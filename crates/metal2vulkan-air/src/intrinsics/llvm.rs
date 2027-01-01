//! The closed `llvm.*` set: kept operations, the markers decode drops, and the Apple GPU family
//! `llvm.agx<N>.*`.
//!
//! An `llvm.*` name is a base name followed by its overload suffix. The overload types are read
//! from the declaration and the suffix must spell them (LLVM's own reader refuses a misspelled
//! intrinsic). Pointer overloads are spelled `p<space>` (opaque) or `p<space><pointee>` (typed);
//! only the space is checked, pointees being decode-only.

use super::sig::{ImmKind, Immediates, Operand, Signature};
use super::ty::{self, Elem, NumTy};
use super::Sign;
use crate::error::IntrinsicError;
use crate::ir::{AddrSpace, Sym, Type, TypeId, TypeTable};

/// A kept floating-point `llvm.*` operation, `T (T × n)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LlvmFloatOp {
    /// `llvm.fmuladd`: `a * b + c`, fused or not as the backend chooses (LangRef).
    FMulAdd,
    /// `llvm.fma`: `a * b + c`, rounded once.
    Fma,
    /// `llvm.fabs`: the absolute value.
    FAbs,
    /// `llvm.minnum`: IEEE `minNum`, the lesser operand, or the other one where one is a NaN.
    MinNum,
    /// `llvm.maxnum`: IEEE `maxNum`, the greater operand, or the other one where one is a NaN.
    MaxNum,
    /// `llvm.exp2`: libm's `exp2` (LangRef), which Apple's math library defines `air.exp2` as.
    Exp2,
    /// `llvm.log2`: libm's `log2` (LangRef), which Apple's math library defines `air.log2` as.
    Log2,
    /// `llvm.sqrt`: the IEEE square root (LangRef), which Apple's math library defines
    /// `air.sqrt` as.
    Sqrt,
    /// `llvm.copysign`: the magnitude of the first operand with the sign bit of the second
    /// (LangRef), exact for every operand, NaNs and zeros included.
    CopySign,
    /// `llvm.floor`: libm's `floor` (LangRef), which `__builtin_floorf` and, in the lanes of a
    /// vector, `__builtin_elementwise_floor` are in MSL. Metal's back end takes it and the six
    /// below; it stops at `llvm.sin`, `llvm.cos`, `llvm.pow`, `llvm.log10`, `llvm.nearbyint` and
    /// `llvm.roundeven`.
    Floor,
    /// `llvm.ceil`: libm's `ceil` (LangRef).
    Ceil,
    /// `llvm.trunc`: libm's `trunc` (LangRef).
    Trunc,
    /// `llvm.round`: libm's `round` (LangRef), a tie away from zero.
    Round,
    /// `llvm.rint`: libm's `rint` (LangRef), a tie to the even number.
    Rint,
    /// `llvm.exp`: libm's `exp` (LangRef).
    Exp,
    /// `llvm.log`: libm's `log` (LangRef).
    Log,
}

/// A kept integer `llvm.*` operation, `T (T × n)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LlvmIntOp {
    /// `llvm.smax`: the signed maximum.
    SMax,
    /// `llvm.smin`: the signed minimum.
    SMin,
    /// `llvm.umax`: the unsigned maximum.
    UMax,
    /// `llvm.umin`: the unsigned minimum.
    UMin,
    /// `llvm.fshl`: funnel shift left, the high half of `a:b` shifted left by `c` modulo the width.
    Fshl,
    /// `llvm.fshr`: funnel shift right, the low half of `a:b` shifted right by `c` modulo the
    /// width.
    Fshr,
    /// `llvm.bswap`: the bytes in reverse order (a width that is a multiple of 16 bits).
    Bswap,
    /// `llvm.bitreverse`: the bits in reverse order.
    BitReverse,
    /// `llvm.ctpop`: the number of set bits.
    Ctpop,
    /// `llvm.uadd.sat`: unsigned saturating addition.
    UAddSat,
    /// `llvm.usub.sat`: unsigned saturating subtraction.
    USubSat,
    /// `llvm.sadd.sat`: signed saturating addition.
    SAddSat,
    /// `llvm.ssub.sat`: signed saturating subtraction.
    SSubSat,
}

/// An `llvm.*.with.overflow` operation: the wrapped answer, and whether it is not the exact one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OverflowOp {
    /// `llvm.sadd.with.overflow` and `llvm.uadd.with.overflow`.
    Add,
    /// `llvm.ssub.with.overflow` and `llvm.usub.with.overflow`.
    Sub,
    /// `llvm.smul.with.overflow` and `llvm.umul.with.overflow`.
    Mul,
}

/// An Apple GPU (`llvm.agx<N>.*`) operation.
///
/// The modeled operations are those whose contract was measured on Apple GPUs: the `agx3`
/// lane-masked accesses and their mask builder (lane `i` of an emask access is active exactly when
/// bit `i` of the first `i16` mask is set; the second `i16` is a constant of the shape; the third,
/// the element stride, has no effect), the `agx2` cluster number, the `agx2` distributed-register
/// matrix multiply-adds, and the `agx2` bit interleave (measured on an M3 Max over every pair of
/// operands).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AgxOp {
    /// `llvm.agx2.cluster.num`: `i32 ()`, the physical GPU cluster the threadgroup runs on.
    ClusterNum,
    /// `llvm.agx2.shfl`: `i32 (i16 a, i16 b)`, the bit interleave: bit `2i` of the result is bit
    /// `i` of `a`, and bit `2i + 1` is bit `i` of `b`.
    Shfl,
    /// `llvm.agx2.{f16,f32}matmad{4x4,8x8}.v2{f16,f32}`: `<2 x T> (<2 x T> a, <2 x T> b,
    /// <2 x T> c)`, `c + a·b` over the 8x8 tile (or over each of its four 4x4 quadrants) whose
    /// cells are distributed two per lane over the 32 lanes of the simdgroup. `elem` is `F16`
    /// or `F32`; `dim` is 4 or 8.
    MatMad {
        /// The element: `F16` or `F32`.
        elem: Elem,
        /// The tile dimension: 4 (each 4x4 quadrant) or 8.
        dim: u8,
    },
    /// `llvm.agx3.edgecheck`: `i16 (i32 base, i32 low, i32 count)`, the four-lane activity mask.
    EdgeCheck,
    /// `llvm.agx3.load.with.emask.<space>.<T>`: `T (ptr, i16 mask, i16 shape, i16 stride)`.
    LoadEmask {
        /// The memory the name spells: `global` (device) or `local` (threadgroup).
        space: AddrSpace,
        /// The loaded type: a 2- or 4-lane vector of `i8`, `i16`, or `i32`.
        ty: NumTy,
    },
    /// `llvm.agx3.store.with.emask.<space>.<T>`: `void (ptr, T, i16 mask, i16 shape, i16
    /// stride)`.
    StoreEmask {
        /// The memory the name spells: `global` (device) or `local` (threadgroup).
        space: AddrSpace,
        /// The stored type: a 2- or 4-lane vector of `i8`, `i16`, or `i32`.
        ty: NumTy,
    },
    /// No exact contract is modeled (the `wide` forms, one-lane vectors, and every other AGX
    /// operation); lowering refuses it. The name is kept for diagnostics.
    Unmodeled(Sym),
}

impl AgxOp {
    /// Parse the name after `llvm.agx<N>.` for generation `gen`.
    fn parse(gen: &str, rest: &str) -> Option<AgxOp> {
        match gen {
            "2" => AgxOp::parse2(rest),
            "3" => AgxOp::parse3(rest),
            _ => None,
        }
    }

    /// Parse an `agx2` name: the cluster number, the bit interleave, and the matrix
    /// multiply-adds, whose overload suffix must spell their element (`v2f16` or `v2f32`).
    fn parse2(rest: &str) -> Option<AgxOp> {
        match rest {
            "cluster.num" => return Some(AgxOp::ClusterNum),
            "shfl" => return Some(AgxOp::Shfl),
            _ => {}
        }
        let (op, suffix) = rest.split_once('.')?;
        let (elem, dim) = match op {
            "f16matmad4x4" => (Elem::F16, 4),
            "f16matmad8x8" => (Elem::F16, 8),
            "f32matmad4x4" => (Elem::F32, 4),
            "f32matmad8x8" => (Elem::F32, 8),
            _ => return None,
        };
        (NumTy::parse(suffix)? == NumTy { elem, lanes: 2 }).then_some(AgxOp::MatMad { elem, dim })
    }

    /// Parse an `agx3` name: the edge check and the emask accesses.
    fn parse3(rest: &str) -> Option<AgxOp> {
        if rest == "edgecheck" {
            return Some(AgxOp::EdgeCheck);
        }
        let (load, rest) = if let Some(r) = rest.strip_prefix("load.with.emask.") {
            (true, r)
        } else {
            (false, rest.strip_prefix("store.with.emask.")?)
        };
        let (space, ty) = rest.split_once('.')?;
        let space =
            ty::space(space).filter(|s| matches!(s, AddrSpace::Device | AddrSpace::Threadgroup))?;
        let ty = NumTy::parse(ty)?;
        let ok = matches!(ty.elem, Elem::I8 | Elem::I16 | Elem::I32) && matches!(ty.lanes, 2 | 4);
        ok.then_some(if load {
            AgxOp::LoadEmask { space, ty }
        } else {
            AgxOp::StoreEmask { space, ty }
        })
    }

    fn signature(&self) -> Option<Signature> {
        let i16s = Operand::Num(NumTy::scalar(Elem::I16));
        let i32s = Operand::Num(NumTy::scalar(Elem::I32));
        Some(match *self {
            AgxOp::ClusterNum => Signature::new(i32s, &[]),
            AgxOp::Shfl => Signature::new(i32s, &[i16s, i16s]),
            AgxOp::MatMad { elem, .. } => {
                let v2 = Operand::Num(NumTy { elem, lanes: 2 });
                Signature::new(v2, &[v2, v2, v2])
            }
            AgxOp::EdgeCheck => Signature::new(i16s, &[i32s, i32s, i32s]),
            AgxOp::LoadEmask { space, ty } => {
                Signature::new(Operand::Num(ty), &[Operand::Ptr(space), i16s, i16s, i16s])
            }
            AgxOp::StoreEmask { space, ty } => Signature::new(
                Operand::Void,
                &[Operand::Ptr(space), Operand::Num(ty), i16s, i16s, i16s],
            ),
            AgxOp::Unmodeled(_) => return None,
        })
    }
}

/// A decoded `llvm.*` intrinsic.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LlvmIntrinsic {
    /// A kept floating-point operation.
    Float {
        /// The operation.
        op: LlvmFloatOp,
        /// The overload type: the result and every operand.
        ty: NumTy,
    },
    /// A kept integer operation.
    Int {
        /// The operation.
        op: LlvmIntOp,
        /// The overload type: the result and every operand.
        ty: NumTy,
    },
    /// A kept integer operation on a scalar integer of a width no [`NumTy`] names (2 to 63 bits
    /// but 8, 16 and 32), as Metal's compiler leaves OpenCL C's fences computing their flags with
    /// `llvm.bitreverse.i2`. Canonicalization folds it over constants; lowering refuses one that
    /// remains.
    NarrowInt {
        /// The operation.
        op: LlvmIntOp,
        /// The width in bits of the result and of every operand.
        bits: u8,
    },
    /// `llvm.{s,u}{add,sub,mul}.with.overflow`, `{T, i1 × n} (T, T)`. Metal's compiler makes them of a
    /// test that asks whether a product or a sum fits its type. Canonicalization replaces each by the
    /// arithmetic it is.
    Overflowing {
        /// The operation.
        op: OverflowOp,
        /// Whether the operands are signed.
        sign: Sign,
        /// The overload type: every operand and the result's first member.
        ty: NumTy,
    },
    /// `llvm.abs`, with its `is_int_min_poison` immediate.
    Abs {
        /// The integer overload type.
        ty: NumTy,
        /// The `is_int_min_poison` immediate: whether the result for the minimum integer is poison.
        int_min_poison: bool,
    },
    /// `llvm.cttz`, with its `is_zero_poison` immediate.
    Cttz {
        /// The integer overload type.
        ty: NumTy,
        /// The `is_zero_poison` immediate: whether the result for a zero operand is poison.
        zero_poison: bool,
    },
    /// `llvm.ctlz`, with its `is_zero_poison` immediate.
    Ctlz {
        /// The integer overload type.
        ty: NumTy,
        /// The `is_zero_poison` immediate: whether the result for a zero operand is poison.
        zero_poison: bool,
    },
    /// `llvm.memset(dst, i8, len, i1 volatile)`.
    Memset {
        /// The destination pointer's address space.
        dst: AddrSpace,
        /// The length operand's type: `I32` or `I64`.
        len: Elem,
        /// The `isvolatile` immediate.
        volatile: bool,
    },
    /// `llvm.memcpy(dst, src, len, i1 volatile)`, and `llvm.memmove`, whose ranges may overlap.
    Memcpy {
        /// The destination pointer's address space.
        dst: AddrSpace,
        /// The source pointer's address space.
        src: AddrSpace,
        /// The length operand's type: `I32` or `I64`.
        len: Elem,
        /// The `isvolatile` immediate.
        volatile: bool,
        /// Whether it is `llvm.memmove`.
        overlaps: bool,
    },
    /// An Apple GPU operation, `llvm.agx<N>.*`.
    Agx(AgxOp),
}

/// The markers decode drops: semantic no-ops when their facts are not exploited (dropping a
/// lifetime marker only extends a lifetime), the debug markers, which execute nothing, the AGX
/// yield, whose only effect is a delay, and the prefetch, whose only effect is on a cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Dropped {
    /// `llvm.lifetime.start`: the start of an object's lifetime.
    LifetimeStart,
    /// `llvm.lifetime.end`: the end of an object's lifetime.
    LifetimeEnd,
    /// `llvm.assume`: an optimizer hint that its `i1` operand is true.
    Assume,
    /// `llvm.experimental.noalias.scope.decl`: a noalias scope declaration for alias analysis.
    NoAliasScopeDecl,
    /// `llvm.dbg.value`: `void (metadata, metadata, metadata)`, a debug marker telling the debugger
    /// that a source variable (the second operand) holds a value (the first, under the expression
    /// the third names) from here on. Full debug info (`xcrun metal -g`) writes one for a local
    /// kept in registers. A debug marker executes nothing: it reads and writes no memory and
    /// returns nothing (LLVM's "Source Level Debugging with LLVM"), so dropping it is by structure,
    /// the program unchanged, not a near-equivalent.
    DbgValue,
    /// `llvm.dbg.declare`: `void (metadata, metadata, metadata)`, a debug marker telling the
    /// debugger that a source variable (the second operand) lives at an address (the first, under
    /// the expression the third names) for its whole scope. Full debug info writes one for a
    /// local kept in memory (an `alloca`). It executes nothing, as [`Dropped::DbgValue`] does, so
    /// dropping it is by structure too.
    DbgDeclare,
    /// `llvm.agx3.yield`: `void (i16 n)`, the calling thread pausing for a time that grows with
    /// `n` (the backoff of a spin loop; the refinement). Measured on an M3 Max and an M4: it reads
    /// and writes nothing (every word of a kernel that yields between its arithmetic, stores and
    /// loads is the word without the yields), a decoupled-lookback chain across threadgroups gives
    /// the same words with and without it, and one call costs from under 0.1 µs at `n = 0` to about
    /// 0.7 ms at `n = 65535` (10 to 12 ns per unit of a large `n`). A delay is no answer a program
    /// can read, so decode drops the call.
    AgxYield,
    /// `llvm.prefetch`: `void (ptr, i32 rw, i32 locality, i32 cache)`, a hint that the memory at the
    /// pointer is about to be read or written, which changes no behaviour of the program (LangRef).
    /// OpenCL C's `prefetch(p, n)` is it.
    Prefetch,
}

/// What a base name decodes to, before its overloads are read.
#[derive(Clone, Copy, Debug)]
pub(super) enum Base {
    Float(LlvmFloatOp),
    Int(LlvmIntOp),
    Overflowing(OverflowOp, Sign),
    Abs,
    Cttz,
    Ctlz,
    Memset,
    Memcpy { overlaps: bool },
    Drop(Dropped),
}

/// The name of [`Dropped::AgxYield`] after `llvm.`; it has no overload suffix.
const AGX_YIELD: &str = "agx3.yield";

/// Every base name.
pub(super) const BASES: &[(&str, Base)] = &[
    ("fmuladd", Base::Float(LlvmFloatOp::FMulAdd)),
    ("fma", Base::Float(LlvmFloatOp::Fma)),
    ("fabs", Base::Float(LlvmFloatOp::FAbs)),
    ("minnum", Base::Float(LlvmFloatOp::MinNum)),
    ("maxnum", Base::Float(LlvmFloatOp::MaxNum)),
    ("exp2", Base::Float(LlvmFloatOp::Exp2)),
    ("log2", Base::Float(LlvmFloatOp::Log2)),
    ("sqrt", Base::Float(LlvmFloatOp::Sqrt)),
    ("copysign", Base::Float(LlvmFloatOp::CopySign)),
    ("floor", Base::Float(LlvmFloatOp::Floor)),
    ("ceil", Base::Float(LlvmFloatOp::Ceil)),
    ("trunc", Base::Float(LlvmFloatOp::Trunc)),
    ("round", Base::Float(LlvmFloatOp::Round)),
    ("rint", Base::Float(LlvmFloatOp::Rint)),
    ("exp", Base::Float(LlvmFloatOp::Exp)),
    ("log", Base::Float(LlvmFloatOp::Log)),
    ("smax", Base::Int(LlvmIntOp::SMax)),
    ("smin", Base::Int(LlvmIntOp::SMin)),
    ("umax", Base::Int(LlvmIntOp::UMax)),
    ("umin", Base::Int(LlvmIntOp::UMin)),
    ("fshl", Base::Int(LlvmIntOp::Fshl)),
    ("fshr", Base::Int(LlvmIntOp::Fshr)),
    ("bswap", Base::Int(LlvmIntOp::Bswap)),
    ("bitreverse", Base::Int(LlvmIntOp::BitReverse)),
    ("ctpop", Base::Int(LlvmIntOp::Ctpop)),
    ("uadd.sat", Base::Int(LlvmIntOp::UAddSat)),
    ("usub.sat", Base::Int(LlvmIntOp::USubSat)),
    ("sadd.sat", Base::Int(LlvmIntOp::SAddSat)),
    ("ssub.sat", Base::Int(LlvmIntOp::SSubSat)),
    (
        "sadd.with.overflow",
        Base::Overflowing(OverflowOp::Add, Sign::Signed),
    ),
    (
        "uadd.with.overflow",
        Base::Overflowing(OverflowOp::Add, Sign::Unsigned),
    ),
    (
        "ssub.with.overflow",
        Base::Overflowing(OverflowOp::Sub, Sign::Signed),
    ),
    (
        "usub.with.overflow",
        Base::Overflowing(OverflowOp::Sub, Sign::Unsigned),
    ),
    (
        "smul.with.overflow",
        Base::Overflowing(OverflowOp::Mul, Sign::Signed),
    ),
    (
        "umul.with.overflow",
        Base::Overflowing(OverflowOp::Mul, Sign::Unsigned),
    ),
    ("abs", Base::Abs),
    ("cttz", Base::Cttz),
    ("ctlz", Base::Ctlz),
    ("memset", Base::Memset),
    ("memcpy", Base::Memcpy { overlaps: false }),
    ("memmove", Base::Memcpy { overlaps: true }),
    ("lifetime.start", Base::Drop(Dropped::LifetimeStart)),
    ("lifetime.end", Base::Drop(Dropped::LifetimeEnd)),
    ("assume", Base::Drop(Dropped::Assume)),
    (
        "experimental.noalias.scope.decl",
        Base::Drop(Dropped::NoAliasScopeDecl),
    ),
    ("dbg.value", Base::Drop(Dropped::DbgValue)),
    ("dbg.declare", Base::Drop(Dropped::DbgDeclare)),
    ("prefetch", Base::Drop(Dropped::Prefetch)),
];

/// The marker family an `llvm.*` symbol name belongs to when decode drops its calls, judged from
/// the name alone (the same base-name table decode uses). Tools that compare decoded IR with a
/// textual disassembly use this to discount the calls decode removes.
pub fn dropped_family(symbol: &str) -> Option<Dropped> {
    let rest = symbol.strip_prefix("llvm.")?;
    match longest_base(rest)?.0 {
        Base::Drop(dropped) => Some(dropped),
        _ => None,
    }
}

/// The longest base that is the whole of `rest`, a name past `llvm.`, or followed by a `.`, with
/// what follows it.
fn longest_base(rest: &str) -> Option<(Base, Option<&str>)> {
    if rest == AGX_YIELD {
        return Some((Base::Drop(Dropped::AgxYield), None));
    }
    let matching = BASES.iter().filter_map(|&(name, base)| {
        let r = rest.strip_prefix(name)?;
        match r.strip_prefix('.') {
            Some(suffix) => Some((name.len(), base, Some(suffix))),
            None => r.is_empty().then_some((name.len(), base, None)),
        }
    });
    let (_, base, suffix) = matching.max_by_key(|&(len, ..)| len)?;
    Some((base, suffix))
}

impl LlvmFloatOp {
    fn arity(self) -> usize {
        match self {
            LlvmFloatOp::FAbs
            | LlvmFloatOp::Exp2
            | LlvmFloatOp::Log2
            | LlvmFloatOp::Sqrt
            | LlvmFloatOp::Floor
            | LlvmFloatOp::Ceil
            | LlvmFloatOp::Trunc
            | LlvmFloatOp::Round
            | LlvmFloatOp::Rint
            | LlvmFloatOp::Exp
            | LlvmFloatOp::Log => 1,
            LlvmFloatOp::MinNum | LlvmFloatOp::MaxNum | LlvmFloatOp::CopySign => 2,
            LlvmFloatOp::FMulAdd | LlvmFloatOp::Fma => 3,
        }
    }
}

impl LlvmIntOp {
    fn arity(self) -> usize {
        match self {
            LlvmIntOp::Bswap | LlvmIntOp::BitReverse | LlvmIntOp::Ctpop => 1,
            LlvmIntOp::Fshl | LlvmIntOp::Fshr => 3,
            _ => 2,
        }
    }
}

/// A classified `llvm.*` declaration.
#[derive(Clone, Copy, Debug)]
pub(super) enum Parsed {
    Kept(LlvmIntrinsic),
    Dropped(Dropped),
}

/// Why a name in the `llvm.` namespace did not decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fail {
    /// Outside the closed set (a base or overload type the model does not name).
    Unknown,
    /// A known base whose declaration or suffix disagrees with it.
    Mismatch,
}

fn check(ok: bool) -> Result<(), Fail> {
    if ok {
        Ok(())
    } else {
        Err(Fail::Mismatch)
    }
}

/// Whether `text` is one pointer into `want` as an overload suffix spells it: `p<space>`, and the
/// pointee where the module's pointers are typed.
fn spells_pointer(text: &str, want: AddrSpace) -> bool {
    ty::pointer(text).is_some_and(|(space, pointee)| {
        space == want && (pointee.is_empty() || spells_type(pointee))
    })
}

/// The types an overload suffix spells by a word alone (`getMangledTypeStr`), but for the integers.
const WORDS: [&str; 11] = [
    "isVoid", "Metadata", "f16", "bf16", "f32", "f64", "f80", "f128", "ppcf128", "x86mmx", "x86amx",
];

/// Whether `text` is one type as LLVM spells it in an overload suffix (`getMangledTypeStr`): a word,
/// `i<bits>`, or one of these around others: `p<space>`, `a<length>`, `v<lanes>` and `nxv<lanes>`
/// before one, `sl_ ... s` around a literal struct's fields, `f_ ... f` around a function's types.
///
/// A named struct is `s_<name>s`, with the name as it is: `s_struct.Corners` is `%struct.Corner`.
/// A name may hold anything, the `.` between two overloads and the spelling of another type
/// included, so what follows the first `s_` is held to nothing but the ends of what is open.
fn spells_type(text: &str) -> bool {
    match spelled(text) {
        Some(Spelled::Whole) => true,
        Some(Spelled::Named { name, close }) => closes(name, name.find('s'), close),
        None => false,
    }
}

/// What the types at the start of an overload suffix come to.
enum Spelled<'t> {
    /// One type and nothing after it.
    Whole,
    /// A named struct: the text past its `s_`, and the letter that ends the outermost literal
    /// struct or function around it, where there is one.
    Named { name: &'t str, close: Option<char> },
}

/// Whether `name`, the text past a named struct's `s_`, ends that struct and around it what `close`
/// ends. `first` is where the first `s` is in `name`, or in a longer text `name` starts.
fn closes(name: &str, first: Option<usize>, close: Option<char>) -> bool {
    match close {
        None => name.ends_with('s'),
        Some(end) => name
            .strip_suffix(end)
            .is_some_and(|name| first.is_some_and(|at| at < name.len())),
    }
}

/// Whether `text` is a pointer into `to`, a `.` and one into `from`, as an overload suffix spells
/// them. A named pointee may hold a `.`, so each `.` past the start of the first pointer's name may be
/// the one between the two. What stands before that name is read once, and each try of a second
/// pointer ends at the next `.` or at a name, so the work is linear in `text`.
fn spells_two(text: &str, to: AddrSpace, from: AddrSpace) -> bool {
    let Some((word, rest)) = text.split_once('.') else {
        return false;
    };
    let Some((_, pointee)) = ty::pointer(word).filter(|&(space, _)| space == to) else {
        return false;
    };
    let (start, close) = match spelled(pointee) {
        Some(Spelled::Named { name, close }) => (word.len() - name.len(), close),
        None if !pointee.is_empty() => return false,
        _ => return spells_pointer(rest, from),
    };
    let named = text.get(start..).unwrap_or_default();
    let first = named.find('s');
    named.match_indices('.').any(|(at, dot)| {
        let (name, second) = named.split_at(at);
        closes(name, first, close)
            && (second.strip_prefix(dot)).is_some_and(|second| spells_pointer(second, from))
    })
}

/// What `text` spells, or `None` where it spells no type.
fn spelled(text: &str) -> Option<Spelled<'_>> {
    let after_digits = |s: &'_ str| {
        let digits = s.bytes().take_while(u8::is_ascii_digit).count();
        s.get(digits..).filter(|_| digits > 0).map(str::len)
    };
    // The text left once `s` and the digits after it are taken.
    let counted = |rest: &str, s: &str| rest.strip_prefix(s).and_then(after_digits);
    let mut rest = text;
    // The letters that end the structs and functions around `rest`, and whether a type must follow.
    let (mut open, mut wanted) = (Vec::new(), true);
    while wanted || !open.is_empty() {
        let around = (["p", "a", "v", "nxv"].iter()).find_map(|s| counted(rest, s));
        if let Some(left) = around {
            rest = &rest[rest.len() - left..];
            wanted = true;
            continue;
        }
        if let Some(name) = rest.strip_prefix("s_") {
            let close = open.first().copied();
            return Some(Spelled::Named { name, close });
        }
        let group = [("sl_", 's'), ("f_", 'f')];
        if let Some((left, end)) =
            (group.iter()).find_map(|&(s, end)| Some((rest.strip_prefix(s)?, end)))
        {
            rest = left;
            open.push(end);
            wanted = false;
            continue;
        }
        let word = WORDS.iter().find_map(|w| rest.strip_prefix(w));
        if let Some(left) = word {
            rest = left;
        } else if let Some(left) = counted(rest, "i") {
            rest = &rest[rest.len() - left..];
        } else if let (false, Some(end)) = (wanted, open.pop()) {
            // A function that takes more ends in a word of its own.
            let last = rest.strip_prefix("vararg").filter(|_| end == 'f');
            rest = last.unwrap_or(rest).strip_prefix(end)?;
        } else {
            return None;
        }
        wanted = false;
    }
    rest.is_empty().then_some(Spelled::Whole)
}

/// Parse `rest` (the name after `llvm.`) against its declaration type.
pub(super) fn parse(
    rest: &str,
    sym: Sym,
    types: &TypeTable,
    fn_ty: TypeId,
) -> Result<Parsed, Fail> {
    let (base, suffix) = if let Some(found) = longest_base(rest) {
        found
    } else if let Some(after) = rest.strip_prefix("agx") {
        let n = after.bytes().take_while(u8::is_ascii_digit).count();
        if let (Some(gen), Some(op)) = (
            after.get(..n),
            after.get(n..).and_then(|r| r.strip_prefix('.')),
        ) {
            if n > 0 {
                let op = AgxOp::parse(gen, op).unwrap_or(AgxOp::Unmodeled(sym));
                return Ok(Parsed::Kept(LlvmIntrinsic::Agx(op)));
            }
        }
        return Err(Fail::Unknown);
    } else {
        return Err(Fail::Unknown);
    };
    let Some(Type::Function {
        ret,
        params,
        vararg: false,
    }) = types.get(fn_ty)
    else {
        return Err(Fail::Mismatch);
    };
    let param = |i: usize| params.get(i).copied().ok_or(Fail::Mismatch);
    // An overload type the model does not name is outside the closed set, not a mismatch.
    let num = |id: TypeId| NumTy::of(types, id).ok_or(Fail::Unknown);
    let space = |id: TypeId| match types.get(id) {
        Some(Type::Ptr { space }) => Ok(*space),
        _ => Err(Fail::Mismatch),
    };
    let token = |i: usize| suffix.and_then(|s| s.split('.').nth(i));
    let count = |n: usize| check(suffix.map_or(0, |s| s.split('.').count()) == n);
    let spells = |i: usize, ty: NumTy| check(token(i).and_then(NumTy::parse) == Some(ty));
    let spells_ptr = |want: AddrSpace| check(suffix.is_some_and(|s| spells_pointer(s, want)));
    // The suffix of a memory intrinsic: its pointers, then its length.
    let length = |len: Elem| match suffix.and_then(|s| s.rsplit_once('.')) {
        Some((pointers, last)) if NumTy::parse(last) == Some(NumTy::scalar(len)) => Ok(pointers),
        _ => Err(Fail::Mismatch),
    };
    let op = match base {
        Base::Float(op) => {
            let ty = num(*ret)?;
            check(ty.elem.is_float() && params.len() == op.arity())?;
            count(1)?;
            spells(0, ty)?;
            LlvmIntrinsic::Float { op, ty }
        }
        Base::Int(op) => match types.get(*ret) {
            // A scalar integer of a width no `NumTy` names, the result and every operand.
            Some(&Type::Int(bits)) if NumTy::of(types, *ret).is_none() => {
                let bswap_ok = op != LlvmIntOp::Bswap || bits % 16 == 0;
                check(
                    (2..64).contains(&bits)
                        && bswap_ok
                        && params.len() == op.arity()
                        && params.iter().all(|p| p == ret),
                )?;
                count(1)?;
                let width = token(0).and_then(|t| t.strip_prefix('i'));
                check(width.and_then(|w| w.parse::<u8>().ok()) == Some(bits))?;
                LlvmIntrinsic::NarrowInt { op, bits }
            }
            _ => {
                let ty = num(*ret)?;
                let bswap_ok = op != LlvmIntOp::Bswap || ty.elem.bits() % 16 == 0;
                check(ty.elem.is_int() && bswap_ok && params.len() == op.arity())?;
                count(1)?;
                spells(0, ty)?;
                LlvmIntrinsic::Int { op, ty }
            }
        },
        Base::Overflowing(op, sign) => {
            let ty = num(param(0)?)?;
            let Some(Type::Struct { fields, .. }) = types.get(*ret) else {
                return Err(Fail::Mismatch);
            };
            let [value, flag] = **fields else {
                return Err(Fail::Mismatch);
            };
            let one_bit = NumTy::of(types, flag);
            check(
                ty.elem.is_int()
                    && params.len() == 2
                    && params.iter().all(|p| *p == value)
                    && one_bit.is_some_and(|f| f.elem == Elem::I1 && f.lanes == ty.lanes),
            )?;
            count(1)?;
            spells(0, ty)?;
            LlvmIntrinsic::Overflowing { op, sign, ty }
        }
        Base::Abs | Base::Cttz | Base::Ctlz => {
            let ty = num(*ret)?;
            check(ty.elem.is_int())?;
            count(1)?;
            spells(0, ty)?;
            match base {
                Base::Abs => LlvmIntrinsic::Abs {
                    ty,
                    int_min_poison: false,
                },
                Base::Cttz => LlvmIntrinsic::Cttz {
                    ty,
                    zero_poison: false,
                },
                _ => LlvmIntrinsic::Ctlz {
                    ty,
                    zero_poison: false,
                },
            }
        }
        Base::Memset => {
            let (dst, len) = (space(param(0)?)?, len_elem(types, param(2)?)?);
            check(spells_pointer(length(len)?, dst))?;
            LlvmIntrinsic::Memset {
                dst,
                len,
                volatile: false,
            }
        }
        Base::Memcpy { overlaps } => {
            let (dst, src) = (space(param(0)?)?, space(param(1)?)?);
            let len = len_elem(types, param(2)?)?;
            check(spells_two(length(len)?, dst, src))?;
            LlvmIntrinsic::Memcpy {
                dst,
                src,
                len,
                volatile: false,
                overlaps,
            }
        }
        Base::Drop(d) => {
            match d {
                // `(ptr)` (LLVM 21+) or `(i64 size, ptr)`, overloaded on the pointer.
                Dropped::LifetimeStart | Dropped::LifetimeEnd => {
                    let ptr = match params.len() {
                        1 => param(0)?,
                        2 if NumTy::of(types, param(0)?) == Some(NumTy::scalar(Elem::I64)) => {
                            param(1)?
                        }
                        _ => return Err(Fail::Mismatch),
                    };
                    spells_ptr(space(ptr)?)?;
                }
                Dropped::Assume => {
                    count(0)?;
                    check(
                        params.len() == 1
                            && NumTy::of(types, param(0)?) == Some(NumTy::scalar(Elem::I1)),
                    )?;
                }
                Dropped::NoAliasScopeDecl => {
                    count(0)?;
                    check(
                        params.len() == 1 && matches!(types.get(param(0)?), Some(Type::Metadata)),
                    )?;
                }
                // `void (metadata, metadata, metadata)`: the location, the variable and the
                // expression.
                Dropped::DbgValue | Dropped::DbgDeclare => {
                    count(0)?;
                    check(
                        params.len() == 3
                            && params
                                .iter()
                                .all(|&p| matches!(types.get(p), Some(Type::Metadata))),
                    )?;
                }
                Dropped::Prefetch => {
                    spells_ptr(space(param(0)?)?)?;
                    check(
                        params.len() == 4
                            && (params.iter().skip(1))
                                .all(|&p| NumTy::of(types, p) == Some(NumTy::scalar(Elem::I32))),
                    )?;
                }
                // `void (i16)`: the operand sets only the delay.
                Dropped::AgxYield => {
                    count(0)?;
                    check(
                        params.len() == 1
                            && NumTy::of(types, param(0)?) == Some(NumTy::scalar(Elem::I16)),
                    )?;
                }
            }
            check(matches!(types.get(*ret), Some(Type::Void)))?;
            return Ok(Parsed::Dropped(d));
        }
    };
    Ok(Parsed::Kept(op))
}

/// The length operand of a memory intrinsic: `i32` or `i64`; another integer width is outside
/// the closed set.
fn len_elem(types: &TypeTable, id: TypeId) -> Result<Elem, Fail> {
    match types.get(id) {
        Some(Type::Int(32)) => Ok(Elem::I32),
        Some(Type::Int(64)) => Ok(Elem::I64),
        Some(Type::Int(_)) => Err(Fail::Unknown),
        _ => Err(Fail::Mismatch),
    }
}

impl LlvmIntrinsic {
    /// The typed signature; `None` for an AGX operation without a modeled contract, and for an
    /// operation on a narrow integer, whose declaration's type the name's parse checks (it has
    /// no immediates and no handles).
    pub fn signature(&self) -> Option<Signature> {
        let flag = Operand::Imm(ImmKind::Bool);
        let mem = |dst: AddrSpace, src: Option<AddrSpace>, len: Elem| {
            let second = match src {
                Some(s) => Operand::Ptr(s),
                None => Operand::Num(NumTy::scalar(Elem::I8)),
            };
            Signature::new(
                Operand::Void,
                &[
                    Operand::Ptr(dst),
                    second,
                    Operand::Num(NumTy::scalar(len)),
                    flag,
                ],
            )
        };
        Some(match *self {
            LlvmIntrinsic::Float { op, ty } => same(ty, op.arity()),
            LlvmIntrinsic::Int { op, ty } => same(ty, op.arity()),
            LlvmIntrinsic::NarrowInt { .. } | LlvmIntrinsic::Overflowing { .. } => return None,
            LlvmIntrinsic::Abs { ty, .. }
            | LlvmIntrinsic::Cttz { ty, .. }
            | LlvmIntrinsic::Ctlz { ty, .. } => {
                Signature::new(Operand::Num(ty), &[Operand::Num(ty), flag])
            }
            LlvmIntrinsic::Memset { dst, len, .. } => mem(dst, None, len),
            LlvmIntrinsic::Memcpy { dst, src, len, .. } => mem(dst, Some(src), len),
            LlvmIntrinsic::Agx(op) => return op.signature(),
        })
    }

    /// The signature of the declaration an older LLVM wrote for a memory intrinsic, which has an
    /// `i32` alignment before the volatile flag; `None` for any other operation.
    pub(super) fn legacy_signature(&self) -> Option<Signature> {
        let sig = self.signature()?;
        let (ret, params) = (sig.ret, sig.params());
        match self {
            LlvmIntrinsic::Memset { .. } | LlvmIntrinsic::Memcpy { .. } => {
                let (head, flag) = params.split_at(params.len().checked_sub(1)?);
                let mut legacy = head.to_vec();
                legacy.push(Operand::Imm(ImmKind::I32));
                legacy.extend_from_slice(flag);
                Some(Signature::new(ret, &legacy))
            }
            _ => None,
        }
    }

    /// Read the call's immediates into the variant.
    pub(super) fn bind(self, imm: &Immediates<'_>) -> Result<LlvmIntrinsic, IntrinsicError> {
        Ok(match self {
            LlvmIntrinsic::Abs { ty, .. } => LlvmIntrinsic::Abs {
                ty,
                int_min_poison: imm.flag(1)?,
            },
            LlvmIntrinsic::Cttz { ty, .. } => LlvmIntrinsic::Cttz {
                ty,
                zero_poison: imm.flag(1)?,
            },
            LlvmIntrinsic::Ctlz { ty, .. } => LlvmIntrinsic::Ctlz {
                ty,
                zero_poison: imm.flag(1)?,
            },
            LlvmIntrinsic::Memset { dst, len, .. } => LlvmIntrinsic::Memset {
                dst,
                len,
                volatile: imm.flag(3)?,
            },
            LlvmIntrinsic::Memcpy {
                dst,
                src,
                len,
                overlaps,
                ..
            } => LlvmIntrinsic::Memcpy {
                dst,
                src,
                len,
                volatile: imm.flag(3)?,
                overlaps,
            },
            other => other,
        })
    }
}

/// `T (T × n)`.
fn same(ty: NumTy, n: usize) -> Signature {
    let t = Operand::Num(ty);
    Signature::new(t, [t, t, t].get(..n).unwrap_or(&[]))
}
