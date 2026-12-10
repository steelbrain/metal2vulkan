//! Four 4-byte stores at consecutive words of one buffer slot, stored together.
//!
//! **A quad** (`plan`). A run of one block's instructions that holds four plain (neither
//! volatile nor atomic) stores of an `i32` or a `float`, at an alignment of at least 4, through
//! device pointers at byte offsets `k`, `k + 4`, `k + 8` and `k + 12` from one base pointer
//! (its address, below), with nothing between them but instructions that read and write no memory
//! (`pure`). Each of the four is selected as its own store; where all four reach the same one
//! slot (one candidate, not the constant blob, no coherence of their own), the last of them in the
//! block emits the four ([`Quad`]) and the others emit nothing ([`AccessStrategy::Joined`]). Each
//! store moves later only past instructions that touch no memory, so no access is reordered with
//! another, and the bytes each store writes are its own.
//!
//! **The split shape** ([`sink`]). Where a block's last store `S` is followed by nothing but such
//! instructions up to a conditional branch, both successors have that block as their only
//! predecessor, and one of them begins (past its phis and such instructions) with three stores
//! at `S`'s address plus 4, 8 and 12, `S` moves from the block to the start of both successors,
//! after their phis. Every path runs the stores it ran, in the same order with every other access,
//! and the successor that holds the three now holds a quad. It runs on the ordered entry, after
//! the lockstep pass found its pairs, which it orders none of (`lower::simd::lockstep`), and
//! before the memory plan, which sees the moved store.
//!
//! **The store** (`emit`). Where the slot's memory stores 16-byte units (`WordMem::sixteen`: a
//! descriptor slot's `uvec4` view, which the quad declares, or a device address), each invocation
//! tests the first word's offset: where it is a multiple of 16 (the unit index's, or the device
//! address's) and the 16 bytes pass the slot's containment check for 16 bytes, the four words are
//! one 16-byte store; elsewhere they are the four stores as selected, each checked by itself, so a
//! store the in-shader check finds partly outside its buffer keeps every byte inside. Through a
//! robust view the 16-byte store is checked against the view's range, which ends at the bind
//! offset plus the buffer's length rounded up only to `robustStorageBufferAccessSizeAlignment`
//! (at most 4), not at a multiple of 16, and Vulkan lets a device drop the whole unit where it
//! straddles that end. Such a unit holds a word past the end of the Metal buffer, and its words
//! are the program's own four stores, so only a program that stores past its buffer's end, which
//! Metal does not define, reaches one: a defined program's unit lies wholly inside the range. A
//! memory without such units takes the four stores.
//!
//! **The exchange** (`exchanged`). Where the first word's offset is not a multiple of 16, a lane's
//! four words are the last of one unit and the first of the next, and the next unit's other words
//! are its neighbour's (subgroup lane `L + 1`) where the neighbour stores the 16 bytes after it. In
//! a kernel whose slot is a descriptor view, where the IR proves the exchange safe ([`exchangeable`])
//! and the device runs the ballot and shuffle classes in its compute stage, the lane stores that
//! unit as one 16-byte store, of its own words and the neighbour's first ones, read by a shuffle;
//! the neighbour then stores only its words the unit does not hold, unless it stores the unit after
//! it in turn. Both lanes' 16 bytes must be in range, and the neighbour must execute the quad with
//! the lane (the ballot of the lanes executing it); a lane without such a neighbour (the last lane
//! of a subgroup, one whose neighbour takes another way or stores elsewhere) stores those words by
//! themselves. Each word is stored once, by one of the two lanes, with the value its own lane's
//! store gives it. The other lane's store of a word is ordered with nothing the word's own lane
//! does, so the IR must show that no other access, fence or barrier of the invocation can observe
//! the difference: the slot reached by no other argument, the quad's block in no cycle, and no
//! other access of the slot, and no fence, on a path through it. A device without those subgroup
//! classes, and a slot at its device address, take the four stores.
//!
//! **Addresses**. A pointer's byte offset from its base pointer, modulo 2^32, as the access family
//! computes every offset: GEP indices (each scaled by the datalayout's size of what it steps over,
//! struct fields at their offsets), read through `zext`, `sext` and `trunc` between `i32` and
//! `i64`, `add`, `sub`, multiplication or a left shift by a constant, and an `or` with a constant
//! no bit of which the other operand can have set (its known trailing zeros). Any other value is a
//! term of its own. Two addresses with the same base and terms differ by the difference of their
//! constants.

use std::collections::{BTreeMap, BTreeSet};

use crate::air::ir::{
    AddrSpace, BinOp, Block, BlockId, Body, CastOp, Const, Idx, Inst, InstId, InstKind, Module,
    Type, TypeId, TypeLayouts, Value,
};
use crate::air::Entry;
use crate::budget::Meter;
use crate::device::subgroup::OpBits;
use crate::error::{Error, InternalError, InternalKind};
use crate::lower::emit::EmitCx;
use crate::lower::select::SelectCx;
use crate::lower::strategy::Strategy;
use crate::memory::leaf::{self, k32, Path, Units, WordMem, WordOps};
use crate::memory::provenance::Root;
use crate::pipeline::sym::Stage;
use crate::spirv::builder::constructs::{ArmEnd, ArmFn};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::Value as SValue;
use crate::spirv::ir::{
    BinOp as SBinOp, ConstBits, Constant, IoDir, MemAccess, ShuffleOp, Type as SType, UnOp,
};

use super::emit::{access, fat_part, prepare, Mem, Prepared};
use super::{Access, AccessStrategy};

/// How far an address or index is followed through the instructions that compute it.
const DEPTH: u32 = 12;

fn invariant(what: &'static str) -> Error {
    Error::Internal(InternalError::new(InternalKind::Invariant, what))
}

/// Four 4-byte stores of one block at consecutive words of one slot ([`plan`]), in address order:
/// emitted together where the last of them in the block stands.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Quad {
    pub stores: [Access; 4],
    /// Whether the kernel's IR and the device let the quad's lanes exchange their words
    /// ([`exchangeable`]): where its slot is a descriptor view, a lane whose words are not one
    /// 16-byte unit stores the unit they share with its neighbour's (the module doc's exchange).
    pub exchange: bool,
}

impl Quad {
    /// An upper estimate of the SPIR-V words it emits: the four stores, the 16-byte store under
    /// its test, and the exchange's lanes, unit and four tests.
    pub(super) fn words(&self) -> u32 {
        let exchange = if self.exchange { 320 } else { 0 };
        self.stores
            .iter()
            .map(Access::words)
            .fold(96 + exchange, u32::saturating_add)
    }
}

/// The subgroup operation classes the exchange's instructions need in the compute stage: the
/// subgroup's lane and size (`BASIC`), the ballot of the lanes executing it (`BALLOT`), and the
/// reads of a neighbour's values by its lane (`SHUFFLE`).
const EXCHANGE_OPS: OpBits = OpBits::BASIC.union(OpBits::BALLOT).union(OpBits::SHUFFLE);

/// An integer value's terms modulo 2^32: a constant plus multiples of values (none of them zero).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Linear {
    terms: BTreeMap<Value, u32>,
    konst: u32,
}

impl Linear {
    fn konst(k: u32) -> Linear {
        Linear {
            terms: BTreeMap::new(),
            konst: k,
        }
    }

    fn term(v: Value) -> Linear {
        Linear {
            terms: BTreeMap::from([(v, 1)]),
            konst: 0,
        }
    }

    /// `self + k * other`.
    fn plus(mut self, other: &Linear, k: u32) -> Linear {
        self.konst = self.konst.wrapping_add(other.konst.wrapping_mul(k));
        for (v, c) in &other.terms {
            let e = self.terms.entry(*v).or_insert(0);
            *e = e.wrapping_add(c.wrapping_mul(k));
        }
        self.terms.retain(|_, c| *c != 0);
        self
    }

    /// `k * self`.
    fn times(self, k: u32) -> Linear {
        Linear::default().plus(&self, k)
    }
}

/// A pointer as the byte offset of its base pointer ([`Shapes::address`]).
#[derive(Clone, Debug, PartialEq, Eq)]
struct Address {
    base: Value,
    offset: Linear,
}

impl Address {
    /// The bytes from `from` to this address, where both have the same base and terms.
    fn delta(&self, from: &Address) -> Option<u32> {
        (self.base == from.base && self.offset.terms == from.offset.terms)
            .then(|| self.offset.konst.wrapping_sub(from.offset.konst))
    }
}

/// Whether `kind` reads and writes no memory and orders nothing: arithmetic, comparisons, casts,
/// selects, vector and aggregate element operations, and address arithmetic.
fn pure(kind: &InstKind) -> bool {
    matches!(
        kind,
        InstKind::BinOp { .. }
            | InstKind::FNeg { .. }
            | InstKind::Cast { .. }
            | InstKind::ICmp { .. }
            | InstKind::FCmp { .. }
            | InstKind::Select { .. }
            | InstKind::Freeze(_)
            | InstKind::ExtractElement { .. }
            | InstKind::InsertElement { .. }
            | InstKind::ShuffleVector { .. }
            | InstKind::ExtractValue { .. }
            | InstKind::InsertValue { .. }
            | InstKind::Gep { .. }
    )
}

/// What the matches read of an entry's body.
struct Shapes<'a> {
    e: &'a Entry,
    body: &'a Body,
    layouts: &'a TypeLayouts,
}

impl Shapes<'_> {
    fn inst(&self, v: Value) -> Option<&Inst> {
        match v {
            Value::Inst(i) => self.body.insts.get(i),
            _ => None,
        }
    }

    fn ty(&self, v: Value) -> Option<&Type> {
        let t = self.e.module.value_ty(self.e.func, v)?;
        self.e.module.types().get(t)
    }

    /// Whether `v` is an `i32` or an `i64`, whose value modulo 2^32 is its low word's.
    fn word_or_wide(&self, v: Value) -> bool {
        matches!(self.ty(v), Some(Type::Int(32 | 64)))
    }

    /// The bits of integer constant `v`.
    fn int(&self, v: Value) -> Option<u64> {
        let Value::Const(c) = v else {
            return None;
        };
        match self.e.module.consts().get(c)?.value {
            Const::Int(x) => Some(x),
            _ => None,
        }
    }

    /// The value and pointer of a plain store of an `i32` or a `float` through a device pointer at
    /// an alignment of at least 4.
    fn word_store(&self, inst: &Inst) -> Option<(Value, Value)> {
        let InstKind::Store {
            val,
            ptr,
            align,
            volatile: false,
            atomic: None,
        } = &inst.kind
        else {
            return None;
        };
        if align.map_or(1, |a| a.bytes()) < 4 {
            return None;
        }
        if !matches!(
            self.ty(*ptr),
            Some(Type::Ptr {
                space: AddrSpace::Device
            })
        ) {
            return None;
        }
        matches!(self.ty(*val), Some(Type::Int(32) | Type::Float)).then_some((*val, *ptr))
    }

    /// The trailing bits of `i32` or `i64` value `v` known to be zero, at most 32.
    fn zeros(&self, v: Value, depth: u32) -> u32 {
        if let Some(x) = self.int(v) {
            return (x as u32).trailing_zeros();
        }
        if depth == 0 || !self.word_or_wide(v) {
            return 0;
        }
        let d = depth - 1;
        match self.inst(v).map(|i| &i.kind) {
            Some(InstKind::BinOp { op, a, b, .. }) => match op {
                BinOp::Shl => match self.int(*b) {
                    Some(k) if k < 32 => (self.zeros(*a, d) + k as u32).min(32),
                    Some(_) => 32,
                    None => 0,
                },
                BinOp::Mul => (self.zeros(*a, d) + self.zeros(*b, d)).min(32),
                BinOp::And => self.zeros(*a, d).max(self.zeros(*b, d)),
                BinOp::Add | BinOp::Sub | BinOp::Or | BinOp::Xor => {
                    self.zeros(*a, d).min(self.zeros(*b, d))
                }
                _ => 0,
            },
            Some(InstKind::Cast {
                op: CastOp::ZExt | CastOp::SExt | CastOp::Trunc,
                v: x,
            }) if self.word_or_wide(*x) => self.zeros(*x, d),
            _ => 0,
        }
    }

    /// `i32` or `i64` value `v` modulo 2^32 ([`Linear`]).
    fn linear(&self, v: Value, depth: u32) -> Linear {
        if let Some(x) = self.int(v) {
            return Linear::konst(x as u32);
        }
        if depth == 0 || !self.word_or_wide(v) {
            return Linear::term(v);
        }
        let d = depth - 1;
        match self.inst(v).map(|i| &i.kind) {
            Some(InstKind::BinOp { op, a, b, .. }) => match (op, self.int(*a), self.int(*b)) {
                (BinOp::Add, _, _) => self.linear(*a, d).plus(&self.linear(*b, d), 1),
                (BinOp::Sub, _, _) => self.linear(*a, d).plus(&self.linear(*b, d), u32::MAX),
                (BinOp::Mul, _, Some(k)) => self.linear(*a, d).times(k as u32),
                (BinOp::Mul, Some(k), _) => self.linear(*b, d).times(k as u32),
                (BinOp::Shl, _, Some(k)) => match k {
                    0..32 => self.linear(*a, d).times(1 << k),
                    _ => Linear::default(),
                },
                // An `or` of a constant below the other operand's known zero bits adds it.
                (BinOp::Or, _, Some(k)) if self.disjoint(*a, k, d) => {
                    self.linear(*a, d).plus(&Linear::konst(k as u32), 1)
                }
                (BinOp::Or, Some(k), _) if self.disjoint(*b, k, d) => {
                    self.linear(*b, d).plus(&Linear::konst(k as u32), 1)
                }
                _ => Linear::term(v),
            },
            Some(InstKind::Cast {
                op: CastOp::ZExt | CastOp::SExt | CastOp::Trunc,
                v: x,
            }) if self.word_or_wide(*x) => self.linear(*x, d),
            _ => Linear::term(v),
        }
    }

    /// Whether constant `k` has no bit that `v` may have set.
    fn disjoint(&self, v: Value, k: u64, depth: u32) -> bool {
        let z = self.zeros(v, depth);
        z >= 64 || k >> z == 0
    }

    /// Pointer `p` as its base pointer's byte offset: through GEPs whose every index is an `i32` or
    /// an `i64`.
    fn address(&self, p: Value) -> Option<Address> {
        let mut offset = Linear::default();
        let mut at = p;
        for _ in 0..DEPTH {
            let Some(InstKind::Gep {
                src_ty,
                base,
                indices,
                ..
            }) = self.inst(at).map(|i| &i.kind)
            else {
                return Some(Address { base: at, offset });
            };
            offset = offset.plus(&self.gep(*src_ty, indices)?, 1);
            at = *base;
        }
        None
    }

    /// The byte offset a GEP over `src_ty` adds with `indices`.
    fn gep(&self, src_ty: TypeId, indices: &[Value]) -> Option<Linear> {
        let types = self.e.module.types();
        let mut out = Linear::default();
        let mut cur = src_ty;
        for (n, &i) in indices.iter().enumerate() {
            let scale = if n == 0 {
                self.layouts.alloc_size(src_ty)?
            } else {
                match types.get(cur)? {
                    Type::Struct { fields, .. } => {
                        let k = usize::try_from(self.int(i)?).ok()?;
                        let off = *self.layouts.field_offsets(cur)?.get(k)?;
                        out = out.plus(&Linear::konst(off as u32), 1);
                        cur = *fields.get(k)?;
                        continue;
                    }
                    Type::Array { elem, .. } | Type::Vector { elem, .. } => {
                        cur = *elem;
                        self.layouts.alloc_size(*elem)?
                    }
                    _ => return None,
                }
            };
            if !self.word_or_wide(i) {
                return None;
            }
            out = out.plus(&self.linear(i, DEPTH), scale as u32);
        }
        Some(out)
    }

    /// Whether `block` begins, past its phis and pure instructions, with three word stores at
    /// `at` plus 4, 8 and 12, in any order.
    fn leads(&self, block: BlockId, at: &Address) -> bool {
        let mut seen = [false; 3];
        let mut found = 0;
        for (_, inst) in self.body.block_insts(block) {
            if matches!(inst.kind, InstKind::Phi { .. }) || pure(&inst.kind) {
                continue;
            }
            let Some(d) = self
                .word_store(inst)
                .and_then(|(_, p)| self.address(p))
                .and_then(|a| a.delta(at))
            else {
                return false;
            };
            let k = match d {
                4 => 0,
                8 => 1,
                12 => 2,
                _ => return false,
            };
            match seen.get_mut(k) {
                Some(s) if !*s => *s = true,
                _ => return false,
            }
            found += 1;
            if found == 3 {
                return true;
            }
        }
        false
    }

    /// The stores [`sink`] moves: each block's last store, with the two successors it moves to.
    fn sinks(&self, m: &mut Meter) -> Result<Vec<(InstId, [BlockId; 2])>, Error> {
        let mut out = Vec::new();
        for (b, block) in self.body.blocks.iter() {
            m.tick(1)?;
            let Some(InstKind::CondBr { t, f, .. }) = self.body.terminator(b).map(|i| &i.kind)
            else {
                continue;
            };
            let (t, f) = (*t, *f);
            if t == f
                || t == b
                || f == b
                || self.e.cfg.predecessors(t).len() != 1
                || self.e.cfg.predecessors(f).len() != 1
            {
                continue;
            }
            let last = block
                .inst_ids()
                .rev()
                .skip(1)
                .filter_map(|i| Some((i, self.body.insts.get(i)?)))
                .find(|(_, inst)| !pure(&inst.kind));
            let Some((s, inst)) = last else {
                continue;
            };
            let Some(at) = self.word_store(inst).and_then(|(_, p)| self.address(p)) else {
                continue;
            };
            if self.leads(t, &at) || self.leads(f, &at) {
                m.reserve(&mut out, 1)?;
                out.push((s, [t, f]));
            }
        }
        Ok(out)
    }
}

/// Entry `e` with each store `Shapes::sinks` finds moved from its block to the start of the
/// block's two successors (the module doc's split shape). The blocks and their edges are
/// unchanged, so `e`'s control-flow graph and dominator tree stay its own.
pub fn sink(mut e: Entry, m: &mut Meter) -> Result<Entry, Error> {
    let moves = {
        let Some(body) = e.module.func(e.func).and_then(|f| f.body.as_ref()) else {
            return Ok(e);
        };
        let layouts = TypeLayouts::new(&e.layout, e.module.types(), m)?;
        let shapes = Shapes {
            e: &e,
            body,
            layouts: &layouts,
        };
        shapes.sinks(m)?
    };
    if moves.is_empty() {
        return Ok(e);
    }
    let mut parts = e.module.into_parts();
    let out = {
        let body = parts
            .funcs
            .get(e.func)
            .and_then(|f| f.body.as_ref())
            .ok_or_else(|| invariant("the entry has no body"))?;
        moved(body, &moves, m)?
    };
    if let Some(old) = parts
        .funcs
        .get_mut(e.func)
        .ok_or_else(|| invariant("entry out of range"))?
        .body
        .replace(out)
    {
        old.release(m);
    }
    e.module = Module::new(parts, m)?;
    Ok(e)
}

/// `body` with each store of `moves` removed from its block and a copy placed at the start of
/// each of its two blocks, after their phis.
fn moved(body: &Body, moves: &[(InstId, [BlockId; 2])], m: &mut Meter) -> Result<Body, Error> {
    let removed: BTreeSet<InstId> = moves.iter().map(|(s, _)| *s).collect();
    let mut heads: BTreeMap<BlockId, Vec<InstId>> = BTreeMap::new();
    for (s, into) in moves {
        for b in into {
            heads.entry(*b).or_default().push(*s);
        }
    }
    let head_of = |block: &Block, copies: usize| -> Result<Option<usize>, Error> {
        if copies == 0 {
            return Ok(None);
        }
        for (pos, id) in block.inst_ids().enumerate() {
            let inst = body
                .insts
                .get(id)
                .ok_or_else(|| invariant("a block names a missing instruction"))?;
            if !matches!(inst.kind, InstKind::Phi { .. }) {
                return Ok(Some(pos));
            }
        }
        Err(invariant("a block without a terminator"))
    };
    // Each old instruction's id in the output: `None` for a moved store, which nothing reads.
    let mut map: Vec<Option<InstId>> = Vec::new();
    m.reserve(&mut map, body.insts.len())?;
    let mut next = 0u32;
    let bump = |next: &mut u32, by: usize| -> Result<u32, Error> {
        let at = *next;
        *next = u32::try_from(by)
            .ok()
            .and_then(|by| at.checked_add(by))
            .ok_or_else(|| invariant("instruction ids"))?;
        Ok(at)
    };
    for (b, block) in body.blocks.iter() {
        let copies = heads.get(&b).map_or(0, Vec::len);
        let head = head_of(block, copies)?;
        for (pos, id) in block.inst_ids().enumerate() {
            if head == Some(pos) {
                bump(&mut next, copies)?;
            }
            map.push(match removed.contains(&id) {
                true => None,
                false => Some(InstId::new(bump(&mut next, 1)?)),
            });
        }
    }
    let remap = |v: Value| -> Result<Value, Error> {
        match v {
            Value::Inst(i) => map
                .get(i.index())
                .copied()
                .flatten()
                .map(Value::Inst)
                .ok_or_else(|| invariant("an operand names a moved store")),
            other => Ok(other),
        }
    };
    let copy = |inst: &Inst| -> Result<Inst, Error> {
        let mut kind = inst.kind.clone();
        let mut failed = None;
        kind.for_each_value_mut(|val| match remap(*val) {
            Ok(n) => *val = n,
            Err(e) => {
                failed.get_or_insert(e);
            }
        });
        match failed {
            Some(e) => Err(e),
            None => Ok(Inst { ty: inst.ty, kind }),
        }
    };
    let mut out = Body::with_capacity(next as usize, body.blocks.len(), m)?;
    for (b, block) in body.blocks.iter() {
        m.tick(1)?;
        let start = InstId::new(u32::try_from(out.insts.len()).map_err(|_| invariant("ids"))?);
        let copies = heads.get(&b).map(Vec::as_slice).unwrap_or(&[]);
        let head = head_of(block, copies.len())?;
        for (pos, id) in block.inst_ids().enumerate() {
            if head == Some(pos) {
                for s in copies {
                    let inst = body
                        .insts
                        .get(*s)
                        .ok_or_else(|| invariant("a moved store out of range"))?;
                    out.push_inst(copy(inst)?, m)?;
                }
            }
            if removed.contains(&id) {
                continue;
            }
            let inst = body
                .insts
                .get(id)
                .ok_or_else(|| invariant("a block names a missing instruction"))?;
            out.push_inst(copy(inst)?, m)?;
        }
        let end = InstId::new(u32::try_from(out.insts.len()).map_err(|_| invariant("ids"))?);
        out.blocks.push(
            Block {
                start,
                end,
                name: block.name,
            },
            m,
        )?;
    }
    m.release(crate::budget::vec_bytes(&map));
    Ok(out)
}

/// The store access selected for instruction `id`, where it can join a quad: one 4-byte word
/// through one static slot, not the blob, with the function's own coherence.
fn joinable<'s>(
    cx: &SelectCx<'_>,
    strategy: &'s [Option<Strategy>],
    id: InstId,
) -> Option<&'s Access> {
    let vid = cx.values.inst(id)?;
    let Some(Strategy::Access(AccessStrategy::Store(a))) = strategy.get(vid.index())?.as_ref()
    else {
        return None;
    };
    (a.leaf.bytes == 4
        && a.leaf.path == Path::Aligned
        && a.targets.len() == 1
        && !a.blob
        && !a.volatile
        && a.coherence.is_none())
    .then_some(a)
}

/// The quads of `body` (the module doc's), once every instruction is selected: the last store
/// of each becomes its [`Quad`], the other three [`AccessStrategy::Joined`], and its slot gets
/// its `uvec4` view.
pub fn plan(
    cx: &mut SelectCx<'_>,
    body: &Body,
    strategy: &mut [Option<Strategy>],
    m: &mut Meter,
) -> Result<(), Error> {
    let mut quads: Vec<(BlockId, [(InstId, u32); 4])> = Vec::new();
    {
        let shapes = Shapes {
            e: cx.entry,
            body,
            layouts: &cx.memory.layouts,
        };
        let selected: &[Option<Strategy>] = strategy;
        for (b, block) in body.blocks.iter() {
            let mut run: Vec<(InstId, Address)> = Vec::new();
            for id in block.inst_ids() {
                m.tick(1)?;
                let inst = body
                    .insts
                    .get(id)
                    .ok_or_else(|| invariant("a block names a missing instruction"))?;
                let at = shapes
                    .word_store(inst)
                    .filter(|_| joinable(cx, selected, id).is_some())
                    .and_then(|(_, p)| shapes.address(p));
                match at {
                    Some(a) => {
                        run.push((id, a));
                        let window = run.get(run.len().saturating_sub(4)..).unwrap_or(&[]);
                        if let Some(q) = quad_of(window) {
                            m.reserve(&mut quads, 1)?;
                            quads.push((b, q));
                            run.clear();
                        }
                    }
                    None if pure(&inst.kind) => {}
                    None => run.clear(),
                }
            }
        }
    }
    for (b, q) in quads {
        let mut stores = Vec::with_capacity(4);
        for (id, _) in &q {
            let a = joinable(cx, strategy, *id).ok_or_else(|| invariant("a quad's store"))?;
            stores.push(a.clone());
        }
        let first = stores.first().ok_or_else(|| invariant("a quad's store"))?;
        if stores
            .iter()
            .any(|a| a.targets != first.targets || a.null != first.null)
        {
            continue;
        }
        let slot = first.targets.first().map(|t| t.slot);
        let ids = q.map(|(id, _)| id);
        let exchange = match slot {
            Some(slot) => exchangeable(cx, body, (b, &ids), slot, m)?,
            None => false,
        };
        let stores: [Access; 4] = stores
            .try_into()
            .map_err(|_| invariant("a quad of four stores"))?;
        let last = q
            .iter()
            .map(|(id, _)| *id)
            .max()
            .ok_or_else(|| invariant("a quad"))?;
        for (id, _) in &q {
            let vid = cx
                .values
                .inst(*id)
                .ok_or_else(|| invariant("a store's value"))?;
            let s = strategy
                .get_mut(vid.index())
                .ok_or_else(|| invariant("a store's strategy"))?;
            *s = Some(Strategy::Access(AccessStrategy::Joined));
        }
        let vid = cx
            .values
            .inst(last)
            .ok_or_else(|| invariant("a store's value"))?;
        *strategy
            .get_mut(vid.index())
            .ok_or_else(|| invariant("a store's strategy"))? =
            Some(Strategy::Access(AccessStrategy::Quad(Box::new(Quad {
                stores,
                exchange,
            }))));
        if let Some(slot) = slot {
            let vec4 = Units {
                vec4: true,
                ..Units::NONE
            }
            .intersect(Units::storage_on(cx.profile));
            let e = cx.families.access.units.entry(slot).or_insert(Units::NONE);
            *e = e.union(vec4);
        }
    }
    Ok(())
}

/// Whether the quad of stores `ids` in block `q`, reaching memory-plan slot `slot`, may exchange its
/// words with its lanes' (the module doc's exchange), decided from the kernel's IR and the device's
/// subgroup query alone:
///
/// - the function is a kernel, and the device runs [`EXCHANGE_OPS`] in its compute stage
///   (`subgroupSupportedStages`, `subgroupSupportedOperations`);
/// - the slot is a plain buffer argument that Metal's compiler declares unaliased
///   (`air-buffer-no-alias`), no atomic reaches, and whose address neither escapes nor comes back
///   through a pointer of another root (`SlotPlan::wide`), so no access but through the slot
///   reaches its memory;
/// - `q` is in no cycle, so each invocation runs the quad at most once;
/// - no other load, store, atomic or call reaches the slot on a path through `q` (in `q`, or in a
///   block that reaches `q` or that `q` reaches), so each word the quad stores is stored at most
///   once per invocation and read by none;
/// - no fence, barrier, ordered atomic or call that is not an intrinsic stands on such a path:
///   one orders an invocation's own stores, and a lane's words stored by its neighbour are not.
fn exchangeable(
    cx: &SelectCx<'_>,
    body: &Body,
    (q, ids): (BlockId, &[InstId; 4]),
    slot: usize,
    m: &mut Meter,
) -> Result<bool, Error> {
    let kernel = cx.profile.subgroups().kernel;
    if cx.stage != Stage::Kernel || !kernel.supported || !kernel.ops.contains(EXCHANGE_OPS) {
        return Ok(false);
    }
    let Some(plan) = cx.memory.slots.get(slot) else {
        return Ok(false);
    };
    if plan.element.is_some()
        || plan.argument_buffer
        || plan.atomic
        || plan.guest_base
        || plan.wide.read
        || plan.wide.write
        || !super::unaliased(cx.entry, plan.param)
    {
        return Ok(false);
    }
    let root = Root::Param(plan.param);
    let after = reached(&cx.entry.cfg, q, true, m)?;
    let before = reached(&cx.entry.cfg, q, false, m)?;
    let on_path = |b: BlockId| {
        b == q
            || after.get(b.index()).copied().unwrap_or(true)
            || before.get(b.index()).copied().unwrap_or(true)
    };
    let mut clear = !after.get(q.index()).copied().unwrap_or(true);
    for (b, _) in body.blocks.iter() {
        if !clear {
            break;
        }
        m.tick(1)?;
        if !on_path(b) {
            continue;
        }
        for (id, inst) in body.block_insts(b) {
            if ids.contains(&id) {
                continue;
            }
            if orders(&inst.kind) || reaches_root(cx, &inst.kind, root) {
                clear = false;
                break;
            }
        }
    }
    m.release(crate::budget::vec_bytes(&after));
    m.release(crate::budget::vec_bytes(&before));
    Ok(clear)
}

/// The blocks reached from `q` by one or more edges, forward (its successors) or backward (its
/// predecessors), by block index: `q` itself only where it is in a cycle.
fn reached(
    cfg: &crate::air::graph::Cfg<BlockId>,
    q: BlockId,
    forward: bool,
    m: &mut Meter,
) -> Result<Vec<bool>, Error> {
    let n = cfg.node_count();
    let mut seen = Vec::new();
    m.reserve(&mut seen, n)?;
    seen.resize(n, false);
    let mut stack: Vec<BlockId> = Vec::new();
    let next = |b: BlockId, stack: &mut Vec<BlockId>, m: &mut Meter| -> Result<(), Error> {
        match forward {
            true => {
                m.grow(stack, cfg.successors(b).len())?;
                stack.extend(cfg.successors(b));
            }
            false => {
                m.grow(stack, cfg.predecessors(b).len())?;
                stack.extend(cfg.predecessors(b));
            }
        }
        Ok(())
    };
    next(q, &mut stack, m)?;
    while let Some(b) = stack.pop() {
        m.tick(1)?;
        match seen.get_mut(b.index()) {
            Some(s) if !*s => *s = true,
            _ => continue,
        }
        next(b, &mut stack, m)?;
    }
    m.release(crate::budget::vec_bytes(&stack));
    Ok(seen)
}

/// Whether `kind` orders memory or may run what this module does not see: a fence, a barrier, an
/// atomic of an order other than relaxed, or a call to a function that is not an intrinsic.
fn orders(kind: &InstKind) -> bool {
    use crate::air::intrinsics::{AirIntrinsic, MemoryOrder};
    use crate::air::ir::{Callee, Ordering};
    let ordered = |a: &crate::air::ir::Atomic| {
        !matches!(a.ordering, Ordering::Unordered | Ordering::Monotonic)
    };
    match kind {
        InstKind::Fence(_) => true,
        InstKind::Load {
            atomic: Some(a), ..
        }
        | InstKind::Store {
            atomic: Some(a), ..
        }
        | InstKind::AtomicRmw { atomic: a, .. } => ordered(a),
        InstKind::CmpXchg {
            success, failure, ..
        } => ordered(success) || !matches!(failure, Ordering::Unordered | Ordering::Monotonic),
        InstKind::Call(call) => match &call.callee {
            Callee::Air {
                op: AirIntrinsic::Sync(_),
                ..
            } => true,
            Callee::Air {
                op: AirIntrinsic::Atomic(a),
                ..
            } => {
                a.order != MemoryOrder::Relaxed
                    || a.failure.is_some_and(|f| f != MemoryOrder::Relaxed)
            }
            Callee::Air { .. } | Callee::Llvm { .. } => false,
            _ => true,
        },
        _ => false,
    }
}

/// Whether `kind` is a load, store, atomic or call with an operand that may point into `root`.
fn reaches_root(cx: &SelectCx<'_>, kind: &InstKind, root: Root) -> bool {
    if !matches!(
        kind,
        InstKind::Load { .. }
            | InstKind::Store { .. }
            | InstKind::AtomicRmw { .. }
            | InstKind::CmpXchg { .. }
            | InstKind::Call(_)
    ) {
        return false;
    }
    let mut reaches = false;
    kind.for_each_value(|v| {
        reaches |= cx
            .memory
            .roots_of(v)
            .is_some_and(|roots| roots.contains(&root));
    });
    reaches
}

/// The four of `window`, in address order with their offsets, where they are a quad: one base and
/// the same terms, at `k`, `k + 4`, `k + 8` and `k + 12`.
fn quad_of(window: &[(InstId, Address)]) -> Option<[(InstId, u32); 4]> {
    let [(_, first), ..] = window else {
        return None;
    };
    if window.len() != 4 {
        return None;
    }
    let mut at: Vec<(u32, InstId)> = Vec::with_capacity(4);
    for (id, a) in window {
        at.push((a.delta(first)?, *id));
    }
    // The least offset, `k`, is the one the others are 4, 8 and 12 past.
    let low = at
        .iter()
        .map(|(d, _)| *d)
        .find(|d| at.iter().all(|(e, _)| e.wrapping_sub(*d) < 16))?;
    let mut q: [Option<(InstId, u32)>; 4] = [None; 4];
    for (d, id) in at {
        let r = d.wrapping_sub(low);
        if r % 4 != 0 {
            return None;
        }
        match q.get_mut((r / 4) as usize) {
            Some(slot @ None) => *slot = Some((id, d)),
            _ => return None,
        }
    }
    let [Some(a), Some(b), Some(c), Some(d)] = q else {
        return None;
    };
    Some([a, b, c, d])
}

/// Emit quad `q` (the module doc's store): the 16-byte store under each invocation's test where
/// its slot's memory has 16-byte units, with the four stores as selected in the other arm; the four
/// stores alone elsewhere.
pub(super) fn emit<'c>(cx: &mut EmitCx<'c>, fb: &mut FunctionBuilder<'_>, q: &Quad) -> BResult<()> {
    let [first, ..] = &q.stores;
    let [t] = first.targets.as_slice() else {
        return Err(cx.fail("a store quad reaches other than one slot"));
    };
    let mut values = Vec::with_capacity(4);
    let mut words = Vec::with_capacity(4);
    for a in &q.stores {
        let Some(val) = a.value else {
            return Err(cx.fail("a store without a value"));
        };
        let v = cx.operand(fb, val)?;
        let [w] = leaf::words_of(fb, &a.leaf, v)?[..] else {
            return Err(cx.fail("a quad's store of other than one word"));
        };
        values.push(v);
        words.push(w);
    }
    let p = cx.operand(fb, first.ptr)?;
    let m = fat_part(fb, p, 1)?;
    let mut at = prepare(cx, fb, t, m, (16, false), false)?;
    at.mem = at
        .mem
        .with(WordOps::of(crate::lower::sync::memory_model::coherence(
            cx.plan,
        )));
    let Some(aligned) = at.mem.sixteen(fb, at.off)? else {
        return four(cx, fb, q, &values);
    };
    let c = match at.inb {
        Some(inb) => fb.binary(SBinOp::LogicalAnd, aligned, inb)?,
        None => aligned,
    };
    let u32_ = fb.module().ty(SType::Int {
        width: 32,
        signed: false,
    })?;
    let uvec4 = fb.module().ty(SType::Vector { elem: u32_, len: 4 })?;
    let x = fb.composite_construct(uvec4, &words)?;
    let then: ArmFn<'_, EmitCx<'c>> = Box::new(move |fb, _| {
        let mut mem = at.mem;
        mem.write_sixteen(fb, at.off, x)?;
        Ok(ArmEnd::FallThrough(Vec::new()))
    });
    // The exchange is the descriptor view's form alone: a slot at its device address keeps the four
    // stores.
    let exchange = q.exchange && matches!(at.mem, Mem::View(_));
    let otherwise: ArmFn<'_, EmitCx<'c>> = Box::new(move |fb, cx| {
        match exchange {
            true => exchanged(cx, fb, q, (&values, &words), at)?,
            false => four(cx, fb, q, &values)?,
        }
        Ok(ArmEnd::FallThrough(Vec::new()))
    });
    fb.if_(cx, c, then, Some(otherwise))?;
    Ok(())
}

/// The exchange of quad `q`, whose words `words` (of `values`) are at byte offset `at.off` of its
/// slot's descriptor view, in the arm where that offset is not a multiple of 16 or the 16 bytes are
/// not in range (the module doc's exchange).
///
/// Lane `L`'s words start `s` words past a unit, `s = (off >> 2) & 3`: the first `4 - s` are the
/// last of that unit and the other `s` the first of the next. Where its neighbour `N`, subgroup
/// lane `L + 1`, executes the quad with it (the ballot of the lanes executing it has `N`'s bit,
/// which also holds `N` inside the subgroup), with its 16 bytes at `off + 16`, and both lanes' 16
/// bytes are in range, `L` stores that next unit as one: its own last `s` words and `N`'s first
/// `4 - s`, which `N` then does not store. `L` reads `N`'s offset (1 where its bytes are not in
/// range, which no lane's `off + 16` is) and first three words by one shuffle, and whether lane
/// `L - 1` stored `L`'s first words by another. Each word no unit holds is stored by itself, as
/// selected. A lane reads only a lane the ballot names, its own where the neighbour is not one, so
/// no shuffle reads an invocation outside its tangle.
fn exchanged<'c>(
    cx: &mut EmitCx<'c>,
    fb: &mut FunctionBuilder<'_>,
    q: &Quad,
    (values, words): (&[SValue], &[SValue]),
    at: Prepared,
) -> BResult<()> {
    let [w0, w1, w2, w3] = words else {
        return Err(cx.fail("a quad's store of other than four words"));
    };
    let u32_ = fb.module().ty(SType::Int {
        width: 32,
        signed: false,
    })?;
    let uvec4 = fb.module().ty(SType::Vector { elem: u32_, len: 4 })?;
    let lane = subgroup_builtin(fb, crate::spv::BuiltIn::SubgroupLocalInvocationId, u32_)?;
    let size = subgroup_builtin(fb, crate::spv::BuiltIn::SubgroupSize, u32_)?;
    let t = true_(fb)?;
    let ballot = fb.group_ballot(t)?;
    let one = k32(fb, 1)?;
    let zero = k32(fb, 0)?;
    // The neighbour above where it is in the subgroup and executes this, else the lane itself.
    let up = leaf::u32_op(fb, SBinOp::IAdd, lane, one)?;
    let inside = fb.binary(SBinOp::ULessThan, up, size)?;
    let up_at = fb.select(inside, up, lane)?;
    let up_bit = live(fb, ballot, up_at)?;
    let up_live = fb.binary(SBinOp::LogicalAnd, inside, up_bit)?;
    let above = fb.select(up_live, up, lane)?;
    // The neighbour below where it executes this, else the lane itself.
    let has_below = fb.binary(SBinOp::INotEqual, lane, zero)?;
    let down = leaf::u32_op(fb, SBinOp::ISub, lane, one)?;
    let down_at = fb.select(has_below, down, lane)?;
    let down_bit = live(fb, ballot, down_at)?;
    let down_live = fb.binary(SBinOp::LogicalAnd, has_below, down_bit)?;
    let below = fb.select(down_live, down, lane)?;
    // Each lane's key: its offset where its 16 bytes are in range, else 1.
    let key = match at.inb {
        Some(inb) => fb.select(inb, at.off, one)?,
        None => at.off,
    };
    let mine = fb.composite_construct(uvec4, &[key, *w0, *w1, *w2])?;
    let theirs = fb.group_shuffle(ShuffleOp::Shuffle, mine, above)?;
    let their_key = fb.composite_extract(theirs, &[0])?;
    let k16 = k32(fb, 16)?;
    let next = leaf::u32_op(fb, SBinOp::IAdd, at.off, k16)?;
    let follows = fb.binary(SBinOp::IEqual, their_key, next)?;
    let k15 = k32(fb, 15)?;
    let within = leaf::u32_op(fb, SBinOp::BitwiseAnd, at.off, k15)?;
    let past = fb.binary(SBinOp::INotEqual, within, zero)?;
    let k3 = k32(fb, 3)?;
    let low = leaf::u32_op(fb, SBinOp::BitwiseAnd, at.off, k3)?;
    let words_at = fb.binary(SBinOp::IEqual, low, zero)?;
    let mut joins = up_live;
    for c in [follows, past, words_at] {
        joins = fb.binary(SBinOp::LogicalAnd, joins, c)?;
    }
    if let Some(inb) = at.inb {
        joins = fb.binary(SBinOp::LogicalAnd, joins, inb)?;
    }
    let joined = fb.select(joins, one, zero)?;
    let from_below = fb.group_shuffle(ShuffleOp::Shuffle, joined, below)?;
    let stored_below = fb.binary(SBinOp::INotEqual, from_below, zero)?;
    let covered = fb.binary(SBinOp::LogicalAnd, down_live, stored_below)?;
    // `s`, and the unit the lane stores: its last `s` words, then its neighbour's first `4 - s`.
    let k2 = k32(fb, 2)?;
    let shifted = leaf::u32_op(fb, SBinOp::ShiftRightLogical, at.off, k2)?;
    let s = leaf::u32_op(fb, SBinOp::BitwiseAnd, shifted, k3)?;
    let mut n = Vec::with_capacity(3);
    for i in 1..4 {
        n.push(fb.composite_extract(theirs, &[i])?);
    }
    let [n0, n1, n2] = n[..] else {
        return Err(cx.fail("a neighbour of other than three words"));
    };
    let unit = [(*w3, *w2, *w1), (n0, *w3, *w2), (n1, n0, *w3), (n2, n1, n0)];
    let store: ArmFn<'_, EmitCx<'c>> = Box::new(move |fb, _| {
        let one = k32(fb, 1)?;
        let two = k32(fb, 2)?;
        let s1 = fb.binary(SBinOp::IEqual, s, one)?;
        let s2 = fb.binary(SBinOp::IEqual, s, two)?;
        let mut parts = Vec::with_capacity(4);
        for (at1, at2, at3) in unit {
            let other = fb.select(s2, at2, at3)?;
            parts.push(fb.select(s1, at1, other)?);
        }
        let u32_ = fb.module().ty(SType::Int {
            width: 32,
            signed: false,
        })?;
        let uvec4 = fb.module().ty(SType::Vector { elem: u32_, len: 4 })?;
        let x = fb.composite_construct(uvec4, &parts)?;
        let keep = k32(fb, !15)?;
        let start = leaf::u32_op(fb, SBinOp::BitwiseAnd, at.off, keep)?;
        let k16 = k32(fb, 16)?;
        let base = leaf::u32_op(fb, SBinOp::IAdd, start, k16)?;
        let mut mem = at.mem;
        mem.write_sixteen(fb, base, x)?;
        Ok(ArmEnd::FallThrough(Vec::new()))
    });
    fb.if_(cx, joins, store, None)?;
    // Word `i` is its unit's last where `s + i < 4`, stored by the lane below where it joined, and
    // the next unit's first otherwise, stored by this lane where it joined.
    for (i, (a, v)) in q.stores.iter().zip(values).enumerate() {
        let left = k32(fb, 4 - i as u32)?;
        let head = fb.binary(SBinOp::ULessThan, s, left)?;
        let held = fb.select(head, covered, joins)?;
        let free = fb.unary(UnOp::LogicalNot, held)?;
        let v = *v;
        let word: ArmFn<'_, EmitCx<'c>> = Box::new(move |fb, cx| {
            access(cx, fb, a, Some(v))?;
            Ok(ArmEnd::FallThrough(Vec::new()))
        });
        fb.if_(cx, free, word, None)?;
    }
    Ok(())
}

/// The `u32` subgroup builtin `b`'s value.
fn subgroup_builtin(
    fb: &mut FunctionBuilder<'_>,
    b: crate::spv::BuiltIn,
    u32_: crate::spirv::ids::TypeId,
) -> BResult<SValue> {
    let g = fb.module().builtin(b, IoDir::Input, u32_)?;
    let p = fb.module().global_value(g)?;
    fb.load(p, MemAccess::default())
}

/// Whether subgroup lane `lane` has its bit in `ballot` (a `uvec4` ballot): word `lane >> 5`'s bit
/// `lane & 31`.
fn live(fb: &mut FunctionBuilder<'_>, ballot: SValue, lane: SValue) -> BResult<SValue> {
    let k5 = k32(fb, 5)?;
    let k31 = k32(fb, 31)?;
    let at = leaf::u32_op(fb, SBinOp::ShiftRightLogical, lane, k5)?;
    let word = fb.vector_extract_dynamic(ballot, at)?;
    let bit = leaf::u32_op(fb, SBinOp::BitwiseAnd, lane, k31)?;
    let moved = leaf::u32_op(fb, SBinOp::ShiftRightLogical, word, bit)?;
    let one = k32(fb, 1)?;
    let set = leaf::u32_op(fb, SBinOp::BitwiseAnd, moved, one)?;
    let zero = k32(fb, 0)?;
    fb.binary(SBinOp::INotEqual, set, zero)
}

/// The `bool` constant `true`.
fn true_(fb: &mut FunctionBuilder<'_>) -> BResult<SValue> {
    let b = fb.module().ty(SType::Bool)?;
    let c = fb.module().constant(Constant::Scalar {
        ty: b,
        bits: ConstBits(1),
    })?;
    fb.module().const_value(c)
}

/// The four stores of `q` as selected, of `values`.
fn four(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    q: &Quad,
    values: &[SValue],
) -> BResult<()> {
    for (a, v) in q.stores.iter().zip(values) {
        access(cx, fb, a, Some(*v))?;
    }
    Ok(())
}

/// The test of a 16-byte unit at byte offset `off`: `(off & 15) == 0`.
pub(super) fn multiple_of_16(fb: &mut FunctionBuilder<'_>, off: SValue) -> BResult<SValue> {
    let k = k32(fb, 15)?;
    let low = leaf::u32_op(fb, SBinOp::BitwiseAnd, off, k)?;
    let zero = k32(fb, 0)?;
    fb.binary(SBinOp::IEqual, low, zero)
}
