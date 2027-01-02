//! What the kernels that unpack the blocks of a compressed texture into plain texels share
//! ([`OwnKernel::AstcUnpack`](super::OwnKernel::AstcUnpack),
//! [`OwnKernel::EtcUnpack`](super::OwnKernel::EtcUnpack)): the parameters they are pushed
//! ([`UnpackBlock`]), the invocation a block and the place of its texels ([`kernel`]), and the
//! arithmetic they are written in ([`E`]). Each writes a buffer and no image, as a device may sample
//! an image of the storage usage more slowly.

use super::samples::{types, Types};
use super::{advance, aligned};
use crate::pipeline::sym::PushField;
use crate::spirv::builder::constructs::{ArmEnd, ArmFn, LoopFn, LoopSpec};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ids::{TypeId, Value};
use crate::spirv::ir::{
    BinOp, Constant, ConvOp, ExecMode, ExecModel, IoDir, MemAccess, Type, TypedModule, UnOp,
    Unrolling,
};

/// The parameters of a kernel that unpacks blocks
/// ([`OwnKernel::AstcUnpack`](super::OwnKernel::AstcUnpack) and
/// [`OwnKernel::EtcUnpack`](super::OwnKernel::EtcUnpack)), pushed themselves
/// ([`PushField::OwnBlock`]) at offset 0, [`BYTES`](Self::BYTES) bytes. The kernel unpacks a box of
/// blocks of one level over any run of slices, dispatched with `ceil(across / 8) x ceil(down / 8) x
/// slices` workgroups of [`GROUP`](Self::GROUP) x `GROUP` invocations, an invocation a block. The
/// blocks of all its slices lie within 4 GiB of the first, and so do their texels. Of each address
/// and number of bytes "a whole number" of blocks or of texels is a multiple of the format's.
#[derive(Clone, Copy, Debug)]
pub struct UnpackBlock;

impl UnpackBlock {
    /// The device address (`u64`, its low word first) of the box's first block, of its first slice,
    /// a whole number of blocks. Nothing writes the blocks while the kernel runs.
    pub const BLOCKS_AT: u32 = 0;
    /// The bytes from a row of blocks to the next (`u32`), a whole number of blocks.
    pub const ROW_AT: u32 = 8;
    /// The bytes from a slice's blocks to the next slice's (`u32`), a whole number of blocks.
    pub const SLICE_AT: u32 = 12;
    /// The device address (`u64`, its low word first) the box's first texel, of its first slice,
    /// goes to, a whole number of texels.
    pub const TEXELS_AT: u32 = 16;
    /// The bytes from a row of texels to the next (`u32`), a whole number of texels.
    pub const TEXEL_ROW_AT: u32 = 24;
    /// The bytes from a slice's texels to the next slice's (`u32`), a whole number of texels.
    pub const TEXEL_SLICE_AT: u32 = 28;
    /// The box's blocks across and down (`u32` each).
    pub const COUNT_AT: u32 = 32;
    /// The texels across and down (`u32` each) the level has of the box: a block's texels past them
    /// are not written.
    pub const EXTENT_AT: u32 = 40;
    /// A block's texels across and down (`u32` each): [`AstcDecode`](crate::bind::AstcDecode)'s
    /// `width` and `height`, or 4 and 4.
    pub const FOOTPRINT_AT: u32 = 48;
    /// 1 for an `_sRGB` ASTC format, else 0 (`u32`).
    pub const SRGB_AT: u32 = 56;
    /// The block's bytes; the last four are 0.
    pub const BYTES: u32 = 64;
    /// The invocations of a workgroup along x, and along y.
    pub const GROUP: u32 = 8;
}

/// An expression of `u32`s, or of vectors of them, and of what they compare as: [`put`] makes its
/// instructions.
pub(super) enum E {
    Is(Value),
    K(u32),
    Bin(BinOp, Box<E>, Box<E>),
    /// The first where the condition holds, else the second.
    Pick(Box<E>, Box<E>, Box<E>),
    /// The scalar in each of four lanes.
    Four(Box<E>),
    Reversed(Box<E>),
}

/// A value an instruction made.
#[derive(Clone, Copy)]
pub(super) struct V(pub(super) Value);

impl From<V> for E {
    fn from(v: V) -> E {
        E::Is(v.0)
    }
}

impl From<u32> for E {
    fn from(k: u32) -> E {
        E::K(k)
    }
}

/// `a op b`.
pub(super) fn bin(op: BinOp, a: impl Into<E>, b: impl Into<E>) -> E {
    E::Bin(op, Box::new(a.into()), Box::new(b.into()))
}

macro_rules! operators {
    ($($trait:ident $name:ident $op:ident),*) => {$(
        impl<T: Into<E>> std::ops::$trait<T> for E {
            type Output = E;
            fn $name(self, b: T) -> E {
                bin(BinOp::$op, self, b)
            }
        }
        impl<T: Into<E>> std::ops::$trait<T> for V {
            type Output = E;
            fn $name(self, b: T) -> E {
                bin(BinOp::$op, self, b)
            }
        }
    )*};
}

operators!(
    Add add IAdd, Sub sub ISub, Mul mul IMul, BitAnd bitand BitwiseAnd, BitOr bitor BitwiseOr,
    BitXor bitxor BitwiseXor, Shl shl ShiftLeftLogical, Shr shr ShiftRightLogical
);

pub(super) fn eq(a: impl Into<E>, b: impl Into<E>) -> E {
    bin(BinOp::IEqual, a, b)
}

pub(super) fn ne(a: impl Into<E>, b: impl Into<E>) -> E {
    bin(BinOp::INotEqual, a, b)
}

/// `a < b`, unsigned.
pub(super) fn lt(a: impl Into<E>, b: impl Into<E>) -> E {
    bin(BinOp::ULessThan, a, b)
}

/// `a <= b` of the two's complement numbers.
pub(super) fn le_signed(a: impl Into<E>, b: impl Into<E>) -> E {
    bin(BinOp::SLessThanEqual, a, b)
}

pub(super) fn both(a: impl Into<E>, b: impl Into<E>) -> E {
    bin(BinOp::LogicalAnd, a, b)
}

pub(super) fn either(a: impl Into<E>, b: impl Into<E>) -> E {
    bin(BinOp::LogicalOr, a, b)
}

pub(super) fn pick(c: impl Into<E>, a: impl Into<E>, b: impl Into<E>) -> E {
    E::Pick(Box::new(c.into()), Box::new(a.into()), Box::new(b.into()))
}

pub(super) fn four(a: impl Into<E>) -> E {
    E::Four(Box::new(a.into()))
}

/// The lesser of `a` and `b`, unsigned.
pub(super) fn least(a: V, b: impl Into<E> + Copy) -> E {
    pick(lt(a, b), a, b)
}

/// The `n` bits of `a` from bit `from`.
pub(super) fn bits(a: V, from: u32, n: u32) -> E {
    a >> from & ((1 << n) - 1)
}

/// `e`'s instructions.
pub(super) fn put(fb: &mut FunctionBuilder<'_>, e: impl Into<E>) -> BResult<V> {
    fn made(fb: &mut FunctionBuilder<'_>, e: E) -> BResult<Value> {
        Ok(match e {
            E::Is(v) => v,
            E::K(k) => fb.u32_value(k)?,
            E::Bin(op, a, b) => {
                let (a, b) = (made(fb, *a)?, made(fb, *b)?);
                fb.binary(op, a, b)?
            }
            E::Pick(c, a, b) => {
                let c = made(fb, *c)?;
                let (a, b) = (made(fb, *a)?, made(fb, *b)?);
                fb.select(c, a, b)?
            }
            E::Four(a) => {
                let a = made(fb, *a)?;
                let u32_ = fb.uint_ty(32)?;
                let uvec4 = fb.vec_of(u32_, 4)?;
                fb.composite_construct(uvec4, &[a; 4])?
            }
            E::Reversed(a) => {
                let a = made(fb, *a)?;
                fb.unary(UnOp::BitReverse, a)?
            }
        })
    }
    made(fb, e.into()).map(V)
}

/// `(a, b, c, d)`.
pub(super) fn vec4(fb: &mut FunctionBuilder<'_>, parts: [E; 4]) -> BResult<V> {
    let u32_ = fb.uint_ty(32)?;
    let uvec4 = fb.vec_of(u32_, 4)?;
    let mut lanes = Vec::with_capacity(4);
    for part in parts {
        lanes.push(put(fb, part)?.0);
    }
    fb.composite_construct(uvec4, &lanes).map(V)
}

/// The four lanes of `v`.
pub(super) fn lanes(fb: &mut FunctionBuilder<'_>, v: V) -> BResult<[V; 4]> {
    let mut lane = |at| fb.composite_extract(v.0, &[at]).map(V);
    Ok([lane(0)?, lane(1)?, lane(2)?, lane(3)?])
}

/// A variable of the invocation's own.
#[derive(Clone, Copy)]
pub(super) struct Var(Value);

impl Var {
    /// A variable that holds `first`.
    pub(super) fn of(fb: &mut FunctionBuilder<'_>, first: impl Into<E>) -> BResult<Var> {
        let first = put(fb, first)?;
        let ty = fb.value_ty(first.0)?;
        let var = fb.local_var(ty, None)?;
        let var = Var(fb.var_ptr(var)?);
        fb.store(var.0, first.0, MemAccess::default())?;
        Ok(var)
    }

    pub(super) fn get(self, fb: &mut FunctionBuilder<'_>) -> BResult<V> {
        fb.load(self.0, MemAccess::default()).map(V)
    }

    pub(super) fn set(self, fb: &mut FunctionBuilder<'_>, to: impl Into<E>) -> BResult<()> {
        let to = put(fb, to)?;
        fb.store(self.0, to.0, MemAccess::default())
    }
}

/// An array of the invocation's own.
#[derive(Clone, Copy)]
pub(super) struct Array {
    at: Value,
    last: u32,
}

impl Array {
    /// An array of `len` zeros.
    pub(super) fn new(fb: &mut FunctionBuilder<'_>, elem: TypeId, len: u32) -> BResult<Array> {
        let count = fb.u32_const(len)?;
        let ty = fb.module().ty(Type::Array {
            elem,
            len: count,
            stride: None,
        })?;
        let zeros = fb.module().constant(Constant::Null { ty })?;
        let var = fb.local_var(ty, Some(zeros))?;
        Ok(Array {
            at: fb.var_ptr(var)?,
            last: len - 1,
        })
    }

    /// An array that holds `words`.
    pub(super) fn of(fb: &mut FunctionBuilder<'_>, words: &[u32]) -> BResult<Array> {
        let elem = fb.uint_ty(32)?;
        let last = words.len() as u32 - 1;
        let count = fb.u32_const(last + 1)?;
        let ty = fb.module().ty(Type::Array {
            elem,
            len: count,
            stride: None,
        })?;
        let mut parts = Vec::with_capacity(words.len());
        for &word in words {
            parts.push(fb.u32_const(word)?);
        }
        let held = fb.module().constant(Constant::Composite {
            ty,
            parts: parts.into(),
        })?;
        let var = fb.local_var(ty, Some(held))?;
        Ok(Array {
            at: fb.var_ptr(var)?,
            last,
        })
    }

    /// Element `i`, the last for an `i` past it.
    fn place(self, fb: &mut FunctionBuilder<'_>, i: impl Into<E>) -> BResult<Value> {
        let i = put(fb, i)?;
        let i = put(fb, least(i, self.last))?;
        fb.access_chain(self.at, &[i.0])
    }

    pub(super) fn get(self, fb: &mut FunctionBuilder<'_>, i: impl Into<E>) -> BResult<V> {
        let place = self.place(fb, i)?;
        fb.load(place, MemAccess::default()).map(V)
    }

    pub(super) fn set(self, fb: &mut FunctionBuilder<'_>, i: impl Into<E>, to: V) -> BResult<()> {
        let place = self.place(fb, i)?;
        fb.store(place, to.0, MemAccess::default())
    }
}

/// A loop while `more` holds.
pub(super) fn each_while<'a>(
    fb: &mut FunctionBuilder<'_>,
    more: impl FnOnce(&mut FunctionBuilder<'_>) -> BResult<V> + 'a,
    body: impl FnOnce(&mut FunctionBuilder<'_>) -> BResult<()> + 'a,
) -> BResult<()> {
    let whole: LoopFn<'_, ()> = Box::new(move |fb, cx, lc| {
        let more = more(fb)?;
        let done = fb.unary(UnOp::LogicalNot, more.0)?;
        let exit: ArmFn<'_, ()> = Box::new(move |fb, _| {
            lc.break_(fb)?;
            Ok(ArmEnd::Exits)
        });
        fb.if_(cx, done, exit, None)?;
        body(fb)
    });
    let spec = LoopSpec {
        exit_sel: None,
        unrolling: Unrolling::DontUnroll,
    };
    fb.loop_(&mut (), spec, whole)
}

/// What the kernel takes of a block's place.
#[derive(Clone, Copy)]
pub(super) struct Place {
    /// The device address of the block's first texel, and the bytes from a row of texels to the
    /// next.
    pub(super) texels: Value,
    pub(super) texel_row: V,
    /// The texels of the block the level has.
    pub(super) kept: [V; 2],
    pub(super) size: [V; 2],
    /// Whether the format is an `_sRGB` ASTC one.
    pub(super) srgb: V,
}

impl Place {
    /// Runs `texel` of each texel of the block the level has, by its column and its row in the
    /// block, row after row: what it makes is the texel's word, whose first `bytes` bytes, 2 or 4,
    /// are the texel's.
    pub(super) fn each_texel(
        self,
        fb: &mut FunctionBuilder<'_>,
        bytes: u8,
        texel: impl FnOnce(&mut FunctionBuilder<'_>, [V; 2]) -> BResult<V> + 'static,
    ) -> BResult<()> {
        let u32_ = fb.uint_ty(32)?;
        let held = fb.uint_ty(8 * bytes)?;
        let [kept_w, kept_h] = self.kept;
        let written = move |fb: &mut FunctionBuilder<'_>, [s, t]: [V; 2]| -> BResult<()> {
            let texel = texel(fb, [s, t])?;
            let texel = match held == u32_ {
                true => texel.0,
                false => fb.convert(ConvOp::UConvert, texel.0, held)?,
            };
            let offset = put(fb, t * self.texel_row + (s << bytes.ilog2()))?;
            let to = advance(fb, self.texels, offset.0)?;
            let to = fb.device_place(to, held)?;
            fb.store(to, texel, aligned(u32::from(bytes)))
        };
        let t = Var::of(fb, 0)?;
        each_while(
            fb,
            move |fb| {
                let t = t.get(fb)?;
                put(fb, lt(t, kept_h))
            },
            move |fb| {
                let row = t.get(fb)?;
                let s = Var::of(fb, 0)?;
                each_while(
                    fb,
                    move |fb| {
                        let s = s.get(fb)?;
                        put(fb, lt(s, kept_w))
                    },
                    move |fb| {
                        let column = s.get(fb)?;
                        written(fb, [column, row])?;
                        s.set(fb, column + 1)
                    },
                )?;
                t.set(fb, row + 1)
            },
        )
    }
}

/// The kernel that unpacks each block of `block` bytes, 8 or 16, into texels of `texel` bytes as
/// `unpack` does: it is given the block's words, two or four, its lowest first.
pub(super) fn kernel(
    [block, texel]: [u8; 2],
    unpack: impl FnOnce(&mut FunctionBuilder<'_>, V, Place) -> BResult<()> + 'static,
) -> BResult<TypedModule> {
    let mut mb = ModuleBuilder::new();
    let t: Types = types(&mut mb)?;
    let uvec = |mb: &mut ModuleBuilder, len| mb.ty(Type::Vector { elem: t.u32_, len });
    let (uvec3, uvec4) = (uvec(&mut mb, 3)?, uvec(&mut mb, 4)?);
    let void = mb.ty(Type::Void)?;
    let four_words = mb.scalar_const(t.u32_, 4)?;
    let parameters = mb.ty(Type::Array {
        elem: uvec4,
        len: four_words,
        stride: Some(16),
    })?;
    let pushed = mb.push_member(PushField::OwnBlock, parameters, 0)?;
    let push = mb.push_global()?;
    let invocation = mb.builtin(crate::spv::BuiltIn::GlobalInvocationId, IoDir::Input, uvec3)?;
    let mut fb = mb.function(void)?;
    let push = fb.module().global_value(push)?;
    let member = fb.u32_value(pushed.index)?;
    let number = |fb: &mut FunctionBuilder<'_>, at: u32| -> BResult<V> {
        let (of, lane) = (fb.u32_value(at / 16)?, at % 16 / 4);
        let place = fb.access_chain(push, &[member, of])?;
        let words = fb.load(place, MemAccess::default())?;
        fb.composite_extract(words, &[lane]).map(V)
    };
    let pair = |fb: &mut FunctionBuilder<'_>, at: u32| -> BResult<[V; 2]> {
        Ok([number(fb, at)?, number(fb, at + 4)?])
    };
    let uvec2 = fb.vec_of(t.u32_, 2)?;
    let words = fb.vec_of(t.u32_, block / 4)?;
    let address = |fb: &mut FunctionBuilder<'_>, at: u32| -> BResult<Value> {
        let words = pair(fb, at)?.map(|word| word.0);
        let words = fb.composite_construct(uvec2, &words)?;
        fb.convert(ConvOp::Bitcast, words, t.u64_)
    };
    let blocks = address(&mut fb, UnpackBlock::BLOCKS_AT)?;
    let row = number(&mut fb, UnpackBlock::ROW_AT)?;
    let slice = number(&mut fb, UnpackBlock::SLICE_AT)?;
    let texels = address(&mut fb, UnpackBlock::TEXELS_AT)?;
    let texel_row = number(&mut fb, UnpackBlock::TEXEL_ROW_AT)?;
    let texel_slice = number(&mut fb, UnpackBlock::TEXEL_SLICE_AT)?;
    let [across, down] = pair(&mut fb, UnpackBlock::COUNT_AT)?;
    let extent = pair(&mut fb, UnpackBlock::EXTENT_AT)?;
    let size = pair(&mut fb, UnpackBlock::FOOTPRINT_AT)?;
    let srgb = number(&mut fb, UnpackBlock::SRGB_AT)?;
    let invocation = fb.module().global_value(invocation)?;
    let invocation = fb.load(invocation, MemAccess::default())?;
    let mut place = |at| fb.composite_extract(invocation, &[at]).map(V);
    let [x, y, z] = [place(0)?, place(1)?, place(2)?];
    let inside = put(&mut fb, both(lt(x, across), lt(y, down)))?;
    let arm: ArmFn<'_, ()> = Box::new(move |fb, _| {
        let offset = put(fb, z * slice + y * row + (x << block.ilog2()))?;
        let at = advance(fb, blocks, offset.0)?;
        let at = fb.device_place_read_only(at, words)?;
        let words = V(fb.load(at, aligned(u32::from(block)))?);
        let [bw, bh] = size;
        let [left, top] = [put(fb, x * bw)?, put(fb, y * bh)?];
        let mut kept = size;
        for ((kept, from), extent) in kept.iter_mut().zip([left, top]).zip(extent) {
            let past = put(fb, extent - from)?;
            let within = pick(lt(from, extent), least(past, *kept), 0);
            *kept = put(fb, within)?;
        }
        let first = put(
            fb,
            z * texel_slice + top * texel_row + (left << texel.ilog2()),
        )?;
        let of = Place {
            texels: advance(fb, texels, first.0)?,
            texel_row,
            kept,
            size,
            srgb: put(fb, ne(srgb, 0))?,
        };
        unpack(fb, words, of)?;
        Ok(ArmEnd::FallThrough(Vec::new()))
    });
    fb.if_(&mut (), inside.0, arm, None)?;
    fb.ret(None)?;
    let f = fb.finish()?;
    let group = UnpackBlock::GROUP;
    mb.entry(
        ExecModel::GLCompute,
        f,
        vec![ExecMode::LocalSize {
            x: group,
            y: group,
            z: 1,
        }],
    )?;
    mb.finalize()
}
