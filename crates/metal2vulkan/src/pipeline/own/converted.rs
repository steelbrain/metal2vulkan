//! The store of a render pass into the planes of a texture of a converted two-plane YCbCr format
//! ([`OwnKernel::YCbCrStore`](super::OwnKernel::YCbCrStore)): Metal's store
//! (`bind::ycbcr_store`) of the pass's image of floats, worked in integers.
//!
//! The kernel reads the image of floats through set 1's sampled-image array (binding 0) at the
//! block's element, and writes the planes through set 1's storage-image array (binding 1), the
//! luma plane's view at the block's plane element and the chroma plane's at the one after it,
//! each texel a code over `2^8 - 1`, or a 10-bit code's word over `2^16 - 1`, as a `float`, which
//! the device converts into the plane's unsigned normalized texel: Vulkan lets it store either
//! code nearest the value times the format's largest code, so the code stored is the device's
//! rounding (`PrecisionNote::DeviceColorConversion`, which the pass carries).
//!
//! The kernel works its codes in `i32`, with no 64-bit product, whose high word some drivers
//! miscompile. A chroma row or a video-range luma row fits in an `i32` as it stands. A
//! full-range luma row's sum can reach `(2^b - 1) 2^26`, so the kernel works it as its luma
//! weights' sum `S` and splits the product by `2^b - 1` ([`Luma::Full`]).

use super::samples::{block_address, f32_value, types};
use super::word;
use crate::bind::ycbcr_store::{encoded_rows, mean_bits, store_rows, StoreRow};
use crate::lower::texture::planes::knots;
use crate::metal::format::{
    ycbcr_format, ChromaSubsampling, YCbCrFormat, YCbCrMatrix, YCbCrRange, YCbCrReads,
};
use crate::metal::PixelFormat;
use crate::pipeline::lower_inputs::PlaneStore;
use crate::pipeline::sym::{
    HandleClass, ImageAccess, ImageDim, ImageHandleClass, PushField, ResourceKind, ResourceSlot,
    SampledType, Stage, StorageFormatClass,
};
use crate::spirv::builder::constructs::ArmEnd;
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ids::{TypeId, Value};
use crate::spirv::ir::{
    BinOp, ConvOp, Dim, ExecMode, ExecModel, GlslOp, ImageOperands, ImageType, ImageUsage, IoDir,
    MemAccess, StorageClass, TexelMemory, Type, TypedModule,
};

/// The layout of a converted two-plane YCbCr format whose passes the runtime stores as Metal
/// stores them (`bind::ycbcr_store`): `YCBCR8_420_2P`, `YCBCR8_422_2P`, `YCBCR8_444_2P`,
/// `YCBCR10_420_2P`, `YCBCR10_422_2P`, `YCBCR10_444_2P` or the `_sRGB` twin of a 4:2:0 or a 4:4:4
/// one.
/// No Metal counterpart: the format's own facts ([`ycbcr_format`]).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConvertedLayout {
    /// `YCBCR8_420_2P`: 8-bit codes, a chroma pair for each 2 x 2 texels.
    Ycbcr8420,
    /// `YCBCR8_422_2P`: 8-bit codes, a chroma pair for each 2 x 1 texels.
    Ycbcr8422,
    /// `YCBCR8_444_2P`: 8-bit codes, a chroma pair for each texel.
    Ycbcr8444,
    /// `YCBCR10_420_2P`: 10-bit codes in the high bits of 16-bit words, a chroma pair for each
    /// 2 x 2 texels.
    Ycbcr10420,
    /// `YCBCR10_422_2P`: 10-bit codes as [`Ycbcr10420`](Self::Ycbcr10420)'s, a chroma pair for
    /// each 2 x 1 texels.
    Ycbcr10422,
    /// `YCBCR10_444_2P`: 10-bit codes as [`Ycbcr10420`](Self::Ycbcr10420)'s, a chroma pair for
    /// each texel.
    Ycbcr10444,
    /// `YCBCR8_420_2P_sRGB`: [`Ycbcr8420`](Self::Ycbcr8420)'s planes, the colours encoded.
    Ycbcr8420Srgb,
    /// `YCBCR8_444_2P_sRGB`: [`Ycbcr8444`](Self::Ycbcr8444)'s planes, the colours encoded.
    Ycbcr8444Srgb,
    /// `YCBCR10_420_2P_sRGB`: [`Ycbcr10420`](Self::Ycbcr10420)'s planes, the colours encoded.
    Ycbcr10420Srgb,
    /// `YCBCR10_444_2P_sRGB`: [`Ycbcr10444`](Self::Ycbcr10444)'s planes, the colours encoded.
    Ycbcr10444Srgb,
}

impl ConvertedLayout {
    /// The layout of `pf`, `None` for every format whose passes the runtime does not store so.
    pub fn of(pf: PixelFormat) -> Option<ConvertedLayout> {
        let f = ycbcr_format(pf)?;
        let encoded = match f.reads {
            YCbCrReads::Converted => false,
            YCbCrReads::Srgb => true,
            _ => return None,
        };
        match (f.bits, f.subsampling, encoded) {
            _ if f.packed => None,
            (8, ChromaSubsampling::Chroma420, false) => Some(ConvertedLayout::Ycbcr8420),
            (8, ChromaSubsampling::Chroma422, false) => Some(ConvertedLayout::Ycbcr8422),
            (8, ChromaSubsampling::Chroma444, false) => Some(ConvertedLayout::Ycbcr8444),
            (10, ChromaSubsampling::Chroma420, false) => Some(ConvertedLayout::Ycbcr10420),
            (10, ChromaSubsampling::Chroma422, false) => Some(ConvertedLayout::Ycbcr10422),
            (10, ChromaSubsampling::Chroma444, false) => Some(ConvertedLayout::Ycbcr10444),
            (8, ChromaSubsampling::Chroma420, true) => Some(ConvertedLayout::Ycbcr8420Srgb),
            (8, ChromaSubsampling::Chroma444, true) => Some(ConvertedLayout::Ycbcr8444Srgb),
            (10, ChromaSubsampling::Chroma420, true) => Some(ConvertedLayout::Ycbcr10420Srgb),
            (10, ChromaSubsampling::Chroma444, true) => Some(ConvertedLayout::Ycbcr10444Srgb),
            _ => None,
        }
    }

    /// The bits of each code: 8 or 10.
    pub fn bits(self) -> u32 {
        match self {
            ConvertedLayout::Ycbcr10420
            | ConvertedLayout::Ycbcr10422
            | ConvertedLayout::Ycbcr10444
            | ConvertedLayout::Ycbcr10420Srgb
            | ConvertedLayout::Ycbcr10444Srgb => 10,
            ConvertedLayout::Ycbcr8420
            | ConvertedLayout::Ycbcr8422
            | ConvertedLayout::Ycbcr8444
            | ConvertedLayout::Ycbcr8420Srgb
            | ConvertedLayout::Ycbcr8444Srgb => 8,
        }
    }

    /// The format of the layout.
    pub(super) fn format(self) -> YCbCrFormat {
        YCbCrFormat {
            bits: self.bits(),
            subsampling: self.subsampling(),
            packed: false,
            reads: match self.encoded() {
                true => YCbCrReads::Srgb,
                false => YCbCrReads::Converted,
            },
        }
    }

    /// Whether the planes hold the codes of the colours through the sRGB curve (an `_sRGB` twin).
    pub fn encoded(self) -> bool {
        matches!(
            self,
            ConvertedLayout::Ycbcr8420Srgb
                | ConvertedLayout::Ycbcr8444Srgb
                | ConvertedLayout::Ycbcr10420Srgb
                | ConvertedLayout::Ycbcr10444Srgb
        )
    }

    /// How many luma texels share a chroma pair.
    fn subsampling(self) -> ChromaSubsampling {
        match self {
            ConvertedLayout::Ycbcr8420
            | ConvertedLayout::Ycbcr10420
            | ConvertedLayout::Ycbcr8420Srgb
            | ConvertedLayout::Ycbcr10420Srgb => ChromaSubsampling::Chroma420,
            ConvertedLayout::Ycbcr8422 | ConvertedLayout::Ycbcr10422 => {
                ChromaSubsampling::Chroma422
            }
            ConvertedLayout::Ycbcr8444
            | ConvertedLayout::Ycbcr10444
            | ConvertedLayout::Ycbcr8444Srgb
            | ConvertedLayout::Ycbcr10444Srgb => ChromaSubsampling::Chroma444,
        }
    }

    /// Whether the chroma plane is half as wide, and half as tall, as the texture: a pair for each
    /// 2 x 2 texels of a 4:2:0 format, each 2 x 1 of a 4:2:2 one, each texel of a 4:4:4 one.
    pub fn halved(self) -> [bool; 2] {
        self.subsampling().halved()
    }
}

/// A texture of a converted two-plane YCbCr format held as its planes: its layout, and its
/// surface's range and matrix, which its reads and its stores convert by. No Metal counterpart:
/// Metal's texture over an IOSurface takes them from the surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ConvertedPlanes {
    /// The format's layout.
    pub layout: ConvertedLayout,
    /// The surface's range.
    pub range: YCbCrRange,
    /// The surface's matrix.
    pub matrix: YCbCrMatrix,
}

/// The parameter block of [`OwnKernel::YCbCrStore`](super::OwnKernel::YCbCrStore): 4-byte
/// aligned, [`BYTES`](Self::BYTES) bytes. The kernel stores the luma texels of the box
/// `[x0, x1) x [y0, y1)` and the chroma pairs of the box, rounded out to whole groups where the
/// chroma plane holds a pair for each 2 x 2 or 2 x 1 texels; such a pair's mean reads its group's
/// texels of the image of floats, inside the box or not. It is dispatched with `ceil(w / 8) x
/// ceil(h / 8)` workgroups of [`WORKGROUP`](Self::WORKGROUP) x `WORKGROUP` invocations, `w x h` the
/// box's chroma pairs, an invocation a pair.
#[derive(Clone, Copy, Debug)]
pub struct YCbCrStoreBlock;

impl YCbCrStoreBlock {
    /// The image of floats' element of set 1's sampled-image array (`u32`).
    pub const FLOATS_AT: u32 = 0;
    /// The luma plane's element of set 1's storage-image array (`u32`); the chroma plane's is
    /// the next.
    pub const PLANES_AT: u32 = 4;
    /// The box: `x0`, `y0`, `x1` and `y1` (`u32` each), in luma texels.
    pub const BOX_AT: u32 = 8;
    /// The block's bytes.
    pub const BYTES: u32 = 24;
    /// The invocations of a workgroup along x, and along y.
    pub const WORKGROUP: u32 = 8;
}

/// The heap class of set 1's 2D float image arrays: the sampled one (binding 0), or the storage
/// one without a format (binding 1).
fn image_class(access: ImageAccess) -> ImageHandleClass {
    ImageHandleClass {
        dim: ImageDim::D2,
        arrayed: false,
        multisampled: false,
        sampled_type: SampledType::Float,
        depth_compare: false,
        access,
        format: match access {
            ImageAccess::Sampled => StorageFormatClass::NotStorage,
            _ => StorageFormatClass::Unknown,
        },
    }
}

/// The `i32` constant `v`.
fn k32s(fb: &mut FunctionBuilder<'_>, i32_: TypeId, v: i32) -> BResult<Value> {
    fb.scalar_value(i32_, u64::from(v as u32))
}

/// The largest step of a channel (`bind::ycbcr_store`): `RoundEven(2048 h)` of `h` in `[0, 1]`, or
/// `RoundEven(8192 h)` of an `_sRGB` twin's (`encoded`).
const fn last_step(encoded: bool) -> i64 {
    match encoded {
        true => 8192,
        false => 2048,
    }
}

/// How the kernel works the luma row.
#[derive(Clone, Copy)]
enum Luma {
    /// A video-range row, worked as a chroma row is.
    Video(StoreRow),
    /// A full-range row: weights `(2^b - 1) K` with no offset at `shift` (`bind::ycbcr_store`),
    /// holding `K`, the matrix's luma weights, which sum to `2^15`. The kernel takes
    /// `S = K . n`, at most `2^shift` (`2^15 2048 = 2^26`, or an `_sRGB` twin's `2^15 8192 =
    /// 2^28`), and with `S = q 2^(shift - b) + r`,
    /// `0 <= r < 2^(shift - b)`, the code `((2^b - 1) S + 2^(shift - 1)) >> shift` is
    /// `q + ((r 2^b - S + 2^(shift - 1)) >> shift)`, since `(2^b - 1) S = q 2^shift + r 2^b - S`.
    /// Each term is within `[-2^shift, 2^(shift + 1))`.
    Full { shift: u32, weights: [i64; 3] },
}

/// The types and constants the store's arithmetic takes.
#[derive(Clone, Copy)]
struct Arith {
    i32_: TypeId,
    f32_: TypeId,
    ivec2: TypeId,
    vec4: TypeId,
    bits: u32,
    luma: Luma,
    /// The Cb and Cr rows.
    chroma: [StoreRow; 2],
    /// The sRGB curve's knots (`ycbcr_convert::srgb_knots`) in private memory, an `_sRGB` twin's.
    knots: Option<Value>,
}

impl Arith {
    /// The arithmetic of the codes of `bits` bits of a store by `range` and `matrix`, of an
    /// `_sRGB` twin where `knots` holds the curve's.
    fn of(
        fb: &mut FunctionBuilder<'_>,
        (range, matrix): (YCbCrRange, YCbCrMatrix),
        bits: u32,
        knots: Option<Value>,
    ) -> BResult<Arith> {
        let i32_ = fb.module().ty(Type::Int {
            width: 32,
            signed: true,
        })?;
        let f32_ = fb.f32_ty()?;
        let [luma, cb, cr] = match knots {
            Some(_) => encoded_rows(range, matrix, bits),
            None => store_rows(range, matrix, bits),
        };
        Ok(Arith {
            i32_,
            f32_,
            ivec2: fb.vec_of(i32_, 2)?,
            vec4: fb.vec_of(f32_, 4)?,
            bits,
            luma: match range {
                YCbCrRange::Video => Luma::Video(luma),
                YCbCrRange::Full => Luma::Full {
                    shift: luma.shift,
                    weights: luma.weights.map(|w| w / ((1 << bits) - 1)),
                },
            },
            chroma: [cb, cr],
            knots,
        })
    }

    /// The `i32` constant `v`.
    fn k(&self, fb: &mut FunctionBuilder<'_>, v: i64) -> BResult<Value> {
        k32s(fb, self.i32_, v as i32)
    }

    /// Each channel's step of `texel`: clamped to `[0, 1]` (a NaN 0), `RoundEven(2048 h)`, or an
    /// `_sRGB` twin's `RoundEven(8192 h)` encoded ([`encoded`](Self::encoded)), as an `i32`.
    fn steps(&self, fb: &mut FunctionBuilder<'_>, texel: Value) -> BResult<[Value; 3]> {
        let zero = f32_value(fb, self.f32_, 0.0)?;
        let one = f32_value(fb, self.f32_, 1.0)?;
        let scale = f32_value(fb, self.f32_, last_step(self.knots.is_some()) as f32)?;
        let mut steps = [texel; 3];
        for (c, step) in steps.iter_mut().enumerate() {
            let v = fb.composite_extract(texel, &[c as u32])?;
            let v = fb.glsl(GlslOp::NMax, &[v, zero])?;
            let v = fb.glsl(GlslOp::NMin, &[v, one])?;
            let v = fb.binary(BinOp::FMul, v, scale)?;
            let v = fb.glsl(GlslOp::RoundEven, &[v])?;
            let v = fb.convert(ConvOp::ConvertFToS, v, self.i32_)?;
            *step = match self.knots {
                Some(knots) => self.encoded(fb, knots, v)?,
                None => v,
            };
        }
        Ok(steps)
    }

    /// The encoded step of linear step `x`, by `bind::ycbcr_store`'s `encoded_step` over `knots`:
    /// the knot at or below `x` by halving, then its two divisions.
    fn encoded(&self, fb: &mut FunctionBuilder<'_>, knots: Value, x: Value) -> BResult<Value> {
        let knot = |fb: &mut FunctionBuilder<'_>, i: Value| -> BResult<Value> {
            let at = fb.access_chain(knots, &[i])?;
            fb.load(at, MemAccess::default())
        };
        let zero = self.k(fb, 0)?;
        let one = self.k(fb, 1)?;
        let four = self.k(fb, 4)?;
        let eight = self.k(fb, 8)?;
        let mut i = zero;
        for bit in (0..9).rev() {
            let up = self.k(fb, 1 << bit)?;
            let up = fb.binary(BinOp::IAdd, i, up)?;
            let k = knot(fb, up)?;
            let reached = fb.binary(BinOp::SLessThanEqual, k, x)?;
            i = fb.select(reached, up, i)?;
        }
        let below = fb.glsl(GlslOp::SMax, &[i, one])?;
        let below = fb.binary(BinOp::ISub, below, one)?;
        let above = fb.binary(BinOp::IAdd, i, one)?;
        let [below, at, above] = [knot(fb, below)?, knot(fb, i)?, knot(fb, above)?];
        let first = fb.binary(BinOp::ShiftLeftLogical, i, four)?;
        let d = fb.binary(BinOp::ISub, above, at)?;
        let odd = fb.binary(BinOp::BitwiseAnd, x, one)?;
        let r = fb.binary(BinOp::ISub, x, at)?;
        let r = fb.binary(BinOp::ShiftLeftLogical, r, four)?;
        let half = fb.binary(BinOp::ISub, eight, odd)?;
        // The first step that decodes to at least `x`: in its own segment, or at a knot in the
        // one before.
        let before = fb.binary(BinOp::ISub, at, below)?;
        let before = fb.glsl(GlslOp::SMax, &[before, one])?;
        let back = fb.binary(BinOp::SDiv, half, before)?;
        let at_knot = fb.binary(BinOp::ISub, zero, back)?;
        let up = fb.binary(BinOp::ISub, r, half)?;
        let up = fb.binary(BinOp::IAdd, up, d)?;
        let up = fb.binary(BinOp::ISub, up, one)?;
        let up = fb.glsl(GlslOp::SMax, &[up, zero])?;
        let within = fb.binary(BinOp::SDiv, up, d)?;
        let on_knot = fb.binary(BinOp::IEqual, r, zero)?;
        let a = fb.select(on_knot, at_knot, within)?;
        // The last step that decodes to at most `x`.
        let b = fb.binary(BinOp::IAdd, r, half)?;
        let b = fb.binary(BinOp::SDiv, b, d)?;
        // The later of a gap's two steps, two past `x`, gives way to the other.
        let gap = fb.binary(BinOp::SGreaterThan, a, b)?;
        let reach = fb.binary(BinOp::IMul, d, a)?;
        let k24 = self.k(fb, 24)?;
        let two = fb.binary(BinOp::IAdd, r, k24)?;
        let two = fb.binary(BinOp::IAdd, two, odd)?;
        let far = fb.binary(BinOp::SGreaterThanEqual, reach, two)?;
        let far = fb.binary(BinOp::LogicalAnd, gap, far)?;
        let far = fb.select(far, one, zero)?;
        let middle = fb.binary(BinOp::IAdd, a, b)?;
        let middle = fb.binary(BinOp::IAdd, middle, one)?;
        let middle = fb.binary(BinOp::ShiftRightArithmetic, middle, one)?;
        let step = fb.binary(BinOp::IAdd, first, middle)?;
        let step = fb.binary(BinOp::ISub, step, far)?;
        let black = fb.binary(BinOp::IEqual, x, zero)?;
        fb.select(black, zero, step)
    }

    /// `start + weights . steps`.
    fn weighted(
        &self,
        fb: &mut FunctionBuilder<'_>,
        start: Value,
        weights: [i64; 3],
        steps: [Value; 3],
    ) -> BResult<Value> {
        let mut sum = start;
        for (weight, step) in weights.into_iter().zip(steps) {
            let weight = self.k(fb, weight)?;
            let term = fb.binary(BinOp::IMul, weight, step)?;
            sum = fb.binary(BinOp::IAdd, sum, term)?;
        }
        Ok(sum)
    }

    /// `row`'s sum over `steps`, before its rounding term: `(offset << shift) + weights . steps`.
    fn sum(
        &self,
        fb: &mut FunctionBuilder<'_>,
        row: StoreRow,
        steps: [Value; 3],
    ) -> BResult<Value> {
        let offset = self.k(fb, row.offset << row.shift)?;
        self.weighted(fb, offset, row.weights, steps)
    }

    /// `(value + add) >> shift` (arithmetic), as the plane's `float` ([`Arith::unit`]).
    fn texel_value(
        &self,
        fb: &mut FunctionBuilder<'_>,
        value: Value,
        (add, shift): (i64, u32),
    ) -> BResult<Value> {
        let add = self.k(fb, add)?;
        let shift = self.k(fb, i64::from(shift))?;
        let v = fb.binary(BinOp::IAdd, value, add)?;
        let v = fb.binary(BinOp::ShiftRightArithmetic, v, shift)?;
        self.unit(fb, v)
    }

    /// `code` clamped to the codes, as the `float` a plane's texel takes: the code over
    /// `2^8 - 1`, or its 10-bit word over `2^16 - 1`.
    fn unit(&self, fb: &mut FunctionBuilder<'_>, code: Value) -> BResult<Value> {
        let low = k32s(fb, self.i32_, 0)?;
        let high = k32s(fb, self.i32_, (1 << self.bits) - 1)?;
        let code = fb.glsl(GlslOp::SClamp, &[code, low, high])?;
        let code = fb.convert(ConvOp::ConvertSToF, code, self.f32_)?;
        let unit = match self.bits {
            8 => 1.0 / 255.0,
            _ => 64.0 / 65535.0,
        };
        let unit = f32_value(fb, self.f32_, unit)?;
        fb.binary(BinOp::FMul, code, unit)
    }

    /// `row`'s code of one texel's `steps`, as the plane's `float`.
    fn code(
        &self,
        fb: &mut FunctionBuilder<'_>,
        row: StoreRow,
        steps: [Value; 3],
    ) -> BResult<Value> {
        let sum = self.sum(fb, row, steps)?;
        self.texel_value(fb, sum, (1 << (row.shift - 1), row.shift))
    }

    /// The luma code of one texel's `steps`, as the plane's `float` ([`Luma`]).
    fn luma_code(&self, fb: &mut FunctionBuilder<'_>, steps: [Value; 3]) -> BResult<Value> {
        let (shift, weights) = match self.luma {
            Luma::Video(row) => return self.code(fb, row, steps),
            Luma::Full { shift, weights } => (shift, weights),
        };
        let low = shift - self.bits;
        let zero = self.k(fb, 0)?;
        let s = self.weighted(fb, zero, weights, steps)?;
        let low_shift = self.k(fb, i64::from(low))?;
        let q = fb.binary(BinOp::ShiftRightArithmetic, s, low_shift)?;
        let mask = self.k(fb, (1 << low) - 1)?;
        let r = fb.binary(BinOp::BitwiseAnd, s, mask)?;
        let bits = self.k(fb, i64::from(self.bits))?;
        let rest = fb.binary(BinOp::ShiftLeftLogical, r, bits)?;
        let rest = fb.binary(BinOp::ISub, rest, s)?;
        let half = self.k(fb, 1 << (shift - 1))?;
        let rest = fb.binary(BinOp::IAdd, rest, half)?;
        let shift = self.k(fb, i64::from(shift))?;
        let rest = fb.binary(BinOp::ShiftRightArithmetic, rest, shift)?;
        let code = fb.binary(BinOp::IAdd, q, rest)?;
        self.unit(fb, code)
    }

    /// `row`'s code of a group's `2^k` texels' `steps`, four of a 4:2:0 pair's and two of a 4:2:2
    /// one's, as the plane's `float`: each sum shifted right by `shift - f`, the sums added,
    /// `(t + 2^(f + k - 1)) >> (f + k)`.
    fn mean(
        &self,
        fb: &mut FunctionBuilder<'_>,
        row: StoreRow,
        group: &[[Value; 3]],
    ) -> BResult<Value> {
        let f = mean_bits(self.bits);
        let down = self.k(fb, i64::from(row.shift - f))?;
        let mut total = self.k(fb, 0)?;
        for &steps in group {
            let sum = self.sum(fb, row, steps)?;
            let floored = fb.binary(BinOp::ShiftRightArithmetic, sum, down)?;
            total = fb.binary(BinOp::IAdd, total, floored)?;
        }
        let k = group.len().ilog2();
        self.texel_value(fb, total, (1 << (f + k - 1), f + k))
    }

    /// `ivec2(x, y)` of unsigned `x` and `y`.
    fn at(&self, fb: &mut FunctionBuilder<'_>, x: Value, y: Value) -> BResult<Value> {
        let x = fb.convert(ConvOp::Bitcast, x, self.i32_)?;
        let y = fb.convert(ConvOp::Bitcast, y, self.i32_)?;
        fb.composite_construct(self.ivec2, &[x, y])
    }

    /// `vec4(a, b, 0, 1)`.
    fn texel(&self, fb: &mut FunctionBuilder<'_>, a: Value, b: Value) -> BResult<Value> {
        let zero = f32_value(fb, self.f32_, 0.0)?;
        let one = f32_value(fb, self.f32_, 1.0)?;
        fb.composite_construct(self.vec4, &[a, b, zero, one])
    }
}

/// The luma and the chroma plane's texels of a function's write of `texel` (a `vec4` of `f32`) to
/// a texture of 8-bit 4:4:4 codes held as its planes (`StorageImageClass::Planes`): `(Y, 0, 0, 1)`
/// and `(Cb, Cr, 0, 1)`, each code over 255 as `store` names it, an encoded one's through the curve
/// `knots` holds.
pub(crate) fn plane_texels(
    fb: &mut FunctionBuilder<'_>,
    store: PlaneStore,
    knots: Option<Value>,
    texel: Value,
) -> BResult<[Value; 2]> {
    let [y, cb, cr] = match store {
        PlaneStore::Codes => {
            let mut lane = |c| fb.composite_extract(texel, &[c]);
            [lane(1)?, lane(2)?, lane(0)?]
        }
        PlaneStore::Converted(range, matrix) | PlaneStore::Encoded(range, matrix) => {
            let a = Arith::of(fb, (range, matrix), 8, knots)?;
            let n = a.steps(fb, texel)?;
            let [cb, cr] = a.chroma;
            [a.luma_code(fb, n)?, a.code(fb, cb, n)?, a.code(fb, cr, n)?]
        }
    };
    let f32_ = fb.f32_ty()?;
    let vec4 = fb.vec_of(f32_, 4)?;
    let zero = f32_value(fb, f32_, 0.0)?;
    let one = f32_value(fb, f32_, 1.0)?;
    Ok([
        fb.composite_construct(vec4, &[y, zero, zero, one])?,
        fb.composite_construct(vec4, &[cb, cr, zero, one])?,
    ])
}

/// [`OwnKernel::YCbCrStore`](super::OwnKernel::YCbCrStore) of `planes`.
pub(super) fn ycbcr_store(planes: ConvertedPlanes) -> BResult<TypedModule> {
    let bits = planes.layout.bits();
    let halved = planes.layout.halved();
    let mut mb = ModuleBuilder::new();
    let t = types(&mut mb)?;
    let uvec3 = mb.ty(Type::Vector {
        elem: t.u32_,
        len: 3,
    })?;
    let void = mb.ty(Type::Void)?;
    let array = |mb: &mut ModuleBuilder, usage| -> BResult<TypeId> {
        let image = mb.ty(Type::Image(ImageType {
            sampled_type: t.f32_,
            dim: Dim::D2,
            depth: false,
            arrayed: false,
            multisampled: false,
            usage,
            format: crate::spv::ImageFormat::Unknown,
        }))?;
        mb.ty(Type::RuntimeArray {
            elem: image,
            stride: None,
        })
    };
    let sampled = array(&mut mb, ImageUsage::Sampled)?;
    let storage = array(&mut mb, ImageUsage::Storage)?;
    let heap = |mb: &mut ModuleBuilder, access, ty| {
        mb.resource(
            ResourceSlot {
                stage: Stage::Kernel,
                kind: ResourceKind::Heap(HandleClass::Image(image_class(access))),
                index: 0,
            },
            StorageClass::UniformConstant,
            ty,
        )
    };
    let floats_heap = heap(&mut mb, ImageAccess::Sampled, sampled)?;
    let planes_heap = heap(&mut mb, ImageAccess::Storage, storage)?;
    let encoded = planes.layout.encoded();
    let knots = match encoded {
        true => Some(knots(&mut mb)?),
        false => None,
    };
    let field = mb.push_member(PushField::ArgumentTableAddress, t.u64_, 0)?;
    let push = mb.push_global()?;
    let invocation = mb.builtin(crate::spv::BuiltIn::GlobalInvocationId, IoDir::Input, uvec3)?;
    let mut fb = mb.function(void)?;
    let push = fb.module().global_value(push)?;
    let block = block_address(&mut fb, push, field.index)?;
    let floats_at = word(&mut fb, block, YCbCrStoreBlock::FLOATS_AT)?;
    let planes_at = word(&mut fb, block, YCbCrStoreBlock::PLANES_AT)?;
    let mut corners = [block; 4];
    for (k, corner) in corners.iter_mut().enumerate() {
        *corner = word(&mut fb, block, YCbCrStoreBlock::BOX_AT + 4 * k as u32)?;
    }
    let [x0, y0, x1, y1] = corners;
    let one = fb.u32_value(1)?;
    // The box's chroma pairs: the box rounded out to whole groups on each axis the plane halves.
    let mut c = [x0, y0, x1, y1];
    for (k, v) in c.iter_mut().enumerate().filter(|&(k, _)| halved[k % 2]) {
        if k >= 2 {
            *v = fb.binary(BinOp::IAdd, *v, one)?;
        }
        *v = fb.binary(BinOp::ShiftRightLogical, *v, one)?;
    }
    let (c0, c1) = ([c[0], c[1]], [c[2], c[3]]);
    let invocation = fb.module().global_value(invocation)?;
    let invocation = fb.load(invocation, MemAccess::default())?;
    let gx = fb.composite_extract(invocation, &[0])?;
    let gy = fb.composite_extract(invocation, &[1])?;
    let cx = fb.binary(BinOp::IAdd, c0[0], gx)?;
    let cy = fb.binary(BinOp::IAdd, c0[1], gy)?;
    let inside_x = fb.binary(BinOp::ULessThan, cx, c1[0])?;
    let inside_y = fb.binary(BinOp::ULessThan, cy, c1[1])?;
    let inside = fb.binary(BinOp::LogicalAnd, inside_x, inside_y)?;
    let floats_heap = fb.module().global_value(floats_heap)?;
    let planes_heap = fb.module().global_value(planes_heap)?;
    let knots = match knots {
        Some(knots) => Some(fb.module().global_value(knots)?),
        None => None,
    };
    let a = Arith::of(&mut fb, (planes.range, planes.matrix), bits, knots)?;
    let arm = Box::new(move |fb: &mut FunctionBuilder<'_>, _: &mut ()| {
        let element = fb.access_chain(floats_heap, &[floats_at])?;
        let floats = fb.load(element, MemAccess::default())?;
        let element = fb.access_chain(planes_heap, &[planes_at])?;
        let luma = fb.load(element, MemAccess::default())?;
        let chroma_at = fb.binary(BinOp::IAdd, planes_at, one)?;
        let element = fb.access_chain(planes_heap, &[chroma_at])?;
        let chroma = fb.load(element, MemAccess::default())?;
        let zero = fb.u32_value(0)?;
        let zero = fb.convert(ConvOp::Bitcast, zero, a.i32_)?;
        let lod = ImageOperands {
            lod: Some(zero),
            ..ImageOperands::default()
        };
        let none = ImageOperands::default();
        // The steps of the image's texel at unsigned `(x, y)`.
        let steps = |fb: &mut FunctionBuilder<'_>, x: Value, y: Value| -> BResult<[Value; 3]> {
            let xy = a.at(fb, x, y)?;
            let texel = fb.fetch(floats, xy, &lod)?;
            a.steps(fb, texel)
        };
        // Writes the luma code of `steps` at unsigned `(x, y)`.
        let luma_write = move |fb: &mut FunctionBuilder<'_>, x: Value, y: Value, n: [Value; 3]| {
            let code = a.luma_code(fb, n)?;
            let xy = a.at(fb, x, y)?;
            let zero = f32_value(fb, a.f32_, 0.0)?;
            let texel = a.texel(fb, code, zero)?;
            fb.write(luma, xy, texel, &none, TexelMemory::PRIVATE)
        };
        let pair = match halved {
            [false, false] => {
                let n = steps(fb, cx, cy)?;
                luma_write(fb, cx, cy, n)?;
                [a.code(fb, a.chroma[0], n)?, a.code(fb, a.chroma[1], n)?]
            }
            _ => {
                // The group's columns, then its rows: the pair's own on an axis kept whole.
                let mut lines = [vec![cx], vec![cy]];
                for (line, _) in lines.iter_mut().zip(halved).filter(|(_, halved)| *halved) {
                    line[0] = fb.binary(BinOp::ShiftLeftLogical, line[0], one)?;
                }
                for (line, _) in lines.iter_mut().zip(halved).filter(|(_, halved)| *halved) {
                    let next = fb.binary(BinOp::IAdd, line[0], one)?;
                    line.push(next);
                }
                let [columns, rows] = lines;
                let texels = (rows.iter()).flat_map(|&ty| columns.iter().map(move |&tx| (tx, ty)));
                let mut group = Vec::with_capacity(4);
                for (tx, ty) in texels {
                    let n = steps(fb, tx, ty)?;
                    group.push(n);
                    // A luma texel of the rounded box's edge, outside the box, keeps its code.
                    let after_x0 = fb.binary(BinOp::UGreaterThanEqual, tx, x0)?;
                    let before_x1 = fb.binary(BinOp::ULessThan, tx, x1)?;
                    let after_y0 = fb.binary(BinOp::UGreaterThanEqual, ty, y0)?;
                    let before_y1 = fb.binary(BinOp::ULessThan, ty, y1)?;
                    let along = fb.binary(BinOp::LogicalAnd, after_x0, before_x1)?;
                    let down = fb.binary(BinOp::LogicalAnd, after_y0, before_y1)?;
                    let inside = fb.binary(BinOp::LogicalAnd, along, down)?;
                    let write = Box::new(move |fb: &mut FunctionBuilder<'_>, _: &mut ()| {
                        luma_write(fb, tx, ty, n)?;
                        Ok(ArmEnd::FallThrough(Vec::new()))
                    });
                    fb.if_(&mut (), inside, write, None)?;
                }
                [
                    a.mean(fb, a.chroma[0], &group)?,
                    a.mean(fb, a.chroma[1], &group)?,
                ]
            }
        };
        let xy = a.at(fb, cx, cy)?;
        let texel = a.texel(fb, pair[0], pair[1])?;
        fb.write(chroma, xy, texel, &none, TexelMemory::PRIVATE)?;
        Ok(ArmEnd::FallThrough(Vec::new()))
    });
    fb.if_(&mut (), inside, arm, None)?;
    fb.ret(None)?;
    let f = fb.finish()?;
    let size = YCbCrStoreBlock::WORKGROUP;
    mb.entry(
        ExecModel::GLCompute,
        f,
        vec![ExecMode::LocalSize {
            x: size,
            y: size,
            z: 1,
        }],
    )?;
    mb.finalize()
}

#[cfg(test)]
mod tests {
    use super::{last_step, ycbcr_store, ConvertedLayout, ConvertedPlanes};
    use crate::bind::ycbcr_store::{encoded_rows, mean_bits, store_rows, StoreRow};
    use crate::metal::format::{ycbcr_format, ChromaSubsampling, YCbCrMatrix, YCbCrRange};
    use crate::metal::PixelFormat;
    use crate::pipeline::{own_kernel, OwnKernel};

    /// The six layouts and the 4:2:0 and 4:4:4 ones' `_sRGB` twins', and the formats that have
    /// none.
    #[test]
    fn the_converted_layouts_are_the_six_formats_and_four_twins() {
        use ChromaSubsampling::{Chroma420, Chroma422, Chroma444};
        use ConvertedLayout as L;
        use PixelFormat as P;
        let layouts = [
            (P::YCBCR84202P, L::Ycbcr8420, 8, Chroma420),
            (P::YCBCR84222P, L::Ycbcr8422, 8, Chroma422),
            (P::YCBCR84442P, L::Ycbcr8444, 8, Chroma444),
            (P::YCBCR104202P, L::Ycbcr10420, 10, Chroma420),
            (P::YCBCR104222P, L::Ycbcr10422, 10, Chroma422),
            (P::YCBCR104442P, L::Ycbcr10444, 10, Chroma444),
            (P::YCBCR84202PSRGB, L::Ycbcr8420Srgb, 8, Chroma420),
            (P::YCBCR84442PSRGB, L::Ycbcr8444Srgb, 8, Chroma444),
            (P::YCBCR104202PSRGB, L::Ycbcr10420Srgb, 10, Chroma420),
            (P::YCBCR104442PSRGB, L::Ycbcr10444Srgb, 10, Chroma444),
        ];
        for (k, (pf, layout, bits, subsampling)) in layouts.into_iter().enumerate() {
            assert_eq!(ConvertedLayout::of(pf), Some(layout), "{pf:?}");
            assert_eq!(layout.bits(), bits, "{pf:?}");
            assert_eq!(layout.halved(), subsampling.halved(), "{pf:?}");
            assert_eq!(layout.encoded(), k >= 6, "{pf:?}");
            assert_eq!(ycbcr_format(pf), Some(layout.format()), "{pf:?}");
        }
        for pf in [
            P::RGB84202P,
            P::RGB84222P,
            P::YCBCR104202PPACKED,
            P::YCBCR104222PPACKED,
            P::YCBCR104442PPACKED,
            P::YCBCR84222PSRGB,
            P::YCBCR104222PSRGB,
            P::RGBA8Unorm,
        ] {
            assert_eq!(ConvertedLayout::of(pf), None, "{pf:?}");
        }
    }

    const MATRICES: [YCbCrMatrix; 3] =
        [YCbCrMatrix::Bt601, YCbCrMatrix::Bt709, YCbCrMatrix::Bt2020];

    /// The largest magnitude `row`'s sum and its rounding term reach, on steps up to `last`.
    fn reach(row: StoreRow, last: i64) -> i64 {
        let weights: i64 = row.weights.iter().map(|w| w.abs() * last).sum();
        (row.offset << row.shift).abs() + weights + (1 << (row.shift - 1))
    }

    /// Every row the kernel works as it stands, each chroma row and a video-range luma row, keeps
    /// its products, partial sums and rounding term within an `i32`, and so does a 4:2:0 mean of
    /// four of its sums, and with it a 4:2:2 one of two.
    #[test]
    fn the_plain_rows_fit_an_i32() {
        for (bits, encoded) in [(8, false), (10, false), (8, true), (10, true)] {
            let last = last_step(encoded);
            for range in [YCbCrRange::Video, YCbCrRange::Full] {
                for matrix in MATRICES {
                    let [luma, cb, cr] = match encoded {
                        true => encoded_rows(range, matrix, bits),
                        false => store_rows(range, matrix, bits),
                    };
                    let mut rows = vec![cb, cr];
                    if range == YCbCrRange::Video {
                        rows.push(luma);
                    }
                    for row in rows {
                        let label = format!("{bits} {encoded} {range:?} {matrix:?} {row:?}");
                        assert!(reach(row, last) <= i64::from(i32::MAX), "{label}");
                        let f = mean_bits(bits);
                        let mean = 4 * (reach(row, last) >> (row.shift - f)) + (1 << (f + 1));
                        assert!(mean <= i64::from(i32::MAX), "{label}");
                    }
                }
            }
        }
    }

    /// A full-range luma row's weights are `(2^b - 1) K` with no offset, `K` the matrix's luma
    /// weights summing to `2^15`, so `S = K . n` is at most `2^26`, or an `_sRGB` twin's `2^28`;
    /// and for every such `S` the kernel's split code (`Luma::Full`) equals the row's code, every
    /// term within an `i32`.
    #[test]
    fn the_full_range_luma_split_is_the_row() {
        for bits in [8, 10] {
            for matrix in MATRICES {
                let [luma, ..] = store_rows(YCbCrRange::Full, matrix, bits);
                let scale = (1 << bits) - 1;
                let k = luma.weights.map(|w| w / scale);
                let label = format!("{bits} {matrix:?}");
                assert_eq!(k.map(|w| w * scale), luma.weights, "{label}");
                assert_eq!(k.iter().sum::<i64>(), 1 << 15, "{label}");
                assert!(k.iter().all(|&w| w >= 0), "{label}");
                assert_eq!((luma.offset, luma.shift), (0, 26), "{label}");
                let [finer, ..] = encoded_rows(YCbCrRange::Full, matrix, bits);
                let want = StoreRow { shift: 28, ..luma };
                assert_eq!(finer, want, "{label}");
            }
            let i32_range = i64::from(i32::MIN)..=i64::from(i32::MAX);
            for shift in [26, 28] {
                let low = shift - bits;
                for s in (0..=(1i64 << shift)).step_by(if shift == 26 { 1 } else { 7 }) {
                    let want = (((1 << bits) - 1) * s + (1 << (shift - 1))) >> shift;
                    let q = s >> low;
                    let rest = ((s & ((1 << low) - 1)) << bits) - s + (1 << (shift - 1));
                    assert!(i32_range.contains(&rest), "{bits} {shift} {s}");
                    assert_eq!(q + (rest >> shift), want, "{bits} {shift} {s}");
                }
            }
        }
    }

    /// The kernel's arithmetic holds no 64-bit product and no signed 64-bit integer: some
    /// drivers miscompile a 64-bit product's high word. Its block's address is a `u64`, only
    /// ever added to.
    fn check_no_wide_arithmetic(planes: ConvertedPlanes) {
        use crate::spirv::ir::{BinOp, Inst, Type};

        let module = ycbcr_store(planes).expect("the module");
        let wide = |ty: &Type, signed: Option<bool>| match ty {
            Type::Int {
                width: 64,
                signed: s,
            } => signed.is_none_or(|signed| signed == *s),
            _ => false,
        };
        for (_, ty) in module.types().iter() {
            assert!(!wide(ty, Some(true)), "{planes:?}: a signed 64-bit integer");
        }
        for node in module.blocks().iter().flat_map(|b| &b.insts) {
            let Inst::Binary {
                op: BinOp::IMul, a, ..
            } = node.inst
            else {
                continue;
            };
            let factor = module.value(a).expect("a factor");
            let ty = module.types().get(factor.ty).expect("a type");
            assert!(!wide(ty, None), "{planes:?}: a 64-bit product");
        }
    }

    /// The store kernel of each layout, range and matrix is valid SPIR-V (the owned verifier and
    /// `spirv-val`) on every committed profile, and the public function makes it there.
    #[test]
    fn the_store_kernel_is_valid_on_every_committed_profile() {
        let profiles = crate::spirv::testing::committed_profiles().expect("the profiles");
        assert!(!profiles.is_empty(), "no committed profile");
        let layouts = [
            ConvertedLayout::Ycbcr8420,
            ConvertedLayout::Ycbcr8422,
            ConvertedLayout::Ycbcr8444,
            ConvertedLayout::Ycbcr10420,
            ConvertedLayout::Ycbcr10422,
            ConvertedLayout::Ycbcr10444,
            ConvertedLayout::Ycbcr8420Srgb,
            ConvertedLayout::Ycbcr8444Srgb,
            ConvertedLayout::Ycbcr10420Srgb,
            ConvertedLayout::Ycbcr10444Srgb,
        ];
        for layout in layouts {
            for range in [YCbCrRange::Video, YCbCrRange::Full] {
                for matrix in [YCbCrMatrix::Bt601, YCbCrMatrix::Bt709, YCbCrMatrix::Bt2020] {
                    let planes = ConvertedPlanes {
                        layout,
                        range,
                        matrix,
                    };
                    check_no_wide_arithmetic(planes);
                    for (stem, profile) in &profiles {
                        let module = ycbcr_store(planes).expect("the module");
                        if let Err(e) = crate::spirv::testing::check_valid(module, profile) {
                            panic!("{stem}: {planes:?}: {e}");
                        }
                        if let Err(e) = own_kernel(OwnKernel::YCbCrStore(planes), profile) {
                            panic!("{stem}: {planes:?}: {e}");
                        }
                    }
                }
            }
        }
    }
}
