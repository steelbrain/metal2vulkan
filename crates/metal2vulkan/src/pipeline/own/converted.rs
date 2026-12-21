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
//! A chroma row or a video-range luma row fits in an `i32` ([`narrow`]). This avoids a
//! 64-bit product with a negative factor, whose high word some drivers miscompile. Full-range
//! luma can reach `(2^b - 1) 2^26`, so it keeps `i64`. Its weights are nonnegative.

use super::samples::{block_address, f32_value, types, word};
use crate::bind::ycbcr_store::{mean_bits, store_rows, StoreRow};
use crate::metal::format::{ycbcr_format, ChromaSubsampling, YCbCrMatrix, YCbCrRange, YCbCrReads};
use crate::metal::PixelFormat;
use crate::pipeline::sym::{
    HandleClass, ImageAccess, ImageDim, ImageHandleClass, PushField, ResourceKind, ResourceSlot,
    SampledType, Stage, StorageFormatClass,
};
use crate::spirv::builder::constructs::ArmEnd;
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ids::{TypeId, Value};
use crate::spirv::ir::{
    BinOp, ConstBits, Constant, ConvOp, Dim, ExecMode, ExecModel, GlslOp, ImageOperands, ImageType,
    ImageUsage, IoDir, MemAccess, StorageClass, TexelMemory, Type, TypedModule,
};

/// The layout of a converted two-plane YCbCr format whose passes the runtime stores as Metal
/// stores them (`bind::ycbcr_store`): `YCBCR8_420_2P`, `YCBCR8_444_2P` or `YCBCR10_420_2P`.
/// No Metal counterpart: the format's own facts ([`ycbcr_format`]).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConvertedLayout {
    /// `YCBCR8_420_2P`: 8-bit codes, a chroma pair for each 2 x 2 texels.
    Ycbcr8420,
    /// `YCBCR8_444_2P`: 8-bit codes, a chroma pair for each texel.
    Ycbcr8444,
    /// `YCBCR10_420_2P`: 10-bit codes in the high bits of 16-bit words, a chroma pair for each
    /// 2 x 2 texels.
    Ycbcr10420,
}

impl ConvertedLayout {
    /// The layout of `pf`, `None` for every format whose passes the runtime does not store so.
    pub fn of(pf: PixelFormat) -> Option<ConvertedLayout> {
        let f = ycbcr_format(pf)?;
        if f.packed || f.reads != YCbCrReads::Converted {
            return None;
        }
        match (f.bits, f.subsampling) {
            (8, ChromaSubsampling::Chroma420) => Some(ConvertedLayout::Ycbcr8420),
            (8, ChromaSubsampling::Chroma444) => Some(ConvertedLayout::Ycbcr8444),
            (10, ChromaSubsampling::Chroma420) => Some(ConvertedLayout::Ycbcr10420),
            _ => None,
        }
    }

    /// The bits of each code: 8 or 10.
    pub fn bits(self) -> u32 {
        match self {
            ConvertedLayout::Ycbcr10420 => 10,
            ConvertedLayout::Ycbcr8420 | ConvertedLayout::Ycbcr8444 => 8,
        }
    }

    /// Whether the chroma plane holds a pair for each 2 x 2 texels.
    pub fn halved(self) -> bool {
        self != ConvertedLayout::Ycbcr8444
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
/// `[x0, x1) x [y0, y1)` and the chroma pairs of the box, rounded out to whole 2 x 2 groups where
/// the chroma plane holds a pair for each; a 4:2:0 pair's mean reads its group's four texels of
/// the image of floats, inside the box or not. It is dispatched with `ceil(w / 8) x ceil(h / 8)`
/// workgroups of [`WORKGROUP`](Self::WORKGROUP) x `WORKGROUP` invocations, `w x h` the box's
/// chroma pairs, an invocation a pair.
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

/// The `i64` constant `v`.
fn k64s(fb: &mut FunctionBuilder<'_>, i64_: TypeId, v: i64) -> BResult<Value> {
    let c = fb.module().constant(Constant::Scalar {
        ty: i64_,
        bits: ConstBits(v as u64),
    })?;
    fb.module().const_value(c)
}

/// The `i32` constant `v`.
fn k32s(fb: &mut FunctionBuilder<'_>, i32_: TypeId, v: i32) -> BResult<Value> {
    let c = fb.module().constant(Constant::Scalar {
        ty: i32_,
        bits: ConstBits(u64::from(v as u32)),
    })?;
    fb.module().const_value(c)
}

/// The largest step of a channel (`bind::ycbcr_store`): `RoundEven(2048 h)` of `h` in `[0, 1]`.
const LAST_STEP: i64 = 2048;

/// Whether the products and all partial sums of this row fit in an `i32`, including the
/// rounding term. For a 4:2:0 chroma mean each of the four sums is shifted down by at
/// least 14 bits before addition, and the rounding term there is at most 128.
fn narrow(row: StoreRow) -> bool {
    let weights: i64 = row.weights.iter().map(|w| w.abs() * LAST_STEP).sum();
    let reach = (row.offset << row.shift).abs() + weights + (1 << (row.shift - 1));
    reach <= i64::from(i32::MAX)
}

/// The types and constants the store's arithmetic takes.
#[derive(Clone, Copy)]
struct Arith {
    i32_: TypeId,
    i64_: TypeId,
    f32_: TypeId,
    ivec2: TypeId,
    vec4: TypeId,
    bits: u32,
    rows: [StoreRow; 3],
}

impl Arith {
    /// Whether this row needs 64-bit arithmetic ([`narrow`]).
    fn wide(&self, row: usize) -> bool {
        !narrow(self.rows[row])
    }

    /// The constant `v` of the row's integer type ([`narrow`]).
    fn k(&self, fb: &mut FunctionBuilder<'_>, row: usize, v: i64) -> BResult<Value> {
        match self.wide(row) {
            true => k64s(fb, self.i64_, v),
            false => k32s(fb, self.i32_, v as i32),
        }
    }

    /// Each channel's step of `texel`: clamped to `[0, 1]` (a NaN 0), `RoundEven(2048 h)`, as an
    /// `i32`.
    fn steps(&self, fb: &mut FunctionBuilder<'_>, texel: Value) -> BResult<[Value; 3]> {
        let zero = f32_value(fb, self.f32_, 0.0)?;
        let one = f32_value(fb, self.f32_, 1.0)?;
        let scale = f32_value(fb, self.f32_, LAST_STEP as f32)?;
        let mut steps = [texel; 3];
        for (c, step) in steps.iter_mut().enumerate() {
            let v = fb.composite_extract(texel, &[c as u32])?;
            let v = fb.glsl(GlslOp::NMax, &[v, zero])?;
            let v = fb.glsl(GlslOp::NMin, &[v, one])?;
            let v = fb.binary(BinOp::FMul, v, scale)?;
            let v = fb.glsl(GlslOp::RoundEven, &[v])?;
            *step = fb.convert(ConvOp::ConvertFToS, v, self.i32_)?;
        }
        Ok(steps)
    }

    /// Row `row`'s sum over `steps`, before its rounding term: `(offset << shift) + weights .
    /// steps`, of the row's integer type.
    fn sum(&self, fb: &mut FunctionBuilder<'_>, row: usize, steps: [Value; 3]) -> BResult<Value> {
        let r = self.rows[row];
        let mut sum = self.k(fb, row, r.offset << r.shift)?;
        for (weight, step) in r.weights.into_iter().zip(steps) {
            let weight = self.k(fb, row, weight)?;
            let step = match self.wide(row) {
                true => fb.convert(ConvOp::SConvert, step, self.i64_)?,
                false => step,
            };
            let term = fb.binary(BinOp::IMul, weight, step)?;
            sum = fb.binary(BinOp::IAdd, sum, term)?;
        }
        Ok(sum)
    }

    /// `(value + add) >> shift` (arithmetic) of row `row`'s integer type, clamped to the codes,
    /// as the `float` a plane's texel takes: the code over `2^8 - 1`, or its 10-bit word over
    /// `2^16 - 1`.
    fn texel_value(
        &self,
        fb: &mut FunctionBuilder<'_>,
        row: usize,
        value: Value,
        (add, shift): (i64, u32),
    ) -> BResult<Value> {
        let add = self.k(fb, row, add)?;
        let shift = self.k(fb, row, i64::from(shift))?;
        let v = fb.binary(BinOp::IAdd, value, add)?;
        let v = fb.binary(BinOp::ShiftRightArithmetic, v, shift)?;
        let v = match self.wide(row) {
            true => fb.convert(ConvOp::SConvert, v, self.i32_)?,
            false => v,
        };
        let low = k32s(fb, self.i32_, 0)?;
        let high = k32s(fb, self.i32_, (1 << self.bits) - 1)?;
        let code = fb.glsl(GlslOp::SClamp, &[v, low, high])?;
        let code = fb.convert(ConvOp::ConvertSToF, code, self.f32_)?;
        let unit = match self.bits {
            8 => 1.0 / 255.0,
            _ => 64.0 / 65535.0,
        };
        let unit = f32_value(fb, self.f32_, unit)?;
        fb.binary(BinOp::FMul, code, unit)
    }

    /// Row `row`'s code of one texel's `steps`, as the plane's `float`.
    fn code(&self, fb: &mut FunctionBuilder<'_>, row: usize, steps: [Value; 3]) -> BResult<Value> {
        let shift = self.rows[row].shift;
        let sum = self.sum(fb, row, steps)?;
        self.texel_value(fb, row, sum, (1 << (shift - 1), shift))
    }

    /// Row `row`'s 4:2:0 code of a group's four texels' `steps`, as the plane's `float`: each
    /// sum shifted right by `shift - f`, the four added, `(t + 2^(f + 1)) >> (f + 2)`.
    fn mean(
        &self,
        fb: &mut FunctionBuilder<'_>,
        row: usize,
        group: &[[Value; 3]; 4],
    ) -> BResult<Value> {
        let f = mean_bits(self.bits);
        let down = self.k(fb, row, i64::from(self.rows[row].shift - f))?;
        let mut total = self.k(fb, row, 0)?;
        for &steps in group {
            let sum = self.sum(fb, row, steps)?;
            let floored = fb.binary(BinOp::ShiftRightArithmetic, sum, down)?;
            total = fb.binary(BinOp::IAdd, total, floored)?;
        }
        self.texel_value(fb, row, total, (1 << (f + 1), f + 2))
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

/// [`OwnKernel::YCbCrStore`](super::OwnKernel::YCbCrStore) of `planes`.
pub(super) fn ycbcr_store(planes: ConvertedPlanes) -> BResult<TypedModule> {
    let bits = planes.layout.bits();
    let halved = planes.layout.halved();
    let mut mb = ModuleBuilder::new();
    let t = types(&mut mb)?;
    let i64_ = mb.ty(Type::Int {
        width: 64,
        signed: true,
    })?;
    let uvec3 = mb.ty(Type::Vector {
        elem: t.u32_,
        len: 3,
    })?;
    let ivec2 = mb.ty(Type::Vector {
        elem: t.i32_,
        len: 2,
    })?;
    let vec4 = mb.ty(Type::Vector {
        elem: t.f32_,
        len: 4,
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
    let field = mb.push_member(PushField::ArgumentTableAddress, t.u64_, 0)?;
    let push = mb.push_global()?;
    let invocation = mb.builtin(crate::spv::BuiltIn::GlobalInvocationId, IoDir::Input, uvec3)?;
    let mut fb = mb.function(void)?;
    let push = fb.module().global_value(push)?;
    let block = block_address(&mut fb, push, field.index)?;
    let floats_at = word(&mut fb, &t, block, YCbCrStoreBlock::FLOATS_AT)?;
    let planes_at = word(&mut fb, &t, block, YCbCrStoreBlock::PLANES_AT)?;
    let mut corners = [block; 4];
    for (k, corner) in corners.iter_mut().enumerate() {
        *corner = word(&mut fb, &t, block, YCbCrStoreBlock::BOX_AT + 4 * k as u32)?;
    }
    let [x0, y0, x1, y1] = corners;
    let one = super::k32(&mut fb, 1)?;
    // The box's chroma pairs: the box rounded out to whole groups where a pair is a group's.
    let (c0, c1) = match halved {
        true => {
            let mut c = [x0, y0, x1, y1];
            for (k, v) in c.iter_mut().enumerate() {
                if k >= 2 {
                    *v = fb.binary(BinOp::IAdd, *v, one)?;
                }
                *v = fb.binary(BinOp::ShiftRightLogical, *v, one)?;
            }
            ([c[0], c[1]], [c[2], c[3]])
        }
        false => ([x0, y0], [x1, y1]),
    };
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
    let a = Arith {
        i32_: t.i32_,
        i64_,
        f32_: t.f32_,
        ivec2,
        vec4,
        bits,
        rows: store_rows(planes.range, planes.matrix, bits),
    };
    let arm = Box::new(move |fb: &mut FunctionBuilder<'_>, _: &mut ()| {
        let element = fb.access_chain(floats_heap, &[floats_at])?;
        let floats = fb.load(element, MemAccess::default())?;
        let element = fb.access_chain(planes_heap, &[planes_at])?;
        let luma = fb.load(element, MemAccess::default())?;
        let chroma_at = fb.binary(BinOp::IAdd, planes_at, one)?;
        let element = fb.access_chain(planes_heap, &[chroma_at])?;
        let chroma = fb.load(element, MemAccess::default())?;
        let zero = super::k32(fb, 0)?;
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
            let code = a.code(fb, 0, n)?;
            let xy = a.at(fb, x, y)?;
            let zero = f32_value(fb, a.f32_, 0.0)?;
            let texel = a.texel(fb, code, zero)?;
            fb.write(luma, xy, texel, &none, TexelMemory::PRIVATE)
        };
        let pair = match halved {
            false => {
                let n = steps(fb, cx, cy)?;
                luma_write(fb, cx, cy, n)?;
                [a.code(fb, 1, n)?, a.code(fb, 2, n)?]
            }
            true => {
                let tx0 = fb.binary(BinOp::ShiftLeftLogical, cx, one)?;
                let ty0 = fb.binary(BinOp::ShiftLeftLogical, cy, one)?;
                let tx1 = fb.binary(BinOp::IAdd, tx0, one)?;
                let ty1 = fb.binary(BinOp::IAdd, ty0, one)?;
                let mut group = Vec::with_capacity(4);
                for (tx, ty) in [(tx0, ty0), (tx1, ty0), (tx0, ty1), (tx1, ty1)] {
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
                let group = [group[0], group[1], group[2], group[3]];
                [a.mean(fb, 1, &group)?, a.mean(fb, 2, &group)?]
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
    use super::{ycbcr_store, ConvertedLayout, ConvertedPlanes};
    use crate::bind::ycbcr_store::store_rows;
    use crate::metal::format::{YCbCrMatrix, YCbCrRange};
    use crate::metal::PixelFormat;
    use crate::pipeline::{own_kernel, OwnKernel};

    /// The three layouts, and the formats that have none.
    #[test]
    fn the_converted_layouts_are_the_three_formats() {
        let layouts = [
            (
                PixelFormat::YCBCR84202P,
                ConvertedLayout::Ycbcr8420,
                8,
                true,
            ),
            (
                PixelFormat::YCBCR84442P,
                ConvertedLayout::Ycbcr8444,
                8,
                false,
            ),
            (
                PixelFormat::YCBCR104202P,
                ConvertedLayout::Ycbcr10420,
                10,
                true,
            ),
        ];
        for (pf, layout, bits, halved) in layouts {
            assert_eq!(ConvertedLayout::of(pf), Some(layout), "{pf:?}");
            assert_eq!((layout.bits(), layout.halved()), (bits, halved), "{pf:?}");
        }
        for pf in [
            PixelFormat::RGB84202P,
            PixelFormat::YCBCR84222P,
            PixelFormat::YCBCR104442P,
            PixelFormat::YCBCR104202PPACKED,
            PixelFormat::YCBCR84202PSRGB,
            PixelFormat::RGBA8Unorm,
        ] {
            assert_eq!(ConvertedLayout::of(pf), None, "{pf:?}");
        }
    }

    /// Check the products the kernel emits. Only the full-range luma weights need 64 bits,
    /// and those are nonnegative. In particular no negative chroma weight gets a wide multiply.
    fn check_products(planes: ConvertedPlanes) {
        use crate::spirv::ir::{BinOp, Inst, Type, ValueOrigin};
        use std::collections::BTreeSet;

        let module = ycbcr_store(planes).expect("the module");
        let mut wide = BTreeSet::new();
        for node in module.blocks().iter().flat_map(|b| &b.insts) {
            let Inst::Binary {
                op: BinOp::IMul,
                a,
                b,
                ..
            } = node.inst
            else {
                continue;
            };
            for input in [a, b] {
                let value = module.value(input).expect("a factor");
                let ValueOrigin::Const(c) = value.origin else {
                    continue;
                };
                let ty = module.types().get(value.ty).expect("a type");
                if matches!(
                    ty,
                    Type::Int {
                        width: 64,
                        signed: true
                    }
                ) {
                    let weight = module.consts().scalar_bits(c).expect("a weight").0 as i64;
                    assert!(weight >= 0, "{planes:?}: wide product by {weight}");
                    wide.insert(weight);
                }
            }
        }
        let want = match planes.range {
            YCbCrRange::Video => BTreeSet::new(),
            YCbCrRange::Full => {
                let rows = store_rows(planes.range, planes.matrix, planes.layout.bits());
                BTreeSet::from(rows[0].weights)
            }
        };
        assert_eq!(wide, want, "{planes:?}");
    }

    /// The store kernel of each layout, range and matrix is valid SPIR-V (the owned verifier and
    /// `spirv-val`) on every committed profile, and the public function makes it there.
    #[test]
    fn the_store_kernel_is_valid_on_every_committed_profile() {
        let profiles = crate::spirv::testing::committed_profiles().expect("the profiles");
        assert!(!profiles.is_empty(), "no committed profile");
        let layouts = [
            ConvertedLayout::Ycbcr8420,
            ConvertedLayout::Ycbcr8444,
            ConvertedLayout::Ycbcr10420,
        ];
        for layout in layouts {
            for range in [YCbCrRange::Video, YCbCrRange::Full] {
                for matrix in [YCbCrMatrix::Bt601, YCbCrMatrix::Bt709, YCbCrMatrix::Bt2020] {
                    let planes = ConvertedPlanes {
                        layout,
                        range,
                        matrix,
                    };
                    check_products(planes);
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
