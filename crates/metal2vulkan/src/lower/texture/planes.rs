//! `YCBCR10_420_2P` held as its planes (`metal::format::plane_formats`): a function's reads and
//! samples of such a texture, converted from its two planes as Metal converts them.
//!
//! **Held.** The texture is two images over its surface's bytes: its luma plane, `R16Unorm` at the
//! texture's size, the element of the sampled-image array at its index, and its chroma plane,
//! `RG16Unorm` at half the size rounded up (a Cb and then a Cr code a texel), the element of the
//! second-plane array at the same index ([`declare`]). Each code is the high 10 bits of its 16-bit
//! word. The texture's resource ID's word carries the surface's range and matrix
//! (`TextureWord::YCBCR_FULL_RANGE`, `TextureWord::YCBCR_MATRIX`).
//!
//! **Metal's texel** (`bind::ycbcr_convert`, measured): luma code `Y` of the texel; chroma the
//! `9 / 3 / 3 / 1` filter of the four nearest chroma texels, the nearer column and row weighted 3,
//! each clamped to the plane, `C = (S + 8) >> 4`; then the integer conversion by the range and
//! matrix, each channel `v / 2048`, alpha 1.
//!
//! **A read** ([`read`]) and a pixel fetch compute it exactly: the luma fetch the access makes,
//! four chroma fetches, the codes `floor(65535 v + 1/2) >> 6` of the device's values (within far
//! less than half a step of `k / 65535` on every device), and the conversion in integers.
//!
//! **A sample** ([`converted_values`]) takes the device's sample of each plane by the program's
//! sampler at the same coordinate, a texel offset moving the chroma plane's coordinate by as many
//! luma texels, and converts the sampled codes in floats with nothing rounded:
//! `PrecisionNote::PlaneSampleConversion` (a linear sample filters each plane, where Metal's chroma
//! filter and conversion are its own; a nearest sample takes one chroma texel, where Metal filters
//! four).
//!
//! **Where a function converts.** The function is lowered for its bindings
//! (`LoweringInputs::two_plane_slots` at a slot, `LoweringInputs::two_plane_handles` through a
//! handle), which name the textures of both two-plane formats; a function lowered without them
//! holds none of this. At such a slot the slot's word's format decides, uniform over the call.
//! Under `two_plane_handles` each heap handle the function loads carries whether its texture is
//! `YCBCR10_420_2P` and the surface's range and matrix ([`marked`]). Each `float` 2D read, sample
//! and pixel fetch there selects between the converted texel and the device's own, both computed,
//! so a sample from the fragment's derivatives stays in uniform control flow.

use crate::bind::ycbcr_convert::coefficients;
use crate::lower::emit::EmitCx;
use crate::metal::format::{YCbCrMatrix, YCbCrRange};
use crate::metal::resource_word::TextureWord;
use crate::metal::PixelFormat;
use crate::pipeline::sym::{
    HandleClass, ImageAccess, ImageDim, ImageHandleClass, ResourceKind, ResourceSlot, SampledType,
    Stage, StorageFormatClass,
};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ids::{GlobalId, Value as SValue};
use crate::spirv::ir::{
    BinOp, ConstBits, Constant, ConvOp, GlslOp, ImageOperands, ImageQuery, MemAccess, StorageClass,
    Type as SType,
};

use super::chroma::{Bound, HANDLE_CHROMA};
use super::{HANDLE_WORD, HANDLE_WORD_SHIFT};

/// The mark of an identity heap handle whose texture is held as its planes, set at the handle's
/// load under `LoweringInputs::two_plane_handles`: [`HANDLE_CHROMA`], the second-plane marker a 4:2:2
/// texture's handle shares, with [`HANDLE_PLANES_YCBCR`].
pub(crate) const HANDLE_PLANES: u32 = HANDLE_CHROMA;

/// With [`HANDLE_PLANES`]: the texture is `YCBCR10_420_2P`. The place of the word's
/// `TextureWord::OUT_OF_BOUNDS_ALPHA_ONE`, which such a texture's word sets, and which a 4:2:2
/// texture's marks clear.
pub(crate) const HANDLE_PLANES_YCBCR: u32 =
    TextureWord::OUT_OF_BOUNDS_ALPHA_ONE << HANDLE_WORD_SHIFT;

/// With [`HANDLE_PLANES`] and [`HANDLE_PLANES_YCBCR`]: the surface's range is full. The place of the
/// word's lowest bit; the handle's border texels are not carried.
pub(crate) const HANDLE_FULL_RANGE: u32 = 1 << HANDLE_WORD_SHIFT;

/// With [`HANDLE_PLANES`] and [`HANDLE_PLANES_YCBCR`]: the lowest of the two bits of the surface's matrix
/// (`TextureWord::YCBCR_MATRIX`'s value), the places of the word's bits 1 and 2.
pub(crate) const HANDLE_MATRIX_SHIFT: u32 = HANDLE_WORD_SHIFT + 1;

/// The bits that tell a handle's texture's kind apart: [`HANDLE_PLANES`], [`HANDLE_PLANES_YCBCR`] and
/// the extended-range mark (`extended_unorm::HANDLE_EXTENDED`), which a texture held as its planes
/// clears.
pub(crate) const HANDLE_KIND: u32 =
    HANDLE_PLANES | HANDLE_PLANES_YCBCR | super::extended_unorm::HANDLE_EXTENDED;

const _: () = assert!(
    HANDLE_PLANES & (HANDLE_WORD << HANDLE_WORD_SHIFT) != 0
        && HANDLE_PLANES_YCBCR & (HANDLE_WORD << HANDLE_WORD_SHIFT) != 0
        && HANDLE_FULL_RANGE & (HANDLE_WORD << HANDLE_WORD_SHIFT) != 0
        && (0b11 << HANDLE_MATRIX_SHIFT) & (HANDLE_WORD << HANDLE_WORD_SHIFT)
            == 0b11 << HANDLE_MATRIX_SHIFT
        && (HANDLE_FULL_RANGE | 0b11 << HANDLE_MATRIX_SHIFT) & HANDLE_KIND == 0
        && HANDLE_PLANES != HANDLE_PLANES_YCBCR
);

/// `MTLPixelFormatYCBCR10_420_2P`.
const YCBCR10_420_2P: u32 = PixelFormat::YCBCR104202P.as_raw();

/// The class of the second-plane array's variable: a `float` 2D sampled image's.
pub(crate) const PLANE_CLASS: ImageHandleClass = ImageHandleClass {
    dim: ImageDim::D2,
    arrayed: false,
    multisampled: false,
    sampled_type: SampledType::Float,
    depth_compare: false,
    access: ImageAccess::Sampled,
    format: StorageFormatClass::NotStorage,
};

/// The second-plane array of stage `stage` (`HandleClass::SecondPlane`): each element the chroma
/// plane of the texture at that index held as its planes, which the link places. The one place the
/// lowering names the array.
pub(crate) fn declare(mb: &mut ModuleBuilder, stage: Stage) -> BResult<GlobalId> {
    let decl = crate::lower::fragment::texture_decl(PLANE_CLASS);
    let ty = decl.declare(mb)?;
    let array = mb.ty(SType::RuntimeArray {
        elem: ty,
        stride: None,
    })?;
    mb.resource(
        ResourceSlot {
            stage,
            kind: ResourceKind::Heap(HandleClass::SecondPlane(PLANE_CLASS)),
            index: 0,
        },
        StorageClass::UniformConstant,
        array,
    )
}

fn u32_ty(fb: &mut FunctionBuilder<'_>) -> BResult<crate::spirv::ids::TypeId> {
    fb.module().ty(SType::Int {
        width: 32,
        signed: false,
    })
}

fn i32_ty(fb: &mut FunctionBuilder<'_>) -> BResult<crate::spirv::ids::TypeId> {
    fb.module().ty(SType::Int {
        width: 32,
        signed: true,
    })
}

fn f32_ty(fb: &mut FunctionBuilder<'_>) -> BResult<crate::spirv::ids::TypeId> {
    fb.module().ty(SType::Float { width: 32 })
}

fn ku(fb: &mut FunctionBuilder<'_>, v: u32) -> BResult<SValue> {
    let c = fb.u32_const(v)?;
    fb.module().const_value(c)
}

/// A constant of `n` lanes (a scalar for 1) of type `elem`, each lane's bits `bits[lane]`.
fn lanes(
    fb: &mut FunctionBuilder<'_>,
    elem: crate::spirv::ids::TypeId,
    bits: &[u64],
) -> BResult<SValue> {
    let mut parts = Vec::with_capacity(bits.len());
    for &b in bits {
        parts.push(fb.module().constant(Constant::Scalar {
            ty: elem,
            bits: ConstBits(b),
        })?);
    }
    let c = match parts[..] {
        [one] => one,
        _ => {
            let ty = fb.module().ty(SType::Vector {
                elem,
                len: bits.len() as u8,
            })?;
            fb.module().constant(Constant::Composite {
                ty,
                parts: parts.into(),
            })?
        }
    };
    fb.module().const_value(c)
}

/// `v` (a scalar) in each of `n` lanes.
fn splat(fb: &mut FunctionBuilder<'_>, v: SValue, n: u8) -> BResult<SValue> {
    let elem = fb.value_ty(v)?;
    let ty = fb.module().ty(SType::Vector { elem, len: n })?;
    fb.composite_construct(ty, &vec![v; usize::from(n)])
}

/// How a site of a texture held as its planes converts: where `test` (a `bool`) holds, by the full
/// range where `full` (a `bool`) and matrix `matrix` (a `u32`, `TextureWord::YCBCR_MATRIX`'s value).
#[derive(Clone, Copy)]
pub(crate) struct Held {
    test: SValue,
    full: SValue,
    matrix: SValue,
}

/// How a read or sample of a `float` 2D image whose texture is `bound` converts (module docs): at a
/// slot `LoweringInputs::two_plane_slots` names, where its word names `YCBCR10_420_2P`; through a
/// handle under `LoweringInputs::two_plane_handles`, where its marks say so; and nowhere (`None`,
/// nothing emitted) else.
pub(crate) fn held(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    bound: Bound,
) -> BResult<Option<Held>> {
    let zero = ku(fb, 0)?;
    let three = ku(fb, 0b11)?;
    match bound {
        Bound::Slot(index) => {
            let Some(two_plane) = (cx.plan.families.texture.slots.get(&index)).map(|s| s.two_plane)
            else {
                return Err(cx.fail(format!("texture slot {index} is not planned")));
            };
            if !two_plane {
                return Ok(None);
            }
            // The slot holds a texture of either two-plane format: its word's format decides,
            // uniform over the call.
            let w = super::identity_word(cx, fb, index)?;
            let shift = ku(fb, TextureWord::PIXEL_FORMAT_SHIFT)?;
            let format = fb.binary(BinOp::ShiftRightLogical, w, shift)?;
            let ycbcr = ku(fb, YCBCR10_420_2P)?;
            let test = fb.binary(BinOp::IEqual, format, ycbcr)?;
            let range = ku(fb, TextureWord::YCBCR_FULL_RANGE)?;
            let range = fb.binary(BinOp::BitwiseAnd, w, range)?;
            let full = fb.binary(BinOp::INotEqual, range, zero)?;
            let shift = ku(fb, TextureWord::YCBCR_MATRIX_SHIFT)?;
            let matrix = fb.binary(BinOp::ShiftRightLogical, w, shift)?;
            let matrix = fb.binary(BinOp::BitwiseAnd, matrix, three)?;
            Ok(Some(Held { test, full, matrix }))
        }
        Bound::Handle(handle) => {
            if !cx.plan.families.access.heap_two_plane {
                return Ok(None);
            }
            let h = cx.operand(fb, handle)?;
            let kind = ku(fb, HANDLE_KIND)?;
            let kind = fb.binary(BinOp::BitwiseAnd, h, kind)?;
            let planes = ku(fb, HANDLE_PLANES | HANDLE_PLANES_YCBCR)?;
            let test = fb.binary(BinOp::IEqual, kind, planes)?;
            let range = ku(fb, HANDLE_FULL_RANGE)?;
            let range = fb.binary(BinOp::BitwiseAnd, h, range)?;
            let full = fb.binary(BinOp::INotEqual, range, zero)?;
            let shift = ku(fb, HANDLE_MATRIX_SHIFT)?;
            let matrix = fb.binary(BinOp::ShiftRightLogical, h, shift)?;
            let matrix = fb.binary(BinOp::BitwiseAnd, matrix, three)?;
            Ok(Some(Held { test, full, matrix }))
        }
    }
}

/// Heap handle `h` (a `u32`) of a texture whose resource ID's word is `word`: under
/// `LoweringInputs::two_plane_handles`, where the word names `YCBCR10_420_2P`, its word bits replaced
/// by [`HANDLE_PLANES`], [`HANDLE_PLANES_YCBCR`], the range at [`HANDLE_FULL_RANGE`] and the matrix at
/// [`HANDLE_MATRIX_SHIFT`]; else `h` itself, nothing emitted.
pub(crate) fn marked(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    word: SValue,
    h: SValue,
) -> BResult<SValue> {
    if !cx.plan.families.access.heap_two_plane {
        return Ok(h);
    }
    let shift = ku(fb, TextureWord::PIXEL_FORMAT_SHIFT)?;
    let format = fb.binary(BinOp::ShiftRightLogical, word, shift)?;
    let ycbcr = ku(fb, YCBCR10_420_2P)?;
    let named = fb.binary(BinOp::IEqual, format, ycbcr)?;
    let kept = ku(fb, !(HANDLE_WORD << HANDLE_WORD_SHIFT))?;
    let cleared = fb.binary(BinOp::BitwiseAnd, h, kept)?;
    // The word's range and matrix, bits 13 to 15, moved to the handle's bits 16 to 18.
    let conversion = ku(
        fb,
        TextureWord::YCBCR_FULL_RANGE | TextureWord::YCBCR_MATRIX,
    )?;
    let conversion = fb.binary(BinOp::BitwiseAnd, word, conversion)?;
    let by = ku(
        fb,
        HANDLE_WORD_SHIFT - TextureWord::YCBCR_FULL_RANGE.trailing_zeros(),
    )?;
    let conversion = fb.binary(BinOp::ShiftLeftLogical, conversion, by)?;
    let marks = ku(fb, HANDLE_PLANES | HANDLE_PLANES_YCBCR)?;
    let marked = fb.binary(BinOp::BitwiseOr, cleared, marks)?;
    let marked = fb.binary(BinOp::BitwiseOr, marked, conversion)?;
    fb.select(named, marked, h)
}

const _: () = assert!(
    TextureWord::YCBCR_FULL_RANGE << (HANDLE_WORD_SHIFT - 13) == HANDLE_FULL_RANGE
        && TextureWord::YCBCR_FULL_RANGE.trailing_zeros() == 13
        && TextureWord::YCBCR_MATRIX << (HANDLE_WORD_SHIFT - 13) == 0b11 << HANDLE_MATRIX_SHIFT
);

/// The chroma plane of the texture bound at `bound`: the second-plane array's element at the
/// index its luma plane's element is read at, a slot's resource ID's index or a handle's element.
pub(crate) fn chroma_image(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    bound: Bound,
) -> BResult<SValue> {
    let Some(planes) = cx.decl.families.texture.planes else {
        return Err(cx.fail("the second-plane array is not declared"));
    };
    let base = fb.module().global_value(planes)?;
    let p = match bound {
        Bound::Slot(index) => {
            let Some(slot) = cx.plan.families.texture.slots.get(&index).map(|s| s.slot) else {
                return Err(cx.fail(format!("texture slot {index} is not planned")));
            };
            let id = cx.push_field(fb, crate::pipeline::sym::PushField::SlotGuestBase(slot))?;
            let element = fb.composite_extract(id, &[0])?;
            fb.access_chain(base, &[element])?
        }
        Bound::Handle(handle) => {
            let h = cx.operand(fb, handle)?;
            let element = super::emit::heap_element_index(cx, fb, h)?;
            fb.access_chain_non_uniform(base, element)?
        }
    };
    fb.load(p, MemAccess::default())
}

/// The `(kb, kr)` of red, green and blue as two `ivec3`s, of the range `full` selects and the
/// matrix `matrix` (`TextureWord::YCBCR_MATRIX`'s value: 0 BT.601, 1 BT.709, 2 BT.2020), as the
/// measured model holds them (`bind::ycbcr_convert::coefficients`); in floats where `float`.
fn weights(fb: &mut FunctionBuilder<'_>, held: &Held, float: bool) -> BResult<[SValue; 2]> {
    let elem = match float {
        true => f32_ty(fb)?,
        false => i32_ty(fb)?,
    };
    let bits = |v: i32| match float {
        true => u64::from((v as f32).to_bits()),
        false => u64::from(v as u32),
    };
    let one = ku(fb, 1)?;
    let two = ku(fb, 2)?;
    let is709 = fb.binary(BinOp::IEqual, held.matrix, one)?;
    let is2020 = fb.binary(BinOp::IEqual, held.matrix, two)?;
    let is709 = splat(fb, is709, 3)?;
    let is2020 = splat(fb, is2020, 3)?;
    let full = splat(fb, held.full, 3)?;
    let mut out = Vec::with_capacity(2);
    for k in 0..2 {
        let mut by_range = Vec::with_capacity(2);
        for range in [YCbCrRange::Video, YCbCrRange::Full] {
            let mut of = |matrix| -> BResult<SValue> {
                let c = coefficients(range, matrix);
                let v = c.map(|(kb, kr)| bits([kb, kr][k]));
                lanes(fb, elem, &v)
            };
            let bt601 = of(YCbCrMatrix::Bt601)?;
            let bt709 = of(YCbCrMatrix::Bt709)?;
            let bt2020 = of(YCbCrMatrix::Bt2020)?;
            let v = fb.select(is2020, bt2020, bt601)?;
            by_range.push(fb.select(is709, bt709, v)?);
        }
        out.push(fb.select(full, by_range[1], by_range[0])?);
    }
    Ok([out[0], out[1]])
}

/// Metal's converted texel (a `vec4` of `f32`) of luma code `y` and chroma codes `cb` and `cr`
/// (`u32`s, 10-bit): the luma term of the range, the sums `T = L + kb Cb' + kr Cr'` in integers,
/// each channel `clamp((T + 2048) >> 12, 0, 2048) / 2048`, alpha 1 (`bind::ycbcr_convert`).
pub(crate) fn converted_codes(
    fb: &mut FunctionBuilder<'_>,
    held: &Held,
    [y, cb, cr]: [SValue; 3],
) -> BResult<SValue> {
    let i = i32_ty(fb)?;
    let f = f32_ty(fb)?;
    let iv3 = fb.module().ty(SType::Vector { elem: i, len: 3 })?;
    let fv3 = fb.module().ty(SType::Vector { elem: f, len: 3 })?;
    let fv4 = fb.module().ty(SType::Vector { elem: f, len: 4 })?;
    let ki = |fb: &mut FunctionBuilder<'_>, v: i32| lanes(fb, i, &[u64::from(v as u32)]);
    // Video range: `9576 (Y - 64)`; full range: `256 floor((32768 Y + 511) / 1023)`.
    let yi = fb.convert(ConvOp::Bitcast, y, i)?;
    let k64 = ki(fb, 64)?;
    let video = fb.binary(BinOp::ISub, yi, k64)?;
    let k9576 = ki(fb, 9576)?;
    let video = fb.binary(BinOp::IMul, video, k9576)?;
    let k32768 = ku(fb, 32768)?;
    let k511 = ku(fb, 511)?;
    let k1023 = ku(fb, 1023)?;
    let full = fb.binary(BinOp::IMul, y, k32768)?;
    let full = fb.binary(BinOp::IAdd, full, k511)?;
    let full = fb.binary(BinOp::UDiv, full, k1023)?;
    let full = fb.convert(ConvOp::Bitcast, full, i)?;
    let k256 = ki(fb, 256)?;
    let full = fb.binary(BinOp::IMul, full, k256)?;
    let l = fb.select(held.full, full, video)?;
    let k512 = ki(fb, 512)?;
    let cbi = fb.convert(ConvOp::Bitcast, cb, i)?;
    let cbi = fb.binary(BinOp::ISub, cbi, k512)?;
    let cri = fb.convert(ConvOp::Bitcast, cr, i)?;
    let cri = fb.binary(BinOp::ISub, cri, k512)?;
    let [kb, kr] = weights(fb, held, false)?;
    let l = fb.composite_construct(iv3, &[l; 3])?;
    let cbi = fb.composite_construct(iv3, &[cbi; 3])?;
    let cri = fb.composite_construct(iv3, &[cri; 3])?;
    let b = fb.binary(BinOp::IMul, kb, cbi)?;
    let r = fb.binary(BinOp::IMul, kr, cri)?;
    let t = fb.binary(BinOp::IAdd, l, b)?;
    let t = fb.binary(BinOp::IAdd, t, r)?;
    let half = lanes(fb, i, &[2048; 3])?;
    let t = fb.binary(BinOp::IAdd, t, half)?;
    let twelve = lanes(fb, i, &[12; 3])?;
    let v = fb.binary(BinOp::ShiftRightArithmetic, t, twelve)?;
    let lo = lanes(fb, i, &[0; 3])?;
    let v = fb.glsl(GlslOp::SClamp, &[v, lo, half])?;
    let v = fb.convert(ConvOp::ConvertSToF, v, fv3)?;
    let step = lanes(fb, f, &[u64::from((1.0f32 / 2048.0).to_bits()); 3])?;
    let v = fb.binary(BinOp::FMul, v, step)?;
    let one = lanes(fb, f, &[u64::from(1.0f32.to_bits())])?;
    let rgb: Vec<SValue> = (0..3)
        .map(|c| fb.composite_extract(v, &[c]))
        .collect::<BResult<_>>()?;
    fb.composite_construct(fv4, &[rgb[0], rgb[1], rgb[2], one])
}

/// The converted texel (a `vec4` of `f32`) of the sampled values `y`, `cb` and `cr` (`f32`s, the
/// device's values of the planes' 16-bit words): each the code `65535 v / 64`, the conversion of
/// [`converted_codes`] in floats with nothing rounded, `clamp((T + 2048) / 4096, 0, 2048) / 2048`
/// (module docs).
pub(crate) fn converted_values(
    fb: &mut FunctionBuilder<'_>,
    held: &Held,
    [y, cb, cr]: [SValue; 3],
) -> BResult<SValue> {
    let f = f32_ty(fb)?;
    let fv3 = fb.module().ty(SType::Vector { elem: f, len: 3 })?;
    let fv4 = fb.module().ty(SType::Vector { elem: f, len: 4 })?;
    let kf = |fb: &mut FunctionBuilder<'_>, v: f32| lanes(fb, f, &[u64::from(v.to_bits())]);
    let code = kf(fb, 65535.0 / 64.0)?;
    let y = fb.binary(BinOp::FMul, y, code)?;
    let cb = fb.binary(BinOp::FMul, cb, code)?;
    let cr = fb.binary(BinOp::FMul, cr, code)?;
    let k64 = kf(fb, 64.0)?;
    let video = fb.binary(BinOp::FSub, y, k64)?;
    let k9576 = kf(fb, 9576.0)?;
    let video = fb.binary(BinOp::FMul, video, k9576)?;
    let scale = kf(fb, 256.0 * 32768.0 / 1023.0)?;
    let full = fb.binary(BinOp::FMul, y, scale)?;
    let l = fb.select(held.full, full, video)?;
    let k512 = kf(fb, 512.0)?;
    let cb = fb.binary(BinOp::FSub, cb, k512)?;
    let cr = fb.binary(BinOp::FSub, cr, k512)?;
    let [kb, kr] = weights(fb, held, true)?;
    let l = fb.composite_construct(fv3, &[l; 3])?;
    let cb = fb.composite_construct(fv3, &[cb; 3])?;
    let cr = fb.composite_construct(fv3, &[cr; 3])?;
    let b = fb.binary(BinOp::FMul, kb, cb)?;
    let r = fb.binary(BinOp::FMul, kr, cr)?;
    let t = fb.binary(BinOp::FAdd, l, b)?;
    let t = fb.binary(BinOp::FAdd, t, r)?;
    let half = lanes(fb, f, &[u64::from(2048.0f32.to_bits()); 3])?;
    let t = fb.binary(BinOp::FAdd, t, half)?;
    let unit = lanes(fb, f, &[u64::from((1.0f32 / 4096.0).to_bits()); 3])?;
    let v = fb.binary(BinOp::FMul, t, unit)?;
    let lo = lanes(fb, f, &[0; 3])?;
    let v = fb.glsl(GlslOp::FClamp, &[v, lo, half])?;
    let step = lanes(fb, f, &[u64::from((1.0f32 / 2048.0).to_bits()); 3])?;
    let v = fb.binary(BinOp::FMul, v, step)?;
    let one = kf(fb, 1.0)?;
    let rgb: Vec<SValue> = (0..3)
        .map(|c| fb.composite_extract(v, &[c]))
        .collect::<BResult<_>>()?;
    fb.composite_construct(fv4, &[rgb[0], rgb[1], rgb[2], one])
}

/// The 10-bit codes (`u32`s, or a `uvecN` of `n` lanes) of the device's values `v` (`f32`s or a
/// `vecN`) of 16-bit words: `floor(65535 v + 1/2) >> 6`.
fn codes(fb: &mut FunctionBuilder<'_>, v: SValue, n: u8) -> BResult<SValue> {
    let f = f32_ty(fb)?;
    let u = u32_ty(fb)?;
    let uty = match n {
        1 => u,
        _ => fb.module().ty(SType::Vector { elem: u, len: n })?,
    };
    let words = lanes(
        fb,
        f,
        &vec![u64::from(65535.0f32.to_bits()); usize::from(n)],
    )?;
    let half = lanes(fb, f, &vec![u64::from(0.5f32.to_bits()); usize::from(n)])?;
    let scaled = fb.binary(BinOp::FMul, v, words)?;
    let nudged = fb.binary(BinOp::FAdd, scaled, half)?;
    let word = fb.convert(ConvOp::ConvertFToU, nudged, uty)?;
    let six = lanes(fb, u, &vec![6; usize::from(n)])?;
    fb.binary(BinOp::ShiftRightLogical, word, six)
}

/// The chroma plane's columns (or rows) texel `t` (a `u32`) reads on an axis of `n` chroma
/// texels: `t / 2`, and the one after it for an odd `t`, before it for an even `t`, clamped.
fn chroma_axis(fb: &mut FunctionBuilder<'_>, t: SValue, n: SValue) -> BResult<[SValue; 2]> {
    let one = ku(fb, 1)?;
    let zero = ku(fb, 0)?;
    let c = fb.binary(BinOp::ShiftRightLogical, t, one)?;
    let parity = fb.binary(BinOp::BitwiseAnd, t, one)?;
    let odd = fb.binary(BinOp::INotEqual, parity, zero)?;
    let last = fb.binary(BinOp::ISub, n, one)?;
    let up = fb.binary(BinOp::IAdd, c, one)?;
    let next = fb.glsl(GlslOp::UMin, &[up, last])?;
    let floor = fb.glsl(GlslOp::UMax, &[c, one])?;
    let prev = fb.binary(BinOp::ISub, floor, one)?;
    Ok([c, fb.select(odd, next, prev)?])
}

/// Metal's texel at `at` (a `uvec2` within the texture) of the texture whose luma plane's value
/// there is `luma` (the device's fetch, a `vec4` of `f32`) and whose chroma plane is `chroma` (module
/// docs): four chroma fetches at the base level, the codes, the `9 / 3 / 3 / 1` filter and the
/// conversion.
pub(crate) fn texel(
    fb: &mut FunctionBuilder<'_>,
    held: &Held,
    (luma, chroma): (SValue, SValue),
    at: SValue,
) -> BResult<SValue> {
    let u = u32_ty(fb)?;
    let uv2 = fb.module().ty(SType::Vector { elem: u, len: 2 })?;
    let y = fb.composite_extract(luma, &[0])?;
    let y = codes(fb, y, 1)?;
    let zero = ku(fb, 0)?;
    let size = fb.query(ImageQuery::SizeLod(zero), chroma)?;
    let ops = ImageOperands {
        lod: Some(zero),
        ..ImageOperands::default()
    };
    let x = fb.composite_extract(at, &[0])?;
    let row = fb.composite_extract(at, &[1])?;
    let w = fb.composite_extract(size, &[0])?;
    let h = fb.composite_extract(size, &[1])?;
    let [x0, x1] = chroma_axis(fb, x, w)?;
    let [y0, y1] = chroma_axis(fb, row, h)?;
    // The nearer texel weighted 9, the two beside it 3, the farther 1; the sum from 8, which
    // rounds it.
    let mut sum = lanes(fb, u, &[8; 2])?;
    for (column, line, weight) in [(x0, y0, 9), (x1, y0, 3), (x0, y1, 3), (x1, y1, 1)] {
        let site = fb.composite_construct(uv2, &[column, line])?;
        let t = fb.fetch(chroma, site, &ops)?;
        let pair = fb.vector_shuffle(t, t, &[0, 1])?;
        let c = codes(fb, pair, 2)?;
        let k = lanes(fb, u, &[weight; 2])?;
        let c = fb.binary(BinOp::IMul, c, k)?;
        sum = fb.binary(BinOp::IAdd, sum, c)?;
    }
    let four = lanes(fb, u, &[4; 2])?;
    let c = fb.binary(BinOp::ShiftRightLogical, sum, four)?;
    let cb = fb.composite_extract(c, &[0])?;
    let cr = fb.composite_extract(c, &[1])?;
    converted_codes(fb, held, [y, cb, cr])
}

/// `converted` (a `vec4`) where `held`'s test holds, else `native`.
pub(crate) fn chosen(
    fb: &mut FunctionBuilder<'_>,
    held: &Held,
    converted: SValue,
    native: SValue,
) -> BResult<SValue> {
    let test = splat(fb, held.test, 4)?;
    fb.select(test, converted, native)
}

/// A sampled read's texel `native` (the device's fetch, a `vec4` of `f32`) at `at` (a `uvec2`)
/// of image `img`'s texture, bound at `bound`: Metal's texel where the function converts there
/// ([`held`]), else `native`.
pub(crate) fn read(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    bound: Bound,
    at: SValue,
    native: SValue,
) -> BResult<SValue> {
    let Some(held) = held(cx, fb, bound)? else {
        return Ok(native);
    };
    let chroma = chroma_image(cx, fb, bound)?;
    let v = texel(fb, &held, (native, chroma), at)?;
    chosen(fb, &held, v, native)
}
