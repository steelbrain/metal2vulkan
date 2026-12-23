//! Apple's 4:2:2 formats, `GBGR422` and `BGRG422`, held as their bytes
//! (`metal::format::FormatEmulation::ChromaPairs`) and decoded where a function reads, samples or
//! gathers them.
//!
//! **Metal's texels** (our probe on an Apple M3 Max under macOS 27.0.1: every texel and 552
//! positions of 16 x 4 and 64 x 8 textures of hashed bytes, plain, over a buffer and over an
//! IOSurface of either FourCC). A texture `W` texels wide (`W` even: Metal makes no other) holds
//! `W / 2` pairs a row, each four bytes, `Y0 Cb Y1 Cr` for `GBGR422` and `Cb Y0 Cr Y1` for
//! `BGRG422`; the texture's format decides, not the surface's FourCC. A function reads texel `x`
//! of pair `p = x / 2` as `(Cr', Y, Cb', 1)`: `Y` the texel's own luma, and each chroma
//! `(3c + n + 2) >> 2` of its pair's code `c` and the code `n` of the pair on its side, the left
//! one for an even `x` and the right one for an odd `x`, the pair itself at the edges; each lane
//! the value `k / 255` of its 8-bit code `k`. Its `read()`, nearest and linear samples and gathers
//! are, bit for bit, those of an `RGBA8Unorm` texture of those codes. Every sample takes the
//! sampler's magnification filter, at every level and bias (the same M3 Max, 72 runs of 60
//! positions: both formats, a sampler minifying nearest and magnifying linearly and its converse,
//! explicit levels and a kernel's biases from -2 to 5).
//!
//! **Held.** The image is `R8G8_UNORM` at the texture's full size, two bytes a texel: texel `x`
//! holds the pair's bytes `2x` and `2x + 1`, its luma and one of the pair's chroma, `(Y, C)` for
//! `GBGR422` and `(C, Y)` for `BGRG422`, `C` the pair's `Cb` at an even `x` and its `Cr` at an odd
//! one. Copies, blits and the texture's bytes over a buffer or a surface move them unchanged.
//!
//! **The decode** ([`texel`]): four fetches at the base level, the texel's pair (`2p`, `2p + 1`)
//! and the pair on its side, each lane's code `floor(255 v + 1/2)` of the device's value `v` of
//! code `k` (within far less than half a step of `k / 255` on every device), Metal's arithmetic
//! on the codes in integers, and each code's value `k / 255` correctly rounded
//! (`words::unorm_values`), so a read, a nearest sample and a gather are Metal's values exactly.
//! Two texels of one row a texel apart, or one texel twice ([`row`], a linear footprint's row and
//! a gather's), share their fetches: the pair of the first and the pairs on either side of it,
//! six fetches, each texel's codes converted once, and each texel's arithmetic and values as
//! [`texel`]'s. A linear and a bicubic sample filter the decoded texels by fetches
//! (`lower::sampler::chroma`).
//!
//! **Where a function decodes.** The function is lowered for its bindings
//! (`LoweringInputs::chroma_pairs` and `LoweringInputs::chroma_handles`), and a function lowered
//! without them holds none of this. A read, sample or gather of a `float` 2D image at a texture
//! slot `chroma_pairs` names takes Metal's decoded answer alone, the format's order read from the
//! slot's word (`TextureWord::PIXEL_FORMAT`). Under `chroma_handles` each heap handle the function
//! loads carries whether its texture's word names a 4:2:2 format and which ([`HANDLE_CHROMA`] and
//! [`HANDLE_CHROMA_BGRG`], in place of the word's low bits, which no access of such a texture
//! reads), and each such access through a handle branches on them between the decode and the
//! device's own access, which stays in place before the branch, so a sample from the fragment's
//! derivatives stays in uniform control flow.

use crate::air::ir::ValueId;
use crate::lower::emit::EmitCx;
use crate::metal::resource_word::TextureWord;
use crate::metal::PixelFormat;
use crate::spirv::builder::constructs::{ArmEnd, ArmFn, Merged};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::{TypeId, Value as SValue};
use crate::spirv::ir::{
    BinOp, ConstBits, Constant, ConvOp, GlslOp, ImageOperands, ImageQuery, Type as SType,
};

use super::{HANDLE_WORD, HANDLE_WORD_SHIFT};

/// The mark of an identity heap handle whose texture's word names a 4:2:2 format, set at the
/// handle's load under `LoweringInputs::chroma_handles`: the place of the word's
/// `TextureWord::TEXEL_BUFFER_LAYOUT` among the bits the handle carries (`HANDLE_WORD`), which a
/// 2D texture's word never sets.
pub(crate) const HANDLE_CHROMA: u32 = TextureWord::TEXEL_BUFFER_LAYOUT << HANDLE_WORD_SHIFT;

/// With [`HANDLE_CHROMA`]: the format is `BGRG422`. The place of the word's lowest bit, whose
/// border texel no access of a 4:2:2 texture reads; the handle's other word bits are cleared.
pub(crate) const HANDLE_CHROMA_BGRG: u32 = 1 << HANDLE_WORD_SHIFT;

const _: () = assert!(
    HANDLE_CHROMA & (HANDLE_WORD << HANDLE_WORD_SHIFT) != 0
        && HANDLE_CHROMA_BGRG & (HANDLE_WORD << HANDLE_WORD_SHIFT) != 0
        && HANDLE_CHROMA != HANDLE_CHROMA_BGRG
);

/// `MTLPixelFormatGBGR422`; `BGRG422` is the next value.
const GBGR422: u32 = PixelFormat::GBGR422.as_raw();
const _: () = assert!(PixelFormat::BGRG422.as_raw() == GBGR422 + 1);

fn u32_ty(fb: &mut FunctionBuilder<'_>) -> BResult<TypeId> {
    fb.module().ty(SType::Int {
        width: 32,
        signed: false,
    })
}

fn f32_ty(fb: &mut FunctionBuilder<'_>) -> BResult<TypeId> {
    fb.module().ty(SType::Float { width: 32 })
}

fn ku(fb: &mut FunctionBuilder<'_>, v: u32) -> BResult<SValue> {
    let c = fb.u32_const(v)?;
    fb.module().const_value(c)
}

fn kf(fb: &mut FunctionBuilder<'_>, v: f32) -> BResult<SValue> {
    let ty = f32_ty(fb)?;
    let c = fb.module().constant(Constant::Scalar {
        ty,
        bits: ConstBits(u64::from(v.to_bits())),
    })?;
    fb.module().const_value(c)
}

/// Whether the word's pixel format (`u32` `format`, `TextureWord::PIXEL_FORMAT` shifted down) is a
/// 4:2:2 one, and whether it is `BGRG422`.
fn of_format(fb: &mut FunctionBuilder<'_>, format: SValue) -> BResult<(SValue, SValue)> {
    let first = ku(fb, GBGR422)?;
    let past = fb.binary(BinOp::ISub, format, first)?;
    let one = ku(fb, 1)?;
    let named = fb.binary(BinOp::ULessThanEqual, past, one)?;
    let bgrg = fb.binary(BinOp::IEqual, past, one)?;
    Ok((named, bgrg))
}

/// Where a site's texture is bound: texture slot `index`, or the heap element whose handle is
/// the IR value `handle`.
#[derive(Clone, Copy)]
pub(crate) enum Bound {
    Slot(u32),
    Handle(ValueId),
}

/// How a site of a 4:2:2 texture decodes ([`held`]): where `test` (a `bool`) holds, or at every
/// run where it is `None`, of a texture whose format is `BGRG422` where `bgrg` (a `bool`).
#[derive(Clone, Copy)]
pub(crate) struct Held {
    test: Option<SValue>,
    pub(crate) bgrg: SValue,
}

/// The value `(mask, marks)` of a 4:2:2 texture's handle in a function lowered under
/// `LoweringInputs::chroma_handles`: the handle is of one where `h & mask == marks`. Its mark alone;
/// and where another texture's handle may share the mark, with `planes::HANDLE_PLANES_YCBCR` or
/// `extended_unorm::HANDLE_EXTENDED` clear, as a 4:2:2 texture's leaves them (`planes::HANDLE_KIND`):
/// a texture held in two planes', under `LoweringInputs::two_plane_handles` (`planes`), and
/// `BGR10_XR_sRGB`'s, under `LoweringInputs::xr_srgb_handles` (`srgb`).
pub(crate) const fn reader(planes: bool, srgb: bool) -> (u32, u32) {
    match planes || srgb {
        true => (super::planes::HANDLE_KIND, HANDLE_CHROMA),
        false => (HANDLE_CHROMA, HANDLE_CHROMA),
    }
}

/// How a read, sample or gather of a `float` 2D image whose texture is `bound` decodes (module
/// docs): at every run at a slot `LoweringInputs::chroma_pairs` names, where its handle's marks
/// say so under `LoweringInputs::chroma_handles`, and nowhere (`None`, nothing emitted) else.
pub(crate) fn held(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    bound: Bound,
) -> BResult<Option<Held>> {
    match bound {
        Bound::Slot(index) => {
            let Some(chroma) = cx.plan.families.texture.slots.get(&index).map(|s| s.chroma) else {
                return Err(cx.fail(format!("texture slot {index} is not planned")));
            };
            if !chroma {
                return Ok(None);
            }
            let w = super::identity_word(cx, fb, index)?;
            let shift = ku(fb, TextureWord::PIXEL_FORMAT_SHIFT)?;
            let format = fb.binary(BinOp::ShiftRightLogical, w, shift)?;
            let (_, bgrg) = of_format(fb, format)?;
            Ok(Some(Held { test: None, bgrg }))
        }
        Bound::Handle(handle) => {
            if !cx.plan.families.access.heap_chroma {
                return Ok(None);
            }
            let h = cx.operand(fb, handle)?;
            let zero = ku(fb, 0)?;
            let access = &cx.plan.families.access;
            let (mask, marks) = reader(access.heap_two_plane, access.heap_xr_srgb);
            let kind = ku(fb, mask)?;
            let kind = fb.binary(BinOp::BitwiseAnd, h, kind)?;
            // One mark, set or not.
            let named = match mask == marks {
                true => fb.binary(BinOp::INotEqual, kind, zero)?,
                false => {
                    let marks = ku(fb, marks)?;
                    fb.binary(BinOp::IEqual, kind, marks)?
                }
            };
            let order = ku(fb, HANDLE_CHROMA_BGRG)?;
            let order = fb.binary(BinOp::BitwiseAnd, h, order)?;
            let bgrg = fb.binary(BinOp::INotEqual, order, zero)?;
            Ok(Some(Held {
                test: Some(named),
                bgrg,
            }))
        }
    }
}

/// A site's values: `decode`'s (in the open block, handed the format's order) where `held` decodes
/// at every run, else the branch on its test between `decode`'s and `native`.
pub(crate) fn chosen<'c, 'd>(
    cx: &mut EmitCx<'c>,
    fb: &mut FunctionBuilder<'_>,
    held: Held,
    native: Vec<SValue>,
    decode: impl FnOnce(&mut FunctionBuilder<'_>, &mut EmitCx<'c>, SValue) -> BResult<Vec<SValue>> + 'd,
) -> BResult<Vec<SValue>> {
    let Some(test) = held.test else {
        return decode(fb, cx, held.bgrg);
    };
    let n = native.len();
    let bgrg = held.bgrg;
    let decoded: ArmFn<'d, EmitCx<'c>> =
        Box::new(move |fb, cx| Ok(ArmEnd::FallThrough(decode(fb, cx, bgrg)?)));
    let device: ArmFn<'d, EmitCx<'c>> = Box::new(move |_, _| Ok(ArmEnd::FallThrough(native)));
    let Merged(m) = fb.if_(cx, test, decoded, Some(device))?;
    match m.len() == n {
        true => Ok(m),
        false => Err(cx.fail("a 4:2:2 site without its merged values")),
    }
}

/// Heap handle `h` (a `u32`) of a texture whose resource ID's word is `word`: under
/// `LoweringInputs::chroma_handles`, with the marks [`HANDLE_CHROMA`] and [`HANDLE_CHROMA_BGRG`]
/// in place of the word's low bits where the word names a 4:2:2 format; else `h` itself, nothing
/// emitted.
pub(crate) fn marked(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    word: SValue,
    h: SValue,
) -> BResult<SValue> {
    if !cx.plan.families.access.heap_chroma {
        return Ok(h);
    }
    let shift = ku(fb, TextureWord::PIXEL_FORMAT_SHIFT)?;
    let format = fb.binary(BinOp::ShiftRightLogical, word, shift)?;
    let (named, bgrg) = of_format(fb, format)?;
    let kept = ku(fb, !(HANDLE_WORD << HANDLE_WORD_SHIFT))?;
    let cleared = fb.binary(BinOp::BitwiseAnd, h, kept)?;
    let both = ku(fb, HANDLE_CHROMA | HANDLE_CHROMA_BGRG)?;
    let one = ku(fb, HANDLE_CHROMA)?;
    let marks = fb.select(bgrg, both, one)?;
    let marked = fb.binary(BinOp::BitwiseOr, cleared, marks)?;
    fb.select(named, marked, h)
}

/// What a decode reads of its image: the image, whether its format is `BGRG422`, its base
/// level's size (a `uvec2`) and its last pair's index on the base level, `W / 2 - 1` (`u32`s).
#[derive(Clone, Copy)]
pub(crate) struct Image {
    pub(crate) img: SValue,
    bgrg: SValue,
    pub(crate) size: SValue,
    last_pair: SValue,
}

impl Image {
    /// The decode's view of image `img` (whose format is `BGRG422` where `bgrg`), its base level's
    /// size queried in the open block.
    pub(crate) fn new(fb: &mut FunctionBuilder<'_>, img: SValue, bgrg: SValue) -> BResult<Image> {
        let zero = ku(fb, 0)?;
        let size = fb.query(ImageQuery::SizeLod(zero), img)?;
        let w = fb.composite_extract(size, &[0])?;
        let one = ku(fb, 1)?;
        let pairs = fb.binary(BinOp::ShiftRightLogical, w, one)?;
        let last_pair = fb.binary(BinOp::ISub, pairs, one)?;
        Ok(Image {
            img,
            bgrg,
            size,
            last_pair,
        })
    }
}

/// The codes `floor(255 v + 1/2)` (a `uvec4`) of the four values `l` (`f32`s) of the device's
/// texels (module docs).
fn codes(fb: &mut FunctionBuilder<'_>, l: &[SValue]) -> BResult<SValue> {
    let u = u32_ty(fb)?;
    let f = f32_ty(fb)?;
    let uv4 = fb.module().ty(SType::Vector { elem: u, len: 4 })?;
    let fv4 = fb.module().ty(SType::Vector { elem: f, len: 4 })?;
    let v = fb.composite_construct(fv4, l)?;
    let k255 = kf(fb, 255.0)?;
    let k255 = fb.composite_construct(fv4, &[k255; 4])?;
    let half = kf(fb, 0.5)?;
    let half = fb.composite_construct(fv4, &[half; 4])?;
    let scaled = fb.binary(BinOp::FMul, v, k255)?;
    let nudged = fb.binary(BinOp::FAdd, scaled, half)?;
    fb.convert(ConvOp::ConvertFToU, nudged, uv4)
}

/// Each lane's chroma `(3c + n + 2) >> 2` of its pair's code `c` and the code `n` of the pair on
/// its side (`u32`s, or `uvec4`s of each lane's).
fn mixed(fb: &mut FunctionBuilder<'_>, c: SValue, n: SValue, lanes: usize) -> BResult<SValue> {
    let three = ku(fb, 3)?;
    let two = ku(fb, 2)?;
    let (three, two) = match lanes {
        1 => (three, two),
        _ => {
            let u = u32_ty(fb)?;
            let uv = fb.module().ty(SType::Vector {
                elem: u,
                len: lanes as u8,
            })?;
            (
                fb.composite_construct(uv, &vec![three; lanes])?,
                fb.composite_construct(uv, &vec![two; lanes])?,
            )
        }
    };
    let c3 = fb.binary(BinOp::IMul, c, three)?;
    let s = fb.binary(BinOp::IAdd, c3, n)?;
    let s = fb.binary(BinOp::IAdd, s, two)?;
    fb.binary(BinOp::ShiftRightLogical, s, two)
}

/// Metal's decoded texel at `at` (a `uvec2`, within the base level) of 4:2:2 image `im`, a `vec4`
/// of `f32` (module docs): four fetches with operands `ops` (the base level's), the codes, and
/// their values.
pub(crate) fn texel(
    fb: &mut FunctionBuilder<'_>,
    im: &Image,
    at: SValue,
    ops: &ImageOperands,
) -> BResult<SValue> {
    let u = u32_ty(fb)?;
    let uv2 = fb.module().ty(SType::Vector { elem: u, len: 2 })?;
    let uv4 = fb.module().ty(SType::Vector { elem: u, len: 4 })?;
    let x = fb.composite_extract(at, &[0])?;
    let y = fb.composite_extract(at, &[1])?;
    let one = ku(fb, 1)?;
    let zero = ku(fb, 0)?;
    // The texel's pair, and the pair on its side: the left one for an even texel, the right one
    // for an odd texel, the pair itself at the edges.
    let p = fb.binary(BinOp::ShiftRightLogical, x, one)?;
    let parity = fb.binary(BinOp::BitwiseAnd, x, one)?;
    let odd = fb.binary(BinOp::INotEqual, parity, zero)?;
    let up = fb.binary(BinOp::IAdd, p, one)?;
    let right = fb.glsl(GlslOp::UMin, &[up, im.last_pair])?;
    let floor = fb.glsl(GlslOp::UMax, &[p, one])?;
    let left = fb.binary(BinOp::ISub, floor, one)?;
    let n = fb.select(odd, right, left)?;
    // The four texels: the pair's two, then the side's two.
    let (mut firsts, mut seconds) = (Vec::with_capacity(4), Vec::with_capacity(4));
    for (k, pair) in [p, p, n, n].into_iter().enumerate() {
        let twice = fb.binary(BinOp::ShiftLeftLogical, pair, one)?;
        let column = match k % 2 {
            0 => twice,
            _ => fb.binary(BinOp::BitwiseOr, twice, one)?,
        };
        let site = fb.composite_construct(uv2, &[column, y])?;
        let t = fb.fetch(im.img, site, ops)?;
        firsts.push(fb.composite_extract(t, &[0])?);
        seconds.push(fb.composite_extract(t, &[1])?);
    }
    // Each texel's first and second bytes' codes, `floor(255 v + 1/2)`.
    let first = codes(fb, &firsts)?;
    let second = codes(fb, &seconds)?;
    // `GBGR422`'s texels are `(Y, C)`, `BGRG422`'s `(C, Y)`.
    let b = fb.module().ty(SType::Bool)?;
    let bv4 = fb.module().ty(SType::Vector { elem: b, len: 4 })?;
    let order = fb.composite_construct(bv4, &[im.bgrg; 4])?;
    let luma = fb.select(order, second, first)?;
    let chroma = fb.select(order, first, second)?;
    let lane = |fb: &mut FunctionBuilder<'_>, v: SValue, i: u32| fb.composite_extract(v, &[i]);
    let y0 = lane(fb, luma, 0)?;
    let y1 = lane(fb, luma, 1)?;
    let luma = fb.select(odd, y1, y0)?;
    // The pair's `Cb` and `Cr`, then the side's.
    let cb = lane(fb, chroma, 0)?;
    let cr = lane(fb, chroma, 1)?;
    let cb_n = lane(fb, chroma, 2)?;
    let cr_n = lane(fb, chroma, 3)?;
    let red = mixed(fb, cr, cr_n, 1)?;
    let blue = mixed(fb, cb, cb_n, 1)?;
    let opaque = ku(fb, 255)?;
    let codes = fb.composite_construct(uv4, &[red, luma, blue, opaque])?;
    super::words::unorm_values(fb, codes, [8; 4])
}

/// Metal's decoded texels at columns `x0` and `x1` (`u32`s within the base level, `x1` either
/// `x0` or `x0 + 1`) of row `y` (a `u32`) of 4:2:2 image `im`, each a `vec4` of `f32` (module
/// docs): six fetches with operands `ops` (the base level's), the pair `b` of `x0` and the pairs
/// on either side of it (the pair itself at the edges), whose texels' codes are converted once.
/// `x0` takes its own pair and the left one where even, the right one where odd; `x1` is `x0`, or
/// `x0 + 1`, which takes pair `b` and the right one where odd, the right one and pair `b` where
/// even. Each texel's codes and values are [`texel`]'s.
pub(crate) fn row(
    fb: &mut FunctionBuilder<'_>,
    im: &Image,
    (x0, x1): (SValue, SValue),
    y: SValue,
    ops: &ImageOperands,
) -> BResult<[SValue; 2]> {
    let u = u32_ty(fb)?;
    let uv2 = fb.module().ty(SType::Vector { elem: u, len: 2 })?;
    let uv4 = fb.module().ty(SType::Vector { elem: u, len: 4 })?;
    let one = ku(fb, 1)?;
    let zero = ku(fb, 0)?;
    // The pair of `x0`, and the pairs on its left and on its right.
    let b = fb.binary(BinOp::ShiftRightLogical, x0, one)?;
    let floor = fb.glsl(GlslOp::UMax, &[b, one])?;
    let left = fb.binary(BinOp::ISub, floor, one)?;
    let up = fb.binary(BinOp::IAdd, b, one)?;
    let right = fb.glsl(GlslOp::UMin, &[up, im.last_pair])?;
    // The six texels, each its first and second bytes: the left pair's two, `b`'s, then the
    // right pair's.
    let bytes = |fb: &mut FunctionBuilder<'_>, column: SValue| -> BResult<(SValue, SValue)> {
        let site = fb.composite_construct(uv2, &[column, y])?;
        let t = fb.fetch(im.img, site, ops)?;
        Ok((
            fb.composite_extract(t, &[0])?,
            fb.composite_extract(t, &[1])?,
        ))
    };
    let pair = |fb: &mut FunctionBuilder<'_>, p: SValue| -> BResult<[(SValue, SValue); 2]> {
        let twice = fb.binary(BinOp::ShiftLeftLogical, p, one)?;
        let odd = fb.binary(BinOp::BitwiseOr, twice, one)?;
        Ok([bytes(fb, twice)?, bytes(fb, odd)?])
    };
    let [l0, l1] = pair(fb, left)?;
    let [b0, b1] = pair(fb, b)?;
    let [r0, r1] = pair(fb, right)?;
    // Each texel's first and second bytes' codes, four lanes a conversion: the first four
    // texels' firsts and seconds, then the right pair's firsts and seconds.
    let first = codes(fb, &[l0.0, l1.0, b0.0, b1.0])?;
    let second = codes(fb, &[l0.1, l1.1, b0.1, b1.1])?;
    let edge = codes(fb, &[r0.0, r1.0, r0.1, r1.1])?;
    // `GBGR422`'s texels are `(Y, C)`, `BGRG422`'s `(C, Y)`.
    let bt = fb.module().ty(SType::Bool)?;
    let bv4 = fb.module().ty(SType::Vector { elem: bt, len: 4 })?;
    let order = fb.composite_construct(bv4, &[im.bgrg; 4])?;
    let luma = fb.select(order, second, first)?;
    let chroma = fb.select(order, first, second)?;
    let swapped = fb.vector_shuffle(edge, edge, &[2, 3, 0, 1])?;
    let edge_luma = fb.select(order, swapped, edge)?;
    let edge_chroma = fb.select(order, edge, swapped)?;
    let lane = |fb: &mut FunctionBuilder<'_>, v: SValue, i: u32| fb.composite_extract(v, &[i]);
    // Each pair's `Cb` and `Cr`, and the lumas of `b` and of the right pair's first texel.
    let (cb_l, cr_l) = (lane(fb, chroma, 0)?, lane(fb, chroma, 1)?);
    let (cb_b, cr_b) = (lane(fb, chroma, 2)?, lane(fb, chroma, 3)?);
    let (cb_r, cr_r) = (lane(fb, edge_chroma, 0)?, lane(fb, edge_chroma, 1)?);
    let (y0_b, y1_b) = (lane(fb, luma, 2)?, lane(fb, luma, 3)?);
    let y0_r = lane(fb, edge_luma, 0)?;
    let parity = |fb: &mut FunctionBuilder<'_>, x: SValue| -> BResult<SValue> {
        let p = fb.binary(BinOp::BitwiseAnd, x, one)?;
        fb.binary(BinOp::INotEqual, p, zero)
    };
    // `x0`: pair `b`, and the right pair where odd, the left one where even.
    let odd0 = parity(fb, x0)?;
    let luma0 = fb.select(odd0, y1_b, y0_b)?;
    let cr_side0 = fb.select(odd0, cr_r, cr_l)?;
    let cb_side0 = fb.select(odd0, cb_r, cb_l)?;
    // `x1`: as `x0` where it lies in pair `b`; else the right pair's first texel, whose side is
    // pair `b`.
    let odd1 = parity(fb, x1)?;
    let p1 = fb.binary(BinOp::ShiftRightLogical, x1, one)?;
    let same = fb.binary(BinOp::IEqual, p1, b)?;
    let luma_b1 = fb.select(odd1, y1_b, y0_b)?;
    let luma1 = fb.select(same, luma_b1, y0_r)?;
    let cr_own1 = fb.select(same, cr_b, cr_r)?;
    let cb_own1 = fb.select(same, cb_b, cb_r)?;
    let cr_even1 = fb.select(same, cr_l, cr_b)?;
    let cb_even1 = fb.select(same, cb_l, cb_b)?;
    let cr_side1 = fb.select(odd1, cr_r, cr_even1)?;
    let cb_side1 = fb.select(odd1, cb_r, cb_even1)?;
    // Both texels' red and blue at once: each lane's own pair's code and its side's.
    let own = fb.composite_construct(uv4, &[cr_b, cb_b, cr_own1, cb_own1])?;
    let side = fb.composite_construct(uv4, &[cr_side0, cb_side0, cr_side1, cb_side1])?;
    let m = mixed(fb, own, side, 4)?;
    let opaque = ku(fb, 255)?;
    let texel = |fb: &mut FunctionBuilder<'_>, k: u32, l: SValue| -> BResult<SValue> {
        let red = lane(fb, m, 2 * k)?;
        let blue = lane(fb, m, 2 * k + 1)?;
        let codes = fb.composite_construct(uv4, &[red, l, blue, opaque])?;
        super::words::unorm_values(fb, codes, [8; 4])
    };
    Ok([texel(fb, 0, luma0)?, texel(fb, 1, luma1)?])
}

/// A read's texel `v` (a `vec4` of `f32`) of a format without alpha, computed from more than the
/// device's own fetch of it: `v` where `in_range` says the read is inside its texture (or the caller
/// has answered it, `None`), and else the zero MSL 4.1 section 6.13 gives a read out of bounds, its
/// alpha 1. The texels beside one outside may be inside, and code 0 may be no zero, so the device's
/// zero fetch does not make it.
pub(crate) fn inside(
    fb: &mut FunctionBuilder<'_>,
    in_range: Option<impl FnOnce(&mut FunctionBuilder<'_>) -> BResult<SValue>>,
    v: SValue,
) -> BResult<SValue> {
    let Some(in_range) = in_range else {
        return Ok(v);
    };
    let ok = in_range(fb)?;
    let ok = super::extended_unorm::spread_bool(fb, ok, 4)?;
    let zero = crate::lower::arith::extended_range::per_lane_f(fb, [0.0, 0.0, 0.0, 1.0])?;
    fb.select(ok, v, zero)
}

/// A sampled read's texel `native` (the device's fetch, a `vec4` of `f32`) at `at` (a `uvec2`)
/// with operands `ops` of image `img`, whose texture is `bound`: Metal's decoded texel where the
/// function decodes there ([`held`]), its zero texel outside ([`inside`]), else `native`.
pub(crate) fn read(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    (bound, img): (Bound, SValue),
    (at, ops): (SValue, &ImageOperands),
    native: SValue,
    in_range: Option<impl FnOnce(&mut FunctionBuilder<'_>) -> BResult<SValue>>,
) -> BResult<SValue> {
    let Some(held) = held(cx, fb, bound)? else {
        return Ok(native);
    };
    let ops = *ops;
    let v = chosen(cx, fb, held, vec![native], move |fb, _, bgrg| {
        let im = Image::new(fb, img, bgrg)?;
        let v = texel(fb, &im, at, &ops)?;
        Ok(vec![inside(fb, in_range, v)?])
    })?;
    match v[..] {
        [v] => Ok(v),
        _ => Err(cx.fail("a 4:2:2 read without its texel")),
    }
}
