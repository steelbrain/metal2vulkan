//! Metal's values of an extended-range texture held as the UNORM codes of its bits
//! (`metal::format::FormatEmulation::ExtendedRangeUnorm`). Both `BGR10_XR` formats use
//! `A2B10G10R10_UNORM_PACK32` and both `BGRA10_XR` formats use `R16G16B16A16_UNORM`. The device reads each
//! field as its normalized value `u`. `RGB10A8_2P_XR10`'s color plane uses the linear codes.
//! Its alpha comes from a second plane, so the decode leaves that lane alone.
//!
//! Under the identity domains a function learns its texture's format only at run time, from the
//! texture's word (`TextureWord`): a slot's from its resource ID, a heap element's from the bits
//! its handle carries ([`HANDLE_EXTENDED`], with `planes::HANDLE_PLANES` for `RGB10A8_2P_XR10`,
//! and `HANDLE_WORD`; [`handle_marks`]). So each `float` or `half` sample,
//! gather and read of a sampled image keeps the device's value, maps each of its lanes to Metal's
//! value as below, and selects the mapped lane where the word names one of these formats and the
//! lane holds a channel's code ([`decoded`]). The site adds no block: its arithmetic runs on every
//! texture, and the word's test, the lanes' flags and each lane's constants (the binding's
//! decode) are made once per texture slot in the function's first block, a heap element's at its
//! site. Under `LoweringInputs::no_extended_slots` a slot is bound to no texture of these formats,
//! and a site of it is the device's value alone, but at the slots the function is lowered for one
//! by name (a `RGB10A8_2P_XR10` texture's planes, a `BGR10_XR_sRGB` texture's transfer). Under
//! `LoweringInputs::no_extended_handles` the same holds of a site that reaches its texture through
//! a handle, but in a function lowered for either of those through one.
//!
//! **`BGR10_XR_sRGB` (555) and `BGRA10_XR_sRGB` (553).** Their codes are `BGR10_XR`'s and
//! `BGRA10_XR`'s, the color values through the signed sRGB transfer and alpha linear. A function is lowered for its bindings: at a slot `LoweringInputs::xr_srgb_slots`
//! names, and through a handle under `LoweringInputs::xr_srgb_handles`, the word's test reaches 555
//! ([`SRGB`]) and each site hands its mapped value to a routine that takes the transfer where the
//! word names either ([`transfer`]), with no branch around the image operation. Everywhere else a
//! site holds no transfer, so a texture of either bound there would read without it; the runtime
//! binds one only to a function lowered for it. The
//! transfer follows the device's filter of the codes (`PrecisionNote::SrgbTexelDecode`), but where
//! `lower::sampler::xr_srgb` takes a filtered sample's value from the footprint's decoded texels.
//! Their attachment reads and blends, which the pipeline knows when it is made, are below.
//!
//! - **The code space.** `w = u · m`, where `m` is the field's maximum over the code's step:
//!   `1023` for a `BGR10_XR` format's 10-bit field, `65535 / 64` for a `BGRA10_XR` one's 16-bit field, whose
//!   code is its top 10 bits. At a texel's own value `w` is the code exactly (every code, both
//!   formats, with the device's conversion `c / (2^b - 1)` correctly rounded); a filter's value is
//!   the same weighted sum of codes, the map being affine.
//! - **One texel's code.** A read and a gather, which hand back texels unfiltered, take the code
//!   whole: a `BGRA10_XR` field's as `floor(w + 1/128)`, whatever its low 6 bits hold (Metal does
//!   not read them), and a `BGR10_XR` field's as the nearest code, `floor(w + 1/2)`, which a device
//!   that widens a 10-bit code by replicating its bits to 16, `(c << 6 | c >> 4) / 65535` (NVIDIA's
//!   gather on the RTX 3090), leaves up to 0.015 of a code low. The floor takes the nudge less
//!   384, so it is the code less 384, `n` below, whole. That sum is not decorated: a device that
//!   fuses the code space's product into it rounds once from the exact product, and the floor is
//!   the code less 384 either way (`a_fused_texel_sum_floors_to_the_code`).
//! - **Alpha.** `BGRA10_XR`'s alpha code is clamped to `[384, 894]`, values `[0, 1]`, as Metal
//!   reads it: `n` is clamped to `[0, 510]`, which is the same, since `w - 384` is exact for `w` in
//!   `[384, 894]` and rounds below 0 and above 510 outside it.
//! - **The value.** `(w - 384) / 510` as `n · kh + n · kl` for `n = w - 384`, where `kh` is the
//!   `f32` nearest `1 / 510` cut to its top 12 significant bits and `kl` the `f32` nearest the
//!   rest: `n · kh` is exact for every code, so the sum rounds once, and it is Metal's correctly
//!   rounded quotient for each of the 1024 codes, fused or not (`decode_is_metals_quotient`). The
//!   sum is decorated `NoContraction`, so no device combines it with another instruction: one free
//!   to factor it would take `n · (kh + kl)`, the product with the `f32` nearest `1 / 510`, which
//!   misrounds 572 of the codes (lavapipe did, one `f32` step from Metal's). A filter's difference
//!   `w - 384` is decorated too: its operand is the product `u · m`, which the RTX 3090, the RTX
//!   5080 and KosmicKrisp otherwise fused into it, so a nearest sample's `n` was a fraction off
//!   the code.
//!
//! **The border.** A sampler of a border address mode blends its border colour in as a code, where
//! a function lowered for it (`LoweringInputs::extended_borders`) hands the decode the border's
//! weight in each lane, `b` (`lower::sampler::border`): positive where the border is 1, negative
//! where it is 0. The device's code space holds `b · m` of a border of 1 and nothing of one of 0,
//! where Metal's 1 is code 894 and its 0 code 384, so `w` loses `b · (m - 894)` or `b · 384`: at a
//! whole weight the codes 894 and 384 exactly, and at none nothing. An opaque black border's alpha
//! is 1 in both samplers, so its lane holds no weight; it is the negated weight of the color
//! lanes, which are 0 in the first alone.
//!
//! **A color attachment's read.** A fragment function's `[[color(n)]]` read of a color
//! attachment held so (`lower::fragment::color`) knows the attachment's format when it is
//! compiled (`ColorForm::Unorm`), so [`fetched`] decodes its texel by
//! [`Fields`] alone, with no word: each lane's code taken whole as a read takes it, clamped to the
//! codes 0 and 1022 (alpha to the codes of `[0, 1]`), times the `f32` nearest `1 / 510` (one
//! product, which rounds to `half` as the quotient does for each of the 1,024 codes, fused or not:
//! `a_fetch_rounds_to_metals_half`) and rounded to `half` by the device's narrowing. Metal's tile
//! holds such an attachment as `half` through the render pass, a loaded code as its value so
//! rounded, code 1023 as code 1022's (measured on an Apple M3 Max, every code); what a draw wrote
//! it holds as the draw's own `half`, which the image's code does not keep
//! (`PrecisionNote::ExtendedRangeFetch`).
//!
//! The lanes the decode maps are the word's own: its border texels (`TextureWord::BORDER_TEXELS`)
//! state, for each lane after the texture's swizzle, whether it reads 0 under transparent black
//! and 1 under opaque white (a channel the format has), and 1 under opaque black (its alpha); a
//! lane the swizzle makes 0 or 1, and `BGR10_XR`'s alpha, which the view reads as 1, are neither
//! and stay. A gather maps its four texels by the gathered component's lane.

use crate::lower::arith::extended_range::signed_srgb_decode;
use crate::lower::arith::legal::{FloatFmt, Form, Held};
use crate::lower::arith::narrow;
use crate::lower::emit::EmitCx;
use crate::metal::PixelFormat;
use crate::spirv::builder::constructs::{ArmEnd, ArmFn};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::{TypeId, Value as SValue};
use crate::spirv::ir::{BinOp, Constant, ConvOp, GlslOp, Type as SType, UnOp};

use crate::metal::resource_word::TextureWord;

/// The bit of an identity heap handle set where its texture's word names a format of this
/// module's: above the word's low bits (`HANDLE_WORD` from `HANDLE_WORD_SHIFT`) and below
/// `memory::handles::HANDLE_ALPHA_ONE`; every heap access masks its handle to the element.
pub(crate) const HANDLE_EXTENDED: u32 = 1 << 30;

/// The marks of the handle of a `BGR10_XR_sRGB` or `BGRA10_XR_sRGB` texture, in a function lowered
/// under `LoweringInputs::xr_srgb_handles`: all of `planes::HANDLE_KIND`; `RGB10A8_2P_XR10`'s
/// carries two of them. `memory::handles::HANDLE_ALPHA_ONE` tells the two apart, `BGR10_XR_sRGB`'s
/// alone having no alpha: bit 28, the word's own, is a mark here.
pub(crate) const HANDLE_SRGB: u32 = super::planes::HANDLE_KIND;

const _: () = assert!(
    HANDLE_EXTENDED & (super::HANDLE_WORD << super::HANDLE_WORD_SHIFT) == 0
        && HANDLE_EXTENDED & crate::memory::handles::HANDLE_ALPHA_ONE == 0
        && HANDLE_EXTENDED & (crate::pipeline::link::IDENTITY_TEXTURES - 1) == 0
        && HANDLE_SRGB & crate::memory::handles::HANDLE_ALPHA_ONE == 0
);

/// `MTLPixelFormatRGB10A8_2P_XR10`, the lowest raw value of the formats held so (its color plane);
/// `BGRA10_XR` is 552 and `BGR10_XR` 554.
const FIRST: u32 = 550;

/// The raw values from [`FIRST`] a word's format may be past it and be held so, one range test.
/// `RGB10A8_2P_XR10_sRGB` (551) is never held so, and no word names it: it is held raw
/// (`FormatEmulation::ExtendedRange`), and the runtime makes no texture or view of a format held
/// raw so. `BGRA10_XR_sRGB` (553) lies in the range, and `BGR10_XR_sRGB` (555) past it: a site
/// lowered for them tests one value more ([`SRGB`]).
const SPAN: u32 = 4;

/// `BGR10_XR_sRGB`'s raw value past [`FIRST`], the end of the range a site lowered for the sRGB
/// formats tests.
const SRGB: u32 = SPAN + 1;

/// The bit of a raw value that tells `BGR10_XR_sRGB` from `BGRA10_XR_sRGB`, which lacks it.
const NO_ALPHA: u32 = 2;

const _: () = {
    use crate::metal::PixelFormat;
    assert!(
        FIRST == PixelFormat::RGB10A82PXR10.as_raw()
            && FIRST + 2 == PixelFormat::BGRA10XR.as_raw()
            && FIRST + SPAN == PixelFormat::BGR10XR.as_raw()
            && FIRST + SRGB == PixelFormat::BGR10XRSRGB.as_raw()
            && PixelFormat::BGRA10XRSRGB.as_raw() | NO_ALPHA == PixelFormat::BGR10XRSRGB.as_raw()
            && PixelFormat::BGRA10XRSRGB.as_raw() & NO_ALPHA == 0
    );
};

/// The estimated words the decode adds at a site: the code space, a filter's decorated difference
/// or a texel's nudge and floor, the clamp, the value's two products and decorated sum, and the
/// selection; a heap element's site adds its decode, with its handle's `RGB10A8_2P_XR10` test and
/// that format's bits ([`planes_bits`]; about 26 words), a slot's binding its decode once. The
/// call a site lowered for the sRGB formats adds is not counted, as a 4:2:2 texture's decode is not.
pub(crate) const ARM_WORDS: u32 = 74;

/// The bound of a lane that is not alpha's: past every value of the code space (`[0, 1024)`, a
/// filter's included), and finite, so no device's float controls change its clamp.
const OPEN: f32 = 65536.0;

/// The `f32` nearest `1 / 510` with its 12 low mantissa bits cleared (module docs).
const KH: u32 = 0x3b00_8000;

/// The `f32` nearest `1 / 510 - KH` (module docs).
const KL: u32 = 0x3300_8081;

/// What a texel's code space `w` gains before its floor, so the floor is the texel's code
/// (module docs): a 10-bit field's (`ten`) half a code, its nearest; a 16-bit field's `1/128`,
/// its top 10 bits whatever its low 6 hold.
const fn texel_nudge(ten: bool) -> f32 {
    match ten {
        true => 0.5,
        false => 1.0 / 128.0,
    }
}

/// A site's device value.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Coded {
    /// The value, a scalar or vector of `f32`.
    pub(crate) x: SValue,
    /// What it is more than the same sample through the sampler of another border colour, where the
    /// function maps the border (`lower::sampler::border`; module docs, **The border**).
    pub(crate) border: Option<SValue>,
}

impl From<SValue> for Coded {
    /// A value no border is in.
    fn from(x: SValue) -> Self {
        Self { x, border: None }
    }
}

/// The lanes a site's value holds.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Lanes {
    /// A texel's lanes, lane `c` channel `c` after the swizzle.
    Texel,
    /// A gather's four texels of component `c` after the swizzle.
    Gather(u32),
}

/// Whether the value is one texel's (a read or a gather), whose code the decode takes, or a filter's
/// (a sample).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Source {
    Texel,
    Filtered,
}

/// Whether a read's operands are inside its image: a read the device's robustness answers out of
/// bounds hands back its zero texel, whose code lanes Metal reads as 0 rather than as code 0's
/// value.
pub(crate) type InRange<'a> = Box<dyn FnOnce(&mut FunctionBuilder<'_>) -> BResult<SValue> + 'a>;

/// What a site knows of its texture's word.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Word {
    /// A slot's: texture slot `index`, whose resource ID's word is a push field.
    Slot(u32),
    /// A heap element's handle, which carries [`HANDLE_EXTENDED`] and the word's low bits.
    Heap(SValue),
}

/// A binding's decode, which every site of its lanes and source shares: made once per texture
/// slot from its word, in the function's first block ([`EmitCx::extended_decode`]), and at the
/// site for a heap element, whose handle is the site's.
#[derive(Clone, Debug)]
struct Decode {
    /// Each lane the decode maps (`bool`s): a channel's code (module docs) of a texture whose
    /// word names a format of this module.
    mapped: SValue,
    /// Each lane's code space scale `m`.
    scale: SValue,
    /// Each lane's bounds on `n = w - 384`: alpha's `[0, 510]` (its code's `[384, 894]`),
    /// `[-OPEN, OPEN]` elsewhere.
    low: SValue,
    high: SValue,
    /// A texel's: each lane's nudge before its floor ([`texel_nudge`]) less 384, so the floor is
    /// `n` itself.
    nudge: Option<SValue>,
    /// Where the site is lowered for the sRGB formats, whether the word names one (a `bool`), whose
    /// mapped values take the sRGB transfer, and the lanes (`bool`s) that hold alpha's code, which
    /// do not.
    srgb: Option<(SValue, SValue)>,
}

impl Decode {
    fn parts(self) -> Vec<SValue> {
        let mut parts = vec![self.mapped, self.scale, self.low, self.high];
        parts.extend(self.nudge);
        parts.extend(
            self.srgb
                .into_iter()
                .flat_map(|(srgb, alpha)| [srgb, alpha]),
        );
        parts
    }

    /// The decode whose [`parts`](Self::parts) are `parts`, of `source`, at a site lowered for
    /// the sRGB formats where `srgb`.
    fn of(parts: &[SValue], source: Source, srgb: bool) -> Option<Decode> {
        let (&[mapped, scale, low, high], rest) = parts.split_first_chunk()?;
        let (nudge, srgb) = match (source, srgb, rest) {
            (Source::Filtered, false, []) => (None, None),
            (Source::Texel, false, &[nudge]) => (Some(nudge), None),
            (Source::Filtered, true, &[srgb, alpha]) => (None, Some((srgb, alpha))),
            (Source::Texel, true, &[nudge, srgb, alpha]) => (Some(nudge), Some((srgb, alpha))),
            _ => return None,
        };
        Some(Decode {
            mapped,
            scale,
            low,
            high,
            nudge,
            srgb,
        })
    }
}

impl Lanes {
    /// The key of a decode of these lanes for `source` among a binding's decodes: a texel's lanes
    /// 0, a gather's of `c` `1 + c`, doubled, and 1 more for a texel's source.
    fn key(self, source: Source) -> u32 {
        let lanes = match self {
            Lanes::Texel => 0,
            Lanes::Gather(c) => 1 + c,
        };
        2 * lanes + u32::from(source == Source::Texel)
    }
}

/// `lanes` scalar constants of `elem`, as a vector of `lanes.len()` (a scalar for one).
fn lanes_of(fb: &mut FunctionBuilder<'_>, elem: TypeId, lanes: &[u64]) -> BResult<SValue> {
    let mut parts = Vec::with_capacity(lanes.len());
    for &bits in lanes {
        parts.push(fb.module().scalar_const(elem, bits)?);
    }
    let n = u8::try_from(lanes.len()).unwrap_or(4);
    if let [only] = parts[..] {
        return fb.module().const_value(only);
    }
    let ty = fb.vec_of(elem, n)?;
    let c = fb.module().constant(Constant::Composite {
        ty,
        parts: parts.into(),
    })?;
    fb.module().const_value(c)
}

fn splat_u32(fb: &mut FunctionBuilder<'_>, n: u8, v: u32) -> BResult<SValue> {
    let u = fb.uint_ty(32)?;
    lanes_of(fb, u, &vec![u64::from(v); usize::from(n)])
}

fn splat_f32(fb: &mut FunctionBuilder<'_>, n: u8, v: f32) -> BResult<SValue> {
    let f = fb.f32_ty()?;
    lanes_of(fb, f, &vec![u64::from(v.to_bits()); usize::from(n)])
}

/// `x` (a `u32`) as `n` lanes.
fn spread(fb: &mut FunctionBuilder<'_>, x: SValue, n: u8) -> BResult<SValue> {
    if n == 1 {
        return Ok(x);
    }
    let u = fb.uint_ty(32)?;
    let ty = fb.vec_of(u, n)?;
    fb.composite_construct(ty, &vec![x; usize::from(n)])
}

/// `x` (an `f32`) as `n` lanes.
fn spread_f32(fb: &mut FunctionBuilder<'_>, x: SValue, n: u8) -> BResult<SValue> {
    if n == 1 {
        return Ok(x);
    }
    let f = fb.f32_ty()?;
    let ty = fb.vec_of(f, n)?;
    fb.composite_construct(ty, &vec![x; usize::from(n)])
}

/// The lane count of `x`, an `f32` scalar or vector.
fn width(fb: &mut FunctionBuilder<'_>, x: SValue) -> BResult<u8> {
    let ty = fb.value_ty(x)?;
    Ok(match fb.module().types().get(ty)? {
        SType::Vector { len, .. } => *len,
        _ => 1,
    })
}

/// What a site's test reads of its texture's word: whether it names a format held as UNORM
/// codes, the word bits the decode reads (bits 0-12 of the word), and whether the format is
/// `RGB10A8_2P_XR10`, whose alpha the decode leaves (module docs); and, where the site is lowered
/// for the sRGB formats, whether it is one.
#[derive(Clone, Copy)]
struct Tested {
    named: SValue,
    bits: SValue,
    planes: SValue,
    srgb: Option<SValue>,
}

/// What [`named`] tells of a format code, `bool`s.
struct Named {
    /// It is one held as UNORM codes.
    named: SValue,
    /// It is `RGB10A8_2P_XR10`.
    planes: SValue,
    /// It is `BGR10_XR_sRGB` or `BGRA10_XR_sRGB`, where the site is lowered for them.
    srgb: Option<SValue>,
}

/// Whether the format code `format` (a `u32`) is one held as UNORM codes, one range from
/// [`FIRST`], and whether it is `RGB10A8_2P_XR10`, the range's first: three instructions. Where
/// `srgb`, the range ends at `BGR10_XR_sRGB`, and two more tell whether the format is it or
/// `BGRA10_XR_sRGB`.
fn named(fb: &mut FunctionBuilder<'_>, format: SValue, srgb: bool) -> BResult<Named> {
    let u = fb.uint_ty(32)?;
    let first = fb.scalar_value(u, u64::from(FIRST))?;
    let past = fb.binary(BinOp::ISub, format, first)?;
    let span = fb.scalar_value(u, u64::from(if srgb { SRGB } else { SPAN }))?;
    let named = fb.binary(BinOp::ULessThanEqual, past, span)?;
    let planes = fb.binary(BinOp::IEqual, format, first)?;
    let srgb = match srgb {
        true => Some(srgb_format(fb, format)?),
        false => None,
    };
    Ok(Named {
        named,
        planes,
        srgb,
    })
}

/// Whether the format code `format` (a `u32`) is `BGR10_XR_sRGB` or `BGRA10_XR_sRGB` (a `bool`).
fn srgb_format(fb: &mut FunctionBuilder<'_>, format: SValue) -> BResult<SValue> {
    let u = fb.uint_ty(32)?;
    let bit = fb.scalar_value(u, u64::from(NO_ALPHA))?;
    let twin = fb.binary(BinOp::BitwiseOr, format, bit)?;
    let srgb = fb.scalar_value(u, u64::from(FIRST + SRGB))?;
    fb.binary(BinOp::IEqual, twin, srgb)
}

/// The marks an identity heap handle of a texture whose word's format code is `format` (a `u32`)
/// carries for this module (a `u32` to OR into the handle): [`HANDLE_EXTENDED`] for a format held
/// as UNORM codes, with `planes::HANDLE_PLANES` for `RGB10A8_2P_XR10` (the 550 kind
/// `lower::texture::planes`' readers tell apart), else 0. In a function lowered under
/// `LoweringInputs::xr_srgb_handles` (`srgb`), [`HANDLE_SRGB`] for the sRGB formats, with
/// `memory::handles::HANDLE_ALPHA_ONE` for `BGR10_XR_sRGB`.
pub(crate) fn handle_marks(
    fb: &mut FunctionBuilder<'_>,
    format: SValue,
    srgb: bool,
) -> BResult<SValue> {
    let u = fb.uint_ty(32)?;
    let Named {
        named,
        planes,
        srgb,
    } = named(fb, format, srgb)?;
    let extended = fb.scalar_value(u, u64::from(HANDLE_EXTENDED))?;
    let both = fb.scalar_value(u, u64::from(HANDLE_EXTENDED | super::planes::HANDLE_PLANES))?;
    let none = fb.scalar_value(u, 0)?;
    let marks = fb.select(named, extended, none)?;
    let marks = fb.select(planes, both, marks)?;
    match srgb {
        Some(srgb) => {
            // [`NO_ALPHA`] moved to the handle's flag; the bit below it is a mark's.
            let up = fb.scalar_value(u, u64::from(ALPHA_ONE_SHIFT))?;
            let flag = fb.binary(BinOp::ShiftLeftLogical, format, up)?;
            let all = fb.scalar_value(u, u64::from(HANDLE_SRGB))?;
            let all = fb.binary(BinOp::BitwiseOr, flag, all)?;
            fb.select(srgb, all, marks)
        }
        None => Ok(marks),
    }
}

/// The places [`NO_ALPHA`] lies below `memory::handles::HANDLE_ALPHA_ONE`.
const ALPHA_ONE_SHIFT: u32 =
    crate::memory::handles::HANDLE_ALPHA_ONE.trailing_zeros() - NO_ALPHA.trailing_zeros();

const _: () = assert!(
    PixelFormat::BGR10XRSRGB.as_raw() << ALPHA_ONE_SHIFT | HANDLE_SRGB
        == crate::memory::handles::HANDLE_ALPHA_ONE | HANDLE_SRGB
        && PixelFormat::BGRA10XRSRGB.as_raw() << ALPHA_ONE_SHIFT | HANDLE_SRGB == HANDLE_SRGB
);

/// A slot's word `w`'s test, at a slot `LoweringInputs::xr_srgb_slots` names where `srgb`.
fn slot_test(fb: &mut FunctionBuilder<'_>, w: SValue, srgb: bool) -> BResult<Tested> {
    let u = fb.uint_ty(32)?;
    let shift = fb.scalar_value(u, u64::from(TextureWord::PIXEL_FORMAT_SHIFT))?;
    let format = fb.binary(BinOp::ShiftRightLogical, w, shift)?;
    let Named {
        named,
        planes,
        srgb,
    } = named(fb, format, srgb)?;
    Ok(Tested {
        named,
        bits: w,
        planes,
        srgb,
    })
}

/// A heap handle `h`'s test: whether it carries [`HANDLE_EXTENDED`], the word bits it carries, and
/// whether its marks are `RGB10A8_2P_XR10`'s (`planes::alpha_reader`) and, in a function lowered
/// under `LoweringInputs::xr_srgb_handles` (`srgb`), [`HANDLE_SRGB`] ([`handle_marks`]), whose
/// word bits have `TextureWord::OUT_OF_BOUNDS_ALPHA_ONE` clear for `BGRA10_XR_sRGB`.
fn heap_test(fb: &mut FunctionBuilder<'_>, h: SValue, srgb: bool) -> BResult<Tested> {
    let u = fb.uint_ty(32)?;
    let zero = fb.scalar_value(u, 0)?;
    let bit = fb.scalar_value(u, u64::from(HANDLE_EXTENDED))?;
    let set = fb.binary(BinOp::BitwiseAnd, h, bit)?;
    let named = fb.binary(BinOp::INotEqual, set, zero)?;
    let (mask, both) = super::planes::alpha_reader(srgb);
    let mask = fb.scalar_value(u, u64::from(mask))?;
    let marks = fb.binary(BinOp::BitwiseAnd, h, mask)?;
    let both = fb.scalar_value(u, u64::from(both))?;
    let planes = fb.binary(BinOp::IEqual, marks, both)?;
    let shift = fb.scalar_value(u, u64::from(super::HANDLE_WORD_SHIFT))?;
    let bits = fb.binary(BinOp::ShiftRightLogical, h, shift)?;
    let (srgb, bits) = match srgb {
        true => {
            let all = fb.scalar_value(u, u64::from(HANDLE_SRGB))?;
            let srgb = fb.binary(BinOp::IEqual, marks, all)?;
            let flag = crate::memory::handles::HANDLE_ALPHA_ONE;
            let kind = fb.scalar_value(u, u64::from(HANDLE_SRGB | flag))?;
            let kind = fb.binary(BinOp::BitwiseAnd, h, kind)?;
            let alpha = fb.binary(BinOp::IEqual, kind, all)?;
            let keep = fb.scalar_value(u, u64::from(!TextureWord::OUT_OF_BOUNDS_ALPHA_ONE))?;
            let sixteen = fb.binary(BinOp::BitwiseAnd, bits, keep)?;
            (Some(srgb), fb.select(alpha, sixteen, bits)?)
        }
        false => (None, bits),
    };
    Ok(Tested {
        named,
        bits,
        planes,
        srgb,
    })
}

/// The value of `x`, the device's `f32` value (a scalar or vector) of a `float` sampled image's
/// texel or filter at a site whose texture's word is `word`: Metal's value where the word names
/// a format held as UNORM codes (module docs), else `x`. Where `in_range` is given (a read the
/// device's robustness bounds), each code lane is 0 where it says the read is outside, Metal's
/// out-of-bounds texel.
///
/// Straight-line: the site computes the mapped value of every lane and selects it where the
/// binding's decode maps the lane (`Decode::mapped`), so it adds no block, branch or phi. A
/// slot's decode is made once per binding in the function's first block
/// ([`EmitCx::extended_decode`]); a heap element's at the site, from its handle. Where `half`, the
/// site's result is a `half`, which an sRGB texture's color value is rounded to here
/// ([`steps_as_half`]); the site's own narrowing rounds every other texture's.
/// A slot that is not [`coded`](super::slot::SlotPlan::coded) holds no texture of these formats,
/// and a handle names none in a function whose are not mapped (`AccessPlan::heap_uncoded`): `x`,
/// nothing emitted.
pub(crate) fn decoded(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    word: Word,
    Coded { x, border }: Coded,
    (lanes, source): (Lanes, Source),
    half: bool,
    in_range: Option<InRange<'_>>,
) -> BResult<SValue> {
    let n = width(fb, x)?;
    let k = match word {
        Word::Slot(index) => {
            let slot = cx.plan.families.texture.slots.get(&index);
            if slot.is_some_and(|s| !s.coded) {
                return Ok(x);
            }
            let srgb = slot.is_some_and(|s| s.xr_srgb);
            let count = 4 + u8::from(source == Source::Texel) + 2 * u8::from(srgb);
            let key = (index, lanes.key(source), n, count);
            let parts = cx.extended_decode(fb, key, |cx, fb| {
                let w = super::identity_word(cx, fb, index)?;
                let tested = slot_test(fb, w, srgb)?;
                Ok(decode(fb, tested, (lanes, source), n)?.parts())
            })?;
            match Decode::of(&parts, source, srgb) {
                Some(k) => k,
                None => return Err(cx.fail("an extended-range decode without its parts")),
            }
        }
        Word::Heap(_) if cx.plan.families.access.heap_uncoded => return Ok(x),
        Word::Heap(h) => {
            let tested = heap_test(fb, h, cx.plan.families.access.heap_xr_srgb)?;
            decode(fb, tested, (lanes, source), n)?
        }
    };
    let border = match border {
        Some(b) => Some(border_codes(fb, &k, b, lanes)?),
        None => None,
    };
    let v = mapped(fb, &k, x, border)?;
    let v = match k.srgb {
        Some((srgb, alpha)) => {
            let linear = transfer(cx, fb, (n, half), srgb, v)?;
            fb.select(alpha, v, linear)?
        }
        None => v,
    };
    let v = match in_range {
        Some(f) => {
            let ok = f(fb)?;
            let ok = spread_bool(fb, ok, n)?;
            let zero = splat_f32(fb, n, 0.0)?;
            fb.select(ok, v, zero)?
        }
        None => v,
    };
    fb.select(k.mapped, v, x)
}

/// The whole texels `texels` (each a `vec4` of `f32`), read of one texture whose word is `w`, each as
/// [`decoded`] gives it: the word is tested once, here. `srgb` says that a slot the texture may be
/// of is lowered for the sRGB formats.
pub(crate) fn texels_decoded(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    (w, srgb): (SValue, bool),
    texels: Vec<SValue>,
) -> BResult<Vec<SValue>> {
    let tested = slot_test(fb, w, srgb)?;
    let k = decode(fb, tested, (Lanes::Texel, Source::Texel), 4)?;
    let mut out = Vec::with_capacity(texels.len());
    for x in texels {
        let v = mapped(fb, &k, x, None)?;
        let v = match k.srgb {
            Some((srgb, alpha)) => {
                let linear = transfer(cx, fb, (4, false), srgb, v)?;
                fb.select(alpha, v, linear)?
            }
            None => v,
        };
        out.push(fb.select(k.mapped, v, x)?);
    }
    Ok(out)
}

/// Whether the texture of `word` is of a format held as UNORM codes (a `bool`): a slot's, one test
/// for each binding in the function's first block. None where the function maps none there, as
/// [`decoded`] says.
pub(crate) fn named_at(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    word: Word,
) -> BResult<Option<SValue>> {
    let index = match word {
        Word::Slot(index) => index,
        Word::Heap(_) if cx.plan.families.access.heap_uncoded => return Ok(None),
        Word::Heap(h) => {
            let bit = fb.u32_value(HANDLE_EXTENDED)?;
            let set = fb.binary(BinOp::BitwiseAnd, h, bit)?;
            let zero = fb.u32_value(0)?;
            return Ok(Some(fb.binary(BinOp::INotEqual, set, zero)?));
        }
    };
    let Some(slot) = (cx.plan.families.texture.slots.get(&index)).filter(|s| s.coded) else {
        return Ok(None);
    };
    let srgb = slot.xr_srgb;
    let parts = cx.extended_decode(fb, (index, NAMED, 1, 1), |cx, fb| {
        let w = super::identity_word(cx, fb, index)?;
        Ok(vec![slot_test(fb, w, srgb)?.named])
    })?;
    match parts[..] {
        [named] => Ok(Some(named)),
        _ => Err(cx.fail("a format's test without its value")),
    }
}

/// The codes the device's border holds past Metal's in each lane of a site whose border weighs
/// `b` (module docs, **The border**).
fn border_codes(
    fb: &mut FunctionBuilder<'_>,
    k: &Decode,
    b: SValue,
    lanes: Lanes,
) -> BResult<SValue> {
    let n = width(fb, b)?;
    let zero = splat_f32(fb, n, 0.0)?;
    let b = match lanes {
        Lanes::Gather(_) => b,
        Lanes::Texel => {
            let mut least = fb.composite_extract(b, &[0])?;
            for lane in 1..u32::from(n) {
                let lane = fb.composite_extract(b, &[lane])?;
                least = fb.glsl(GlslOp::FMin, &[least, lane])?;
            }
            let weight = fb.unary(UnOp::FNegate, least)?;
            let weight = spread_f32(fb, weight, n)?;
            // Alpha's lanes are those of its code's bounds.
            let alpha = fb.binary(BinOp::FOrdEqual, k.low, zero)?;
            let same = fb.binary(BinOp::FOrdEqual, b, zero)?;
            let alpha = fb.binary(BinOp::LogicalAnd, alpha, same)?;
            fb.select(alpha, weight, b)?
        }
    };
    let white = fb.binary(BinOp::FOrdGreaterThan, b, zero)?;
    let one = splat_f32(fb, n, 894.0)?;
    let past = fb.binary(BinOp::FSub, k.scale, one)?;
    let black = splat_f32(fb, n, 384.0)?;
    let codes = fb.select(white, past, black)?;
    fb.binary(BinOp::FMul, b, codes)
}

/// The key of [`names_srgb`]'s one part among a binding's decodes, past every [`Lanes::key`].
const NAMES_SRGB: u32 = u32::MAX;

/// Whether the texture at slot `index`, a slot lowered for them, is of `BGR10_XR_sRGB` or
/// `BGRA10_XR_sRGB` (a `bool`): one test for each binding, in the function's first block.
pub(crate) fn names_srgb(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    index: u32,
) -> BResult<SValue> {
    let parts = cx.extended_decode(fb, (index, NAMES_SRGB, 1, 1), |cx, fb| {
        let w = super::identity_word(cx, fb, index)?;
        let u = fb.uint_ty(32)?;
        let shift = fb.scalar_value(u, u64::from(TextureWord::PIXEL_FORMAT_SHIFT))?;
        let format = fb.binary(BinOp::ShiftRightLogical, w, shift)?;
        Ok(vec![srgb_format(fb, format)?])
    })?;
    match parts[..] {
        [srgb] => Ok(srgb),
        _ => Err(cx.fail("a format's test without its value")),
    }
}

/// The key of a slot's base level's size among a binding's decodes
/// (`lower::sampler::xr_srgb::base_size`).
pub(crate) const BASE_SIZE: u32 = NAMES_SRGB - 1;

/// The key of [`named_at`]'s one part among a binding's decodes.
const NAMED: u32 = NAMES_SRGB - 2;

/// Whether a texture of `BGR10_XR_sRGB` or `BGRA10_XR_sRGB` of word `w` holds a 10-bit field's code
/// in each color lane and 1 in alpha, as an unswizzled `BGR10_XR_sRGB` one does.
pub(crate) fn reads_channels(w: u32) -> bool {
    // Three border bits a lane (`flags`): a code's under transparent black and opaque white, and a
    // constant 1's. The format without alpha is the one of 10-bit fields.
    let ten = TextureWord::OUT_OF_BOUNDS_ALPHA_ONE;
    w & (ten | 0b111_101_101_101) == ten | 0b111_100_100_100
}

/// How the texels of a `BGR10_XR_sRGB` or `BGRA10_XR_sRGB` texture decode one at a time
/// ([`srgb_texel`]), made once from its word.
#[derive(Clone, Copy)]
pub(crate) struct SrgbTexels {
    /// The lanes (`bool`s) that hold a channel's code after the swizzle, and those that hold
    /// alpha's.
    mapped: SValue,
    alpha: SValue,
    /// Each lane's code space scale, and its nudge before the floor ([`texel_nudge`]) less 384.
    scale: SValue,
    nudge: SValue,
}

/// The decode of the texels of a texture of word bits `bits`.
pub(crate) fn srgb_texels(fb: &mut FunctionBuilder<'_>, bits: SValue) -> BResult<SrgbTexels> {
    let (mapped, alpha) = flags(fb, bits, Lanes::Texel, 4)?;
    let ten = ten_bits(fb, bits)?;
    let (scale, nudge) = (field_scale(fb, ten, 4)?, field_nudge(fb, ten, 4)?);
    Ok(SrgbTexels {
        mapped,
        alpha,
        scale,
        nudge,
    })
}

/// The value of a texel `x`, the device's normalized fields (a `vec4`): a color channel's code
/// through [`srgb_steps`], alpha's its linear value in `[0, 1]`, and a lane that holds no code as
/// it is.
pub(crate) fn srgb_texel(
    fb: &mut FunctionBuilder<'_>,
    texels: SrgbTexels,
    x: SValue,
    half: bool,
) -> BResult<SValue> {
    let n = centred(fb, x, (texels.scale, texels.nudge))?;
    let v = srgb_steps(fb, n, half)?;
    let zero = splat_f32(fb, 4, 0.0)?;
    let most = splat_f32(fb, 4, 510.0)?;
    let a = fb.glsl(GlslOp::FClamp, &[n.0, zero, most])?;
    let a = quotient(fb, a)?;
    let v = fb.select(texels.alpha, a, v)?;
    fb.select(texels.mapped, v, x)
}

/// The coefficients of [`srgb_near`]'s polynomial in the distance of a code from 384, lowest first.
const NEAR: [u32; 6] = [
    0x38f0_fc09,
    0x359c_7265,
    0x3234_17ad,
    0xadba_826a,
    0x28ee_a381,
    0xa373_307e,
];

/// The coefficients of [`srgb_read`]'s polynomial in the distance of a code from 384, in Metal's
/// `1 / 8192` steps, lowest first.
const READ: [u32; 9] = [
    0x3a65_aa1f + STEPS,
    0x388e_20e5 + STEPS,
    0x35ff_1ae3 + STEPS,
    0x31d1_d6f0 + STEPS,
    0xad35_f9e6 + STEPS,
    0x28a8_39d9 + STEPS,
    0xa3da_2030 + STEPS,
    0x1ea5_f18b + STEPS,
    0x98dc_3df3 + STEPS,
];

/// What a finite `f32`'s bits gain times 8192.
const STEPS: u32 = 13 << 23;

/// The last distance from code 384 on the sRGB transfer's line.
const LINE: f32 = 20.0;

/// The code space scale and the nudge less 384 of `n` lanes of 10-bit fields.
fn tens(fb: &mut FunctionBuilder<'_>, n: u8) -> BResult<(SValue, SValue)> {
    let scale = splat_f32(fb, n, 1023.0)?;
    let nudge = splat_f32(fb, n, texel_nudge(true) - 384.0)?;
    Ok((scale, nudge))
}

/// The code less 384 of each lane of `x`, the device's normalized fields of code space scale
/// `scale` and nudge `nudge` (less 384), and its magnitude.
fn centred(
    fb: &mut FunctionBuilder<'_>,
    x: SValue,
    (scale, nudge): (SValue, SValue),
) -> BResult<(SValue, SValue)> {
    let v = fb.binary(BinOp::FMul, x, scale)?;
    let v = fb.binary(BinOp::FAdd, v, nudge)?;
    let v = fb.glsl(GlslOp::Floor, &[v])?;
    Ok((v, fb.glsl(GlslOp::FAbs, &[v])?))
}

/// The polynomial of coefficients `c` (`f32` bits, lowest first) at each lane of `x`.
fn polynomial(fb: &mut FunctionBuilder<'_>, c: &[u32], x: SValue) -> BResult<SValue> {
    let n = width(fb, x)?;
    let mut y = None;
    for &c in c.iter().rev() {
        let c = splat_f32(fb, n, f32::from_bits(c))?;
        y = Some(match y {
            None => c,
            Some(y) => {
                let y = fb.binary(BinOp::FMul, y, x)?;
                fb.binary(BinOp::FAdd, y, c)?
            }
        });
    }
    match y {
        Some(y) => Ok(y),
        None => splat_f32(fb, n, 0.0),
    }
}

/// The linear value of each lane of `x`, a channel's normalized fields of texels of a
/// `BGR10_XR_sRGB` texture, as a filter weighs it: `d max(1 / (12.92 * 510), p(|d|))` of the code's
/// distance `d` from 384, `p` [`NEAR`]'s polynomial.
pub(crate) fn srgb_near(fb: &mut FunctionBuilder<'_>, x: SValue) -> BResult<SValue> {
    let n = width(fb, x)?;
    let fields = tens(fb, n)?;
    let (d, m) = centred(fb, x, fields)?;
    let p = polynomial(fb, &NEAR, m)?;
    let line = splat_f32(fb, n, 1.0 / 12.92 / 510.0)?;
    let p = fb.glsl(GlslOp::FMax, &[p, line])?;
    // Round the decoded texel before the dot product weighs it. At white (code 894),
    // 510 * p rounds to 1. Folding the weight into that product can put a footprint
    // of white texels one ulp above 1.
    fb.binary_no_contraction(BinOp::FMul, d, p)
}

/// The linear value of each lane of `x`, the normalized fields of a texel of a `BGR10_XR_sRGB`
/// texture, as Metal reads it ([`srgb_steps`]).
pub(crate) fn srgb_read(fb: &mut FunctionBuilder<'_>, x: SValue, half: bool) -> BResult<SValue> {
    let n = width(fb, x)?;
    let fields = tens(fb, n)?;
    let codes = centred(fb, x, fields)?;
    srgb_steps(fb, codes, half)
}

/// The linear value of each lane of the code `d` less 384 of magnitude `m`: the sRGB transfer to
/// the nearest of Metal's `1 / 8192` steps and, where `half`, Metal's `half` of it
/// ([`steps_as_half`]).
fn srgb_steps(
    fb: &mut FunctionBuilder<'_>,
    (d, m): (SValue, SValue),
    half: bool,
) -> BResult<SValue> {
    let n = width(fb, d)?;
    let p = polynomial(fb, &READ, m)?;
    let slope = splat_f32(fb, n, 8192.0 / 12.92 / 510.0)?;
    let line = fb.binary(BinOp::FMul, m, slope)?;
    let last = splat_f32(fb, n, LINE)?;
    let dark = fb.binary(BinOp::FOrdLessThanEqual, m, last)?;
    let v = fb.select(dark, line, p)?;
    let up = splat_f32(fb, n, 0.5)?;
    let v = fb.binary(BinOp::FAdd, v, up)?;
    let v = fb.glsl(GlslOp::Floor, &[v])?;
    let step = splat_f32(fb, n, 1.0 / 8192.0)?;
    let v = fb.binary(BinOp::FMul, v, step)?;
    let zero = splat_f32(fb, n, 0.0)?;
    let below = fb.binary(BinOp::FOrdLessThan, d, zero)?;
    let minus = fb.unary(UnOp::FNegate, v)?;
    let v = fb.select(below, minus, v)?;
    match half {
        true => steps_as_half(fb, v),
        false => Ok(v),
    }
}

/// The linear values of a texel `x` of an sRGB format's `fields` (a `vec4` of the device's
/// normalized fields, in Metal's channel order after the view's components), as Metal's sampler
/// reads it ([`srgb_steps`]), alpha in `[0, 1]`.
pub(crate) fn srgb_value(
    fb: &mut FunctionBuilder<'_>,
    fields: Fields,
    x: SValue,
) -> BResult<SValue> {
    let scale = match fields.ten() {
        true => 1023.0f32,
        false => 65535.0 / 64.0,
    };
    let scale = splat_f32(fb, 4, scale)?;
    let nudge = splat_f32(fb, 4, texel_nudge(fields.ten()) - 384.0)?;
    let codes = centred(fb, x, (scale, nudge))?;
    let rgb = srgb_steps(fb, codes, false)?;
    let zero = splat_f32(fb, 4, 0.0)?;
    let most = splat_f32(fb, 4, 510.0)?;
    let a = fb.glsl(GlslOp::FClamp, &[codes.0, zero, most])?;
    let a = quotient(fb, a)?;
    fb.vector_shuffle(rgb, a, &[0, 1, 2, 7])
}

/// `x` (a `bool`) as `n` lanes.
pub(crate) fn spread_bool(fb: &mut FunctionBuilder<'_>, x: SValue, n: u8) -> BResult<SValue> {
    if n == 1 {
        return Ok(x);
    }
    let b = fb.module().ty(SType::Bool)?;
    let ty = fb.vec_of(b, n)?;
    fb.composite_construct(ty, &vec![x; usize::from(n)])
}

/// The lanes of `n` that hold a channel's code, and those that hold alpha's, by word bits `bits`
/// (module docs), as `bool`s of `n` lanes.
fn flags(
    fb: &mut FunctionBuilder<'_>,
    bits: SValue,
    lanes: Lanes,
    n: u8,
) -> BResult<(SValue, SValue)> {
    let u = fb.uint_ty(32)?;
    // Each lane's three border bits: transparent black, opaque black, opaque white.
    let t = match lanes {
        Lanes::Texel => {
            let shifts: Vec<u64> = (0..u64::from(n)).map(|c| 3 * c).collect();
            let shifts = lanes_of(fb, u, &shifts)?;
            let spread = spread(fb, bits, n)?;
            fb.binary(BinOp::ShiftRightLogical, spread, shifts)?
        }
        Lanes::Gather(c) => {
            let shift = fb.scalar_value(u, u64::from(3 * c))?;
            let t = fb.binary(BinOp::ShiftRightLogical, bits, shift)?;
            spread(fb, t, n)?
        }
    };
    // A channel's code: 0 under transparent black, 1 under opaque white; alpha's also 1 under
    // opaque black.
    let five = splat_u32(fb, n, 0b101)?;
    let four = splat_u32(fb, n, 0b100)?;
    let seven = splat_u32(fb, n, 0b111)?;
    let six = splat_u32(fb, n, 0b110)?;
    let low = fb.binary(BinOp::BitwiseAnd, t, five)?;
    let code = fb.binary(BinOp::IEqual, low, four)?;
    let all = fb.binary(BinOp::BitwiseAnd, t, seven)?;
    let alpha = fb.binary(BinOp::IEqual, all, six)?;
    Ok((code, alpha))
}

/// The bits of a word's lane 3 among its border texels (`TextureWord::BORDER_TEXELS`, three bits a
/// lane, lane `c` at bit `3c`).
const ALPHA_LANE: u32 = 0b111 << 9;

/// Word bits `bits` as the decode reads them where `planes` (a `bool`) holds, the texture
/// `RGB10A8_2P_XR10`: lane 3's border bits cleared, so the decode maps no lane of its alpha, which
/// is its second plane's (`lower::texture::planes` reads it into that lane: such a texture is
/// unswizzled, its alpha lane 3), and [`TextureWord::OUT_OF_BOUNDS_ALPHA_ONE`] set, so its color
/// plane's fields are read as `BGR10_XR`'s 10-bit ones. Elsewhere `bits`. Three instructions on
/// the decode's own scalar; the texture's word is not changed.
fn planes_bits(fb: &mut FunctionBuilder<'_>, planes: SValue, bits: SValue) -> BResult<SValue> {
    let u = fb.uint_ty(32)?;
    let keep = fb.scalar_value(u, u64::from(!ALPHA_LANE))?;
    let cleared = fb.binary(BinOp::BitwiseAnd, bits, keep)?;
    let one = fb.scalar_value(u, u64::from(TextureWord::OUT_OF_BOUNDS_ALPHA_ONE))?;
    let rewritten = fb.binary(BinOp::BitwiseOr, cleared, one)?;
    fb.select(planes, rewritten, bits)
}

/// Whether the format of word bits `bits`, one held as UNORM codes, has 10-bit fields, as those
/// without alpha have (a `bool`).
fn ten_bits(fb: &mut FunctionBuilder<'_>, bits: SValue) -> BResult<SValue> {
    let u = fb.uint_ty(32)?;
    let zero = fb.scalar_value(u, 0)?;
    let alpha_one = fb.scalar_value(u, u64::from(TextureWord::OUT_OF_BOUNDS_ALPHA_ONE))?;
    let alpha_one = fb.binary(BinOp::BitwiseAnd, bits, alpha_one)?;
    fb.binary(BinOp::INotEqual, alpha_one, zero)
}

/// The code space scale of `n` lanes of 10-bit fields where `ten` (a `bool`), else of 16-bit ones.
fn field_scale(fb: &mut FunctionBuilder<'_>, ten: SValue, n: u8) -> BResult<SValue> {
    let f = fb.f32_ty()?;
    let m10 = fb.scalar_value(f, u64::from(1023.0f32.to_bits()))?;
    let m16 = fb.scalar_value(f, u64::from((65535.0f32 / 64.0).to_bits()))?;
    let m = fb.select(ten, m10, m16)?;
    spread_f32(fb, m, n)
}

/// The nudge ([`texel_nudge`]) less 384 of `n` lanes of 10-bit fields where `ten` (a `bool`), else
/// of 16-bit ones.
fn field_nudge(fb: &mut FunctionBuilder<'_>, ten: SValue, n: u8) -> BResult<SValue> {
    let f = fb.f32_ty()?;
    let half = fb.scalar_value(f, u64::from((texel_nudge(true) - 384.0).to_bits()))?;
    let past = fb.scalar_value(f, u64::from((texel_nudge(false) - 384.0).to_bits()))?;
    let nudge = fb.select(ten, half, past)?;
    spread_f32(fb, nudge, n)
}

/// The decode of `n` lanes of kind `lanes` from `source` for a word that names a format of this
/// module where `tested`'s test holds, of its word bits (bits 0-12 of the word valid): the lanes
/// it maps, and each lane's code space scale, bounds and, for a texel, nudge (module docs). Word
/// bits 0 where the test fails map no lane; `RGB10A8_2P_XR10`'s alpha lanes are not mapped.
fn decode(
    fb: &mut FunctionBuilder<'_>,
    tested: Tested,
    (lanes, source): (Lanes, Source),
    n: u8,
) -> BResult<Decode> {
    let u = fb.uint_ty(32)?;
    let zero = fb.scalar_value(u, 0)?;
    let bits = fb.select(tested.named, tested.bits, zero)?;
    let bits = planes_bits(fb, tested.planes, bits)?;
    // The field's maximum over the code's step, and a texel's nudge: 10-bit fields for the
    // `BGR10_XR` formats, which have no alpha, and `RGB10A8_2P_XR10`'s color plane.
    let ten = ten_bits(fb, bits)?;
    let scale = field_scale(fb, ten, n)?;
    let nudge = match source {
        Source::Filtered => None,
        Source::Texel => Some(field_nudge(fb, ten, n)?),
    };
    let (mapped, alpha) = flags(fb, bits, lanes, n)?;
    // Alpha's `n` clamped to `[0, 510]`, its code to `[384, 894]`; another lane's to
    // `[-OPEN, OPEN]`, past every value of the code space, so its clamp leaves it as it is.
    let lo = splat_f32(fb, n, 0.0)?;
    let hi = splat_f32(fb, n, 510.0)?;
    let below = splat_f32(fb, n, -OPEN)?;
    let above = splat_f32(fb, n, OPEN)?;
    let low = fb.select(alpha, lo, below)?;
    let high = fb.select(alpha, hi, above)?;
    Ok(Decode {
        mapped,
        scale,
        low,
        high,
        nudge,
        srgb: tested.srgb.map(|srgb| (srgb, alpha)),
    })
}

/// The mapped value of each lane of `x` under decode `k` (module docs): `n = w - 384` of the code
/// space `w` (a texel's code taken whole, its floor past the nudge less 384), clamped by the
/// lane's bounds, then the value `n · kh + n · kl`. A filter's difference and the sum are
/// decorated `NoContraction`, so no device fuses the code space's product into the difference, or
/// a product into the sum, or factors `n` out of it. The clamp of `n` is the clamp of the code:
/// `w - 384` is exact for `w` in `[384, 894]`, and rounds to below 0 and above 510 outside.
fn mapped(
    fb: &mut FunctionBuilder<'_>,
    k: &Decode,
    x: SValue,
    border: Option<SValue>,
) -> BResult<SValue> {
    let n = width(fb, x)?;
    let w = fb.binary(BinOp::FMul, x, k.scale)?;
    // Decorated as the difference below is: `w` is rounded first.
    let w = match border {
        Some(codes) => fb.binary_no_contraction(BinOp::FSub, w, codes)?,
        None => w,
    };
    let d = match k.nudge {
        None => {
            // Decorated `NoContraction`: its operand is the product `w`, which a device would
            // otherwise fuse into it, `fma(u, m, -384)`, rounding `n` once from the exact product
            // where Metal's code space rounds `w` first (a nearest sample's `w` is the code, the
            // fused `n` a fraction off it).
            let centre = splat_f32(fb, n, 384.0)?;
            fb.binary_no_contraction(BinOp::FSub, w, centre)?
        }
        Some(nudge) => {
            // The nearest code of a 10-bit field; a 16-bit field's top 10 bits; less 384. Not
            // decorated: fused with the product `w` or not, the sum's floor is the code less 384
            // (`a_fused_texel_sum_floors_to_the_code`).
            let w = fb.binary(BinOp::FAdd, w, nudge)?;
            fb.glsl(GlslOp::Floor, &[w])?
        }
    };
    let d = fb.glsl(GlslOp::FClamp, &[d, k.low, k.high])?;
    quotient(fb, d)
}

/// `d / 510` of each lane of `d` (module docs, **The value**).
fn quotient(fb: &mut FunctionBuilder<'_>, d: SValue) -> BResult<SValue> {
    let n = width(fb, d)?;
    let kh = splat_f32(fb, n, f32::from_bits(KH))?;
    let kl = splat_f32(fb, n, f32::from_bits(KL))?;
    let high = fb.binary(BinOp::FMul, d, kh)?;
    let low = fb.binary(BinOp::FMul, d, kl)?;
    fb.binary_no_contraction(BinOp::FAdd, high, low)
}

/// `value` (`lanes` lanes of [`mapped`]'s) through the signed sRGB transfer where `srgb` (a `bool`)
/// holds, to the nearest of Metal's `1 / 8192` steps and, where the site's result is `half`, to
/// Metal's `half` of it ([`steps_as_half`]), else as it is: one routine for each lane count, which
/// every site of the function calls, so the division and `Pow` run only for a texture of an sRGB
/// format.
fn transfer(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    (lanes, half): (u8, bool),
    srgb: SValue,
    value: SValue,
) -> BResult<SValue> {
    let routine = match cx.xr_transfers.get(&lanes) {
        Some(&id) => id,
        None => {
            let ty = fb.value_ty(value)?;
            let b = fb.module().ty(SType::Bool)?;
            let mut f = fb.module().kept_routine(ty)?;
            let enabled = f.param(b)?;
            let v = f.param(ty)?;
            let half = f.param(b)?;
            let decode: ArmFn<'_, ()> = Box::new(move |fb, _| {
                let form = Form {
                    held: Held::Float(FloatFmt::F32),
                    lanes,
                };
                let linear = signed_srgb_decode(fb, form, v)?;
                let scale = splat_f32(fb, lanes, 8192.0)?;
                let steps = fb.binary(BinOp::FMul, linear, scale)?;
                let steps = fb.glsl(GlslOp::RoundEven, &[steps])?;
                let step = splat_f32(fb, lanes, 1.0 / 8192.0)?;
                let linear = fb.binary(BinOp::FMul, steps, step)?;
                let half = spread_bool(fb, half, lanes)?;
                let rounded = steps_as_half(fb, linear)?;
                let linear = fb.select(half, rounded, linear)?;
                Ok(ArmEnd::FallThrough(vec![linear]))
            });
            let keep: ArmFn<'_, ()> = Box::new(move |_, _| Ok(ArmEnd::FallThrough(vec![v])));
            let [result] = f.if_(&mut (), enabled, decode, Some(keep))?.0[..] else {
                return Err(cx.fail("an sRGB transfer without a result"));
            };
            f.ret(Some(result))?;
            let id = f.finish()?;
            cx.xr_transfers.insert(lanes, id);
            id
        }
    };
    let b = fb.module().ty(SType::Bool)?;
    let half = fb.scalar_value(b, u64::from(half))?;
    fb.call(routine, &[srgb, value, half])?
        .ok_or_else(|| cx.fail("a void sRGB transfer"))
}

/// `x` (`f32` lanes), whole steps of `1 / 8192` below 2 in magnitude, to the nearest `half`, a tie
/// away from zero, as Metal's read, sample and gather of a `BGR10_XR_sRGB` texture give a `half`
/// (measured on an Apple M3 Max over every code and 18 million filtered lanes, the conformance probe
/// `bgr10_xr_srgb_linear_filter.m`). Any but 0 is at least `2^-13`, a normal `half`, so its 13 low
/// bits go, half of their place added first: a carry goes into the exponent for either sign, and 0
/// stays 0. A later narrowing keeps the value.
pub(crate) fn steps_as_half(fb: &mut FunctionBuilder<'_>, x: SValue) -> BResult<SValue> {
    let n = width(fb, x)?;
    let f = fb.value_ty(x)?;
    let u = fb.uint_ty(32)?;
    let words = fb.vec_of(u, n)?;
    let bits = fb.convert(ConvOp::Bitcast, x, words)?;
    let place = splat_u32(fb, n, 1 << 12)?;
    let keep = splat_u32(fb, n, !((1 << 13) - 1))?;
    let up = fb.binary(BinOp::IAdd, bits, place)?;
    let kept = fb.binary(BinOp::BitwiseAnd, up, keep)?;
    fb.convert(ConvOp::Bitcast, kept, f)
}

/// The `f32` nearest `1 / 510`, whose product with a code less 384 a color attachment's read
/// rounds to `half` ([`fetched`]).
const FETCH_STEP: f32 = 1.0 / 510.0;

/// The bounds on `n = c - 384` of a color attachment's read ([`fetched`]): a color lane's codes 0
/// and 1022, where Metal's tile clamps its colors (code 1023 reads code 1022's `half`).
const FETCH_COLOR: (f32, f32) = (-384.0, 638.0);

/// The fields of a color attachment held as the UNORM codes of its bits, which a `[[color(n)]]`
/// read decodes ([`fetched`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Fields {
    /// `BGR10_XR`'s, and `RGB10A8_2P_XR10`'s color plane's, 10-bit fields, whose alpha the image's
    /// view reads as 1.
    Ten,
    /// `BGR10_XR_sRGB`'s 10-bit fields with an sRGB color transfer.
    TenSrgb,
    /// `BGRA10_XR`'s 16-bit fields, each code in its top 10 bits.
    Sixteen,
    /// `BGRA10_XR_sRGB`'s 16-bit fields with an sRGB color transfer.
    SixteenSrgb,
}

impl Fields {
    /// The fields of an attachment of `pf`, if it is held as the UNORM codes of its bits
    /// (`metal::format::extended_unorm`).
    pub(crate) fn of(pf: PixelFormat) -> Option<Fields> {
        if !crate::metal::format::extended_unorm(pf) {
            return None;
        }
        Some(match pf {
            PixelFormat::BGRA10XR => Fields::Sixteen,
            PixelFormat::BGRA10XRSRGB => Fields::SixteenSrgb,
            PixelFormat::BGR10XRSRGB => Fields::TenSrgb,
            _ => Fields::Ten,
        })
    }

    /// Whether the fields are 10 bits wide.
    fn ten(self) -> bool {
        matches!(self, Fields::Ten | Fields::TenSrgb)
    }

    /// Whether the color codes are sRGB-encoded.
    fn srgb(self) -> bool {
        matches!(self, Fields::TenSrgb | Fields::SixteenSrgb)
    }

    /// The bounds on alpha's `n`: the codes of `[0, 1]`, or, for a 10-bit field whose view reads
    /// alpha as 1, the code of 1 alone, which keeps it.
    fn alpha(self) -> (f32, f32) {
        match self {
            Fields::Ten | Fields::TenSrgb => (510.0, 510.0),
            Fields::Sixteen | Fields::SixteenSrgb => (0.0, 510.0),
        }
    }
}

/// What Metal's `[[color(n)]]` read answers of `x`, the texel a fetch of a color attachment held
/// as the UNORM codes of its bits reads (a `vec4` of the device's normalized fields, in Metal's
/// channel order after the view's components), its fields `fields` (module docs, **A color
/// attachment's read**): each lane's code taken whole, less 384 (`n`), clamped to the codes 0 and
/// 1022 (alpha to `[0, 510]`, and kept at 1 where the view reads it so), times [`FETCH_STEP`],
/// decoded through the signed sRGB transfer for an sRGB format's RGB lanes, `BGR10_XR_sRGB`'s
/// clamped to the linear-light values of codes 0 and 1022, then rounded to
/// `half` by the device's narrowing (`narrow::round`).
pub(crate) fn fetched(fb: &mut FunctionBuilder<'_>, fields: Fields, x: SValue) -> BResult<SValue> {
    let f = fb.f32_ty()?;
    let scale = match fields.ten() {
        true => 1023.0f32,
        false => 65535.0 / 64.0,
    };
    let scale = splat_f32(fb, 4, scale)?;
    let w = fb.binary(BinOp::FMul, x, scale)?;
    // A texel's code whole, less 384: fused with the product or not, the floor is the code less
    // 384 (`a_fused_texel_sum_floors_to_the_code`).
    let nudge = splat_f32(fb, 4, texel_nudge(fields.ten()) - 384.0)?;
    let w = fb.binary(BinOp::FAdd, w, nudge)?;
    let n = fb.glsl(GlslOp::Floor, &[w])?;
    let (lo, hi) = FETCH_COLOR;
    let (alpha_lo, alpha_hi) = fields.alpha();
    let bits = |v: [f32; 4]| v.map(|v| u64::from(v.to_bits()));
    let low = lanes_of(fb, f, &bits([lo, lo, lo, alpha_lo]))?;
    let high = lanes_of(fb, f, &bits([hi, hi, hi, alpha_hi]))?;
    let n = fb.glsl(GlslOp::FClamp, &[n, low, high])?;
    let step = splat_f32(fb, 4, FETCH_STEP)?;
    let v = fb.binary(BinOp::FMul, n, step)?;
    let v = if fields.srgb() {
        let form = Form {
            held: Held::Float(FloatFmt::F32),
            lanes: 4,
        };
        let rgb = signed_srgb_decode(fb, form, v)?;
        // Metal's tile holds `BGR10_XR_sRGB`'s decoded colour clamped to the linear-light values
        // of codes 0 and 1022, a linear attachment's bounds: code 1022 decodes to 1.6689, which
        // the tile holds as 1.2510 (the Apple M3 Max's `xr-blend-bgr10xr-srgb-add` and `-premul`,
        // whose destination term is the tile's value). `BGRA10_XR_sRGB`'s it holds as decoded
        // (`xr-blend-bgra10xr-srgb-add` and `-premul`).
        let rgb = match fields.ten() {
            true => {
                let low = splat_f32(fb, 4, lo * FETCH_STEP)?;
                let high = splat_f32(fb, 4, hi * FETCH_STEP)?;
                fb.glsl(GlslOp::FClamp, &[rgb, low, high])?
            }
            false => rgb,
        };
        fb.vector_shuffle(rgb, v, &[0, 1, 2, 7])?
    } else {
        v
    };
    let half = Form {
        held: Held::Float(FloatFmt::Half),
        lanes: 4,
    };
    narrow::round(fb, half, v)
}

#[cfg(test)]
mod tests {
    use super::{texel_nudge, Fields, FETCH_COLOR, FETCH_STEP, KH, KL};

    /// `x` rounded to `half` to nearest, ties to even, as an `f32`.
    fn half(x: f32) -> f32 {
        crate::float16::f16_bits_to_f32(crate::float16::f32_to_f16_bits(x))
    }

    /// For every code of both field widths, a color attachment's read of the device's normalized
    /// value (a 16-bit field's low 6 bits zero and all ones, as a blend leaves them) is Metal's:
    /// the code's value rounded to `half`, a color code 1023 at code 1022's (measured), an alpha
    /// code at the codes of `[0, 1]`, with the product rounded before the narrowing or fused into
    /// it.
    #[test]
    fn a_fetch_rounds_to_metals_half() {
        for c in 0u32..1024 {
            let metal = |alpha: bool| {
                let code = match alpha {
                    true => c.clamp(384, 894),
                    false => c.min(1022),
                };
                half(((f64::from(code) - 384.0) / 510.0) as f32)
            };
            let fields = [
                (Fields::Ten, vec![(f64::from(c) / 1023.0) as f32]),
                (
                    Fields::Sixteen,
                    [0u32, 63]
                        .iter()
                        .map(|low| (f64::from(c << 6 | low) / 65535.0) as f32)
                        .collect(),
                ),
            ];
            for (fields, values) in fields {
                let scale = match fields {
                    Fields::Ten | Fields::TenSrgb => 1023.0f32,
                    Fields::Sixteen | Fields::SixteenSrgb => 65535.0 / 64.0,
                };
                for u in values {
                    let n = (u * scale + (texel_nudge(fields.ten()) - 384.0)).floor();
                    for (alpha, (lo, hi)) in [(false, FETCH_COLOR), (true, (0.0, 510.0))] {
                        let n = n.clamp(lo, hi);
                        let want = metal(alpha);
                        assert_eq!(half(n * FETCH_STEP).to_bits(), want.to_bits(), "{c}");
                        // The exact product rounded to `half` once, a narrowing fused into it: it
                        // lies nearer `want` than either `half` beside it.
                        let exact = f64::from(n) * f64::from(FETCH_STEP);
                        if exact != 0.0 {
                            let bits = crate::float16::f32_to_f16_bits(want);
                            for side in [bits - 1, bits + 1] {
                                let side = f64::from(crate::float16::f16_bits_to_f32(side));
                                let near = (exact - f64::from(want)).abs() < (exact - side).abs();
                                assert!(near, "{fields:?} {c}");
                            }
                        }
                    }
                }
            }
        }
        // A 10-bit field's alpha, which the view reads as 1, is kept at 1.
        let n = (1023.0f32 + (texel_nudge(true) - 384.0)).floor();
        let (lo, hi) = Fields::Ten.alpha();
        assert_eq!(half(n.clamp(lo, hi) * FETCH_STEP), 1.0);
    }

    /// `f32` rounding of an `f64` (round to nearest even, as the cast does).
    fn f32_of(x: f64) -> f32 {
        x as f32
    }

    /// `v / 2^46` rounded once to the nearest `f32`, ties to even: an exact sum's rounding, as a
    /// fused multiply-add's.
    fn f32_of_scaled(v: i128) -> f32 {
        let a = v.unsigned_abs();
        let shift = (128 - a.leading_zeros()).saturating_sub(24);
        let (q, rem, half) = (a >> shift, a & ((1 << shift) - 1), (1u128 << shift) >> 1);
        let q = q + u128::from(rem > half || (shift > 0 && rem == half && q & 1 == 1));
        let magnitude = q as f64 * 2f64.powi(shift as i32 - 46);
        (if v < 0 { -magnitude } else { magnitude }) as f32
    }

    /// Metal's value of code `c`: `(c - 384) / 510` correctly rounded to `f32`. The quotient of two
    /// small integers is never a tie at `f32`'s precision, and its `f64` is within half an `f64`
    /// step of it, far below half an `f32` step, so the `f64`'s rounding is the quotient's.
    fn metal(c: u32) -> f32 {
        f32_of((f64::from(c) - 384.0) / 510.0)
    }

    /// `KH` is `1 / 510` cut to its top 12 significant bits, `KL` the rest's nearest `f32`.
    #[test]
    fn the_constants_split_the_reciprocal() {
        let k = 1.0f32 / 510.0;
        assert_eq!(KH, k.to_bits() & !0xfff);
        let rest = 1.0f64 / 510.0 - f64::from(f32::from_bits(KH));
        assert_eq!(KL, f32_of(rest).to_bits());
    }

    /// For every code of both formats, the decode's code space from the device's normalized value is
    /// the code (a filter's value and a texel's whole code alike: a 10-bit field's nearest, a
    /// 16-bit field's floor past `1/128`), and its value is Metal's quotient, with the second
    /// product rounded before the sum or fused into it.
    #[test]
    fn decode_is_metals_quotient() {
        let (kh, kl) = (f32::from_bits(KH), f32::from_bits(KL));
        for c in 0u32..1024 {
            for (m, u, nudge) in [
                (1023.0f32, f32_of(f64::from(c) / 1023.0), texel_nudge(true)),
                (
                    65535.0 / 64.0,
                    f32_of(f64::from(c << 6) / 65535.0),
                    texel_nudge(false),
                ),
            ] {
                let w = u * m;
                assert_eq!(w, c as f32, "code {c}, scale {m}");
                assert_eq!((w + nudge).floor(), c as f32, "code {c}, scale {m}");
                assert_eq!((w + (nudge - 384.0)).floor(), c as f32 - 384.0, "code {c}");
                let n = w - 384.0;
                let unfused = n * kh + n * kl;
                // `kh + kl` spans 40 bits and `n` 10, so the `f64` product is the exact sum of
                // the two exact products, rounded once to `f32` as a fused multiply-add does.
                let fused = f32_of(f64::from(n) * (f64::from(kh) + f64::from(kl)));
                assert_eq!(unfused, metal(c), "code {c}");
                assert_eq!(fused, metal(c), "code {c}");
            }
        }
    }

    /// Alpha's bounds on `n = w - 384`, `[0, 510]`, are its code's, `[384, 894]`, for every `f32`
    /// `w` of the code space: a code's, a filter's between two codes, and one past either end.
    #[test]
    fn clamping_the_difference_clamps_the_code() {
        let mut w = 0.0f32;
        while w < 1024.0 {
            let code = w.clamp(384.0, 894.0) - 384.0;
            let difference = (w - 384.0).clamp(0.0, 510.0);
            assert_eq!(code.to_bits(), difference.to_bits(), "w {w}");
            // Every 64th `f32` above 1, and every one near the bounds.
            let step = if (380.0..390.0).contains(&w) || (890.0..900.0).contains(&w) {
                1
            } else {
                64
            };
            w = if w < 1.0 {
                w + 1.0 / 1024.0
            } else {
                f32::from_bits(w.to_bits() + step)
            };
        }
    }

    /// The product a device would take were it free to factor the sum (`n · (kh + kl)`, the `f32`
    /// sum rounded first) misrounds 572 of the 1024 codes, so the decode's arithmetic is
    /// `NoContraction`.
    #[test]
    fn the_rounded_reciprocal_misrounds_codes() {
        let k = f32::from_bits(KH) + f32::from_bits(KL);
        assert_eq!(k, 1.0f32 / 510.0);
        let misrounded = (0u32..1024)
            .filter(|&c| (c as f32 - 384.0) * k != metal(c))
            .count();
        assert_eq!(misrounded, 572);
    }

    /// A `BGR10_XR` code a device widens by replicating its bits to 16 before converting,
    /// `(c << 6 | c >> 4) / 65535` (NVIDIA's gather), is up to 0.015 of a code from `c`, and the
    /// nearest code is `c` for every code.
    #[test]
    fn a_replicated_ten_bit_code_is_its_nearest() {
        let mut worst = 0.0f32;
        for c in 0u32..1024 {
            let u = f32_of(f64::from(c << 6 | c >> 4) / 65535.0);
            let w = u * 1023.0;
            worst = worst.max((w - c as f32).abs());
            assert_eq!((w + texel_nudge(true)).floor(), c as f32, "code {c}");
            let n = (w + (texel_nudge(true) - 384.0)).floor();
            assert_eq!(n, c as f32 - 384.0, "code {c}");
        }
        assert!(worst > 1.0 / 128.0 && worst < 0.016, "{worst}");
    }

    /// A `BGRA10_XR` field's low 6 bits, which Metal does not read, leave a texel's code as it is.
    #[test]
    fn a_fields_low_bits_leave_its_code() {
        for c in 0u32..1024 {
            for low in [1u32, 31, 63] {
                let u = f32_of(f64::from(c << 6 | low) / 65535.0);
                let w = u * (65535.0 / 64.0);
                assert_eq!(
                    (w + texel_nudge(false)).floor(),
                    c as f32,
                    "code {c}, low {low}"
                );
                assert_eq!(
                    (w + (texel_nudge(false) - 384.0)).floor(),
                    c as f32 - 384.0,
                    "code {c}, low {low}"
                );
            }
        }
    }

    /// A texel's sum `w + (nudge - 384)` is not decorated, so a device may fuse the code space's
    /// product into it, `fma(u, m, nudge - 384)`, rounding once from the exact product. For every
    /// code of both formats, with each of a `BGRA10_XR` field's 64 low-bit patterns and a
    /// `BGR10_XR` code widened by replicating its bits, the floor of that sum, and of the unfused
    /// one, is the code less 384: the exact sum's fraction stays near `1/128` to `0.992` for a
    /// 16-bit field and `0.5 ± 0.016` for a 10-bit one, far past one rounding's error, below
    /// `2^-14`.
    #[test]
    fn a_fused_texel_sum_floors_to_the_code() {
        // In steps of `2^-46`: `u` is a multiple of `2^-40` (each nonzero `u` here is above
        // `2^-17`), `m` of `2^-6` and the nudge less 384 of `2^-7`, so the sum is exact.
        let scaled = |x: f32, bits: i32| {
            let s = f64::from(x) * 2f64.powi(bits);
            assert_eq!(s.fract(), 0.0, "{x}");
            s as i128
        };
        for c in 0u32..1024 {
            let mut fields = vec![
                (true, f32_of(f64::from(c) / 1023.0)),
                (true, f32_of(f64::from(c << 6 | c >> 4) / 65535.0)),
            ];
            fields.extend((0u32..64).map(|low| (false, f32_of(f64::from(c << 6 | low) / 65535.0))));
            for (ten, u) in fields {
                let m = if ten { 1023.0f32 } else { 65535.0 / 64.0 };
                let nudge = texel_nudge(ten) - 384.0;
                let fused = scaled(u, 40) * scaled(m, 6) + (scaled(nudge, 7) << 39);
                let n = c as f32 - 384.0;
                assert_eq!(
                    f32_of_scaled(fused).floor(),
                    n,
                    "code {c}, u {u}, scale {m}"
                );
                assert_eq!((u * m + nudge).floor(), n, "code {c}, u {u}, scale {m}");
            }
        }
    }

    /// The polynomial of coefficients `c` (`f32` bits, lowest first) at `x`, its step from
    /// coefficient `i` one rounding where bit `i` of `fused` is set, else a product's and a sum's.
    fn polynomial(c: &[u32], x: f32, fused: u32) -> f32 {
        let mut c = c.iter().copied().map(f32::from_bits).enumerate().rev();
        let last = c.next().expect("a coefficient").1;
        c.fold(last, |y, (i, c)| match fused >> i & 1 {
            1 => y.mul_add(x, c),
            _ => y * x + c,
        })
    }

    /// The sRGB transfer of the code `n` past 384, in `f64`.
    fn transfer(n: u32) -> f64 {
        let x = f64::from(n) / 510.0;
        match x <= 0.04045 {
            true => x / 12.92,
            false => ((x + 0.055) / 1.055).powf(2.4),
        }
    }

    /// The value a filter weighs a code by ([`super::srgb_near`]), however a device fuses its
    /// polynomial's steps: 0 at code 384 and 1 at code 894, exactly; each code's above the last's;
    /// and within 4.3 of Metal's `1 / 8192` steps and 0.43 of the distance to the next code's from
    /// the transfer. The codes below 384 are the ones above, signed.
    #[test]
    fn a_filters_decode_keeps_each_code_apart() {
        let line = 1.0f32 / 12.92 / 510.0;
        for fused in 0..1 << (super::NEAR.len() - 1) {
            let near = |n: u32| {
                let n = n as f32;
                n * polynomial(&super::NEAR, n, fused).max(line)
            };
            assert_eq!((near(0), near(510)), (0.0, 1.0), "{fused:b}");
            for n in 0..640 {
                let off = (f64::from(near(n)) - transfer(n)).abs();
                assert!(off <= 4.3 / 8192.0, "{fused:b}: {n}: {off}");
                let gap = match n {
                    639 => transfer(639) - transfer(638),
                    n => transfer(n + 1) - transfer(n),
                };
                assert!(off < 0.43 * gap, "{fused:b}: {n}: {off} of {gap}");
                assert!(n == 639 || near(n) < near(n + 1), "{fused:b}: {n}");
            }
        }
    }

    /// The value a sample at a texel's centre takes ([`super::srgb_read`]) is Metal's at every code,
    /// however a device fuses its polynomial's steps.
    #[test]
    fn a_centres_decode_is_metals_at_every_code() {
        use crate::metal::format::extended_srgb::SRGB_DECODE_STEPS;
        for fused in 0..1 << (super::READ.len() - 1) {
            for (n, &steps) in SRGB_DECODE_STEPS.iter().enumerate() {
                let m = n as f32;
                let v = match m <= super::LINE {
                    true => m * (8192.0 / 12.92 / 510.0),
                    false => polynomial(&super::READ, m, fused),
                };
                assert_eq!((v + 0.5).floor(), f32::from(steps), "{fused:b}: {n}");
            }
        }
    }

    /// The instructions a binding's decode of a texel's four lanes emits, in order, from a word
    /// `test` reads: the `Load` of the word left out.
    fn emitted(
        test: impl FnOnce(
            &mut crate::spirv::builder::FunctionBuilder<'_>,
            crate::spirv::ids::Value,
        ) -> crate::spirv::error::BResult<super::Tested>,
    ) -> Vec<String> {
        use crate::spirv::builder::ModuleBuilder;
        use crate::spirv::ir::{ExecMode, ExecModel, Inst, MemAccess, Type};
        let mut b = ModuleBuilder::new();
        let void = b.ty(Type::Void).expect("void");
        let u = (b.uint_ty(32)).expect("u32");
        let mut f = b.function(void).expect("function");
        let zero = f.u32_const(0).expect("zero");
        let var = f.local_var(u, Some(zero)).expect("the word's variable");
        let at = f.var_ptr(var).expect("its pointer");
        let word = f.load(at, MemAccess::default()).expect("the word");
        let tested = test(&mut f, word).expect("the test");
        let lanes = (super::Lanes::Texel, super::Source::Texel);
        super::decode(&mut f, tested, lanes, 4).expect("the decode");
        f.ret(None).expect("return");
        let main = f.finish().expect("finish");
        let size = vec![ExecMode::LocalSize { x: 1, y: 1, z: 1 }];
        b.entry(ExecModel::GLCompute, main, size).expect("entry");
        let m = b.finalize().expect("finalize");
        (m.blocks().iter().flat_map(|block| block.insts.iter()))
            .filter_map(|node| match &node.inst {
                Inst::Load { .. } => None,
                Inst::Binary { op, .. } => Some(format!("{op:?}")),
                Inst::Unary { op, .. } => Some(format!("{op:?}")),
                Inst::Select { .. } => Some("Select".to_owned()),
                Inst::CompositeConstruct { .. } => Some("CompositeConstruct".to_owned()),
                other => Some(format!("{other:?}")),
            })
            .collect()
    }

    /// A binding's decode, its word's test included, adds four instructions for
    /// `RGB10A8_2P_XR10` at a slot and five at a heap element: the range test's `IEqual` or the
    /// handle's mark test (`BitwiseAnd`, `IEqual`), and `planes_bits`' three. The rest is the
    /// one-image formats' decode: a test of three instructions and a decode of fifteen.
    #[test]
    fn a_decode_adds_four_instructions_at_a_slot_and_five_at_a_heap_element_for_its_planes() {
        let decode = [
            "Select",
            // `planes_bits`.
            "BitwiseAnd",
            "BitwiseOr",
            "Select",
            // The 10-bit test, the scale and the nudge.
            "BitwiseAnd",
            "INotEqual",
            "Select",
            "CompositeConstruct",
            "Select",
            "CompositeConstruct",
            // `flags`.
            "CompositeConstruct",
            "ShiftRightLogical",
            "BitwiseAnd",
            "IEqual",
            "BitwiseAnd",
            "IEqual",
            // The bounds.
            "Select",
            "Select",
        ];
        let with = |test: &[&str]| -> Vec<String> {
            (test.iter().chain(&decode))
                .map(|s| (*s).to_owned())
                .collect()
        };
        // The format's shift, the range test, and `RGB10A8_2P_XR10`'s `IEqual`.
        let slot = with(&["ShiftRightLogical", "ISub", "ULessThanEqual", "IEqual"]);
        assert_eq!(
            emitted(|fb, w| super::slot_test(fb, w, false)),
            slot,
            "a slot's decode"
        );
        // The extended mark's test, `RGB10A8_2P_XR10`'s marks' test, and the word's bits.
        let heap = with(&[
            "BitwiseAnd",
            "INotEqual",
            "BitwiseAnd",
            "IEqual",
            "ShiftRightLogical",
        ]);
        assert_eq!(
            emitted(|fb, h| super::heap_test(fb, h, false)),
            heap,
            "a heap element's decode"
        );
        // Lowered for the `_sRGB` formats, a slot's test adds the one of either, and a handle's
        // that of its marks and the field width they name; the decode adds nothing.
        let added = |mut ops: Vec<String>, at: usize, test: &[&str]| {
            ops.splice(at..at, test.iter().map(|s| (*s).to_owned()));
            ops
        };
        let srgb = added(slot, 4, &["BitwiseOr", "IEqual"]);
        assert_eq!(
            emitted(|fb, w| super::slot_test(fb, w, true)),
            srgb,
            "a slot's decode with the sRGB format"
        );
        let marks = ["IEqual", "BitwiseAnd", "IEqual", "BitwiseAnd", "Select"];
        let srgb = added(heap, 5, &marks);
        assert_eq!(
            emitted(|fb, h| super::heap_test(fb, h, true)),
            srgb,
            "a heap element's decode with the sRGB format"
        );
    }
}
