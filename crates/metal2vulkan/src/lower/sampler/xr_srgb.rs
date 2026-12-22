//! Filtered samples of a `BGR10_XR_sRGB` texture, whose image holds `BGR10_XR`'s codes
//! (`lower::texture::extended_unorm`), from its decoded texels.
//!
//! The device's filter of the image sums codes, which the sRGB transfer does not keep: Metal
//! decodes each texel and filters the linear values. So a sample of a texture slot lowered for the
//! format (`LoweringInputs::xr_srgb_slots`) takes its value from a routine that reads the
//! footprint's texels, decodes each as a read does and filters them, in a branch taken only where
//! the texture's word names the format and the sampler's word filters ([`site`]). Everywhere else
//! the site takes the device's sample, in the branch's other arm.
//!
//! - **Which sites.** A `float` or `half` sample without a comparison of a 2D or 2D array colour
//!   texture slot ([`reaches`]). A 1D, 3D or cube texture's sample keeps the device's filter of the
//!   codes, as one through an anisotropic sampler does (`PrecisionNote::SrgbTexelDecode`): their
//!   footprints are not built here. So does a sample through
//!   an argument buffer's sampler, whose word no draw holds to one value, and one through a handle:
//!   a function that may reach the format so is lowered for every texture its handles
//!   reach, and a driver compiles the routine again at each call. A site whose constexpr sampler
//!   filters nothing is the device's sample alone.
//! - **The sampler** is read as its word (`metal::sampler::SamplerWord`), a constexpr sampler's
//!   the word of its state: its filters, border and the levels its clamp leaves a nearest mip
//!   filter. Its device sampler addresses a gather's texels, the word's modes a fetch's.
//! - **The footprint** is Metal's: its first texel and its fraction in 1/256 of a texel, of the
//!   coordinate's product with the level's size as the device rounds it, a texel offset placed by
//!   Metal's rule (`bicubic::word_placed_offset`). Its texels are a gather a channel at the corner
//!   the four share ([`common`]) or a fetch each ([`general`]), so no rounding of the device's own
//!   footprint moves or mixes them.
//! - **The arithmetic** is the device's: each texel decoded by a polynomial, then the weighted sum
//!   in `f32`. Metal takes whole steps of 1/8192, each tap's product with its weight down to 1/512
//!   of a step, and rounds the sum (the conformance probe `bgr10_xr_srgb_linear_filter.m`); that
//!   rounding is not reproduced (`PrecisionNote::SrgbTexelDecode`). A texture of one code filters
//!   to that code's one value.
//! - **The decode** of a footprint of four texels is `extended_unorm::srgb_near`, within 4.3 of
//!   Metal's steps and 0.43 of the distance to the next code. One texel's, of a sample at its
//!   centre inside the level, is Metal's value of its code (`extended_unorm::srgb_read`), as is
//!   each texel's in [`general`].
//! - **A tap** outside a border axis is the border texel's, a linear 0 or 1.
//! - **The level** is the operand's, or in a fragment function Vulkan's level of detail from the
//!   derivatives or the gradients (`PrecisionNote::DeviceSampleLevel`). It picks the minification
//!   or the magnification filter (`extended::word_filter`), and the word's mip filter the levels,
//!   by Metal's rule (`level`), in a routine of its own ([`levels`]): under one filter for both and
//!   no mip filter no level is taken, and nothing is asked of it. The word holds no fraction of a
//!   level clamp and no level bias of the sampler, so neither is applied.
//!
//! **The routines.** What a driver compiles into a draw's shader costs the draw registers, and on
//! ANV its compile width, even where the draw does not run it. So a function holds what the state
//! its textures and samplers are bound with needs, which the consumer states
//! (`LoweringInputs::xr_srgb_state`): no filter where no bound sampler filters; [`common`] for the
//! common state, one level of a texture that reads its channels (`extended_unorm::reads_channels`)
//! under a linear filter without a border ([`common_word`]); and for any other [`general`], which
//! reads a texel at a time in a loop the driver is asked not to unroll. Each is one for each image
//! shape and form of a site's operands, called by every site (`ModuleBuilder::kept_routine`).
//!
//! **The cap.** A driver compiles the routine again at each call, so a function of more than
//! [`MOST_SITES`] such samples, the same on every device, keeps the device's filter of the codes at
//! every one: no two samples of one texture in it differ in filter. Sixteen add 22 ms to the first
//! draw of a pipeline of nothing else on RADV (Mesa 26.3.2, a Radeon 780M) and 25 ms on NVIDIA's
//! driver (an RTX 5080) through [`common`], 43 and 63 ms through [`general`]; 32 add 115 ms through
//! [`general`] on the RTX 5080. A function whose module passes the stage bound
//! (`pipeline::COMPILED_STAGE_WEIGHT`) with them keeps the device's filter too ([`without`]), so
//! none is refused for this one.

use crate::lower::emit::EmitCx;
use crate::lower::select::Plan;
use crate::lower::texture::extended_unorm as xr;
use crate::lower::texture::TexelClass;
use crate::metal::bicubic::BicubicTexels;
use crate::metal::sampler::{SamplerUse, SamplerWord};
use crate::metal::SamplerMipFilter;
use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::sym::{ImageHandleClass, SamplerRef};
use crate::pipeline::{XrSrgbSamplers, XrSrgbState};
use crate::spirv::builder::constructs::{ArmEnd, ArmFn, LoopFn, LoopSpec, Merged};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ids::{FuncId, TypeId, Value as SValue};
use crate::spirv::ir::{
    BinOp, ConvOp, DerivOp, GlslOp, ImageOperands, ImageQuery, MemAccess, Type as SType, UnOp,
    Unrolling,
};

use super::bicubic::{
    missing_routine, scalar, value, word_border_texel, word_field, word_tap, Bits, Tys,
};
use super::chroma::Word;
use super::{BindingKey, CombinedImage, Offset, SampleOp, Sampling, Source};
use std::collections::BTreeSet;

/// A function's samples that filter decoded texels, and what they record.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DecodedFilter {
    /// Their number.
    pub(super) sites: u32,
    /// Whether one of them takes its level from derivatives or gradients.
    pub(super) derived: bool,
    /// The state they sample under (`LoweringInputs::xr_srgb_state`).
    pub(super) state: XrSrgbState,
    /// The notes the function records for these samples alone.
    own: Vec<PrecisionNote>,
}

/// The most samples of a function that filter decoded texels: past it each of them keeps the
/// device's filter of the codes (module docs, **The cap**).
pub(crate) const MOST_SITES: u32 = 16;

/// Drops `filter` where it holds more samples than [`MOST_SITES`], else adds to `notes` what its
/// samples record, once the function's other samples have recorded theirs.
pub(super) fn note(notes: &mut BTreeSet<PrecisionNote>, filter: &mut Option<DecodedFilter>) {
    if filter.as_ref().is_some_and(|f| f.sites > MOST_SITES) {
        *filter = None;
    }
    let Some(filter) = filter else {
        return;
    };
    let level = (filter.derived).then_some(PrecisionNote::DeviceSampleLevel);
    filter.own.extend(level.filter(|&n| notes.insert(n)));
}

/// `plan` with every sample of the function the device's filter of the codes, whose note
/// (`PrecisionNote::SrgbTexelDecode`) it holds already: the plan of a function whose module passes
/// the stage bound with the filter of decoded texels.
pub(crate) fn without(plan: &mut Plan) {
    if let Some(filter) = &plan.families.sampler.decoded_filter {
        plan.precision.retain(|n| !filter.own.contains(n));
    }
    plan.families.sampler.decoded_filter = None;
}

/// The word bits of a sampler that may filter: a linear filter within a level or between two.
const FILTERS: u32 = SamplerWord::LINEAR | MIP_LINEAR;

/// The mip filter's bit that `SamplerMipFilter::Linear` alone sets.
const MIP_LINEAR: u32 = SamplerMipFilter::Linear.as_raw() << SamplerWord::MIP_FILTER_SHIFT;

const _: () = assert!(
    SamplerMipFilter::Linear.as_raw() == 2
        && SamplerMipFilter::Nearest.as_raw() == 1
        && SamplerMipFilter::NotMipmapped.as_raw() == 0
        && FILTERS < SamplerWord::ANISOTROPIC
);

/// Whether a sampler of word `w` filters and is isotropic: a site through any other keeps the
/// device's sample.
pub(crate) fn decodes(w: u32) -> bool {
    w & FILTERS != 0 && w & SamplerWord::ANISOTROPIC == 0
}

/// Whether a sample through a sampler slot may filter decoded texels under `state`.
pub(super) fn slots_filter(state: XrSrgbState) -> bool {
    state.samplers != XrSrgbSamplers::Unfiltered
}

/// Whether sampling `s` of image `image` is one whose filtered value this module takes from the
/// decoded texels (module docs).
pub(super) fn reaches(s: &Sampling, image: CombinedImage) -> bool {
    matches!(s.op, SampleOp::Sample { dref: None, .. })
        && image.texel == TexelClass::Float
        && image.plane == 2
        && !s.cube
        && !s.depth
}

/// A routine's shape: the image it reads, and which operands its call passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Shape {
    class: ImageHandleClass,
    image: CombinedImage,
    form: Form,
}

/// What a routine answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Form {
    /// A site's value from its decoded texels under the common state ([`common`]), gathered
    /// through a sampler of the array of `use_`.
    Common { use_: SamplerUse, of: Of },
    /// Its value under any state ([`general`]).
    General(Of),
    /// The filter and the levels a site reads ([`levels`]) at a level of detail its call passes (an
    /// `f32`).
    At,
    /// Those at the level of its coordinate's gradients: its call passes the two, and the level's
    /// `bias` and least level (`f32`s) where the site has them.
    Gradients { bias: bool, floor: bool },
}

/// What a site's value depends on beside its operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Of {
    /// The site has a texel offset.
    offset: bool,
    /// The site's result is a `half`.
    half: bool,
}

/// The routines defined so far, by shape and by the types of their call's arguments.
pub(crate) type Filters = std::collections::HashMap<(Shape, Vec<TypeId>), FuncId>;

/// Where a site's level comes from: its operand, its gradients and least level, or its plane
/// coordinate's derivatives, a bias and a least level.
#[derive(Clone, Copy)]
enum Level {
    At(SValue),
    Gradients((SValue, SValue), Option<SValue>),
    Plane(SValue, Option<SValue>, Option<SValue>),
}

/// A site that may take its value from the decoded texels.
#[derive(Clone, Copy)]
pub(super) struct Site {
    /// Whether it does (a `bool`).
    filters: SValue,
    /// Whether it samples under the common state ([`common`]).
    common: bool,
    level: Level,
    /// The plane coordinate the device samples at (a `vec2`, normalized).
    plane: SValue,
    image: CombinedImage,
}

/// The word bits a sampler of the common state is told by, its mip filter aside: its filters within
/// a level, whether it is anisotropic, and each plane axis's address mode's bit that a border mode
/// alone sets.
const COMMON: u32 =
    SamplerWord::LINEAR_FILTER & !SamplerWord::MIP_FILTER | BORDER_AXIS[0] | BORDER_AXIS[1];

/// Whether a sampler of word `w` is of the common state over textures of one level (`one_level`) or
/// of any number: it filters the base level linearly whatever the level of detail, and addresses no
/// axis by a border.
pub(crate) fn common_word(w: u32, one_level: bool) -> bool {
    w & COMMON == SamplerWord::LINEAR && (one_level || w & SamplerWord::MIP_FILTER == 0)
}

/// The bit of each plane axis's address mode that a border mode alone sets.
const BORDER_AXIS: [u32; 2] = [
    0b100 << SamplerWord::ADDRESS_SHIFT[0],
    0b100 << SamplerWord::ADDRESS_SHIFT[1],
];

const _: () = {
    use crate::metal::SamplerAddressMode as Mode;
    assert!(
        Mode::ClampToZero.as_raw() == 4
            && Mode::ClampToBorderColor.as_raw() == 5
            && Mode::MirrorRepeat.as_raw() == 3
    );
};

/// The slot pair sampling `s` reads, where its texture's slot is lowered for `BGR10_XR_sRGB`.
fn lowered(cx: &EmitCx<'_>, s: &Sampling) -> Option<BindingKey> {
    let Source::Combined(key) = s.source else {
        return None;
    };
    let t = cx.plan.families.texture.slots.get(&key.texture)?;
    t.xr_srgb.then_some(key)
}

/// The value part of [`EmitCx::pixel_pair`] that holds a slot pair's [`Site::filters`].
const PAIR_DECODES: u8 = u8::MAX;

/// The site of sampling `s` of image `image`, whose plane coordinate the device reads as `plane`
/// and whose operands are `ops`, if it may take its value from the decoded texels.
pub(super) fn site(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
    image: CombinedImage,
    (plane, ops): (SValue, &ImageOperands),
) -> BResult<Option<Site>> {
    let filter = cx.plan.families.sampler.decoded_filter.as_ref();
    let Some(state) = filter.map(|f| f.state).filter(|_| reaches(s, image)) else {
        return Ok(None);
    };
    let Some(key) = lowered(cx, s) else {
        return Ok(None);
    };
    let (filters, common) = match key.sampler {
        SamplerRef::Slot(_) if !slots_filter(state) => return Ok(None),
        // The slots' words, whose test every site of the pair shares.
        SamplerRef::Slot(n) => {
            let filters = cx.pixel_pair(fb, (key.texture, n, 0, PAIR_DECODES), |cx, fb| {
                let srgb = xr::names_srgb(cx, fb, key.texture)?;
                match super::chroma::sampler_word(cx, fb, s)? {
                    Word::Read(word) => decoding(fb, srgb, word),
                    Word::Known(_) => Err(cx.fail("a sampler slot of a known word")),
                }
            })?;
            (filters, state.samplers == XrSrgbSamplers::Common)
        }
        SamplerRef::Constexpr(_) => match super::chroma::sampler_word(cx, fb, s)? {
            Word::Known(w) if !decodes(w) => return Ok(None),
            Word::Known(w) => (
                xr::names_srgb(cx, fb, key.texture)?,
                common_word(w, state.one_level),
            ),
            Word::Read(_) => return Err(cx.fail("a constexpr sampler of an unknown word")),
        },
    };
    let common = common && state.channels;
    let level = match (ops.lod, ops.grad) {
        (Some(level), _) => Level::At(level),
        (None, Some(grad)) => Level::Gradients(grad, ops.min_lod),
        (None, None) => Level::Plane(plane, ops.bias, ops.min_lod),
    };
    Ok(Some(Site {
        filters,
        common,
        level,
        plane,
        image,
    }))
}

/// `srgb` (a `bool`) and [`decodes`] of `word`, which the function reads, by one range test: of the
/// bits both tests read, `ANISOTROPIC` is the highest.
fn decoding(fb: &mut FunctionBuilder<'_>, srgb: SValue, word: SValue) -> BResult<SValue> {
    let t = Tys::new(fb)?;
    let mask = u32s(fb, &t, FILTERS | SamplerWord::ANISOTROPIC)?;
    let one = u32s(fb, &t, 1)?;
    let last = u32s(fb, &t, SamplerWord::ANISOTROPIC - 1)?;
    let bits = fb.binary(BinOp::BitwiseAnd, word, mask)?;
    let past = fb.binary(BinOp::ISub, bits, one)?;
    let filters = fb.binary(BinOp::ULessThan, past, last)?;
    fb.binary(BinOp::LogicalAnd, srgb, filters)
}

/// The value (a `vec4` of `f32`) of sampling `s` at `site`, whose coordinate the device reads as
/// `coord`: the filter of the decoded texels where the site takes it, else `device`'s, the device's
/// sample, decoded as a function lowered for the format decodes one. The branch is taken on the
/// slots' words, one value for every invocation of a draw, so the device's implicit level, and the
/// derivatives the filter's level comes from, are as defined in it as before it.
pub(super) fn chosen<'c: 'd, 'd>(
    cx: &mut EmitCx<'c>,
    fb: &mut FunctionBuilder<'_>,
    s: &'d Sampling,
    (site, coord): (Site, SValue),
    device: ArmFn<'d, EmitCx<'c>>,
) -> BResult<SValue> {
    let filtered: ArmFn<'d, EmitCx<'c>> = Box::new(move |fb, cx| {
        Ok(ArmEnd::FallThrough(vec![filtered(
            cx,
            fb,
            s,
            (site, coord),
        )?]))
    });
    let raw: ArmFn<'d, EmitCx<'c>> = Box::new(move |fb, cx| match device(fb, cx)? {
        ArmEnd::FallThrough(v) => match v[..] {
            [x] => {
                let x = super::emit::extended_value(cx, fb, s, site.image, x)?;
                Ok(ArmEnd::FallThrough(vec![x]))
            }
            _ => Err(cx.fail("a sample without its texel")),
        },
        ArmEnd::Exits => Err(cx.fail("a device sample that ends its block")),
    });
    let Merged(m) = fb.if_(cx, site.filters, filtered, Some(raw))?;
    match m[..] {
        [v] => Ok(v),
        _ => Err(cx.fail("a decoded filter without its merged texel")),
    }
}

/// The base level of texture slot `key.texture`, made once in the function's first block: its plane
/// size and that size's inverse (`vec2`s).
fn base_size(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    key: BindingKey,
) -> BResult<(SValue, SValue)> {
    let parts = cx.extended_decode(fb, (key.texture, xr::BASE_SIZE, 2, 2), |cx, fb| {
        let t = Tys::new(fb)?;
        let (img, i) = super::emit::identity_image(cx, fb, key)?;
        let none = u32s(fb, &t, 0)?;
        let size = level_size(fb, &t, (img, i.combined()), none)?.0;
        Ok(vec![size, inverse(fb, &t, size)?])
    })?;
    match parts[..] {
        [size, inverse] => Ok((size, inverse)),
        _ => Err(cx.fail("a slot's size without its inverse")),
    }
}

/// The plane size of level `level` (a `u32`) of `img` (image facts `image`), a `vec2` of `f32`, and
/// the query's lanes.
fn level_size(
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    (img, image): (SValue, CombinedImage),
    level: SValue,
) -> BResult<(SValue, SValue)> {
    let raw = fb.query(ImageQuery::SizeLod(level), img)?;
    let uvec2 = fb.module().ty(SType::Vector {
        elem: t.u32_,
        len: 2,
    })?;
    let plane = match image.arrayed {
        true => {
            let w = fb.composite_extract(raw, &[0])?;
            let h = fb.composite_extract(raw, &[1])?;
            fb.composite_construct(uvec2, &[w, h])?
        }
        false => raw,
    };
    let vec2 = vec2_ty(fb, t)?;
    Ok((fb.convert(ConvOp::ConvertUToF, plane, vec2)?, raw))
}

/// One over `size` (a `vec2`).
fn inverse(fb: &mut FunctionBuilder<'_>, t: &Tys, size: SValue) -> BResult<SValue> {
    let one = two(fb, t, 1.0)?;
    fb.binary(BinOp::FDiv, one, size)
}

/// The value of `site`'s sampling `s` from its decoded texels: the call of the common state's
/// routine where it samples under that, else of any state's, at the levels a third reads.
fn filtered(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
    (site, coord): (Site, SValue),
) -> BResult<SValue> {
    let t = Tys::new(fb)?;
    let Some(key) = lowered(cx, s) else {
        return Err(cx.fail("a decoded filter of no slot"));
    };
    let Some(identity) = cx.plan.families.sampler.identity.get(&key).copied() else {
        return Err(cx.fail(format!("combined binding {key:?} has no identity sampling")));
    };
    let (element, bits) = crate::lower::texture::identity_id(cx, fb, key.texture)?;
    let word = match super::chroma::sampler_word(cx, fb, s)? {
        Word::Known(w) => u32s(fb, &t, w)?,
        Word::Read(w) => w,
    };
    let shape = |form| Shape {
        class: identity.class,
        image: site.image,
        form,
    };
    let mut args = vec![element, site.plane, word];
    match site.common {
        true => {
            let use_ = identity.use_;
            args.push(super::emit::identity_sampler_element(
                cx,
                fb,
                key.sampler,
                use_,
            )?);
            let (size, inverse) = base_size(cx, fb, key)?;
            args.extend([size, inverse]);
        }
        false => {
            let mut of = vec![element, word];
            let form = match site.level {
                Level::At(level) => {
                    of.push(level);
                    Form::At
                }
                Level::Gradients(grad, floor) => {
                    of.extend([grad.0, grad.1]);
                    of.extend(floor);
                    Form::Gradients {
                        bias: false,
                        floor: floor.is_some(),
                    }
                }
                Level::Plane(plane, bias, floor) => {
                    of.push(fb.derivative(DerivOp::DPdx, plane)?);
                    of.push(fb.derivative(DerivOp::DPdy, plane)?);
                    of.extend(bias);
                    of.extend(floor);
                    Form::Gradients {
                        bias: bias.is_some(),
                        floor: floor.is_some(),
                    }
                }
            };
            let levels = call(cx, fb, shape(form), &of)?;
            args.extend([bits, levels]);
        }
    }
    if site.image.arrayed {
        args.push(fb.composite_extract(coord, &[2])?);
    }
    let offset = match &s.op {
        SampleOp::Sample { offset, .. } => offset.as_ref(),
        _ => None,
    };
    let offset = match offset {
        Some(Offset::Const(k)) if k.iter().all(|&k| k == 0) => None,
        Some(Offset::Const(k)) => Some(super::emit::const_offset(fb, k)?),
        o => super::chroma::offsets(cx, fb, o, s.lanes)?
            .1
            .map(|(v, _)| v),
    };
    args.extend(offset);
    let of = Of {
        offset: offset.is_some(),
        half: s.half(),
    };
    let form = match site.common {
        true => Form::Common {
            use_: identity.use_,
            of,
        },
        false => Form::General(of),
    };
    call(cx, fb, shape(form), &args)
}

/// The value of `shape`'s routine at `args`, defined at its first call.
fn call(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    shape: Shape,
    args: &[SValue],
) -> BResult<SValue> {
    let mut tys = Vec::with_capacity(args.len());
    for &v in args {
        tys.push(fb.value_ty(v)?);
    }
    let key = (shape, tys);
    let f = match cx.xr_filters.get(&key) {
        Some(&f) => f,
        None => {
            let mut rcx = cx.for_new_function();
            let made = define(&mut rcx, fb.module(), &key);
            cx.adopt(rcx);
            let f = made?;
            cx.xr_filters.insert(key, f);
            f
        }
    };
    fb.call(f, args)?.ok_or_else(missing_routine)
}

/// Define the routine of `shape`, its parameters of `tys` in [`filtered`]'s order.
fn define(
    cx: &mut EmitCx<'_>,
    mb: &mut ModuleBuilder,
    (shape, tys): &(Shape, Vec<TypeId>),
) -> BResult<FuncId> {
    let f32_ = mb.ty(SType::Float { width: 32 })?;
    let len = match shape.form {
        Form::Common { .. } | Form::General(_) => 4,
        Form::At | Form::Gradients { .. } => 3,
    };
    let ret = mb.ty(SType::Vector { elem: f32_, len })?;
    let mut fb = mb.kept_routine(ret)?;
    let mut params = Vec::with_capacity(tys.len());
    for &ty in tys {
        params.push(fb.param(ty)?);
    }
    let mut params = params.into_iter();
    let mut next = |cx: &mut EmitCx<'_>| {
        (params.next()).ok_or_else(|| cx.fail("a decoded filter's routine without its parameters"))
    };
    let fb_ = &mut fb;
    let t = Tys::new(fb_)?;
    let element = next(cx)?;
    let Some(images) = cx.decl.families.texture.heap.get(&shape.class).copied() else {
        return Err(cx.fail(format!("heap class {:?} is not declared", shape.class)));
    };
    let base = fb_.module().global_value(images)?;
    let at = fb_.access_chain(base, &[element])?;
    let img = fb_.load(at, MemAccess::default())?;
    let x = match shape.form {
        Form::Common { of, .. } | Form::General(of) => {
            let (plane, word) = (next(cx)?, next(cx)?);
            let sampler = match shape.form {
                Form::Common { use_, .. } => {
                    let sampler = next(cx)?;
                    let samplers = cx.decl.families.sampler.identity.get(&use_).copied();
                    let Some(samplers) = samplers else {
                        return Err(
                            cx.fail(format!("the sampler array of {use_:?} is not declared"))
                        );
                    };
                    let base = fb_.module().global_value(samplers)?;
                    let at = fb_.access_chain(base, &[sampler])?;
                    Some(fb_.load(at, MemAccess::default())?)
                }
                _ => None,
            };
            let state = (next(cx)?, next(cx)?);
            let site = Filtered {
                img,
                image: shape.image,
                plane,
                word,
                layer: (shape.image.arrayed).then(|| next(cx)).transpose()?,
                offset: (of.offset).then(|| next(cx)).transpose()?,
                half: of.half,
            };
            match sampler {
                Some(sampler) => common(cx, fb_, &t, (site, sampler), state)?,
                None => general(cx, fb_, &t, site, state)?,
            }
        }
        Form::At => {
            let word = next(cx)?;
            let level = next(cx)?;
            levels(cx, fb_, &t, (img, word), level)?
        }
        Form::Gradients { bias, floor } => {
            let word = next(cx)?;
            let grad = (next(cx)?, next(cx)?);
            let bias = bias.then(|| next(cx)).transpose()?;
            let axes = shape.image.plane;
            let mut level = super::extended::derived_level(fb_, &t, (axes, img), grad, bias)?;
            if floor {
                level = fb_.glsl(GlslOp::NMax, &[level, next(cx)?])?;
            }
            levels(cx, fb_, &t, (img, word), level)?
        }
    };
    fb.ret(Some(x))?;
    fb.finish()
}

/// The filter and the levels a sample of image `img` at level of detail `level` reads through the
/// sampler of word `word`, a `vec3` of `f32`: 1 where the filter is nearest, else 0, the first
/// level, and the share of the next. The level is clamped into the whole levels the word's clamp
/// leaves, and the mip filter reads the levels by Metal's rule
/// (`level`).
fn levels(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    (img, word): (SValue, SValue),
    level: SValue,
) -> BResult<SValue> {
    let zero = f32s(fb, t, 0.0)?;
    let one = f32s(fb, t, 1.0)?;
    let f32_ = t.f32_;
    let none = u32s(fb, t, 0)?;
    let mip = word_field(fb, t, word, SamplerWord::MIP_FILTER_SHIFT, 0b11)?;
    let mipped = fb.binary(BinOp::INotEqual, mip, none)?;
    let low = word_field(fb, t, word, SamplerWord::LEVEL_MIN_SHIFT, 0xf)?;
    let below = word_field(fb, t, word, SamplerWord::LEVEL_MAX_SHIFT, 0xf)?;
    let last = u32s(fb, t, crate::metal::sampler::LAST_WORD_LEVEL)?;
    let high = fb.binary(BinOp::ISub, last, below)?;
    let low = fb.convert(ConvOp::ConvertUToF, low, f32_)?;
    let high = fb.convert(ConvOp::ConvertUToF, high, f32_)?;
    let level = fb.glsl(GlslOp::NClamp, &[level, low, high])?;
    let linear = super::extended::word_filter(fb, t, word, Some(level))?;
    let nearest = fb.select(linear, zero, one)?;
    let read: ArmFn<'_, EmitCx<'_>> = Box::new(move |fb, _| {
        let count = fb.query(ImageQuery::Levels, img)?;
        let one = u32s(fb, t, 1)?;
        let last = fb.binary(BinOp::ISub, count, one)?;
        let last = fb.convert(ConvOp::ConvertUToF, last, f32_)?;
        let grid = super::level::clamped_on_grid(fb, level, (zero, None), last)?;
        let near = super::level::nearest_on_grid(fb, grid)?;
        let linear = u32s(fb, t, SamplerMipFilter::Linear.as_raw())?;
        let blends = fb.binary(BinOp::IEqual, mip, linear)?;
        Ok(ArmEnd::FallThrough(vec![
            fb.select(blends, grid.0, near)?,
            fb.select(blends, grid.1, zero)?,
        ]))
    });
    let base: ArmFn<'_, EmitCx<'_>> =
        Box::new(move |_, _| Ok(ArmEnd::FallThrough(vec![zero, zero])));
    let Merged(m) = fb.if_(cx, mipped, read, Some(base))?;
    let [first, share] = m[..] else {
        return Err(cx.fail("a decoded filter without its levels"));
    };
    let vec3 = fb.module().ty(SType::Vector {
        elem: t.f32_,
        len: 3,
    })?;
    fb.composite_construct(vec3, &[nearest, first, share])
}

/// What a filter's routine reads.
#[derive(Clone, Copy)]
struct Filtered {
    img: SValue,
    image: CombinedImage,
    /// The plane coordinate (a `vec2`, normalized).
    plane: SValue,
    /// The sampler's word.
    word: SValue,
    /// The array layer, as the device samples it (an `f32`).
    layer: Option<SValue>,
    /// The texel offset (two `int`s).
    offset: Option<SValue>,
    half: bool,
}

/// The value (a `vec4` of `f32`) of a sample at `site` under the common state: the linear filter of
/// the decoded texels of the base level, of plane size `size` and its inverse `inverse` (`vec2`s),
/// gathered through `sampler`, at a texel's centre inside the level that texel's value.
fn common(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    (site, sampler): (Filtered, SValue),
    (size, inverse): (SValue, SValue),
) -> BResult<SValue> {
    let steps = two(fb, t, 256.0)?;
    let scale = fb.binary(BinOp::FMul, size, steps)?;
    let (middle, down) = (two(fb, t, 127.5)?, two(fb, t, 1.0 / 256.0)?);
    let (first, k) = footprint(fb, site, (scale, middle, down))?;
    let first = match site.offset {
        Some(offset) => {
            let none = u32s(fb, t, 0)?;
            let by = placed(fb, t, site, (offset, none))?;
            fb.binary(BinOp::FAdd, first, by)?
        }
        None => first,
    };
    // The common state's texture reads 1 in alpha.
    let one = f32s(fb, t, 1.0)?;
    let none = two(fb, t, 0.0)?;
    // A whole footprint inside the level is its first texel, which no addressing moves.
    let whole = fb.binary(BinOp::FOrdEqual, k, none)?;
    let low = fb.binary(BinOp::FOrdGreaterThanEqual, first, none)?;
    let high = fb.binary(BinOp::FOrdLessThan, first, size)?;
    let whole = fb.binary(BinOp::LogicalAnd, whole, low)?;
    let whole = fb.binary(BinOp::LogicalAnd, whole, high)?;
    let whole = fb.unary(UnOp::All, whole)?;
    let single: ArmFn<'_, EmitCx<'_>> = Box::new(move |fb, cx| {
        let mut at = Vec::with_capacity(3);
        for axis in 0..2 {
            let i = fb.composite_extract(first, &[axis])?;
            at.push(fb.convert(ConvOp::ConvertFToU, i, t.u32_)?);
        }
        let none = u32s(fb, t, 0)?;
        if let Some(layer) = site.layer {
            let (_, raw) = level_size(fb, t, (site.img, site.image), none)?;
            at.push(layer_index(fb, t, layer, raw)?);
        }
        let x = fetched(cx, fb, t, site.img, (&at, none))?;
        let x = fb.vector_shuffle(x, x, &[0, 1, 2])?;
        let x = xr::srgb_read(fb, x, site.half)?;
        let x = fb.composite_construct(t.vec4, &[x, one])?;
        Ok(ArmEnd::FallThrough(vec![x]))
    });
    let four: ArmFn<'_, EmitCx<'_>> = Box::new(move |fb, _| {
        let (kx, ky) = (
            fb.composite_extract(k, &[0])?,
            fb.composite_extract(k, &[1])?,
        );
        let rx = fb.binary(BinOp::FSub, one, kx)?;
        let ry = fb.binary(BinOp::FSub, one, ky)?;
        // The weights of a gather's texels: (0, 1), (1, 1), (1, 0), (0, 0).
        let mut w = Vec::with_capacity(4);
        for (x, y) in [(rx, ky), (kx, ky), (kx, ry), (rx, ry)] {
            w.push(fb.binary(BinOp::FMul, x, y)?);
        }
        let w = fb.composite_construct(t.vec4, &w)?;
        let ones = two(fb, t, 1.0)?;
        let at = fb.binary(BinOp::FAdd, first, ones)?;
        let at = coordinate(fb, t, site, (at, inverse))?;
        let sampled = fb.sampled_image(site.img, sampler)?;
        let mut v = Vec::with_capacity(4);
        for lane in 0..3 {
            let x = fb.gather(sampled, at, lane, &ImageOperands::default())?;
            let x = xr::srgb_near(fb, x)?;
            v.push(fb.binary(BinOp::Dot, x, w)?);
        }
        v.push(one);
        Ok(ArmEnd::FallThrough(vec![
            fb.composite_construct(t.vec4, &v)?
        ]))
    });
    match fb.if_(cx, whole, single, Some(four))?.0[..] {
        [v] => Ok(v),
        _ => Err(cx.fail("a footprint's filter without its value")),
    }
}

/// The layer of a texture whose size query answers `raw` that the array layer `layer` (an `f32`, as
/// the device samples it) names, as the device takes one: the nearest, within the texture's (a
/// `u32`).
fn layer_index(
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    layer: SValue,
    raw: SValue,
) -> BResult<SValue> {
    let (none, one) = (f32s(fb, t, 0.0)?, f32s(fb, t, 1.0)?);
    let count = fb.composite_extract(raw, &[2])?;
    let count = fb.convert(ConvOp::ConvertUToF, count, t.f32_)?;
    let last = fb.binary(BinOp::FSub, count, one)?;
    let layer = fb.glsl(GlslOp::RoundEven, &[layer])?;
    let layer = fb.glsl(GlslOp::NClamp, &[layer, none, last])?;
    fb.convert(ConvOp::ConvertFToU, layer, t.u32_)
}

/// The texel (a `vec4` of its normalized fields) of `img` at `at` (`u32`s: each plane axis's index,
/// then the layer of an array) of level `level` (a `u32`).
fn fetched(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    img: SValue,
    (at, level): (&[SValue], SValue),
) -> BResult<SValue> {
    let len = u8::try_from(at.len()).map_err(|_| cx.fail("a texel of too many axes"))?;
    let coord = fb.module().ty(SType::Vector { elem: t.u32_, len })?;
    let at = fb.composite_construct(coord, at)?;
    let level = ImageOperands {
        lod: Some(level),
        ..ImageOperands::default()
    };
    fb.fetch(img, at, &level)
}

/// The first texel of the footprint of `site`'s coordinate and the fraction of the next, whole
/// 1/256ths (`vec2`s): the coordinate times `scale`, less `middle`, taken down to a whole number of
/// steps, each `down` of a texel.
fn footprint(
    fb: &mut FunctionBuilder<'_>,
    site: Filtered,
    (scale, middle, down): (SValue, SValue, SValue),
) -> BResult<(SValue, SValue)> {
    let y = fb.binary(BinOp::FMul, site.plane, scale)?;
    let q = fb.binary(BinOp::FSub, y, middle)?;
    let q = fb.glsl(GlslOp::Floor, &[q])?;
    let q = fb.binary(BinOp::FMul, q, down)?;
    let first = fb.glsl(GlslOp::Floor, &[q])?;
    Ok((first, fb.binary(BinOp::FSub, q, first)?))
}

/// The value (a `vec4` of `f32`) of a sample at `site` of a texture of word bits `bits` under any
/// state, at the levels `levels` ([`levels`]): the sum of the footprints' texels, each its value
/// ([`xr::srgb_read`]) or the border's times its weight, in one loop over the texels of the one or
/// two levels, so that a driver keeps no more than one texel at a time.
fn general(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    site: Filtered,
    (bits, levels): (SValue, SValue),
) -> BResult<SValue> {
    let none = u32s(fb, t, 0)?;
    let (zero, one) = (f32s(fb, t, 0.0)?, f32s(fb, t, 1.0)?);
    let near = fb.composite_extract(levels, &[0])?;
    let near = fb.binary(BinOp::FOrdNotEqual, near, zero)?;
    let base = fb.composite_extract(levels, &[1])?;
    let share = fb.composite_extract(levels, &[2])?;
    let blends = fb.binary(BinOp::FOrdGreaterThan, share, zero)?;
    let (four, eight) = (u32s(fb, t, 4)?, u32s(fb, t, 8)?);
    let count = fb.select(blends, eight, four)?;
    // The filter's grid: 1/256ths of a texel from the first texel's centre, or whole texels.
    let (steps, middle) = (f32s(fb, t, 256.0)?, f32s(fb, t, 127.5)?);
    let steps = fb.select(near, one, steps)?;
    let middle = fb.select(near, zero, middle)?;
    let vec2 = vec2_ty(fb, t)?;
    let steps = fb.composite_construct(vec2, &[steps; 2])?;
    let middle = fb.composite_construct(vec2, &[middle; 2])?;
    let down = inverse(fb, t, steps)?;
    let mapped = xr::srgb_mapped(fb, bits)?;
    let bool_ = fb.module().ty(SType::Bool)?;
    let yes = scalar(fb, bool_, 1)?;
    let yes = value(fb, yes)?;
    // The texture word's border texels, where a format's treatment holds them.
    let up = u32s(fb, t, BicubicTexels::BORDER)?;
    let border = fb.binary(BinOp::ShiftLeftLogical, bits, up)?;
    let border = word_border_texel(fb, t, Bits(border), site.word)?;
    let (trip, sum) = (fb.local_var(t.u32_, None)?, fb.local_var(t.vec4, None)?);
    let (trip, sum) = (fb.var_ptr(trip)?, fb.var_ptr(sum)?);
    let empty = fb.composite_construct(t.vec4, &[zero; 4])?;
    fb.store(trip, none, MemAccess::default())?;
    fb.store(sum, empty, MemAccess::default())?;
    let body: LoopFn<'_, EmitCx<'_>> = Box::new(move |fb, cx, lc| {
        let n = fb.load(trip, MemAccess::default())?;
        let next = fb.binary(BinOp::UGreaterThanEqual, n, four)?;
        let after = fb.binary(BinOp::FAdd, base, one)?;
        let level = fb.select(next, after, base)?;
        let rest = fb.binary(BinOp::FSub, one, share)?;
        let mut w = fb.select(next, share, rest)?;
        let at = fb.convert(ConvOp::ConvertFToU, level, t.u32_)?;
        let (size, raw) = level_size(fb, t, (site.img, site.image), at)?;
        let scale = fb.binary(BinOp::FMul, size, steps)?;
        let (mut first, k) = footprint(fb, site, (scale, middle, down))?;
        if let Some(offset) = site.offset {
            let by = placed(fb, t, site, (offset, at))?;
            first = fb.binary(BinOp::FAdd, first, by)?;
        }
        // The trip's texel: bit 0 of its number the first axis's step, bit 1 the second's.
        let mut tap = Vec::with_capacity(2);
        let mut inside = yes;
        for (axis, shift) in (0..2).zip(SamplerWord::ADDRESS_SHIFT) {
            let bit = u32s(fb, t, 1 << axis)?;
            let bit = fb.binary(BinOp::BitwiseAnd, n, bit)?;
            let far = fb.binary(BinOp::INotEqual, bit, none)?;
            let i = fb.composite_extract(first, &[axis])?;
            let k = fb.composite_extract(k, &[axis])?;
            let step = fb.select(far, one, zero)?;
            let i = fb.binary(BinOp::FAdd, i, step)?;
            let r = fb.binary(BinOp::FSub, one, k)?;
            let k = fb.select(far, k, r)?;
            w = fb.binary(BinOp::FMul, w, k)?;
            let mode = word_field(fb, t, site.word, shift, 0b111)?;
            let n = fb.composite_extract(raw, &[axis])?;
            let (i, within) = word_tap(fb, t, i, (mode, n))?;
            if let Some(within) = within {
                inside = fb.binary(BinOp::LogicalAnd, inside, within)?;
            }
            tap.push(i);
        }
        if let Some(layer) = site.layer {
            tap.push(layer_index(fb, t, layer, raw)?);
        }
        let x = fetched(cx, fb, t, site.img, (&tap, at))?;
        let v = xr::srgb_read(fb, x, site.half)?;
        let v = fb.select(mapped, v, x)?;
        let bvec4 = fb.module().ty(SType::Vector {
            elem: bool_,
            len: 4,
        })?;
        let inside = fb.composite_construct(bvec4, &[inside; 4])?;
        let v = fb.select(inside, v, border)?;
        let w = fb.composite_construct(t.vec4, &[w; 4])?;
        let v = fb.binary(BinOp::FMul, v, w)?;
        let x = fb.load(sum, MemAccess::default())?;
        let x = fb.binary(BinOp::FAdd, x, v)?;
        fb.store(sum, x, MemAccess::default())?;
        let bit = u32s(fb, t, 1)?;
        let n = fb.binary(BinOp::IAdd, n, bit)?;
        fb.store(trip, n, MemAccess::default())?;
        let done = fb.binary(BinOp::UGreaterThanEqual, n, count)?;
        let exit: ArmFn<'_, EmitCx<'_>> = Box::new(move |fb, _| {
            lc.break_(fb)?;
            Ok(ArmEnd::Exits)
        });
        fb.if_(cx, done, exit, None)?;
        Ok(())
    });
    fb.loop_(cx, ONCE, body)?;
    fb.load(sum, MemAccess::default())
}

/// The texel offset `offset` of `site` as Metal places it on level `level` (a `u32`), a `vec2` of
/// `f32` (`bicubic::placed_offset`).
fn placed(
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    site: Filtered,
    (offset, level): (SValue, SValue),
) -> BResult<SValue> {
    let none = u32s(fb, t, 0)?;
    let (_, size) = level_size(fb, t, (site.img, site.image), level)?;
    let (_, base) = level_size(fb, t, (site.img, site.image), none)?;
    let mut by = Vec::with_capacity(2);
    for (axis, shift) in (0..2).zip(SamplerWord::ADDRESS_SHIFT) {
        let v = fb.composite_extract(offset, &[axis])?;
        let mode = word_field(fb, t, site.word, shift, 0b111)?;
        let n = fb.composite_extract(size, &[axis])?;
        let nb = fb.composite_extract(base, &[axis])?;
        let v = super::bicubic::word_placed_offset(fb, t, v, (mode, n, nb))?;
        by.push(fb.convert(ConvOp::ConvertSToF, v, t.f32_)?);
    }
    let vec2 = vec2_ty(fb, t)?;
    fb.composite_construct(vec2, &by)
}

/// The coordinate of texel position `at` (a `vec2`) of a level whose size's inverse is `inverse`,
/// with `site`'s layer.
fn coordinate(
    fb: &mut FunctionBuilder<'_>,
    t: &Tys,
    site: Filtered,
    (at, inverse): (SValue, SValue),
) -> BResult<SValue> {
    let at = fb.binary(BinOp::FMul, at, inverse)?;
    match site.layer {
        Some(layer) => {
            let vec3 = fb.module().ty(SType::Vector {
                elem: t.f32_,
                len: 3,
            })?;
            fb.composite_construct(vec3, &[at, layer])
        }
        None => Ok(at),
    }
}

/// A loop written so that the driver compiles its body once.
const ONCE: LoopSpec = LoopSpec {
    exit_sel: None,
    unrolling: Unrolling::DontUnroll,
};

/// The type of two `f32`s.
fn vec2_ty(fb: &mut FunctionBuilder<'_>, t: &Tys) -> BResult<TypeId> {
    fb.module().ty(SType::Vector {
        elem: t.f32_,
        len: 2,
    })
}

/// The `f32` constant `v` in two lanes.
fn two(fb: &mut FunctionBuilder<'_>, t: &Tys, v: f32) -> BResult<SValue> {
    let v = f32s(fb, t, v)?;
    let vec2 = vec2_ty(fb, t)?;
    fb.composite_construct(vec2, &[v; 2])
}

/// The `u32` constant `v`.
fn u32s(fb: &mut FunctionBuilder<'_>, t: &Tys, v: u32) -> BResult<SValue> {
    let c = scalar(fb, t.u32_, u64::from(v))?;
    value(fb, c)
}

/// The `f32` constant `v`.
fn f32s(fb: &mut FunctionBuilder<'_>, t: &Tys, v: f32) -> BResult<SValue> {
    let c = scalar(fb, t.f32_, u64::from(v.to_bits()))?;
    value(fb, c)
}
