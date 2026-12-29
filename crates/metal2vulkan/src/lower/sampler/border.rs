//! The border of an extended-range texture held as UNORM codes (`lower::texture::extended_unorm`).
//!
//! A sampler of a border address mode blends its border colour, 0 or 1 a channel, into the texels
//! at the border's weight. The device blends it as the image's own value, which here is a code: its
//! 0 decodes as -0.7529 and its 1 as 1.2529 (`BGRA10_XR`'s 1.2549), where Metal's border is the
//! colour's 0 or 1. So in a function lowered for it (`LoweringInputs::extended_borders`) a sample or
//! a gather of a `float` colour texture is taken a second time through the sampler of another border
//! colour (`SamplerUse::with_other_border`), at the same index of its own array, with the same
//! operands. The two filters hold the same texels at the same weights, so their difference is 0
//! away from the border and the border's weight past it, positive where the sampler's border is 1
//! and negative where it is 0, and the decode takes the border's code out by it
//! (`extended_unorm`'s **The border**). A sampler that reads no border has itself in the second
//! array.
//!
//! - **Where.** The second value is taken in a branch, where the texture's word or handle names
//!   such a format and the sampler's word reads a border on an axis of the texture. The words of
//!   slots are one value for every invocation of a draw, so a sample at the fragment's implicit
//!   level is as defined in the branch as before it. A handle or an argument buffer's sampler may
//!   differ between the invocations of a quad, so there a sample at the implicit level is taken
//!   twice with no branch; its difference is 0 where the sampler reads no border, and the decode
//!   leaves every other texture alone. A constexpr sampler without a border takes nothing.
//! - **Not here.** A cube has no border. A bicubic sample and a filter of decoded texels
//!   (`xr_srgb`) read the border's texel themselves. An opaque black border's alpha is told from
//!   the texels by the color lanes of the same sample: a gather of alpha decodes it as it is,
//!   which clamps to 1.

use crate::lower::emit::EmitCx;
use crate::lower::texture::chroma::Bound;
use crate::lower::texture::extended_unorm::{self as xr, Word as Texture};
use crate::metal::sampler::SamplerWord;
use crate::spirv::builder::constructs::{ArmEnd, ArmFn, Merged};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::Value as SValue;
use crate::spirv::ir::{BinOp, Constant};

use super::chroma::Word;
use super::{CombinedImage, Sampling, Source};

/// The estimated words a site adds: the word's test, the branch, the second sampler and sample,
/// and the decode's subtraction.
pub(crate) const SITE_WORDS: u32 = 170;

/// The bits a sampler's word sets where it reads a border on one of the first `axes` axes.
fn border_bits(axes: u8) -> u32 {
    (SamplerWord::ADDRESS.iter().take(usize::from(axes)))
        .fold(0, |bits, axis| bits | axis & SamplerWord::READS_BORDER)
}

/// Whether a sampler of word `w` reads a border on an axis of a texture of `axes` axes.
pub(super) fn reads_border(w: u32, axes: u8) -> bool {
    w & border_bits(axes) != 0
}

/// The difference (a `vec4` of `f32`) of sampling `s`'s device value `x` of image `image` and the
/// value `other` takes with the sampler of another border colour: the border's weight in each lane
/// (module docs). `implicit` says that the sample's level is the fragment's own. None where the
/// function maps no border here (`Sampling::border`).
pub(super) fn weight<'a, 'c>(
    cx: &mut EmitCx<'c>,
    fb: &mut FunctionBuilder<'_>,
    (s, image): (&Sampling, CombinedImage),
    (x, implicit): (SValue, bool),
    other: impl FnOnce(&mut EmitCx<'c>, &mut FunctionBuilder<'_>) -> BResult<SValue> + 'a,
) -> BResult<Option<SValue>> {
    if !s.border {
        return Ok(None);
    }
    let texture = match super::chroma::bound(s) {
        Bound::Slot(index) => Texture::Slot(index),
        Bound::Handle(handle) => {
            Texture::Heap(crate::lower::access::handle::heap_value(cx, fb, handle)?)
        }
    };
    let Some(named) = xr::named_at(cx, fb, texture)? else {
        return Ok(None);
    };
    let test = match super::chroma::sampler_word(cx, fb, s)? {
        Word::Known(w) if !reads_border(w, image.plane) => return Ok(None),
        Word::Known(_) => named,
        Word::Read(w) => {
            let bits = fb.u32_value(border_bits(image.plane))?;
            let bits = fb.binary(BinOp::BitwiseAnd, w, bits)?;
            let zero = fb.u32_value(0)?;
            let border = fb.binary(BinOp::INotEqual, bits, zero)?;
            fb.binary(BinOp::LogicalAnd, named, border)?
        }
    };
    if implicit && !matches!(s.source, Source::Combined(_)) {
        let y = other(cx, fb)?;
        return Ok(Some(fb.binary(BinOp::FSub, x, y)?));
    }
    let ty = fb.value_ty(x)?;
    let none = fb.module().constant(Constant::Null { ty })?;
    let none = fb.module().const_value(none)?;
    let border: ArmFn<'a, EmitCx<'c>> = Box::new(move |fb, cx| {
        let y = other(cx, fb)?;
        Ok(ArmEnd::FallThrough(vec![fb.binary(BinOp::FSub, x, y)?]))
    });
    let texels: ArmFn<'a, EmitCx<'c>> = Box::new(move |_, _| Ok(ArmEnd::FallThrough(vec![none])));
    let Merged(merged) = fb.if_(cx, test, border, Some(texels))?;
    match merged[..] {
        [d] => Ok(Some(d)),
        _ => Err(cx.fail("a border's weight without its merged value")),
    }
}

const _: () = {
    use crate::metal::SamplerAddressMode as Mode;
    assert!(
        Mode::ClampToZero.as_raw() == 4
            && Mode::ClampToBorderColor.as_raw() == 5
            && Mode::ClampToEdge.as_raw() < 4
            && Mode::MirrorClampToEdge.as_raw() < 4
            && Mode::Repeat.as_raw() < 4
            && Mode::MirrorRepeat.as_raw() < 4
    );
};
