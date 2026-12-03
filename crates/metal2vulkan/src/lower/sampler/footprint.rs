//! Metal's footprint of a sample or gather whose residency the function observes.
//!
//! `sparse_color::resident()` of a filtered sample is whether every texel the filter weighs is
//! resident. Metal counts only the texels its filter gives a nonzero weight, and Vulkan's linear
//! footprint holds the 2x2 texels around the position even where one weighs zero (lavapipe counts
//! it). Apple's rule, measured on apple-m3-max-macos26.7 (cases 39503d65 and efe06aaf at a width of
//! 256, both axes and the clamp-to-zero border, 363e39a2 at 384, off the sweep, and 203caac1 along
//! a 3D texture's z): per axis of size `N` and normalized coordinate `u`,
//!
//! - the position is `X = f32(u · N)`, the product rounded to `float` with ties away from zero
//!   (the probes: these cases hold no tie; `position`);
//! - a linear filter's sample position `X - 1/2` is rounded to 1/256 of a texel, ties up:
//!   `q = floor(256·X + 1/2) - 128`; its texels are `i0 = floor(q / 256)` with weight
//!   `(256 - q mod 256) / 256`, never 0, and `i0 + 1` with weight `(q mod 256) / 256`, counted only
//!   where it is not 0;
//! - a gather reads the same `i0` and `i0 + 1`, all four counted;
//! - a nearest filter reads `floor(X)`, not rounded to the quantum.
//!
//! A clamp-to-edge axis reads the texel clamped into the level, which counts; a clamp-to-zero or
//! clamp-to-border axis's texel outside the level is the border, which is no texel (Metal answers
//! resident across it; fd292944 measured both modes). [`of`] states where the rule decides the
//! footprint: a constexpr normalized sampler, no comparison or anisotropy (a lowered sampler's
//! reduction is the weighted average), one filter for minification and magnification, clamp
//! addressing, level 0 (the sampler not mipmapped, or a level-0 sample whose sampler neither
//! biases nor clamps the level), and no texel offset. Elsewhere (a runtime sampler, mip levels,
//! repeat or mirrored addressing, an offset, none of them measured) no tile map answers the
//! access. The rule is the residency of a device without residency code of its own (no
//! `shaderResourceResidency`), whose slot's tile map answers it; a device with it answers a
//! sample's or gather's residency itself (its `OpImageSparse*` word,
//! `PrecisionNote::SparseResidency`), and selection asks for no rule there.

use crate::air::abi::SamplerState;
use crate::air::abi::{AddressMode, Coordinates, Filter, MipFilter};
use crate::air::intrinsics::{ImageDim, ImageShape};

use super::{Lod, SampleOp};

/// How the footprint's texels follow from the position.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    /// `floor(X)`.
    Nearest,
    /// `i0`, and `i0 + 1` where its quantized weight is not 0.
    Linear,
    /// `i0` and `i0 + 1`, every one.
    Gather,
}

/// Metal's footprint of one sample or gather.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Footprint {
    pub kind: Kind,
    /// The axes (2 for a 2D or 2D-array texture, 3 for a 3D one).
    pub axes: u8,
    /// Per axis, whether a texel outside the level is the border (clamp-to-zero or
    /// clamp-to-border) rather than the edge texel (clamp-to-edge).
    pub border: [bool; 3],
}

/// Metal's footprint of `op` on a texture of `shape` through the constexpr sampler `state`, where
/// the rule decides it; `None` elsewhere. `integer`: the texture's texels are integers (a sample of
/// one is not filtered).
pub fn of(
    state: &SamplerState,
    op: &SampleOp,
    shape: ImageShape,
    integer: bool,
) -> Option<Footprint> {
    if shape.ms || shape.depth {
        return None;
    }
    let axes: u8 = match (shape.dim, shape.array) {
        (ImageDim::D2, _) => 2,
        (ImageDim::D3, false) => 3,
        _ => return None,
    };
    // A comparison is the op's (`dref`, a depth texture's): the sampler's compare function
    // applies only there.
    if state.coordinates != Coordinates::Normalized || state.max_anisotropy > 1 {
        return None;
    }
    let mut border = [false; 3];
    let modes = [state.address_s, state.address_t, state.address_r];
    for (b, mode) in border.iter_mut().zip(modes).take(usize::from(axes)) {
        *b = match mode {
            AddressMode::ClampToEdge => false,
            AddressMode::ClampToZero | AddressMode::ClampToBorder => true,
            AddressMode::Repeat | AddressMode::MirroredRepeat => return None,
        };
    }
    let kind = match op {
        SampleOp::Gather { offset: None, .. } if axes == 2 => Kind::Gather,
        SampleOp::Sample {
            lod,
            dref: None,
            min_lod,
            offset: None,
        } if !integer => {
            let kind = match (state.min_filter, state.mag_filter) {
                (Filter::Nearest, Filter::Nearest) => Kind::Nearest,
                (Filter::Linear, Filter::Linear) => Kind::Linear,
                _ => return None,
            };
            // Level 0: the sampler is not mipmapped, or the sample reads level 0 and the sampler
            // neither biases nor clamps it.
            let base = matches!(
                lod,
                Lod::Level(None)
                    | Lod::Base {
                        bias: None,
                        min: None,
                        ..
                    }
            ) && min_lod.is_none()
                && state.lod_min_clamp.to_f32() == 0.0
                && state.lod_bias.to_f32() == 0.0;
            if state.mip_filter != MipFilter::None && !base {
                return None;
            }
            kind
        }
        _ => return None,
    };
    Some(Footprint { kind, axes, border })
}
