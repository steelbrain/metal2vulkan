//! What a fragment function reads of an extended-range attachment it draws into, by the type it
//! declares the colour as.
//!
//! Metal holds such an attachment as `half` while a pass draws, so a function reads it as `half4`
//! or `float4`, and Metal makes no pipeline of one that reads it as integers.
//!
//! - `own-extended-range-color-by-its-declared-type`: which of six types Metal makes a pipeline
//!   for, over four extended-range formats and `RGBA8Unorm`; and what `half4` and `float4` read of
//!   a clear, and of a draw that swaps the channels it reads, twice over.
//!
//! A channel is 0 or 1, which each format's codes hold exactly, so a device that reads the tile and
//! one that reads the stored codes answer alike. A GPU with the attachment feedback loop reads the
//! attachment in place, one without it a copy; both take the same functions.
//!
//! # Why this family is safe
//!
//! Three triangles over 8 by 8 pixels a pass.

use crate::case::{Abort, Handle};
use crate::degradation::Degradation;
use crate::render::{
    ColorState, PassColor, RenderPass, RenderPipelineSpec, RenderStep, RenderWork, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{ColorWriteMask, PixelFormat, PrimitiveType};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("own-extended-range-color-by-its-declared-type", types).announcing(&[
            Degradation::ExtendedRangeFetch,
            Degradation::HalfOutputFastMathBlend,
            Degradation::UnorderedFetchWithinDraw,
        ]),
    ]
}

const FIXTURE: &str = "own_color_types";
const SIDE: u32 = 8;
const SEEN: PixelFormat = PixelFormat::RGBA32Float;

const FORMATS: [(&str, PixelFormat); 5] = [
    ("bgr10-xr", PixelFormat::BGR10XR),
    ("bgr10-xr-srgb", PixelFormat::BGR10XRSRGB),
    ("bgra10-xr", PixelFormat::BGRA10XR),
    ("rgb10a8-2p-xr10", PixelFormat::RGB10A82PXR10),
    ("rgba8-unorm", PixelFormat::RGBA8Unorm),
];

/// The functions that read colour 0 and leave it as it is, each by its type.
const TYPES: [(&str, &str); 6] = [
    ("half", "oct_half"),
    ("float", "oct_float"),
    ("uint", "oct_uint"),
    ("int", "oct_int"),
    ("ushort", "oct_ushort"),
    ("short", "oct_short"),
];

/// The two colours of a pipeline into `format`, whose functions of [`TYPES`] write the second alone.
fn colors(format: PixelFormat, kept: bool) -> [Option<ColorState>; 2] {
    let own = ColorState::new(format);
    let own = match kept {
        true => own.masked(ColorWriteMask::NONE),
        false => own,
    };
    [Some(own), Some(ColorState::new(SEEN))]
}

/// The pass over a new target of `format`, which clears it and draws `steps`, and what colour 1
/// holds behind it.
fn seen(b: &mut Bench<'_>, format: PixelFormat, draws: &[Handle]) -> Result<Vec<u8>, Abort> {
    let own = b.target(&TargetSpec::read(format, [SIDE; 2]))?;
    let seen = b.target(&TargetSpec::read(SEEN, [SIDE; 2]))?;
    let steps = (draws.iter())
        .flat_map(|&state| {
            [
                RenderStep::Pipeline(state),
                draw(PrimitiveType::Triangle, 3),
            ]
        })
        .collect();
    let colors = vec![
        PassColor::cleared(own, [0.0, 1.0, 0.0, 1.0]),
        PassColor::cleared(seen, [0.5; 4]),
    ];
    b.render(&[RenderWork::Pass(
        RenderPass::clearing(colors).drawing(steps),
    )])?;
    b.texels(seen, [SIDE; 2], Element::F32, 4)
}

fn types(b: &mut Bench<'_>) {
    for (name, format) in FORMATS {
        b.row(&format!("{name}/made"), |b| {
            for (of, entry) in TYPES {
                let colors = colors(format, true);
                let spec = RenderPipelineSpec::new("oct_vertex", entry, &colors);
                b.whether_made(of, FIXTURE, &spec)?;
            }
            Ok(())
        });
        for (of, entry) in &TYPES[..2] {
            b.row(&format!("{name}/{of}"), |b| {
                let kept = colors(format, true);
                let both = colors(format, false);
                let reads = RenderPipelineSpec::new("oct_vertex", entry, &kept);
                let reads = b.pipeline(FIXTURE, &reads)?;
                let swaps = RenderPipelineSpec::new("oct_vertex", "oct_swapped", &both);
                let swaps = b.pipeline(FIXTURE, &swaps)?;
                for (what, draws) in [
                    ("a-clear", vec![reads]),
                    ("behind-a-swap", vec![swaps, reads]),
                    ("behind-two-swaps", vec![swaps, swaps, reads]),
                ] {
                    let read = seen(b, format, &draws)?;
                    b.shows(what, read, Element::F32, 4 * SIDE);
                }
                Ok(())
            });
        }
    }
}
