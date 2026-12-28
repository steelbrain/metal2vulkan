//! What a fragment function reads of the colour it draws over, `[[color(0)]]`, in targets of several
//! formats one after the other in one program.
//!
//! `reads-of-colors-by-format`: for `BGRA8Unorm`, `R8Unorm`, `R32Float` and `RGBA16Float` in turn, and
//! for the four once more with another colour, a pass clears an 8 by 8 target, draws the colour `c` over
//! it, and then draws a function that returns what lies there and twice `c`. Every texel then holds
//! three times `c`. The two functions are the same for every format, so a device that keeps what a read
//! of one format compiled to for the next one's answers with that format's texels.
//!
//! - `kept`: every pipeline and target lives to the program's end.
//! - `released`: the program lets go of a format's pipelines and target before it makes the next one's.
//!
//! Each colour and its triple are codes of an 8-bit normalized number, or numbers a `half` holds, so no
//! byte differs by a conversion's rounding.
//!
//! A driver this is for: ARM's for Mali GPUs answers such a read wrong through
//! `VK_EXT_shader_tile_image` once a program has read targets of several formats
//! (`DriverBug::ShaderTileImageColorRead`). No device this suite was replayed on does.
//!
//! Nothing here can fault a GPU: two triangles a pass over 8 by 8 pixels, and no loop.

use crate::case::Abort;
use crate::degradation::Degradation;
use crate::render::{
    ColorState, PassColor, Released, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    TargetSpec,
};
use crate::scene::{Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::PixelFormat;

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    // Row: Programmable blending, from Apple2
    vec![Scene::new("reads-of-colors-by-format", by_format)
        .announcing(&[Degradation::UnorderedFetchWithinDraw])]
}

/// The owned fixture: a triangle over the whole target, a colour, and what lies there and twice a colour.
const FIXTURE: &str = "forms/added_reads";
/// The sides of every target.
const SIZE: [u32; 2] = [8, 8];

/// The formats in their order: the name of each one's site, its lanes, and whether a lane is a code of
/// 8 bits.
const FORMATS: [(PixelFormat, &str, Element, u32, bool); 4] = [
    (PixelFormat::BGRA8Unorm, "bgra8", Element::U8, 4, true),
    (PixelFormat::R8Unorm, "r8", Element::U8, 1, true),
    (PixelFormat::R32Float, "r32", Element::F32, 1, false),
    (PixelFormat::RGBA16Float, "rgba16", Element::F16, 4, false),
];

/// The colour of each round, in codes of 8 bits and in numbers a `half` holds.
const COLORS: [([u8; 4], [f32; 4]); 2] = [
    ([51, 34, 17, 68], [0.25, 0.125, 0.5, 1.0]),
    ([20, 80, 3, 41], [2.0, 0.75, 0.0625, 0.375]),
];

/// The bytes of a round's colour, a `float4`.
fn color(round: usize, codes: bool) -> Vec<u8> {
    let (bytes, numbers) = COLORS[round];
    let lanes = if codes {
        bytes.map(|code| f32::from(code) / 255.0)
    } else {
        numbers
    };
    lanes.into_iter().flat_map(f32::to_le_bytes).collect()
}

fn by_format(b: &mut Bench<'_>) {
    b.row("kept", |b| in_turn(b, false));
    b.row("released", |b| in_turn(b, true));
}

/// Each round's formats in turn, letting go of what each one's draws used where `released`.
fn in_turn(b: &mut Bench<'_>, released: bool) -> Result<(), Abort> {
    // What the handles of a pipeline let go of name from then on.
    let other = [Some(ColorState::new(PixelFormat::RG32Float))];
    let other = b.pipeline(
        FIXTURE,
        &RenderPipelineSpec::new("added_whole", "added_first", &other),
    )?;
    for round in 0..COLORS.len() {
        for (format, name, element, lanes, codes) in FORMATS {
            let colors = [Some(ColorState::new(format))];
            let mut pipeline = |fragment| {
                b.pipeline(
                    FIXTURE,
                    &RenderPipelineSpec::new("added_whole", fragment, &colors),
                )
            };
            let (first, twice) = (pipeline("added_first")?, pipeline("added_twice")?);
            let target = b.target(&TargetSpec::plain(format, SIZE))?;
            b.render(&[RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]).drawing(vec![
                    RenderStep::FragmentBytes {
                        bytes: color(round, codes),
                        index: 0,
                    },
                    RenderStep::Pipeline(first),
                    RenderStep::triangle(),
                    RenderStep::Pipeline(twice),
                    RenderStep::triangle(),
                ]),
            )])?;
            b.shows_texels(&format!("{name}-{round}"), target, SIZE, element, lanes)?;
            if released {
                let gone = [
                    Released::Pipeline {
                        released: first,
                        other,
                    },
                    Released::Pipeline {
                        released: twice,
                        other,
                    },
                    Released::Texture(target),
                ];
                b.render(&gone.map(RenderWork::Release))?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Three times each colour is a number the format holds, and the codes stay below 255.
    #[test]
    fn three_times_a_color_is_exact() {
        for (codes, numbers) in COLORS {
            assert!(codes.iter().all(|&code| code <= 85), "{codes:?}");
            for (number, of) in numbers.iter().map(|&n| (3.0 * n, n)) {
                assert_eq!(number * 64.0, (number * 64.0).round(), "{of}");
            }
        }
        assert_eq!(color(0, true).len(), 16);
    }
}
