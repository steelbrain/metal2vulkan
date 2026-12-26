//! `slices-one-thread-writes-for-its-threadgroup`: every thread fills its cell of an imageblock,
//! and behind a barrier one thread writes two slices of it, the whole and a part, to two textures.
//! That thread is chosen by its index, by each part of its position, and by its position at once.
//!
//! # Why this family is safe
//!
//! One dispatch of four threadgroups of 8 by 8 threads a row, over textures of 16 by 16 texels
//! that the slices lie inside.

use crate::compute_pass::ComputeStep;
use crate::render::TargetSpec;
use crate::scene::{Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::PixelFormat;

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![Scene::new(
        "slices-one-thread-writes-for-its-threadgroup",
        slices,
    )]
}

const FIXTURE: &str = "shader_programs/imageblock_slices";
const SIZE: [u32; 2] = [16, 16];
const GROUP: u32 = 8;

fn slices(b: &mut Bench<'_>) {
    for (name, entry) in [
        ("by-index", "is_by_index"),
        ("by-each-part", "is_by_both"),
        ("by-position", "is_by_all"),
    ] {
        b.row(name, |b| {
            let formats = [PixelFormat::RGBA32Float, PixelFormat::RG16Float];
            let [color, pair] = formats.map(|format| TargetSpec::read(format, SIZE).written());
            let (color, pair) = (b.target(&color)?, b.target(&pair)?);
            let pipeline = b.kernel(FIXTURE, entry)?;
            // The part leaves texels of its texture alone: they are zeros first.
            let zeros = b.kernel(FIXTURE, "is_zeros")?;
            let texture = |texture, index| ComputeStep::Texture { texture, index };
            let threads = ComputeStep::DispatchThreads {
                grid: [SIZE[0], SIZE[1], 1],
                threads: [GROUP, GROUP, 1],
            };
            b.compute(&[
                texture(color, 0),
                texture(pair, 1),
                ComputeStep::Pipeline(zeros),
                threads.clone(),
                ComputeStep::Pipeline(pipeline),
                ComputeStep::ImageblockSize {
                    width: GROUP,
                    height: GROUP,
                },
                threads,
            ])?;
            b.shows_texels("whole", color, SIZE, Element::F32, 4)?;
            b.shows_texels("part", pair, SIZE, Element::F16, 2)
        });
    }
}
