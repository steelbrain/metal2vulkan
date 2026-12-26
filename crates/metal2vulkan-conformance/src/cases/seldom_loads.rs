//! Fields read side by side, levels a bias moves, and a store a branch repeats.
//!
//! - `fields-of-an-element-behind-a-pointer`: every field of a 112-byte struct, of the elements a
//!   buffer names, read in one block through a `constant` pointer that an argument buffer holds.
//! - `biases-beside-a-samplers-own`: the level an implicit sample reads under a bias of -1, 0, 1 and
//!   2, through a `constexpr sampler` of eight anisotropic samples, one with a bias of its own and
//!   one with none, of a footprint four texels wide and high and of one four wide and one high.
//!   An M3 Max adds no bias of a sampler's own; the runtime adds it, as Metal's language states it.
//!   A bias of its own of a sixteenth of a level moves none of these, and those rows compare.
//! - `a-store-an-arm-repeats`: a store, then a branch whose arm stores a quad's first word at the
//!   same place.
//!
//! Every value stored is an integer, and each level holds one color, far from its neighbors'.
//!
//! # Why this family is safe
//!
//! One dispatch or one draw a row, of at most 64 threads or pixels, each access inside its buffer.

use crate::case::{ArgumentSlot, Handle};
use crate::compute_pass::{ComputeStep, PassResource, USAGE_READ};
use crate::degradation::Degradation;
use crate::render::{
    AttachmentPlace, ColorState, PassColor, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    StageFunction, TargetShape, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{PixelFormat, PrimitiveType};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("fields-of-an-element-behind-a-pointer", fields),
        Scene::new("biases-beside-a-samplers-own", biases)
            .announcing(&[Degradation::GradFromBias, Degradation::CappedLodBias]),
        Scene::new("a-store-an-arm-repeats", repeated)
            .announcing(&[Degradation::UnmeasuredGroupSpeculation]),
    ]
}

const FIXTURE: &str = "shader_programs/seldom_loads";

fn threads(count: u32) -> ComputeStep {
    ComputeStep::DispatchThreads {
        grid: [count, 1, 1],
        threads: [count, 1, 1],
    }
}

fn bound(buffer: Handle, index: u32) -> ComputeStep {
    ComputeStep::Buffer {
        buffer,
        offset: 0,
        index,
    }
}

fn fields(b: &mut Bench<'_>) {
    const ELEMENTS: u32 = 5;
    const THREADS: u32 = 8;
    b.row("one-block", |b| {
        let mut words = Vec::new();
        for of in 0..ELEMENTS {
            let float = |n: u32| ((of * 40 + n) as f32).to_bits();
            words.extend((0..7).map(float));
            words.extend([1000 + of, (of + 3) << 16 | (0xffff - of)]);
            words.push((200 + of) << 24 | 0x0001_0200 | (7 * of));
            // The scale, then the matrix, whose products stay whole numbers.
            words.extend((8..26).map(float));
        }
        let materials = b.words(&words)?;
        let which = b.words(&[4, 0, 2, 1, 3, 3, 0, 4])?;
        let things = b.arguments(&[
            ArgumentSlot::Address {
                buffer: materials,
                offset: 0,
            },
            ArgumentSlot::Address {
                buffer: which,
                offset: 0,
            },
        ])?;
        let length = 64 * THREADS as usize;
        let out = b.zeroed(length)?;
        let mut steps = vec![ComputeStep::Pipeline(b.kernel(FIXTURE, "sl_fields")?)];
        steps.extend([materials, which].map(|buffer| ComputeStep::UseResource {
            resource: PassResource::Buffer(buffer),
            usage: USAGE_READ,
        }));
        steps.extend([bound(things, 0), bound(out, 1), threads(THREADS)]);
        b.compute(&steps)?;
        let read = b.read(out, length)?;
        b.shows("fields", read, Element::F32, 16);
        Ok(())
    });
}

fn biases(b: &mut Bench<'_>) {
    const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
    const SIZE: [u32; 2] = [8, 8];
    const LEVELS: u32 = 7;
    for (footprint, scale) in [("square", [0.0625, 0.0625]), ("wide", [0.0625, 0.015_625])] {
        for entry in [
            "sl_wide",
            "sl_both",
            "sl_fixed",
            "sl_leaning",
            "sl_set",
            "sl_far",
        ] {
            b.row(&format!("{footprint}/{}", &entry[3..]), |b| {
                let shape = TargetShape::chain(LEVELS);
                let leveled = b.target(&TargetSpec::read(FORMAT, [64, 64]).shaped(shape))?;
                let mut work = Vec::new();
                for level in 0..LEVELS {
                    let value = f64::from(level) / 15.0;
                    let color = PassColor::cleared(leveled, [value, 1.0, 0.0, 1.0]);
                    let color = color.placed(AttachmentPlace::level(level));
                    work.push(RenderWork::Pass(RenderPass::clearing(vec![color])));
                }
                let colors = [Some(ColorState::new(FORMAT))];
                let sampled = b.library(FIXTURE)?;
                let spec = RenderPipelineSpec::of(
                    StageFunction::named("at_box"),
                    Some(StageFunction::of(sampled, entry)),
                    &colors,
                );
                let pipeline = b.pipeline("shader_programs/attachment_texels", &spec)?;
                let corners = b.floats(&[-1.0, -1.0, 1.0, 1.0, 0.5, 0.5, 0.0, 0.0])?;
                let scale = b.floats(&scale)?;
                let mut targets = Vec::new();
                for more in [-1.0f32, 0.0, 1.0, 2.0] {
                    let more = b.floats(&[more])?;
                    let steps = vec![
                        RenderStep::Pipeline(pipeline),
                        RenderStep::vertex_buffer(corners, 0),
                        RenderStep::fragment_buffer(scale, 0),
                        RenderStep::fragment_buffer(more, 1),
                        RenderStep::FragmentTexture {
                            texture: leveled,
                            index: 0,
                        },
                        draw(PrimitiveType::TriangleStrip, 4),
                    ];
                    let target = b.target(&TargetSpec::read(FORMAT, SIZE))?;
                    let color = PassColor::cleared(target, [0.0; 4]);
                    let pass = RenderPass::clearing(vec![color]).drawing(steps);
                    work.push(RenderWork::Pass(pass));
                    targets.push(target);
                }
                b.render(&work)?;
                for (name, target) in ["less", "none", "one", "two"].into_iter().zip(targets) {
                    b.shows_texels(name, target, SIZE, Element::U8, 4)?;
                }
                Ok(())
            });
        }
    }
}

fn repeated(b: &mut Bench<'_>) {
    const THREADS: u32 = 16;
    for every in [3, 2, 4, 1] {
        b.row(&format!("each-{every}"), |b| {
            let out = b.zeroed(4 * THREADS as usize)?;
            let period = b.words(&[every])?;
            let pipeline = b.kernel(FIXTURE, "sl_repeated")?;
            b.compute(&[
                ComputeStep::Pipeline(pipeline),
                bound(out, 0),
                bound(period, 1),
                threads(THREADS),
            ])?;
            let read = b.read(out, 4 * THREADS as usize)?;
            b.shows("words", read, Element::U32, 4);
            Ok(())
        });
    }
}
