//! Programs past a count this implementation bounds and Metal does not.
//!
//! - `functions-that-call-twice`: a kernel whose chain of functions, each calling the next twice,
//!   is a million calls that its thread does not make, and a fragment function of sixteen thousand
//!   that each pixel makes.
//! - `functions-that-call-twice-unoptimized`: a kernel compiled without optimization whose eight
//!   threads each make a chain's 16,384 calls of the last function, which adds to one of four
//!   atomics.
//! - `functions-that-call-twice-between-tests-of-a-constant`: a kernel whose chain of functions tests
//!   a function constant around its calls, made with a value that takes the tested code out and
//!   with one that leaves it.
//! - `functions-that-call-twice-between-barriers`: a kernel whose eight threads each make such a
//!   chain's 16,384 calls in each turn of a loop, hand the word to the thread beside them between
//!   two barriers, and make the calls again where the word they got says so.
//! - `large-kernel-with-its-buffers-in-an-object`: a kernel of more than 131,072 instructions with
//!   its calls in line, whose functions take the buffers from an object in thread memory and find a
//!   pointer to thread memory in another; with a second such object, and with the first set again
//!   between the calls.
//! - `texture-found-by-seventy-moves`: the address of a texture in an argument buffer, moved on 70
//!   times, each time or not as a word of a buffer says.
//! - `interpolant-ten-structs-deep`: an array of two interpolants that lies in ten structs, one in
//!   the other, indexed by a word of a buffer.
//! - `fragment-function-of-a-million-calls`: the kernel's chain, in a fragment function whose pixels
//!   make none of the calls.
//! - `short-threadgroups-beside-full-memory`: threadgroups that are no whole number of SIMD groups,
//!   of a kernel that holds all the threadgroup memory Metal gives one.
//! - `samplers-bound-with-as-many-clamps`: a sampler bound with 4,096 pairs of clamps in one pass.
//! - `textures-written-at-a-computed-level`: 4,100 textures of two levels, and as many of nine,
//!   each written at the level its kernel computes, in one command buffer.
//! - `loops-left-by-as-many-ways`: a kernel that leaves 24 nested loops from the innermost to one of
//!   200 ends, or runs them out.
//! - `matrices-multiplied-by-an-object-function`: two 8 by 8 matrices of one SIMD group, outside a
//!   kernel.
//!
//! # Why this family is safe
//!
//! No thread and no pixel makes the million calls: they lie behind a branch, because a fragment
//! function that made them hung Metal's GPU. Every loop's rounds are the case's.

use crate::case::{Abort, ArgumentSlot, Handle, SamplerSpec};
use crate::compute_pass::{ComputeStep, PassResource, USAGE_READ};
use crate::degradation::Degradation;
use crate::function_facts::{ConstantAt, ConstantValue};
use crate::render::{
    AttachmentPlace, ColorState, Dispatch, LodClamp, MeshPipelineSpec, PassColor, Plane, ReadAt,
    RenderPass, RenderPipelineSpec, RenderStep, RenderWork, ScissorBox, StageFunction, TargetShape,
    TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::texture::{TextureRequest, Upload};
use crate::transcript::Element;
use metal2vulkan::metal::{DataType, PixelFormat, PrimitiveType, SamplerMipFilter};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("functions-that-call-twice", doubled),
        Scene::new("functions-that-call-twice-unoptimized", tallied),
        Scene::new(
            "functions-that-call-twice-between-tests-of-a-constant",
            gated,
        ),
        // Row: none, core Metal
        Scene::new("functions-that-call-twice-between-barriers", met),
        Scene::new("large-kernel-with-its-buffers-in-an-object", walked),
        // Row: Argument buffers tier 2, from Apple6
        Scene::new("texture-found-by-seventy-moves", moved_on),
        // Row: none, core Metal
        Scene::new("interpolant-ten-structs-deep", nested)
            .announcing(&[Degradation::DeviceInterpolation]),
        Scene::new("fragment-function-of-a-million-calls", doubled_more),
        Scene::new("short-threadgroups-beside-full-memory", short_groups),
        Scene::new("samplers-bound-with-as-many-clamps", clamps)
            .announcing(&[Degradation::PixelSamplerScaling]),
        Scene::new("textures-written-at-a-computed-level", levels),
        Scene::new("loops-left-by-as-many-ways", left),
        Scene::new("matrices-multiplied-by-an-object-function", matrices),
    ]
}

const FIXTURE: &str = "shader_programs/counted_forms";
/// The vertex function of a box that `buffer(0)` places.
const BOXES: &str = "shader_programs/attachment_texels";

fn dispatched(pipeline: Handle, buffers: Vec<Handle>, grid: u32, threads: u32) -> RenderWork {
    RenderWork::Dispatch(Dispatch {
        pipeline,
        buffers: buffers.into_iter().map(|buffer| (buffer, 0)).collect(),
        textures: Vec::new(),
        grid: [grid, 1, 1],
        threads: [threads, 1, 1],
    })
}

fn doubled(b: &mut Bench<'_>) {
    b.row("a-kernel", |b| {
        let pipeline = b.kernel(FIXTURE, "cf_doubled")?;
        let out = b.words(&[7])?;
        b.render(&[dispatched(pipeline, vec![out], 1, 1)])?;
        let word = b.read(out, 4)?;
        b.shows("word", word, Element::U32, 1);
        Ok(())
    });
    let of = (FIXTURE, "cf_doubled_fragment");
    b.row("a-fragment-function", |b| doubled_by_pixels(b, of, [4, 1]));
}

fn tallied(b: &mut Bench<'_>) {
    b.row("a-kernel", |b| {
        let pipeline = b.kernel("shader_programs/calls_unoptimized", "cu_tallied")?;
        let out = b.words(&[1, 2, 3, 40, 500, 6_000, 70_000, 800_000])?;
        let tallies = b.zeroed(16)?;
        b.render(&[dispatched(pipeline, vec![out, tallies], 8, 8)])?;
        let words = b.read(out, 32)?;
        b.shows("words", words, Element::U32, 8);
        let sums = b.read(tallies, 16)?;
        b.shows("tallies", sums, Element::U32, 4);
        Ok(())
    });
}

fn gated(b: &mut Bench<'_>) {
    for (name, added) in [("without", 0u32), ("with", 5)] {
        b.row(name, |b| {
            let added = ConstantValue {
                at: ConstantAt::Index(0),
                data_type: DataType::UInt,
                bytes: added.to_le_bytes().to_vec(),
            };
            let pipeline = b.kernel_with("shader_programs/calls_gated", "cg_gated", &[added])?;
            let out = b.words(&[1, 2, 3, 40, 500, 6_000, 70_000, 800_000])?;
            b.render(&[dispatched(pipeline, vec![out], 8, 8)])?;
            let words = b.read(out, 32)?;
            b.shows("words", words, Element::U32, 8);
            Ok(())
        });
    }
}

fn met(b: &mut Bench<'_>) {
    for turns in [0u32, 1, 3] {
        b.row(&format!("{turns}-turns"), |b| {
            let pipeline = b.kernel("shader_programs/calls_met", "cm_met")?;
            let out = b.words(&[1, 2, 3, 40, 500, 6_000, 70_000, 800_000])?;
            let turns = b.words(&[turns])?;
            b.render(&[dispatched(pipeline, vec![out, turns], 8, 8)])?;
            let words = b.read(out, 32)?;
            b.shows("words", words, Element::U32, 8);
            Ok(())
        });
    }
}

fn walked(b: &mut Bench<'_>) {
    let rows = ["one-object", "set-again", "two-objects", "both"];
    for (which, row) in (0u32..).zip(rows) {
        b.row(row, |b| {
            let pipeline = b.kernel("shader_programs/large_objects", "lo_walked")?;
            let out = b.words(&[1, 2, 3, 40, 500, 6_000, 70_000, 800_000])?;
            let table: Vec<u32> = (1u32..=128).map(|n| n.wrapping_mul(0x9e37_79b1)).collect();
            let more: Vec<u32> = (1u32..=128).map(|n| n.wrapping_mul(0x85eb_ca6b)).collect();
            let (table, more, which) = (b.words(&table)?, b.words(&more)?, b.words(&[which])?);
            b.render(&[dispatched(pipeline, vec![out, table, more, which], 8, 8)])?;
            let words = b.read(out, 32)?;
            b.shows("words", words, Element::U32, 8);
            Ok(())
        });
    }
}

const DEEP: &str = "shader_programs/deep_choices";

fn moved_on(b: &mut Bench<'_>) {
    // The places of the moves made, at most three, so that each address lies in the buffer's four.
    let rows: [(&str, &[usize]); 5] = [
        ("no-move", &[]),
        ("the-first", &[0]),
        ("the-last", &[69]),
        ("two", &[3, 68]),
        ("three", &[0, 35, 69]),
    ];
    for (name, made) in rows {
        b.row(name, |b| {
            let format = PixelFormat::R32Uint;
            let mut textures = Vec::new();
            for at in 0u32..4 {
                let bytes: Vec<u8> = [90 + at, 11 * (at + 1)]
                    .iter()
                    .flat_map(|texel| texel.to_le_bytes())
                    .collect();
                let request = TextureRequest::read_2d(format.as_raw(), 2, 1);
                textures.push(b.texture(&request.loaded(&[Upload::level_0(
                    [2, 1],
                    8,
                    1,
                    &bytes,
                )]))?);
            }
            let slots: Vec<_> = textures
                .iter()
                .copied()
                .map(ArgumentSlot::Texture)
                .collect();
            let slots = b.arguments(&slots)?;
            for (entry, kept) in [("dc_moved_on", 0), ("dc_kept", 0), ("dc_kept", 1)] {
                let mut moves = [0u32; 71];
                for &at in made {
                    moves[at] = 1;
                }
                moves[70] = kept;
                let (moves, out) = (b.words(&moves)?, b.zeroed(8)?);
                let kernel = b.kernel(DEEP, entry)?;
                let bound = [slots, moves, out];
                let mut steps = vec![
                    ComputeStep::UseResources {
                        resources: textures
                            .iter()
                            .copied()
                            .map(PassResource::Texture)
                            .collect(),
                        usage: USAGE_READ,
                    },
                    ComputeStep::Pipeline(kernel),
                ];
                steps.extend(
                    (0u32..)
                        .zip(bound)
                        .map(|(index, buffer)| ComputeStep::Buffer {
                            buffer,
                            offset: 0,
                            index,
                        }),
                );
                steps.push(ComputeStep::DispatchThreads {
                    grid: [1; 3],
                    threads: [1; 3],
                });
                b.compute(&steps)?;
                let words = b.read(out, 8)?;
                b.shows(&format!("{entry}-{kept}"), words, Element::U32, 2);
            }
            Ok(())
        });
    }
}

fn nested(b: &mut Bench<'_>) {
    b.row("a-draw", |b| {
        const SIZE: [u32; 2] = [4, 4];
        let format = PixelFormat::RGBA32Float;
        let colors = [Some(ColorState::new(format))];
        let spec = RenderPipelineSpec::new("dc_place", "dc_nested", &colors);
        let target = b.target(&TargetSpec::read(format, SIZE))?;
        let steps = vec![
            RenderStep::Pipeline(b.pipeline(DEEP, &spec)?),
            RenderStep::fragment_buffer(b.words(&[0, 1, 1, 0])?, 0),
            draw(PrimitiveType::Triangle, 3),
        ];
        let color = PassColor::cleared(target, [0.0; 4]);
        b.render(&[RenderWork::Pass(
            RenderPass::clearing(vec![color]).drawing(steps),
        )])?;
        b.shows_texels("texels", target, SIZE, Element::F32, 4)
    });
}

fn doubled_more(b: &mut Bench<'_>) {
    let of = ("shader_programs/device_ends", "de_doubled");
    b.row("a-draw", |b| doubled_by_pixels(b, of, [2, 1]));
}

/// A draw of `size` pixels of the fragment function `of` names, by its fixture and its name.
fn doubled_by_pixels(
    b: &mut Bench<'_>,
    of: (&'static str, &str),
    size: [u32; 2],
) -> Result<(), Abort> {
    let library = b.library(of.0)?;
    let colors = [Some(ColorState::new(PixelFormat::RGBA32Uint))];
    let spec = RenderPipelineSpec::of(
        StageFunction::named("at_box"),
        Some(StageFunction::of(library, of.1)),
        &colors,
    );
    let target = b.target(&TargetSpec::read(PixelFormat::RGBA32Uint, size))?;
    let steps = vec![
        RenderStep::Pipeline(b.pipeline(BOXES, &spec)?),
        RenderStep::vertex_buffer(whole_box(b)?, 0),
        draw(PrimitiveType::TriangleStrip, 4),
    ];
    let color = PassColor::cleared(target, [0.0; 4]);
    b.render(&[RenderWork::Pass(
        RenderPass::clearing(vec![color]).drawing(steps),
    )])?;
    b.shows_texels("words", target, size, Element::U32, 4)
}

/// The box's vertex function, and `fragment` of this family's fixture.
fn functions<'a>(
    b: &mut Bench<'_>,
    fragment: &'a str,
) -> Result<(StageFunction<'a>, StageFunction<'a>), Abort> {
    let library = b.library(FIXTURE)?;
    Ok((
        StageFunction::named("at_box"),
        StageFunction::of(library, fragment),
    ))
}

fn whole_box(b: &mut Bench<'_>) -> Result<Handle, Abort> {
    b.floats(&[-1.0, -1.0, 1.0, 1.0, 0.5, 0.5, 0.0, 0.0])
}

fn short_groups(b: &mut Bench<'_>) {
    for threads in [20, 40, 63] {
        b.row(&format!("{threads}-threads"), |b| {
            let pipeline = b.kernel(FIXTURE, "cf_short_group")?;
            let rounds = b.words(&[3])?;
            let out = b.zeroed(4 * threads as usize)?;
            let counted = b.zeroed(16)?;
            b.render(&[dispatched(
                pipeline,
                vec![out, rounds, counted],
                threads,
                threads,
            )])?;
            let held = b.read(out, 4 * threads as usize)?;
            b.shows("words", held, Element::U32, threads);
            let sum = b.read(counted, 4)?;
            b.shows("threads-counted", sum, Element::U32, 1);
            Ok(())
        });
    }
}

fn left(b: &mut Bench<'_>) {
    b.row("a-kernel", |b| {
        let pipeline = b.kernel("shader_programs/loop_ladders", "ll_left")?;
        // Two hundred ends, and the rest run the loops out.
        let ends = [0, 1, 2, 3, 57, 102, 156, 199, 200, 4_000_000_000];
        let count = ends.len() as u32;
        let out = b.zeroed(4 * ends.len())?;
        let ends = b.words(&ends)?;
        let rounds = b.words(&[1; 24])?;
        b.render(&[dispatched(pipeline, vec![out, ends, rounds], count, count)])?;
        let words = b.read(out, 4 * count as usize)?;
        b.shows("words", words, Element::U32, count);
        Ok(())
    });
}

fn clamps(b: &mut Bench<'_>) {
    const SIZE: [u32; 2] = [64, 64];
    const LEVELS: u32 = 4;
    b.row("one-pass", |b| {
        let format = PixelFormat::RGBA8Unorm;
        let shape = TargetShape::chain(LEVELS);
        let leveled = b.target(&TargetSpec::read(format, [8, 8]).shaped(shape))?;
        let mut work = Vec::new();
        for level in 0..LEVELS {
            let color = PassColor::cleared(leveled, [f64::from(level) / 5.0, 1.0, 0.0, 1.0]);
            let color = color.placed(AttachmentPlace::level(level));
            work.push(RenderWork::Pass(RenderPass::clearing(vec![color])));
        }
        let target = b.target(&TargetSpec::read(format, SIZE))?;
        let colors = [Some(ColorState::new(format))];
        let (vertex, fragment) = functions(b, "cf_clamped")?;
        let spec = RenderPipelineSpec::of(vertex, Some(fragment), &colors);
        let mut sampler = SamplerSpec::new();
        sampler.mip_filter = SamplerMipFilter::Nearest;
        let sampler = b.sampler(&sampler)?;
        let mut steps = vec![
            RenderStep::Pipeline(b.pipeline(BOXES, &spec)?),
            RenderStep::vertex_buffer(whole_box(b)?, 0),
            RenderStep::FragmentTexture {
                texture: leveled,
                index: 0,
            },
        ];
        for at in 0..SIZE[0] * SIZE[1] {
            // Each its own, and none nearer than a quarter to the middle between two levels.
            let level = (at % LEVELS) as f32 + (at / LEVELS) as f32 / 4096.0;
            steps.extend([
                RenderStep::FragmentSamplerClamped {
                    sampler,
                    clamp: LodClamp::new(level, level),
                    index: 0,
                },
                RenderStep::Scissor(ScissorBox::new(
                    u64::from(at % SIZE[0]),
                    u64::from(at / SIZE[0]),
                    1,
                    1,
                )),
                draw(PrimitiveType::TriangleStrip, 4),
            ]);
        }
        let color = PassColor::cleared(target, [0.0; 4]);
        work.push(RenderWork::Pass(
            RenderPass::clearing(vec![color]).drawing(steps),
        ));
        b.render(&work)?;
        b.shows_texels("levels", target, SIZE, Element::U8, 4)
    });
}

fn levels(b: &mut Bench<'_>) {
    level_chains(b, "one-command-buffer", [2, 2], 2);
    level_chains(b, "nine-levels-each", [256, 1], 9);
}

/// 4,100 textures of `size` and `chain` levels, each written over its first texels at one of its
/// first two levels.
fn level_chains(b: &mut Bench<'_>, name: &str, size: [u32; 2], chain: u32) {
    const TEXTURES: u32 = 4100;
    b.row(name, |b| {
        let format = PixelFormat::R32Uint;
        let pipeline = b.kernel(FIXTURE, "cf_level")?;
        let spec = TargetSpec::read(format, size)
            .unrendered()
            .written()
            .shaped(TargetShape::chain(chain));
        // A texture's word at each 32 bytes, which every device binds a constant buffer at.
        let words: Vec<u32> = (0..TEXTURES)
            .flat_map(|at| [2 * at + at % 2, 0, 0, 0, 0, 0, 0, 0])
            .collect();
        let words = b.words(&words)?;
        let mut made = Vec::new();
        let mut work = Vec::new();
        for at in 0..TEXTURES {
            let texture = b.target(&spec)?;
            work.push(RenderWork::Dispatch(Dispatch {
                pipeline,
                buffers: vec![(words, 32 * u64::from(at))],
                textures: vec![texture],
                grid: [2, 2, 1],
                threads: [2, 2, 1],
            }));
            made.push(texture);
        }
        b.render(&work)?;
        for at in [0, 1, TEXTURES / 2, TEXTURES - 2, TEXTURES - 1] {
            let level = at % 2;
            // What the kernel's threads wrote, at most two texels a side.
            let size = TargetShape::level_size(size, level).map(|side| side.min(2));
            let place = (ReadAt::new(level, 0), Plane::Whole);
            let texels = b.texels_at(made[at as usize], place, size, Element::U32, 1)?;
            b.shows(&format!("texture-{at}"), texels, Element::U32, size[0]);
        }
        Ok(())
    });
}

fn matrices(b: &mut Bench<'_>) {
    b.row("one-simd-group", |b| {
        let of = StageFunction::named;
        let colors = [ColorState::new(PixelFormat::RGBA8Unorm)];
        let state = MeshPipelineSpec::new(of("cf_no_mesh"), of("cf_no_fragment"), &colors)
            .launched_by(of("cf_matrices"));
        let pipeline = b.mesh_pipeline_of(FIXTURE, &state)?;
        let held: Vec<f32> = (0u8..128).map(|at| f32::from(at % 11) - 4.0).collect();
        let held = b.floats(&held)?;
        let out = b.zeroed(256)?;
        let target = b.target(&TargetSpec::plain(PixelFormat::RGBA8Unorm, [4, 4]))?;
        let steps = vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::ObjectBuffer {
                buffer: held,
                offset: 0,
                index: 0,
            },
            RenderStep::ObjectBuffer {
                buffer: out,
                offset: 0,
                index: 1,
            },
            RenderStep::DrawObjectThreadgroups {
                groups: [1; 3],
                object: [32, 1, 1],
                mesh: [1; 3],
            },
        ];
        let color = PassColor::cleared(target, [0.0; 4]);
        b.render(&[RenderWork::Pass(
            RenderPass::clearing(vec![color]).drawing(steps),
        )])?;
        let product = b.read(out, 256)?;
        b.shows("product", product, Element::F32, 8);
        Ok(())
    });
}
