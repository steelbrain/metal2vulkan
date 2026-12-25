//! Forms of Metal that need no query and that fewer programs use.
//!
//! - `resources-bound-at-program-scope`: MSL 3.2's textures, samplers, texture buffer, argument
//!   buffer and threadgroup memory named at program scope, read and written by kernels, by a
//!   function of a kernel's kept out of line, and by the two functions of a draw.
//! - `depth-resolved-into-textures-no-pass-renders`: the depth, the stencil and both of a pass of four
//!   samples resolved into textures made for shader reads alone, beside a colour of the same pass.
//! - `ragged-grid-over-full-threadgroup-memory`: a kernel whose threadgroup array is Metal's 32 KiB
//!   and whose barriers lie in a loop, over grids that are no whole number of threadgroups.
//! - `private-array-past-the-floor-counted-in-a-buffer`: a kernel whose threads each keep 36 KiB,
//!   dispatched with the counts in its call and with them in a buffer.
//! - `offsets-read-from-a-buffer-past-a-branch`: `interpolate_at_offset` on one side of a branch,
//!   behind a discard and in a loop.
//!
//! Every texel, word, depth and rounded offset is exact, so no answer rests on how a GPU rounds.
//!
//! # Why this family is safe
//!
//! The kernels run at most 100 threads, each loop has a fixed bound (6 rounds, 4 rounds, or the 9,216
//! words of a thread's own array), every index lies inside its buffer, and the counts a buffer holds
//! are the case's own. The draws are rectangles over targets of at most 32 by 16 pixels.

use super::frame_steps::{at_depth, CORNERS};
use super::surface_composites::{FIXTURE, FORMAT, SIZE};
use crate::case::{Abort, ArgumentSlot, Handle, SamplerSpec};
use crate::compute_pass::{ComputeStep, PassResource, USAGE_READ};
use crate::degradation::Degradation;
use crate::render::{
    ColorState, PassColor, PassDepth, PassStencil, Plane, ReadAt, RenderPass, RenderPipelineSpec,
    RenderStep, RenderWork, ScissorBox, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::texture::{TextureRequest, Upload};
use crate::transcript::Element;
use crate::values::StoreAction;
use metal2vulkan::metal::state::DepthStencilDescriptor;
use metal2vulkan::metal::{
    CompareFunction, PixelFormat, PrimitiveType, SamplerAddressMode, StencilOperation,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        // A sampler the program binds, in a slot or in an argument buffer, may take pixel
        // coordinates for all the shader knows.
        Scene::new("resources-bound-at-program-scope", at_program_scope).announcing(&[
            Degradation::PixelSamplerScaling,
            Degradation::ArgumentPixelSamplerScaling,
        ]),
        Scene::new("depth-resolved-into-textures-no-pass-renders", resolved),
        Scene::new("ragged-grid-over-full-threadgroup-memory", ragged),
        Scene::new(
            "private-array-past-the-floor-counted-in-a-buffer",
            counted_in_a_buffer,
        ),
        Scene::new("offsets-read-from-a-buffer-past-a-branch", offsets).announcing(&[
            Degradation::DeviceInterpolation,
            Degradation::ExtrapolatedInterpolation,
        ]),
    ]
}

/// The side of every picture a program-scope name is bound to, in texels, and the threads that read
/// one.
const SIDE: u32 = 4;
const THREADS: u32 = SIDE * SIDE;

/// A picture of `SIDE` by `SIDE` texels, texel (x, y) of it `(from + x, y, from, 1)`.
fn picture(b: &mut Bench<'_>, from: u8) -> Result<Handle, Abort> {
    let mut texels = Vec::new();
    for y in 0..SIDE {
        for x in 0..SIDE {
            for value in [f32::from(from) + x as f32, y as f32, f32::from(from), 1.0] {
                texels.extend(value.to_le_bytes());
            }
        }
    }
    let uploads = [Upload::level_0([SIDE; 2], SIDE * 16, SIDE, &texels)];
    let format = PixelFormat::RGBA32Float.as_raw();
    b.texture(&TextureRequest::read_2d(format, SIDE, SIDE).loaded(&uploads))
}

/// A sampler whose coordinates past the edge take `mode`.
fn sampler(b: &mut Bench<'_>, mode: SamplerAddressMode) -> Result<Handle, Abort> {
    b.sampler(&SamplerSpec::new().addressed(mode))
}

fn at_program_scope(b: &mut Bench<'_>) {
    const RESOURCES: &str = "program_scope_resources";
    /// The rows that write four floats a thread, and the textures and samplers each binds from
    /// index 0.
    const READS: [(&str, &str, [bool; 3], bool, bool); 6] = [
        (
            "texture-and-sampler",
            "psr_sampled",
            [true, false, false],
            true,
            false,
        ),
        (
            "arrays-chosen-by-the-thread",
            "psr_chosen",
            [false, true, true],
            false,
            true,
        ),
        (
            "array-at-a-constant",
            "psr_second",
            [false, true, true],
            false,
            false,
        ),
        (
            "array-copied",
            "psr_copied",
            [false, true, true],
            false,
            false,
        ),
        (
            "beside-a-parameter",
            "psr_beside",
            [true, false, false],
            false,
            false,
        ),
        (
            "from-a-function-out-of-line",
            "psr_told",
            [true, true, true],
            true,
            false,
        ),
    ];
    for (name, entry, pictures, one, two) in READS {
        b.row(name, |b| {
            let mut steps = vec![ComputeStep::Pipeline(b.kernel(RESOURCES, entry)?)];
            for ((index, from), bound) in (0..).zip([0, 20, 40]).zip(pictures) {
                if bound {
                    let texture = picture(b, from)?;
                    steps.push(ComputeStep::Texture { texture, index });
                }
            }
            for (index, mode, bound) in [
                (0, SamplerAddressMode::ClampToEdge, one),
                (1, SamplerAddressMode::ClampToEdge, two),
                (2, SamplerAddressMode::Repeat, two),
            ] {
                if bound {
                    let sampler = sampler(b, mode)?;
                    steps.push(ComputeStep::Sampler { sampler, index });
                }
            }
            shows_floats(b, steps)
        });
    }
    b.row("texture-written", |b| {
        let format = PixelFormat::RGBA32Float;
        let texture = b.target(&TargetSpec::read(format, [SIDE; 2]).unrendered().written())?;
        let kernel = b.kernel(RESOURCES, "psr_written")?;
        b.compute(&[
            ComputeStep::Pipeline(kernel),
            ComputeStep::Texture { texture, index: 3 },
            ComputeStep::DispatchThreads {
                grid: [SIDE, SIDE, 1],
                threads: [SIDE, 1, 1],
            },
        ])?;
        b.shows_texels("texels", texture, [SIDE; 2], Element::F32, 4)
    });
    b.row("argument-buffer", |b| {
        let texture = picture(b, 60)?;
        let sampler = b.sampler(&SamplerSpec::new().for_argument_buffer())?;
        let slots = [
            ArgumentSlot::Texture(texture),
            ArgumentSlot::Sampler(sampler),
        ];
        let buffer = b.arguments(&slots)?;
        let steps = vec![
            ComputeStep::Pipeline(b.kernel(RESOURCES, "psr_held")?),
            ComputeStep::UseResource {
                resource: PassResource::Texture(texture),
                usage: USAGE_READ,
            },
            ComputeStep::Buffer {
                buffer,
                offset: 0,
                index: 1,
            },
        ];
        shows_floats(b, steps)
    });
    b.row("texture-buffer", |b| {
        let texels: Vec<f32> = (0..4 * THREADS).map(|n| n as f32).collect();
        let buffer = b.floats(&texels)?;
        let format = PixelFormat::RGBA32Float.as_raw();
        let bytes = u64::from(THREADS) * 16;
        let request = TextureRequest::texel_buffer(format, THREADS, buffer, 0, bytes);
        let steps = vec![
            ComputeStep::Pipeline(b.kernel(RESOURCES, "psr_from_buffer")?),
            ComputeStep::Texture {
                texture: b.texture(&request)?,
                index: 4,
            },
        ];
        shows_floats(b, steps)
    });
    b.row("threadgroup-memory", |b| {
        let into = b.zeroed(THREADS as usize * 4)?;
        let kernel = b.kernel(RESOURCES, "psr_exchanged")?;
        b.compute(&[
            ComputeStep::Pipeline(kernel),
            ComputeStep::Buffer {
                buffer: into,
                offset: 0,
                index: 0,
            },
            ComputeStep::ThreadgroupMemory {
                length: 32,
                index: 0,
            },
            ComputeStep::DispatchThreadgroups {
                groups: [2, 1, 1],
                threads: [8, 1, 1],
            },
        ])?;
        let words = b.read(into, THREADS as usize * 4)?;
        b.shows("words", words, Element::U32, 8);
        Ok(())
    });
    b.row("both-functions-of-a-draw", |b| {
        let format = PixelFormat::RGBA32Float;
        let screen = b.target(&TargetSpec::read(format, SIZE))?;
        let colors = [Some(ColorState::new(format))];
        let spec = RenderPipelineSpec::new("psr_vertex", "psr_fragment", &colors);
        let pipeline = b.pipeline(RESOURCES, &spec)?;
        let texture = picture(b, 0)?;
        let steps = vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::VertexTexture { texture, index: 0 },
            RenderStep::FragmentTexture { texture, index: 0 },
            RenderStep::FragmentSampler {
                sampler: sampler(b, SamplerAddressMode::Repeat)?,
                index: 0,
            },
            draw(PrimitiveType::Triangle, 6),
        ];
        let clear = PassColor::cleared(screen, [0.0; 4]);
        b.render(&[RenderWork::Pass(
            RenderPass::clearing(vec![clear]).drawing(steps),
        )])?;
        b.shows_texels("texels", screen, SIZE, Element::F32, 4)
    });
}

/// Runs `steps` and a dispatch of a thread a texel of a picture, and emits the four floats each
/// writes to buffer 0.
fn shows_floats(b: &mut Bench<'_>, mut steps: Vec<ComputeStep>) -> Result<(), Abort> {
    let length = THREADS as usize * 16;
    let into = b.zeroed(length)?;
    steps.extend([
        ComputeStep::Buffer {
            buffer: into,
            offset: 0,
            index: 0,
        },
        ComputeStep::DispatchThreads {
            grid: [THREADS, 1, 1],
            threads: [THREADS, 1, 1],
        },
    ]);
    b.compute(&steps)?;
    let floats = b.read(into, length)?;
    b.shows("floats", floats, Element::F32, SIDE * 4);
    Ok(())
}

fn resolved(b: &mut Bench<'_>) {
    const DRAWN: ScissorBox = ScissorBox::new(3, 2, 15, 9);
    let both = PixelFormat::Depth32FloatStencil8;
    for (name, format, depth, stencil) in [
        ("depth", PixelFormat::Depth32Float, true, false),
        ("stencil", PixelFormat::Stencil8, false, true),
        ("both", both, true, true),
        ("depth-of-both", both, true, false),
    ] {
        b.row(name, |b| {
            let samples = TargetSpec::plain(FORMAT, SIZE).multisampled(4);
            let drawn = b.target(&samples)?;
            let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
            let tested = b.target(&TargetSpec::plain(format, SIZE).multisampled(4))?;
            let into = b.target(&TargetSpec::read(format, SIZE).unrendered())?;
            let colors = [Some(ColorState::new(FORMAT))];
            let spec = RenderPipelineSpec::new("tob_rect", "tob_solid", &colors)
                .multisampled(4)
                .depth_stencil(
                    (depth || format == both).then_some(format),
                    (stencil || format == both).then_some(format),
                );
            let pipeline = b.pipeline(FIXTURE, &spec)?;
            let mut state = DepthStencilDescriptor::default();
            state.depth_write_enabled = depth;
            state.depth_compare_function = CompareFunction::Always;
            if stencil || format == both {
                for face in [&mut state.front_face_stencil, &mut state.back_face_stencil] {
                    face.depth_stencil_pass_operation = StencilOperation::Replace;
                }
            }
            let state = b.depth_state(&state)?;
            let corners = b.floats(&CORNERS)?;
            let red = b.floats(&[1.0, 0.0, 0.0, 1.0])?;
            let mut color = PassColor::cleared(drawn, [0.0, 0.0, 1.0, 1.0])
                .stored(StoreAction::MultisampleResolve);
            color.resolve = Some(screen);
            let mut pass = RenderPass::clearing(vec![color]);
            if depth || format == both {
                let mut attachment = PassDepth::cleared(tested, 0.75);
                if depth {
                    attachment = attachment.stored(StoreAction::MultisampleResolve);
                    attachment.resolve = Some(into);
                }
                pass = pass.with_depth(attachment);
            }
            if stencil || format == both {
                let mut attachment = PassStencil::cleared(tested, 0x15);
                match stencil {
                    true => {
                        attachment = attachment.stored(StoreAction::MultisampleResolve);
                        attachment.resolve = Some(into);
                    }
                    // Beside a depth that resolves, a stencil that stores is not allowed.
                    false => attachment = attachment.stored(StoreAction::DontCare),
                }
                pass = pass.with_stencil(attachment);
            }
            b.render(&[RenderWork::Pass(pass.drawing(vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::DepthStencilState(state),
                RenderStep::StencilReference(0x69),
                RenderStep::vertex_buffer(corners, 0),
                RenderStep::fragment_buffer(red, 0),
                RenderStep::Scissor(DRAWN),
                at_depth(0.25),
                draw(PrimitiveType::Triangle, 6),
            ]))])?;
            b.shows_texels("screen", screen, SIZE, Element::U8, 4)?;
            if depth {
                let place = (ReadAt::BASE, Plane::Depth);
                let texels = b.texels_at(into, place, SIZE, Element::F32, 1)?;
                b.shows("depth", texels, Element::F32, SIZE[0]);
            }
            if stencil {
                let place = (ReadAt::BASE, Plane::Stencil);
                let texels = b.texels_at(into, place, SIZE, Element::U8, 1)?;
                b.shows("stencil", texels, Element::U8, SIZE[0]);
            }
            Ok(())
        });
    }
}

fn ragged(b: &mut Bench<'_>) {
    for threads in [64, 100, 37] {
        b.row(&format!("{threads}-threads-of-64"), |b| {
            let length = threads as usize * 4;
            let into = b.zeroed(length)?;
            let kernel = b.kernel("threadgroup_scan_full", "threadgroup_scan_full")?;
            b.compute(&[
                ComputeStep::Pipeline(kernel),
                ComputeStep::Buffer {
                    buffer: into,
                    offset: 0,
                    index: 0,
                },
                ComputeStep::DispatchThreads {
                    grid: [threads, 1, 1],
                    threads: [64, 1, 1],
                },
            ])?;
            let words = b.read(into, length)?;
            b.shows("words", words, Element::U32, threads);
            Ok(())
        });
    }
}

fn counted_in_a_buffer(b: &mut Bench<'_>) {
    const GROUPS: [u32; 3] = [2, 1, 1];
    const GROUP: [u32; 3] = [4, 1, 1];
    for (name, in_a_buffer) in [("in-the-call", false), ("in-a-buffer", true)] {
        b.row(name, |b| {
            let into = b.zeroed(32)?;
            let kernel = b.kernel("kernel_private_and_static_memory", "private_past_the_floor")?;
            let dispatch = match in_a_buffer {
                false => ComputeStep::DispatchThreadgroups {
                    groups: GROUPS,
                    threads: GROUP,
                },
                true => ComputeStep::DispatchThreadgroupsIndirect {
                    buffer: b.words(&GROUPS)?,
                    offset: 0,
                    threads: GROUP,
                },
            };
            b.compute(&[
                ComputeStep::Pipeline(kernel),
                ComputeStep::Buffer {
                    buffer: into,
                    offset: 0,
                    index: 0,
                },
                dispatch,
            ])?;
            let words = b.read(into, 32)?;
            b.shows("words", words, Element::U32, 8);
            Ok(())
        });
    }
}

fn offsets(b: &mut Bench<'_>) {
    /// Whole sixteenths of a pixel, inside it.
    const OFFSETS: [[f32; 2]; 4] = [[0.25, 0.75], [0.875, 0.125], [0.0, 0.9375], [0.5, 0.5]];
    const SCREEN: [u32; 2] = [8, 8];
    for (name, fragment) in [
        ("in-a-branch", "iro_in_a_branch"),
        ("after-a-discard", "iro_after_a_discard"),
        ("in-a-loop", "iro_in_a_loop"),
    ] {
        b.row(name, |b| {
            let format = PixelFormat::RGBA32Float;
            let screen = b.target(&TargetSpec::read(format, SCREEN))?;
            let colors = [Some(ColorState::new(format))];
            let spec = RenderPipelineSpec::new("iro_place", fragment, &colors);
            let pipeline = b.pipeline("interpolant_run_time_offsets", &spec)?;
            let size = b.floats(&SCREEN.map(|side| side as f32))?;
            let offsets = b.floats(OFFSETS.as_flattened())?;
            let clear = PassColor::cleared(screen, [-1.0; 4]);
            let pass = RenderPass::clearing(vec![clear]).drawing(vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::vertex_buffer(size, 0),
                RenderStep::fragment_buffer(offsets, 0),
                draw(PrimitiveType::Triangle, 6),
            ]);
            b.render(&[RenderWork::Pass(pass)])?;
            b.shows_texels("texels", screen, SCREEN, Element::F32, 4)
        });
    }
}
