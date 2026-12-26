//! Programs Metal runs that the runtime refuses, most of them on some devices alone.
//!
//! - `commands-that-bind-forty-buffers`: an indirect command buffer whose commands bind twenty
//!   buffers for the vertex function and twenty for the fragment function, each at an offset of
//!   its own: more addresses than the 256 bytes of push constants a device may stop at.
//! - `commands-that-bind-fifteen-buffers`: the same of fifteen for the vertex function alone, more
//!   than the tokens a device may take in a command.
//! - `a-surface-drawn-and-read-in-one-pass`: a texture over a surface's one plane, rendered alone,
//!   beside a depth buffer and beside another colour, while a draw reads texels of it that no draw
//!   of the pass writes; and the same after another draw and a barrier of buffers.
//! - `two-planes-drawn-and-read-after-a-barrier`: that of a two-plane YCbCr texture.
//! - `simd-groups-that-end-short-beside-full-threadgroup-memory`: a kernel that adds over its SIMD
//!   group and holds Metal's whole 32 KiB of threadgroup memory, in threadgroups of 32, 20 and 48.
//! - `simd-groups-beside-threadgroup-memory-of-two-kinds`: the same where a threadgroup argument
//!   holds the last 16 bytes.
//! - `ten-bit-two-planes-cleared`: a pass that clears a surface of 10-bit luma and chroma planes.
//! - `extended-range-srgb-samples-resolved`: four samples a pixel of `BGR10_XR_sRGB`, resolved.
//! - `eight-colors-one-of-two-planes-drawn`: a pipeline state of eight colours, one of them held in
//!   two planes.
//!
//! # Why this family is safe
//!
//! Draws of at most four rectangles over targets of 16 by 8 pixels, and dispatches of at most 96 threads
//! without a loop; a clear of a target each in two. Every read and write is inside its texture or buffer.

use super::one_pass_limits::{boxed, read_left, FIXTURE as TEXELS, LEFT, RIGHT};
use crate::case::{Abort, PlaneTexture, SurfacePlane, SurfaceRoute, SurfaceTexture};
use crate::compute_pass::ComputeStep;
use crate::degradation::Degradation;
use crate::indirect_commands::{EncodedCommand, IcbDescriptor, RenderCommandStep};
use crate::render::{
    ColorState, PassColor, PassDepth, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    StepResource, TargetSpec,
};
use crate::scene::{Bench, Scene};
use crate::transcript::{Element, Value};
use metal2vulkan::metal::format::{YCbCrMatrix, YCbCrRange};
use metal2vulkan::metal::{
    BarrierScope, IndirectCommandType, PixelFormat, PrimitiveType, RenderStages, ResourceUsage,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("commands-that-bind-forty-buffers", |b| bound(b, true)),
        Scene::new("commands-that-bind-fifteen-buffers", |b| bound(b, false)),
        Scene::new("a-surface-drawn-and-read-in-one-pass", surface),
        Scene::new(
            "two-planes-drawn-and-read-after-a-barrier",
            planes_read_late,
        )
        .announcing(&[Degradation::PlaneSampleConversion]),
        Scene::new(
            "simd-groups-that-end-short-beside-full-threadgroup-memory",
            short_groups,
        ),
        Scene::new(
            "simd-groups-beside-threadgroup-memory-of-two-kinds",
            two_kinds,
        ),
        Scene::new("ten-bit-two-planes-cleared", ten_bits)
            .announcing(&[Degradation::PlaneSampleConversion]),
        Scene::new("extended-range-srgb-samples-resolved", resolved),
        Scene::new("eight-colors-one-of-two-planes-drawn", eight_drawn),
    ]
}

const FIXTURE: &str = "shader_programs/many_binds";
const SIZE: [u32; 2] = [16, 8];

/// Four commands that each bind twenty buffers for either function, or fifteen for the vertex one.
fn bound(b: &mut Bench<'_>, both: bool) {
    const COMMANDS: u32 = 4;
    const BUFFERS: u32 = 20;
    let (vertex, fragment, of_vertex) = match both {
        true => ("mb_column", "mb_words", BUFFERS),
        false => ("mb_column_of_fifteen", "mb_flat", 15),
    };
    const FORMAT: PixelFormat = PixelFormat::RG32Uint;
    /// The bytes between two binds of the words' buffer, which any Mac binds at.
    const SLOT: u64 = 256;
    for (name, ranges) in [
        ("in-one-execution", &[[0u64, 4]][..]),
        ("one-by-one", &[[0, 1], [1, 1], [2, 1], [3, 1]]),
    ] {
        b.row(name, |b| {
            // A bind's first word is its place, and its second the command's column.
            let slots = COMMANDS * 2 * BUFFERS;
            let words: Vec<u32> = (0..slots)
                .flat_map(|slot| {
                    let mut words = [0; SLOT as usize / 4];
                    words[..2].copy_from_slice(&[slot + 1, slot / (2 * BUFFERS)]);
                    words
                })
                .collect();
            let buffer = b.words(&words)?;
            let target = b.target(&TargetSpec::read(FORMAT, SIZE))?;
            let colors = [Some(ColorState::new(FORMAT))];
            let spec = RenderPipelineSpec::new(vertex, fragment, &colors);
            let pipeline = b.pipeline(FIXTURE, &spec.for_indirect_commands())?;
            let descriptor = IcbDescriptor {
                command_types: IndirectCommandType::DRAW,
                inherit_pipeline_state: true,
                inherit_buffers: false,
                max_vertex_buffer_bind_count: BUFFERS,
                max_fragment_buffer_bind_count: BUFFERS,
                ..IcbDescriptor::new()
            };
            let commands: Vec<EncodedCommand> = (0..COMMANDS)
                .map(|command| {
                    let first = u64::from(command * 2 * BUFFERS);
                    let bind = |at: u32| SLOT * (first + u64::from(at));
                    let of_vertex = (0..of_vertex).map(|index| RenderCommandStep::VertexBuffer {
                        buffer,
                        offset: bind(index),
                        index,
                    });
                    let of_fragment = (0..if both { BUFFERS } else { 0 }).map(|index| {
                        RenderCommandStep::FragmentBuffer {
                            buffer,
                            offset: bind(BUFFERS + index),
                            index,
                        }
                    });
                    EncodedCommand::Render(
                        of_vertex
                            .chain(of_fragment)
                            .chain([RenderCommandStep::Draw {
                                primitive: PrimitiveType::TriangleStrip,
                                first: 0,
                                count: 4,
                                instances: 1,
                                base_instance: 0,
                            }])
                            .collect(),
                    )
                })
                .collect();
            let commands = b.commands(&descriptor, &commands)?;
            let mut steps = vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::UseResourceInStages {
                    resource: StepResource::Buffer(buffer),
                    usage: ResourceUsage::READ,
                    stages: RenderStages::VERTEX | RenderStages::FRAGMENT,
                },
            ];
            steps.extend(
                ranges
                    .iter()
                    .map(|&[first, count]| RenderStep::ExecuteCommands {
                        commands,
                        first,
                        count,
                    }),
            );
            let color = PassColor::cleared(target, [9.0; 4]);
            b.render(&[RenderWork::Pass(
                RenderPass::clearing(vec![color]).drawing(steps),
            )])?;
            b.shows_texels("drawn", target, SIZE, Element::U32, 2)
        });
    }
}

fn surface(b: &mut Bench<'_>) {
    const DEPTH: PixelFormat = PixelFormat::Depth32Float;
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Beside {
        Nothing,
        Depth,
        Color,
    }
    let (vaapi, nvidia) = (SurfaceRoute::VaApi, SurfaceRoute::Nvidia);
    for (format, ostype, texel, route) in [
        (PixelFormat::BGRA8Unorm, *b"BGRA", 4, vaapi),
        (PixelFormat::RGBA16Float, *b"RGhA", 8, vaapi),
        (PixelFormat::BGRA8Unorm, *b"BGRA", 4, nvidia),
    ] {
        // A draw reads what no draw of its pass wrote, so what it reads is the same with a barrier
        // between the two draws, here one of buffers alone.
        for (name, beside, barrier) in [
            ("alone", Beside::Nothing, false),
            ("beside-a-depth", Beside::Depth, false),
            ("beside-a-color", Beside::Color, false),
            ("alone-after-a-barrier", Beside::Nothing, true),
            ("beside-a-depth-after-a-barrier", Beside::Depth, true),
            ("beside-a-color-after-a-barrier", Beside::Color, true),
        ] {
            b.row(&format!("{format:?}/{route:?}/{name}"), |b| {
                let bytes_per_row = 256;
                let target = b.surface_texture(&SurfaceTexture {
                    ostype,
                    planar: false,
                    planes: vec![SurfacePlane {
                        format,
                        size: SIZE,
                        texel,
                        offset: 0,
                        bytes_per_row,
                    }],
                    length: bytes_per_row * u64::from(SIZE[1]),
                    plane: 0,
                    route,
                    rendered: true,
                    viewed: false,
                })?;
                let one = [Some(ColorState::new(format))];
                let spec = RenderPipelineSpec::new("at_box", "at_color", &one);
                let mut filled = vec![RenderStep::Pipeline(b.pipeline(TEXELS, &spec)?)];
                filled.extend(boxed(b, LEFT, 0.5, [1.0, 0.0, 1.0, 1.0])?);
                let filled =
                    RenderPass::clearing(vec![PassColor::cleared(target, [0.0, 1.0, 0.0, 1.0])])
                        .drawing(filled);
                let mut colors = vec![PassColor::loaded(target)];
                if beside == Beside::Color {
                    let other = b.target(&TargetSpec::read(format, SIZE))?;
                    colors.push(PassColor::cleared(other, [0.0; 4]));
                }
                let depths = (beside == Beside::Depth).then_some(DEPTH);
                let formats = vec![format; colors.len()];
                let mut steps = Vec::new();
                if barrier {
                    steps.extend(drawn_before(b, &formats, depths)?);
                }
                steps.extend(read_left(b, target, &formats, depths)?);
                let mut pass = RenderPass::clearing(colors).drawing(steps);
                if beside == Beside::Depth {
                    let depth = b.target(&TargetSpec::plain(DEPTH, SIZE))?;
                    pass = pass.with_depth(PassDepth::cleared(depth, 1.0));
                }
                b.render(&[RenderWork::Pass(filled), RenderWork::Pass(pass)])?;
                let element = match texel {
                    4 => Element::U8,
                    _ => Element::F16,
                };
                b.shows_texels("drawn", target, SIZE, element, 4)
            });
        }
    }
}

/// A draw of the right half of a pass's targets of `formats`, in blue, and a barrier of buffers
/// alone.
fn drawn_before(
    b: &mut Bench<'_>,
    formats: &[PixelFormat],
    depth: Option<PixelFormat>,
) -> Result<Vec<RenderStep>, Abort> {
    let colors: Vec<_> = (formats.iter())
        .map(|&format| Some(ColorState::new(format)))
        .collect();
    let spec = RenderPipelineSpec::new("at_box", "at_color", &colors).depth_stencil(depth, None);
    let mut steps = vec![RenderStep::Pipeline(b.pipeline(TEXELS, &spec)?)];
    steps.extend(boxed(b, RIGHT, 0.5, [0.0, 0.0, 1.0, 1.0])?);
    steps.push(RenderStep::BarrierScope {
        scope: BarrierScope::BUFFERS,
        after: RenderStages::VERTEX,
        before: RenderStages::VERTEX,
    });
    Ok(steps)
}

/// The left half of the planes is white before the pass; the draw before the barrier covers the
/// right one, as does the draw that reads the left one.
fn planes_read_late(b: &mut Bench<'_>) {
    const FORMAT: PixelFormat = PixelFormat::RGB84202P;
    /// Bytes between the rows of either plane.
    const PITCH: u32 = 64;
    b.row("white", |b| {
        let luma = PITCH * SIZE[1];
        let codes: Vec<u8> = (0..luma + luma / 2)
            .map(|at| match (at < luma, at % PITCH) {
                (true, 0..8) => 255,
                (true, _) => 0,
                (false, _) => 128,
            })
            .collect();
        let bytes = b.buffer(&codes)?;
        let target = b.plane_target(
            bytes,
            &PlaneTexture {
                ostype: Some(*b"420f"),
                format: FORMAT.as_raw(),
                size: SIZE,
                plane: 0,
                planes: [(0, u64::from(PITCH)), (u64::from(luma), u64::from(PITCH))],
                conversion: Some((YCbCrRange::Full, YCbCrMatrix::Bt601)),
            },
        )?;
        let mut steps = drawn_before(b, &[FORMAT], None)?;
        steps.extend(read_left(b, target, &[FORMAT], None)?);
        let pass = RenderPass::clearing(vec![PassColor::loaded(target)]).drawing(steps);
        b.render(&[RenderWork::Pass(pass)])?;
        b.shows_surface("codes", target, PITCH)
    });
}

fn short_groups(b: &mut Bench<'_>) {
    for size in [32, 20, 48] {
        b.row(&format!("threadgroups-of-{size}"), |b| {
            summed(b, "mb_summed", size, None)
        });
    }
}

fn two_kinds(b: &mut Bench<'_>) {
    for size in [32, 20, 64] {
        b.row(&format!("threadgroups-of-{size}"), |b| {
            summed(b, "mb_summed_beside", size, Some(16))
        });
    }
}

/// What `entry` writes in two threadgroups of `size` threads, with `beside` bytes of a threadgroup
/// argument.
fn summed(b: &mut Bench<'_>, entry: &str, size: u32, beside: Option<u32>) -> Result<(), Abort> {
    let length = 32 * size as usize;
    let into = b.zeroed(length)?;
    let mut steps = vec![
        ComputeStep::Pipeline(b.kernel(FIXTURE, entry)?),
        ComputeStep::Buffer {
            buffer: into,
            offset: 0,
            index: 0,
        },
    ];
    steps.extend(beside.map(|length| ComputeStep::ThreadgroupMemory { length, index: 0 }));
    steps.push(ComputeStep::DispatchThreadgroups {
        groups: [2, 1, 1],
        threads: [size, 1, 1],
    });
    b.compute(&steps)?;
    let words = b.read(into, length)?;
    b.shows("words", words, Element::U32, 4);
    Ok(())
}

fn ten_bits(b: &mut Bench<'_>) {
    /// Bytes between the rows of either plane.
    const PITCH: u32 = 64;
    b.row("black", |b| {
        let luma = PITCH * SIZE[1];
        let bytes = b.zeroed((luma + luma / 2) as usize)?;
        let target = b.plane_target(
            bytes,
            &PlaneTexture {
                ostype: Some(*b"xf20"),
                format: PixelFormat::RGB104202P.as_raw(),
                size: SIZE,
                plane: 0,
                planes: [(0, u64::from(PITCH)), (u64::from(luma), u64::from(PITCH))],
                conversion: Some((YCbCrRange::Full, YCbCrMatrix::Bt601)),
            },
        )?;
        let color = PassColor::cleared(target, [0.0, 0.0, 0.0, 1.0]);
        b.render(&[RenderWork::Pass(RenderPass::clearing(vec![color]))])?;
        b.shows_surface("codes", target, PITCH)
    });
}

fn resolved(b: &mut Bench<'_>) {
    const FORMAT: PixelFormat = PixelFormat::BGR10XRSRGB;
    b.row("cleared", |b| {
        let samples = b.target(&TargetSpec::plain(FORMAT, SIZE).multisampled(4))?;
        let target = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let color = PassColor::cleared(samples, [0.0, 1.0, 0.0, 1.0]).resolving(target);
        b.render(&[RenderWork::Pass(RenderPass::clearing(vec![color]))])?;
        b.shows_texels("codes", target, SIZE, Element::U32, 1)
    });
}

fn eight_drawn(b: &mut Bench<'_>) {
    b.row("a-state", |b| {
        let colors: Vec<_> = (0..8)
            .map(|at| match at {
                0 => PixelFormat::RGB10A82PXR10,
                _ => PixelFormat::RGBA16Float,
            })
            .map(|format| Some(ColorState::new(format)))
            .collect();
        let spec = RenderPipelineSpec::new("at_box", "at_color", &colors);
        b.pipeline(TEXELS, &spec)?;
        b.shows_value("made", Value::Bool(true));
        Ok(())
    });
}
