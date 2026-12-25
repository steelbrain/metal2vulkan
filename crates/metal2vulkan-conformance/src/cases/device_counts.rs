//! Programs within Metal's own limits and past a limit of one of our Vulkan devices.
//!
//! - `mesh-layers-past-eight`: a mesh function that chooses among twelve layers.
//! - `vertex-layers-past-a-thousand`: a vertex function that chooses among 1,100.
//! - `samplers-past-four-thousand`: 4,200 sampler states, no two alike, the last ones drawn with.
//! - `texels-past-two-to-the-27th`: a texture buffer of 134,221,824 texels, its last ones written.
//! - `varyings-of-120-components`: thirty vectors from a vertex to a fragment function, where Metal
//!   passes at most 124 components.
//! - `private-memory-of-object-and-mesh-functions`: 20 KiB a thread, and 30 KiB of threadgroup
//!   memory of a mesh function.
//! - `commands-of-fourteen-buffers`: an indirect draw whose vertex function reads each.
//! - `sampler-bias-past-fifteen`: a `constexpr sampler`'s level bias of -15.5, read where the level
//!   is 0 without it and where it is 2. The level read is the device's own: 2 there on an M3 Max.
//! - `instances-stepped-past-two-to-the-28th`: a vertex attribute fetched once for 300,000,000
//!   instances, of which four are drawn.
//!
//! Every value drawn or stored is an integer.
//!
//! # Why this family is safe
//!
//! Each program stays within the limits Apple's feature table gives every Mac. The one large buffer
//! holds 128 MiB, and a kernel writes four of its bytes.

use super::frame_steps::over_words;
use crate::case::{Abort, Handle, SamplerSpec, STAGE_VERTEX};
use crate::degradation::Degradation;
use crate::indirect_commands::{EncodedCommand, IcbDescriptor, RenderCommandStep};
use crate::render::{
    AttachmentPlace, ColorState, MeshPipelineSpec, PassColor, Plane, ReadAt, RenderPass,
    RenderPipelineSpec, RenderStep, RenderWork, ScissorBox, StageFunction, TargetShape, TargetSpec,
    VertexAttribute, VertexBufferLayout, VertexLayout,
};
use crate::scene::{draw, Bench, Scene};
use crate::texture::TextureRequest;
use crate::transcript::Element;
use metal2vulkan::metal::{
    IndirectCommandType, PixelFormat, PrimitiveTopologyClass, PrimitiveType, SamplerMipFilter,
    TextureUsage, VertexFormat, VertexStepFunction,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("mesh-layers-past-eight", mesh_layers),
        Scene::new("vertex-layers-past-a-thousand", vertex_layers),
        Scene::new("samplers-past-four-thousand", samplers)
            .announcing(&[Degradation::PixelSamplerScaling]),
        Scene::new("texels-past-two-to-the-27th", texels),
        Scene::new("varyings-of-120-components", varyings),
        Scene::new("private-memory-of-object-and-mesh-functions", memory)
            .announcing(&[Degradation::FunctionStorageAssumed]),
        Scene::new("commands-of-fourteen-buffers", many_buffers),
        Scene::new("sampler-bias-past-fifteen", wide_bias),
        Scene::new("instances-stepped-past-two-to-the-28th", long_steps),
    ]
}

const FIXTURE: &str = "shader_programs/device_counts";
/// The vertex function that draws one box, and the functions of the two last cases.
const BOXES: &str = "shader_programs/attachment_texels";
const ENDS: &str = "shader_programs/device_ends";
const LAYERS: PixelFormat = PixelFormat::RGBA16Uint;
const TRIANGLE: PrimitiveType = PrimitiveType::Triangle;

fn whole(pass: RenderPass) -> RenderWork {
    RenderWork::Pass(pass)
}

/// The texels of `slices` of `target`, a site each.
fn shows_slices(
    b: &mut Bench<'_>,
    target: Handle,
    size: [u32; 2],
    slices: &[u32],
) -> Result<(), Abort> {
    for &slice in slices {
        let place = (ReadAt::new(0, slice), Plane::Whole);
        let texels = b.texels_at(target, place, size, Element::U16, 4)?;
        b.shows(&format!("layer-{slice}"), texels, Element::U16, 4 * size[0]);
    }
    Ok(())
}

fn mesh_layers(b: &mut Bench<'_>) {
    const COUNT: u32 = 12;
    const SIZE: [u32; 2] = [4, 4];
    b.row("a-draw", |b| {
        let of = StageFunction::named;
        let colors = [ColorState::new(LAYERS)];
        let state = MeshPipelineSpec::new(of("dc_layer_mesh"), of("dc_layer"), &colors);
        let pipeline = b.mesh_pipeline_of(FIXTURE, &state)?;
        let shape = TargetShape::array(COUNT);
        let target = b.target(&TargetSpec::read(LAYERS, SIZE).shaped(shape))?;
        let color = PassColor::cleared(target, [0.0; 4]);
        b.render(&[whole(
            RenderPass::clearing(vec![color])
                .layered(COUNT)
                .drawing(vec![
                    RenderStep::Pipeline(pipeline),
                    RenderStep::DrawMeshThreadgroups {
                        groups: [COUNT, 1, 1],
                        mesh: [1; 3],
                    },
                ]),
        )])?;
        shows_slices(b, target, SIZE, &(0..COUNT).collect::<Vec<u32>>())
    });
}

fn vertex_layers(b: &mut Bench<'_>) {
    const COUNT: u32 = 1100;
    const SIZE: [u32; 2] = [1, 1];
    b.row("a-draw", |b| {
        let colors = [Some(ColorState::new(LAYERS))];
        let spec = RenderPipelineSpec::new("dc_layer_vertex", "dc_layer", &colors)
            .topology_class(PrimitiveTopologyClass::Triangle);
        let pipeline = b.pipeline(FIXTURE, &spec)?;
        let shape = TargetShape::array(COUNT);
        let target = b.target(&TargetSpec::read(LAYERS, SIZE).shaped(shape))?;
        let color = PassColor::cleared(target, [0.0; 4]);
        b.render(&[whole(
            RenderPass::clearing(vec![color])
                .layered(COUNT)
                .drawing(vec![
                    RenderStep::Pipeline(pipeline),
                    RenderStep::Draw {
                        primitive: TRIANGLE,
                        first: 0,
                        count: 3,
                        instances: COUNT,
                    },
                ]),
        )])?;
        shows_slices(b, target, SIZE, &[0, 1, 255, 256, 1023, 1024, COUNT - 1])
    });
}

fn samplers(b: &mut Bench<'_>) {
    const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
    const SIZE: [u32; 2] = [8, 1];
    const COUNT: u32 = 4200;
    const LEVELS: u32 = 4;
    b.row("one-pass", |b| {
        let shape = TargetShape::chain(LEVELS);
        let leveled = b.target(&TargetSpec::read(FORMAT, [8, 8]).shaped(shape))?;
        let mut work = Vec::new();
        for level in 0..LEVELS {
            let color = PassColor::cleared(leveled, [f64::from(level) / 5.0, 1.0, 0.0, 1.0]);
            let color = color.placed(AttachmentPlace::level(level));
            work.push(whole(RenderPass::clearing(vec![color])));
        }
        let mut held = Vec::new();
        for at in 0..COUNT {
            // Each its own, and none nearer than a quarter to the middle between two levels.
            let level = (at % LEVELS) as f32 + (at / LEVELS) as f32 / 8192.0;
            let mut sampler = SamplerSpec::new();
            sampler.mip_filter = SamplerMipFilter::Nearest;
            sampler.lod_min_clamp = level;
            sampler.lod_max_clamp = level;
            held.push(b.sampler(&sampler)?);
        }
        let colors = [Some(ColorState::new(FORMAT))];
        let sampled = b.library("shader_programs/counted_forms")?;
        let spec = RenderPipelineSpec::of(
            StageFunction::named("at_box"),
            Some(StageFunction::of(sampled, "cf_clamped")),
            &colors,
        );
        let target = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let mut steps = vec![
            RenderStep::Pipeline(b.pipeline(BOXES, &spec)?),
            RenderStep::vertex_buffer(b.floats(&[-1.0, -1.0, 1.0, 1.0, 0.5, 0.5, 0.0, 0.0])?, 0),
            RenderStep::FragmentTexture {
                texture: leveled,
                index: 0,
            },
        ];
        // The first four of them, and the last four.
        for x in 0..SIZE[0] {
            let at = match x < 4 {
                true => x,
                false => COUNT - SIZE[0] + x,
            };
            steps.extend([
                RenderStep::FragmentSampler {
                    sampler: held[at as usize],
                    index: 0,
                },
                RenderStep::Scissor(ScissorBox::new(u64::from(x), 0, 1, 1)),
                draw(PrimitiveType::TriangleStrip, 4),
            ]);
        }
        let color = PassColor::cleared(target, [0.0; 4]);
        work.push(whole(RenderPass::clearing(vec![color]).drawing(steps)));
        b.render(&work)?;
        b.shows_texels("levels", target, SIZE, Element::U8, 4)
    });
}

fn texels(b: &mut Bench<'_>) {
    const COUNT: u32 = (1 << 27) + 4096;
    const SHOWN: u32 = 16;
    b.row("a-kernel-writes", |b| {
        let texels = b.private(COUNT as usize)?;
        let format = PixelFormat::R8Uint.as_raw();
        let mut request = TextureRequest::texel_buffer(format, COUNT, texels, 0, u64::from(COUNT));
        request.usage = TextureUsage::SHADER_WRITE;
        request.private = true;
        let texture = b.texture(&request)?;
        let places = b.words(&[COUNT - 16, COUNT - 11, COUNT - 2, COUNT - 1])?;
        let width = b.zeroed(4)?;
        let shown = b.zeroed(SHOWN as usize)?;
        let mut kernel = over_words(
            b.kernel(FIXTURE, "dc_texels")?,
            vec![(places, 0), (width, 0)],
            4,
        );
        if let RenderWork::Dispatch(dispatch) = &mut kernel {
            dispatch.textures.push(texture);
        }
        let last = u64::from(COUNT - SHOWN);
        b.render(&[
            RenderWork::FillBuffer {
                buffer: texels,
                offset: last,
                length: u64::from(SHOWN),
                value: 0xee,
            },
            kernel,
            RenderWork::CopyBuffer {
                from: texels,
                from_offset: last,
                into: shown,
                into_offset: 0,
                length: u64::from(SHOWN),
            },
        ])?;
        let width = b.read(width, 4)?;
        b.shows("width", width, Element::U32, 1);
        let shown = b.read(shown, SHOWN as usize)?;
        b.shows("last", shown, Element::U8, SHOWN);
        Ok(())
    });
}

fn varyings(b: &mut Bench<'_>) {
    const FORMAT: PixelFormat = PixelFormat::RGBA32Float;
    const SIZE: [u32; 2] = [4, 4];
    b.row("a-draw", |b| {
        let colors = [Some(ColorState::new(FORMAT))];
        let spec = RenderPipelineSpec::new("dc_wide_vertex", "dc_wide", &colors);
        let pipeline = b.pipeline(FIXTURE, &spec)?;
        let held: Vec<f32> = (0u16..120).map(|at| f32::from(at * 7 % 41)).collect();
        let target = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let steps = vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::vertex_buffer(b.floats(&held)?, 0),
            draw(TRIANGLE, 3),
        ];
        let color = PassColor::cleared(target, [0.0; 4]);
        b.render(&[whole(RenderPass::clearing(vec![color]).drawing(steps))])?;
        b.shows_texels("sums", target, SIZE, Element::F32, 4)
    });
}

fn memory(b: &mut Bench<'_>) {
    const FORMAT: PixelFormat = PixelFormat::RGBA8Uint;
    for (name, object, mesh) in [
        (
            "an-object-function",
            Some("dc_private_object"),
            "dc_no_mesh",
        ),
        ("a-mesh-function", None, "dc_private_mesh"),
        (
            "threadgroup-memory-of-a-mesh-function",
            None,
            "dc_shared_mesh",
        ),
    ] {
        b.row(name, |b| {
            let of = StageFunction::named;
            let colors = [ColorState::new(FORMAT)];
            let mut state = MeshPipelineSpec::new(of(mesh), of("dc_layer"), &colors);
            if let Some(object) = object {
                state = state.launched_by(of(object));
            }
            let pipeline = b.mesh_pipeline_of(FIXTURE, &state)?;
            let seed = b.words(&[12345])?;
            let out = b.zeroed(16)?;
            let target = b.target(&TargetSpec::plain(FORMAT, [4, 4]))?;
            let mut steps = vec![RenderStep::Pipeline(pipeline)];
            for (buffer, index) in [(seed, 0), (out, 1)] {
                steps.push(match object {
                    Some(_) => RenderStep::ObjectBuffer {
                        buffer,
                        offset: 0,
                        index,
                    },
                    None => RenderStep::MeshBuffer {
                        buffer,
                        offset: 0,
                        index,
                    },
                });
            }
            steps.push(match object {
                Some(_) => RenderStep::DrawObjectThreadgroups {
                    groups: [1; 3],
                    object: [4, 1, 1],
                    mesh: [1; 3],
                },
                None => RenderStep::DrawMeshThreadgroups {
                    groups: [1; 3],
                    mesh: [4, 1, 1],
                },
            });
            let color = PassColor::cleared(target, [0.0; 4]);
            b.render(&[whole(RenderPass::clearing(vec![color]).drawing(steps))])?;
            let words = b.read(out, 16)?;
            b.shows("words", words, Element::U32, 4);
            Ok(())
        });
    }
}

fn many_buffers(b: &mut Bench<'_>) {
    const COUNT: u32 = 14;
    const SIZE: [u32; 2] = [2, 2];
    const TARGETS: u32 = 5;
    b.row("one-command", |b| {
        let colors = [Some(ColorState::new(LAYERS))];
        let spec = RenderPipelineSpec::new("dc_many_buffers", "dc_layer", &colors)
            .topology_class(PrimitiveTopologyClass::Triangle);
        let pipeline = b.pipeline(FIXTURE, &spec.for_indirect_commands())?;
        let descriptor = IcbDescriptor {
            command_types: IndirectCommandType::DRAW,
            inherit_pipeline_state: true,
            max_vertex_buffer_bind_count: COUNT,
            ..IcbDescriptor::new()
        };
        let mut command = Vec::new();
        let mut steps = vec![RenderStep::Pipeline(pipeline)];
        for index in 0..COUNT {
            let buffer = b.words(&[3 * index + 1; 3])?;
            command.push(RenderCommandStep::VertexBuffer {
                buffer,
                offset: 0,
                index,
            });
            steps.push(RenderStep::UseBuffer {
                buffer,
                write: false,
                stages: STAGE_VERTEX,
            });
        }
        command.push(RenderCommandStep::Draw {
            primitive: TRIANGLE,
            first: 0,
            count: 3,
            instances: 1,
            base_instance: 0,
        });
        steps.push(RenderStep::ExecuteCommands {
            commands: b.commands(&descriptor, &[EncodedCommand::Render(command)])?,
            first: 0,
            count: 1,
        });
        let shape = TargetShape::array(TARGETS);
        let target = b.target(&TargetSpec::read(LAYERS, SIZE).shaped(shape))?;
        let color = PassColor::cleared(target, [0.0; 4]);
        b.render(&[whole(
            RenderPass::clearing(vec![color])
                .layered(TARGETS)
                .drawing(steps),
        )])?;
        shows_slices(b, target, SIZE, &(0..TARGETS).collect::<Vec<u32>>())
    });
}

fn wide_bias(b: &mut Bench<'_>) {
    const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
    const SIZE: [u32; 2] = [8, 8];
    const LEVELS: u32 = 4;
    // A texel of the first level a pixel, and four.
    for (name, scale) in [("level-0-without-it", 0.125), ("level-2-without-it", 0.5)] {
        b.row(name, |b| {
            let leveled =
                b.target(&TargetSpec::read(FORMAT, SIZE).shaped(TargetShape::chain(LEVELS)))?;
            let mut work = Vec::new();
            for level in 0..LEVELS {
                let color = PassColor::cleared(leveled, [f64::from(level) / 5.0, 1.0, 0.0, 1.0]);
                let color = color.placed(AttachmentPlace::level(level));
                work.push(whole(RenderPass::clearing(vec![color])));
            }
            let sampled = b.library(ENDS)?;
            let colors = [Some(ColorState::new(FORMAT))];
            let spec = RenderPipelineSpec::of(
                StageFunction::named("at_box"),
                Some(StageFunction::of(sampled, "de_biased")),
                &colors,
            );
            let steps = vec![
                RenderStep::Pipeline(b.pipeline(BOXES, &spec)?),
                RenderStep::vertex_buffer(
                    b.floats(&[-1.0, -1.0, 1.0, 1.0, 0.5, 0.5, 0.0, 0.0])?,
                    0,
                ),
                RenderStep::fragment_buffer(b.floats(&[scale])?, 0),
                RenderStep::FragmentTexture {
                    texture: leveled,
                    index: 0,
                },
                draw(PrimitiveType::TriangleStrip, 4),
            ];
            let target = b.target(&TargetSpec::read(FORMAT, SIZE))?;
            let color = PassColor::cleared(target, [0.0; 4]);
            work.push(whole(RenderPass::clearing(vec![color]).drawing(steps)));
            b.render(&work)?;
            b.shows_texels("levels", target, SIZE, Element::U8, 4)
        });
    }
}

fn long_steps(b: &mut Bench<'_>) {
    const SIZE: [u32; 2] = [4, 1];
    const RATE: u32 = 300_000_000;
    b.row("a-draw", |b| {
        let mut layout = VertexBufferLayout::per_vertex(1, 4);
        (layout.step, layout.rate) = (VertexStepFunction::PerInstance, RATE);
        let layouts = [layout];
        let attributes = [VertexAttribute::new(0, VertexFormat::UInt, 0, 1)];
        let colors = [Some(ColorState::new(LAYERS))];
        let mut spec = RenderPipelineSpec::new("de_stepped", "de_value", &colors);
        spec.vertex_layout = Some(VertexLayout::new(&attributes, &layouts));
        let steps = vec![
            RenderStep::Pipeline(b.pipeline(ENDS, &spec)?),
            RenderStep::vertex_buffer(b.words(&[7, 9, 11, 13])?, 1),
            RenderStep::Draw {
                primitive: PrimitiveType::TriangleStrip,
                first: 0,
                count: 4,
                instances: 4,
            },
        ];
        let target = b.target(&TargetSpec::read(LAYERS, SIZE))?;
        let color = PassColor::cleared(target, [0.0; 4]);
        b.render(&[whole(RenderPass::clearing(vec![color]).drawing(steps))])?;
        b.shows_texels("values", target, SIZE, Element::U16, 4)
    });
}
