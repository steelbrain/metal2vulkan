//! `patches-of-factors-counts-and-indices-the-gpu-writes`: patch draws whose tessellation factors,
//! draw arguments and control point indices a kernel or a blit writes in the same command buffer.
//!
//! Eight triangles lie side by side, a colour each, and three draws of a pass take them. The buffer
//! is written again for a second pass, which another two patches' zero edges cull, whose draws take
//! other counts and whose indices name the triangles in another order: a draw that read what the
//! buffer held before, or another draw's arguments, shows other triangles.
//!
//! No edge passes through a pixel's centre, and a patch is of one colour, so nothing here rests on
//! where the tessellator places a point.
//!
//! # Why this family is safe
//!
//! Each pass draws at most eight patches at factors of 3 or less, and every fetch lies inside its
//! buffer for the counts and the indices this file writes.

use super::frame_steps::over_words;
use super::frame_targets::pass;
use super::tessellation_sweeps::Domain;
use crate::degradation::Degradation;
use crate::render::{
    ColorState, PassColor, RenderPipelineSpec, RenderStep, RenderWork, StageFunction, TargetSpec,
    TessellationState, VertexAttribute, VertexBufferLayout, VertexLayout, VertexStride,
};
use crate::scene::{Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{
    PixelFormat, TessellationControlPointIndexType, TessellationFactorStepFunction, VertexFormat,
    VertexStepFunction,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("patches-of-factors-counts-and-indices-the-gpu-writes", made).announcing(&[
            Degradation::TessellationWinding,
            Degradation::TessellationFactorEdgeCases,
            Degradation::TessellationTriangleOrder,
        ]),
    ]
}

const FIXTURE: &str = "tess_rendered_patches";
const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
const SIZE: [u32; 2] = [32, 16];
const PATCHES: u32 = 8;

/// Where the arguments and the indices begin behind the factors, 8 bytes a patch.
const ARGUMENTS: u64 = 8 * PATCHES as u64;
const INDICES: u64 = ARGUMENTS + 3 * 16;
const WORDS: u32 = INDICES as u32 / 4 + 3 * PATCHES;

/// What a pass draws: the patches a zero edge culls, each draw's first patch and count, and whether
/// the indices name the last triangle first.
struct Turn {
    culled: [u32; 2],
    draws: [[u32; 2]; 3],
    backwards: bool,
}

const TURNS: [Turn; 2] = [
    Turn {
        culled: [2, 5],
        draws: [[0, 3], [3, 2], [5, 3]],
        backwards: true,
    },
    Turn {
        culled: [0, 4],
        draws: [[0, 2], [3, 2], [6, 2]],
        backwards: false,
    },
];

impl Turn {
    /// The factors, the arguments and the indices, one behind another.
    fn bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::new();
        for patch in 0..PATCHES {
            let edge = match self.culled.contains(&patch) {
                true => 0.0,
                false => 1.0 + (patch % 3) as f32,
            };
            bytes.extend(Domain::Triangle.factors([edge, 3.0, 2.0, 0.0], [2.0, 0.0]));
        }
        for [first, count] in self.draws {
            bytes.extend([count, 1, first, 0].map(u32::to_le_bytes).concat());
        }
        for patch in 0..PATCHES {
            let of = match self.backwards {
                true => PATCHES - 1 - patch,
                false => patch,
            };
            bytes.extend(
                [3 * of, 3 * of + 1, 3 * of + 2]
                    .map(u32::to_le_bytes)
                    .concat(),
            );
        }
        bytes
    }
}

/// How a draw states its patches.
#[derive(Clone, Copy)]
struct Form {
    indirect: bool,
    indexed: bool,
}

fn made(b: &mut Bench<'_>) {
    for writer in ["a-kernel", "a-blit"] {
        for (name, form) in [
            ("direct", (false, false)),
            ("indirect", (true, false)),
            ("indexed", (false, true)),
            ("indexed-indirect", (true, true)),
        ] {
            let form = Form {
                indirect: form.0,
                indexed: form.1,
            };
            b.row(&format!("{writer}/{name}"), |b| {
                let colors = [Some(ColorState::new(FORMAT))];
                let mut spec = RenderPipelineSpec::of(
                    StageFunction::named(FIXTURE),
                    Some(StageFunction::named("tess_rendered_patches_fragment")),
                    &colors,
                );
                let attributes = [
                    VertexAttribute::new(0, VertexFormat::Float2, 0, 0),
                    VertexAttribute::new(1, VertexFormat::Float4, 0, 1),
                ];
                let layout = |index, stride, step| VertexBufferLayout {
                    index,
                    stride: VertexStride::Bytes(stride),
                    step,
                    rate: 1,
                };
                let layouts = [
                    layout(0, 8, VertexStepFunction::PerPatchControlPoint),
                    layout(1, 16, VertexStepFunction::PerPatch),
                ];
                spec.vertex_layout = Some(VertexLayout::new(&attributes, &layouts));
                let state =
                    TessellationState::new().stepping(TessellationFactorStepFunction::PerPatch);
                spec.tessellation = Some(match form.indexed {
                    true => state.indexed_by(TessellationControlPointIndexType::UInt32),
                    false => state,
                });
                let pipeline = b.pipeline(FIXTURE, &spec)?;
                let kernel = b.kernel("compute_orders", "copy_words")?;
                // A triangle a cell of 8 by 8 pixels, its third edge between two lines of centres.
                let points: Vec<f32> = (0..PATCHES)
                    .flat_map(|patch| {
                        let (x, y) = ((8 * (patch % 4)) as f32, (8 * (patch / 4)) as f32);
                        [[0.25, 0.25], [7.25, 0.25], [0.25, 7.25]]
                            .map(|[right, down]| [(x + right) / 16.0 - 1.0, 1.0 - (y + down) / 8.0])
                    })
                    .flatten()
                    .collect();
                let points = b.floats(&points)?;
                let colors: Vec<f32> = (0..PATCHES)
                    .flat_map(|patch| [patch & 1, patch >> 1 & 1, patch >> 2, 1])
                    .map(|channel| channel as f32)
                    .collect();
                let colors = b.floats(&colors)?;
                let buffer = b.zeroed(4 * WORDS as usize)?;
                let mut work = Vec::new();
                let mut targets = Vec::new();
                for turn in &TURNS {
                    let laid = b.buffer(&turn.bytes())?;
                    work.push(match writer {
                        "a-kernel" => over_words(kernel, vec![(laid, 0), (buffer, 0)], WORDS),
                        _ => RenderWork::CopyBuffer {
                            from: laid,
                            from_offset: 0,
                            into: buffer,
                            into_offset: 0,
                            length: 4 * u64::from(WORDS),
                        },
                    });
                    let mut steps = vec![
                        RenderStep::Pipeline(pipeline),
                        RenderStep::vertex_buffer(points, 0),
                        RenderStep::vertex_buffer(colors, 1),
                        RenderStep::TessellationFactorBuffer {
                            buffer: Some(buffer),
                            offset: 0,
                            instance_stride: 0,
                        },
                    ];
                    for (at, [first, count]) in (0u64..).zip(turn.draws) {
                        let offset = ARGUMENTS + 16 * at;
                        steps.push(match (form.indirect, form.indexed) {
                            (false, false) => RenderStep::DrawPatches {
                                control_points: 3,
                                first,
                                count,
                                patch_indices: None,
                                patch_index_offset: 0,
                                instances: 1,
                                base_instance: 0,
                            },
                            (true, false) => RenderStep::DrawPatchesIndirect {
                                control_points: 3,
                                patch_indices: None,
                                patch_index_offset: 0,
                                arguments: buffer,
                                offset,
                            },
                            (false, true) => RenderStep::DrawIndexedPatches {
                                control_points: 3,
                                first,
                                count,
                                patch_indices: None,
                                patch_index_offset: 0,
                                control_point_indices: buffer,
                                control_point_index_offset: INDICES,
                                instances: 1,
                                base_instance: 0,
                            },
                            (true, true) => RenderStep::DrawIndexedPatchesIndirect {
                                control_points: 3,
                                patch_indices: None,
                                patch_index_offset: 0,
                                control_point_indices: buffer,
                                control_point_index_offset: INDICES,
                                arguments: buffer,
                                offset,
                            },
                        });
                    }
                    let target = b.target(&TargetSpec::read(FORMAT, SIZE))?;
                    let color = PassColor::cleared(target, [0.0; 4]);
                    work.push(pass(vec![color], None, steps));
                    targets.push(target);
                }
                b.render(&work)?;
                for (name, target) in ["first", "second"].into_iter().zip(targets) {
                    b.shows_texels(name, target, SIZE, Element::U8, 4)?;
                }
                Ok(())
            });
        }
    }
}
