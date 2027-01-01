//! Render passes drawn by lot: what an encoder's state does to the draws behind it, and what of it a
//! draw leaves to the next.
//!
//! - `passes-drawn-by-lot`: thirty-two rows, each a fixed chance order of eight draws over three
//!   colour targets, a depth and a stencil, of one sample in half of the rows and of four in the
//!   others. Before each draw some of the state is set anew, now and then to what it is, at once or by
//!   way of another value, and the rest stands as the draws before it left it: the pipeline (its blend and write mask for each
//!   target, alpha to coverage, its functions, which may write a depth, a sample mask or nothing),
//!   the depth and stencil state, the stencil references, the face culled, the winding, the depth
//!   clip, the depth bias, one viewport and scissor rectangle or two, the blend colour and the
//!   vertex buffers' offsets. The draws take lists and strips, of vertices or of 16-bit or 32-bit
//!   indices, with strips that start again, base vertices and base instances, and their counts from
//!   the call or from a buffer. Now and then an encoder ends and another goes on in the same
//!   targets, with Metal's defaults for every state again.
//! - `passes-with-patches-drawn-by-lot`: such rows where every other pipeline draws patches of three
//!   control points in place of triangles, of a tessellation factor of 1 or of 2 and wound either way.
//!   Their draws take control points in a row or by indices, and their counts from the call or from
//!   a buffer, among draws of triangles that take the state they left.
//!
//! A row draws its pass eight times over, one draw longer each time, and shows a hash of every sample
//! of every target behind each: the first that differs names the draw, and stands beside the state it
//! was drawn under. One target holds, for each sample, the draw, the primitive, a number of the
//! vertex and the instance that gave the colour, and the face.
//!
//! # A wrong answer shrinks itself
//!
//! Beside the device, `answers` works each pass out by Metal's documented rules. Where the two part,
//! the row takes away one draw, one encoder's end and one setter at a time, draws what is left again,
//! and keeps it away where the two still part. It shows the rest at `smallest`: every setter and draw
//! the wrong answer needs, and the first sample that is wrong. Metal's own recording has no such
//! place, so a device with one fails its row.
//!
//! # Why every answer is exact
//!
//! Colours are quarters or thirds, blended by factors of 0 and 1, so no sum or code rounds. Each
//! triangle lies at one depth, an eighth; depth bias adds whole powers of two of the depth's own
//! exponent. An alpha is 0 or 1, so alpha to coverage takes every sample or none. No edge of a
//! triangle passes through a sample, which the lot checks and draws again, so no rule for such a
//! sample decides an answer.
//!
//! # What is left out
//!
//! Two forms in which an Apple M3 Max parts from every Vulkan device this suite ran on, each asked by a
//! case of its own: under the depth clip mode `Clamp`, the depth of a primitive outside the viewport's
//! depths whose fragments may leave samples out (`depths-past-both-ends-of-a-viewport`), and alpha to
//! coverage beside a depth output (`tests-of-samples-left-out`).
//!
//! # Why this family is safe
//!
//! Each draw has at most 12 vertices and 3 instances, and each target 16 texels a side; no function
//! loops, and every index, offset and rectangle lies inside what it names.

mod answers;
mod lot;
#[cfg(test)]
mod tests;

use super::by_lot::{shrunk, Lot};
use super::sample_words::SampleWords;
use crate::case::{Abort, Handle};
use crate::degradation::Degradation;
use crate::render::{
    BlendColorChannels, ColorState, DepthBiasValues, PassColor, PassDepth, PassStencil, Plane,
    ReadAt, RenderPass, RenderPipelineSpec, RenderStep, RenderWork, TargetSpec, TessellationState,
    VertexAttribute, VertexBufferLayout, VertexLayout, VertexStride,
};
use crate::scene::{Bench, Scene};
use crate::transcript::{Element, Value};
use crate::values::LoadAction;
use answers::{sound, Planes, Targets};
use lot::{Drawn, Held, Kit, Set, Turn, PLACES, WIDTHS};
use metal2vulkan::metal::{
    PixelFormat, TessellationControlPointIndexType, TessellationPartitionMode, VertexFormat,
    VertexStepFunction,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("passes-drawn-by-lot", |b| passes(b, false)).costing(45),
        // Row: Tessellation, from Apple3
        // Row: Indirect tessellation arguments, from Apple5
        Scene::new("passes-with-patches-drawn-by-lot", |b| passes(b, true)).announcing(&[
            Degradation::TessellationWinding,
            Degradation::TessellationFactorEdgeCases,
            Degradation::TessellationTriangleOrder,
        ]),
    ]
}

const FIXTURE: &str = "shader_programs/passes_by_lot";
/// The same functions, and a post-tessellation vertex function.
const PATCH_FIXTURE: &str = "shader_programs/patches_by_lot";
const ROWS: u32 = 32;
const DRAWS: u32 = 8;
/// The texels along each side of a target.
const SIDE: u32 = 16;
const QUARTERS: PixelFormat = PixelFormat::RGBA16Float;
const NAMES: PixelFormat = PixelFormat::RGBA32Uint;
const DEPTH: PixelFormat = PixelFormat::Depth32FloatStencil8;
/// The names of the planes a row reads, in [`Planes`]' order.
const PLANES: [&str; 5] = ["quarters", "names", "thirds", "depth", "stencil"];
/// A vertex's bytes and an instance's, and the bytes of a draw's counts.
const VERTEX: u32 = 20;
const INSTANCE: u32 = 20;
const ARGUMENTS: u64 = 20;

/// The objects of a row.
struct Table<'a> {
    kit: &'a Kit,
    pipelines: Vec<Handle>,
    tests: Vec<Handle>,
    /// The vertices and the instances.
    buffers: [Handle; 2],
    /// 16-bit and 32-bit indices, [`PLACES`] a draw.
    indices: [Handle; 2],
    /// The draws' counts, [`ARGUMENTS`] bytes a draw.
    arguments: Handle,
    /// Four factors of 1 and four of 2, of 16 bits.
    factors: Handle,
    /// The targets, the depth last.
    targets: [Handle; 4],
    /// What reads the samples of targets of several, plane by plane.
    readers: Vec<SampleWords>,
}

impl<'a> Table<'a> {
    fn new(b: &mut Bench<'_>, kit: &'a Kit, turns: &[Turn]) -> Result<Table<'a>, Abort> {
        let attributes = [
            VertexAttribute::new(0, VertexFormat::Float4, 0, 1),
            VertexAttribute::new(1, VertexFormat::UInt, 16, 1),
            VertexAttribute::new(2, VertexFormat::Float4, 0, 2),
            VertexAttribute::new(3, VertexFormat::UInt, 16, 2),
        ];
        let layouts = [
            VertexBufferLayout::per_vertex(1, VERTEX),
            VertexBufferLayout {
                index: 2,
                stride: VertexStride::Bytes(INSTANCE),
                step: VertexStepFunction::PerInstance,
                rate: 1,
            },
        ];
        let control_points = [VertexBufferLayout {
            step: VertexStepFunction::PerPatchControlPoint,
            ..layouts[0]
        }];
        let mut pipelines = Vec::new();
        for pipeline in &kit.pipelines {
            let vertex = match (pipeline.patches, pipeline.two) {
                (Some(_), _) => "patched_by_lot",
                (_, true) => "placed_in_one_of_two",
                (_, false) => "placed_by_lot",
            };
            let [quarters, thirds] = pipeline.colors;
            let colors = [Some(quarters), Some(ColorState::new(NAMES)), Some(thirds)];
            let mut spec = RenderPipelineSpec::new(vertex, pipeline.fragment.entry(), &colors)
                .depth_stencil(Some(DEPTH), Some(DEPTH))
                .multisampled(kit.samples);
            spec.vertex_layout = Some(VertexLayout::new(&attributes, &layouts));
            spec.alpha_to_coverage = pipeline.alpha_to_coverage;
            let Some(patches) = pipeline.patches else {
                pipelines.push(b.pipeline(FIXTURE, &spec)?);
                continue;
            };
            let index_type = match patches.indexed {
                None => TessellationControlPointIndexType::None,
                Some(0) => TessellationControlPointIndexType::UInt16,
                Some(_) => TessellationControlPointIndexType::UInt32,
            };
            let state = TessellationState::new()
                .partitioned(TessellationPartitionMode::Integer)
                .indexed_by(index_type)
                .wound(patches.winding);
            spec.tessellation = Some(state);
            // The instances are no vertex layout's: the function reads them of their buffer.
            spec.vertex_layout = Some(VertexLayout::new(&attributes[..2], &control_points));
            pipelines.push(b.pipeline(PATCH_FIXTURE, &spec)?);
        }
        let mut tests = Vec::new();
        for state in &kit.tests {
            tests.push(b.depth_state(state)?);
        }
        let buffers = [
            b.buffer(&kit.shapes.vertex_bytes())?,
            b.buffer(&kit.shapes.instance_bytes())?,
        ];
        let [narrow, wide, arguments] = counts(turns);
        let indices = [b.buffer(&narrow)?, b.buffer(&wide)?];
        let arguments = b.buffer(&arguments)?;
        let factors = match kit.with_patches() {
            true => b.words(&[0x3c00_3c00, 0x3c00_3c00, 0x4000_4000, 0x4000_4000])?,
            false => Handle(0),
        };
        let mut targets = [Handle(0); 4];
        for (target, format) in targets.iter_mut().zip(kit.formats()) {
            *target = b.target(&match kit.samples {
                1 => TargetSpec::plain(format, [SIDE; 2]),
                samples => TargetSpec::read(format, [SIDE; 2])
                    .viewed()
                    .multisampled(samples),
            })?;
        }
        let mut table = Table {
            kit,
            pipelines,
            tests,
            buffers,
            indices,
            arguments,
            factors,
            targets,
            readers: Vec::new(),
        };
        if kit.samples > 1 {
            for (at, width) in table.widths().into_iter().enumerate() {
                let (plane, ..) = table.plane(at);
                let reader = SampleWords::of(b, targets[at.min(3)], (plane, width))?;
                table.readers.push(reader);
            }
        }
        Ok(table)
    }

    fn set(&self, set: &Set) -> RenderStep {
        match set {
            Set::Pipeline(at) => RenderStep::Pipeline(self.pipelines[*at]),
            Set::DepthStencilState(at) => RenderStep::DepthStencilState(self.tests[*at]),
            Set::References([front, back]) if front == back => RenderStep::StencilReference(*front),
            Set::References([front, back]) => RenderStep::StencilReferences {
                front: *front,
                back: *back,
            },
            Set::Cull(cull) => RenderStep::Cull(*cull),
            Set::FrontFacing(winding) => RenderStep::FrontFacing(*winding),
            Set::DepthClip(clip) => RenderStep::DepthClip(*clip),
            Set::DepthBias(bias, slope) => {
                RenderStep::DepthBias(DepthBiasValues::new(*bias as f32, *slope, 0.0))
            }
            Set::Viewports(all) => match all[..] {
                [one] => RenderStep::Viewport(one),
                _ => RenderStep::Viewports(all.clone()),
            },
            Set::Scissors(all) => match all[..] {
                [one] => RenderStep::Scissor(one),
                _ => RenderStep::Scissors(all.clone()),
            },
            Set::BlendColor(color) => {
                let channels = color.map(|channel| channel as f32);
                RenderStep::BlendColor(BlendColorChannels::new(channels))
            }
            Set::Buffer(at) => RenderStep::vertex_buffer(self.buffers[*at], *at as u32 + 1),
            Set::Offset(at, first) => RenderStep::VertexBufferOffset {
                offset: u64::from(first * [VERTEX, INSTANCE][*at]),
                index: *at as u32 + 1,
            },
        }
    }

    /// The row's draw `at`.
    fn draw(&self, drawn: &Drawn, at: u32) -> RenderStep {
        let count = drawn.vertices.len() as u32;
        let primitive = drawn.primitive;
        let place = u64::from(at) * ARGUMENTS;
        if drawn.patches.is_some() {
            return self.patches(drawn, at);
        }
        match drawn.indexed {
            None if drawn.indirect => RenderStep::DrawIndirect {
                primitive,
                arguments: self.arguments,
                offset: place,
            },
            None => RenderStep::Draw {
                primitive,
                first: drawn.first,
                count,
                instances: drawn.instances,
            },
            Some(wide) if drawn.indirect => RenderStep::DrawIndexedIndirect {
                primitive,
                index_type: WIDTHS[wide].0,
                indices: self.indices[wide],
                index_offset: 0,
                arguments: self.arguments,
                offset: place,
            },
            Some(wide) => RenderStep::DrawIndexed {
                primitive,
                count,
                index_type: WIDTHS[wide].0,
                indices: self.indices[wide],
                offset: u64::from(at * PLACES) * WIDTHS[wide].1,
                instances: drawn.instances,
                base_vertex: drawn.first as i32,
                base_instance: drawn.first_instance,
            },
        }
    }

    /// The row's draw `at`, of patches.
    fn patches(&self, drawn: &Drawn, at: u32) -> RenderStep {
        const POINTS: u32 = 3;
        let (first, count) = (drawn.first / POINTS, drawn.vertices.len() as u32 / POINTS);
        let (arguments, offset) = (self.arguments, u64::from(at) * ARGUMENTS);
        let (instances, base_instance) = (drawn.instances, drawn.first_instance);
        let indices = drawn
            .indexed
            .map(|wide| (self.indices[wide], u64::from(at * PLACES) * WIDTHS[wide].1));
        match indices {
            None if drawn.indirect => RenderStep::DrawPatchesIndirect {
                control_points: POINTS,
                patch_indices: None,
                patch_index_offset: 0,
                arguments,
                offset,
            },
            None => RenderStep::DrawPatches {
                control_points: POINTS,
                first,
                count,
                patch_indices: None,
                patch_index_offset: 0,
                instances,
                base_instance,
            },
            Some((indices, from)) if drawn.indirect => RenderStep::DrawIndexedPatchesIndirect {
                control_points: POINTS,
                patch_indices: None,
                patch_index_offset: 0,
                control_point_indices: indices,
                control_point_index_offset: from,
                arguments,
                offset,
            },
            Some((indices, from)) => RenderStep::DrawIndexedPatches {
                control_points: POINTS,
                first,
                count,
                patch_indices: None,
                patch_index_offset: 0,
                control_point_indices: indices,
                control_point_index_offset: from,
                instances,
                base_instance,
            },
        }
    }

    /// The passes of `turns`, each encoder behind the first going on in the targets.
    fn passes(&self, turns: &[Turn]) -> Vec<RenderWork> {
        let mut encoders: Vec<Vec<RenderStep>> = Vec::new();
        // The factors the encoder holds.
        let mut factor = None;
        for turn in turns {
            if turn.begins || encoders.is_empty() {
                encoders.push(Vec::new());
                factor = None;
            }
            let encoder = encoders.last_mut().expect("the first turn begins one");
            encoder.extend(turn.sets.iter().map(|set| self.set(set)));
            if let Some(drawn) = &turn.drawn {
                encoder.push(RenderStep::FragmentBytes {
                    bytes: turn.at.to_le_bytes().to_vec(),
                    index: 0,
                });
                let patches = drawn.patches.map(|patches| patches.factor);
                if let Some(of) = patches.filter(|of| factor != Some(*of)) {
                    factor = Some(of);
                    encoder.push(RenderStep::TessellationFactorBuffer {
                        buffer: Some(self.factors),
                        offset: 8 * (of as u64 - 1),
                        instance_stride: 0,
                    });
                }
                encoder.push(self.draw(drawn, turn.at));
            }
        }
        let [quarters, names, thirds, deep] = self.targets;
        let passes = encoders.into_iter().enumerate().map(|(at, steps)| {
            let colors = [quarters, names, thirds];
            let mut depth = PassDepth::cleared(deep, 0.5);
            let mut stencil = PassStencil::cleared(deep, 0x3c);
            let colors = match at {
                0 => [
                    PassColor::cleared(colors[0], [0.25, 0.5, 0.75, 1.0]),
                    PassColor::cleared(colors[1], [255.0, 0.0, 0.0, 0.0]),
                    PassColor::cleared(colors[2], [1.0 / 3.0, 0.0, 1.0, 1.0]),
                ],
                _ => {
                    depth.load = LoadAction::Load;
                    stencil.load = LoadAction::Load;
                    colors.map(PassColor::loaded)
                }
            };
            let pass = RenderPass::clearing(colors.to_vec()).drawing(steps);
            RenderWork::Pass(pass.with_depth(depth).with_stencil(stencil))
        });
        passes.collect()
    }

    /// The bytes of a sample in each plane.
    fn widths(&self) -> [usize; 5] {
        [8, 16, self.kit.thirds.1, 4, 1]
    }

    /// What `turns` leave in the targets.
    fn left(&self, b: &mut Bench<'_>, turns: &[Turn]) -> Result<Planes, Abort> {
        b.render(&self.passes(turns))?;
        let mut planes = [const { Vec::new() }; 5];
        for (at, bytes) in planes.iter_mut().enumerate() {
            *bytes = match self.kit.samples {
                1 => {
                    let (plane, element, lanes) = self.plane(at);
                    let place = (ReadAt::BASE, plane);
                    b.texels_at(self.targets[at.min(3)], place, [SIDE; 2], element, lanes)?
                }
                samples => self.readers[at].read(b, [SIDE; 2], samples)?,
            };
        }
        for half in planes[0].chunks_mut(2) {
            // A blend's zero of either sign is one zero.
            if half == [0x00, 0x80] {
                half.fill(0);
            }
        }
        Ok(planes)
    }

    /// Plane `at` of the row's reads, with its elements and how many a texel has.
    fn plane(&self, at: usize) -> (Plane, Element, u32) {
        [
            (Plane::Whole, Element::F16, 4),
            (Plane::Whole, Element::U32, 4),
            (Plane::Whole, Element::U8, self.kit.thirds.1 as u32),
            (Plane::Depth, Element::F32, 1),
            (Plane::Stencil, Element::U8, 1),
        ][at]
    }

    /// The words of a wrong answer: every setter and draw of `turns`, and the first sample of the
    /// first plane that differs.
    fn wrong(&self, turns: &[Turn], [left, right]: [&Planes; 2]) -> Vec<String> {
        let mut lines = Vec::new();
        for turn in turns {
            if turn.begins {
                lines.push("an encoder".to_owned());
            }
            lines.extend(turn.sets.iter().map(|set| match set {
                Set::Pipeline(at) => format!("set {:?}", self.kit.pipelines[*at]),
                Set::DepthStencilState(at) => format!("set {:?}", self.kit.tests[*at]),
                set => format!("set {set:?}"),
            }));
            if let Some(drawn) = &turn.drawn {
                lines.push(format!("draw {}: {}", turn.at, shape(drawn)));
            }
        }
        for (at, width) in self.widths().into_iter().enumerate() {
            let pairs = left[at].chunks(width).zip(right[at].chunks(width));
            let mut wrong = pairs.enumerate().filter(|(_, (left, right))| left != right);
            if let Some((sample, (left, right))) = wrong.next() {
                let (sample, samples) = (sample as u32, self.kit.samples);
                let texel = sample / samples;
                lines.push(format!(
                    "{} at ({}, {}), sample {}: {left:02x?} for {right:02x?}; {} more",
                    PLANES[at],
                    texel % SIDE,
                    texel / SIDE,
                    sample % samples,
                    wrong.count()
                ));
            }
        }
        lines
    }
}

/// The words of a draw.
fn shape(drawn: &Drawn) -> String {
    let vertices = drawn.vertices.iter().map(|vertex| match vertex {
        Some(vertex) => vertex.to_string(),
        None => "again".to_owned(),
    });
    let primitive = match drawn.patches {
        Some(patches) => format!("{patches:?}"),
        None => format!("{:?}", drawn.primitive),
    };
    format!(
        "{primitive} from {}, {:?}{}: {}; {} instances from {}",
        drawn.first,
        drawn.indexed.map(|wide| WIDTHS[wide].0),
        if drawn.indirect { " indirect" } else { "" },
        vertices.collect::<Vec<_>>().join(" "),
        drawn.instances,
        drawn.first_instance
    )
}

/// The words of a draw and of the state it is drawn under.
fn words(kit: &Kit, held: &Held, drawn: &Drawn) -> Vec<String> {
    vec![
        shape(drawn),
        format!("{:?}", held.pipeline.map(|at| &kit.pipelines[at])),
        format!("{:?}", held.tests.map(|at| &kit.tests[at])),
        format!(
            "references {:?}, blend colour {:?}",
            held.references, held.blend
        ),
        format!(
            "{:?} {:?} {:?} bias {}",
            held.cull, held.winding, held.clip, held.bias
        ),
        format!("{:?}", held.viewports),
        format!("{:?}", held.scissors),
        format!("offsets {:?}", held.offsets),
    ]
}

/// The bytes of the row's indices of 16 bits and of 32, and of its draws' counts.
fn counts(turns: &[Turn]) -> [Vec<u8>; 3] {
    let [mut narrow, mut wide, mut arguments] = [const { Vec::new() }; 3];
    for (at, _, drawn) in lot::drawn(turns) {
        for place in 0..PLACES as usize {
            let vertex = drawn.vertices.get(place).copied().unwrap_or(Some(0));
            let short = vertex.map_or(u16::MAX, |vertex| vertex as u16);
            narrow.extend(short.to_le_bytes());
            wide.extend(vertex.unwrap_or(u32::MAX).to_le_bytes());
        }
        arguments.extend(drawn.arguments(at).into_iter().flat_map(u32::to_le_bytes));
    }
    [narrow, wide, arguments]
}

/// The hash of `planes` (FNV-1a).
fn hashed(planes: &Planes) -> u64 {
    (planes.iter().flatten()).fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// The samples of a row's targets.
fn samples(row: u32) -> u32 {
    [1, 4][row as usize % 2]
}

fn passes(b: &mut Bench<'_>, patches: bool) {
    for row in 0..ROWS {
        b.lone_row(&format!("pass-{row}"), |b| {
            let mut lot = Lot::of_row(row);
            let kit = Kit::new(&mut lot, samples(row), patches);
            let turns = lot::turns(&mut lot, &kit);
            let table = Table::new(b, &kit, &turns)?;
            let right = |turns: &[Turn]| Targets::behind(&kit, turns).planes(&kit);
            let mut parted = false;
            for (at, (_, held, drawn)) in lot::drawn(&turns).iter().enumerate() {
                let so_far = &turns[..=at];
                let left = table.left(b, so_far)?;
                let mut lines = vec![format!("{:016x}", hashed(&left))];
                lines.extend(words(&kit, held, drawn));
                b.shows_value(&format!("draw-{at}"), Value::Lines(lines));
                let first = (!parted).then(|| b.parted(&left, || Some(right(so_far))));
                if let Some(once) = first.flatten() {
                    parted = true;
                    let sound = |fewer: &[Turn]| sound(&kit, fewer);
                    let smallest = shrunk(once, so_far.to_vec(), sound, |fewer| {
                        Ok(table.left(b, fewer)? != right(fewer))
                    })?;
                    let both = [&table.left(b, &smallest)?, &right(&smallest)];
                    b.shows_value("smallest", Value::Lines(table.wrong(&smallest, both)));
                }
            }
            Ok(())
        });
    }
}
