//! Draws that read the texture they render into, and one kernel at more threadgroup sizes than an
//! implementation may keep a pipeline of.
//!
//! - `target-read-at-places-its-draw-leaves`: a draw reads its own target through two textures, or
//!   under two scissor rectangles or sixteen, again behind a draw that writes memory, and at its
//!   own pixels and then, behind a barrier of buffers, at others; each texel read is one no draw of
//!   the pass has written.
//! - `levels-of-one-texture-each-from-the-last`: each level of a texture rendered from the one
//!   above it, read through the whole texture; the texture its own, placed in a heap, and placed in
//!   a heap over another.
//! - `commands-of-a-range-that-read-their-target`: an indirect command buffer's draws that halve
//!   what the attachment holds, their range read from a buffer.
//! - `one-kernel-at-eighty-threadgroup-sizes`: each size from 1 to 80, in order, there and back, and
//!   in a command buffer each.
//!
//! # Why this family is safe
//!
//! Passes of at most sixteen rectangles over targets of at most 32 pixels a side, and dispatches of
//! eighty threads without a loop. Every read and write is inside its texture or buffer.

use crate::case::{Abort, Handle};
use crate::compute_pass::ComputeStep;
use crate::degradation::Degradation;
use crate::heap_query::HeapSpec;
use crate::indirect_commands::{EncodedCommand, IcbDescriptor, RenderCommandStep};
use crate::render::{
    AttachmentPlace, ColorState, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec,
    RenderStep, RenderWork, ScissorBox, TargetShape, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::texture_query::Storage;
use crate::texture_views::{ViewCall, ViewRequest};
use crate::transcript::Element;
use crate::values::HazardTrackingMode;
use metal2vulkan::metal::{
    BarrierScope, IndirectCommandType, PixelFormat, PrimitiveType, RenderStages,
    TextureSwizzleChannels, TextureType,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("target-read-at-places-its-draw-leaves", places),
        Scene::new("levels-of-one-texture-each-from-the-last", levels),
        Scene::new("commands-of-a-range-that-read-their-target", commands)
            .announcing(&[Degradation::UnorderedFetchWithinDraw]),
        Scene::new("one-kernel-at-eighty-threadgroup-sizes", sizes),
    ]
}

const FIXTURE: &str = "shader_programs/own_reads";
const FORMAT: PixelFormat = PixelFormat::RGBA16Float;
const SIZE: [u32; 2] = [16, 8];

/// A colour whose red and green the pixel's column and row are added to.
const FIRST: [f32; 4] = [1.0, 2.0, 0.5, 1.0];
const SECOND: [f32; 4] = [0.25, 0.75, 4.0, 1.0];

fn state(b: &mut Bench<'_>, fragment: &str) -> Result<Handle, Abort> {
    let colors = [Some(ColorState::new(FORMAT))];
    b.pipeline(
        FIXTURE,
        &RenderPipelineSpec::new("own_whole", fragment, &colors),
    )
}

/// The columns `from..to` of the target's rows.
const fn columns(from: u64, to: u64) -> ScissorBox {
    ScissorBox {
        x: from,
        y: 0,
        width: to - from,
        height: SIZE[1] as u64,
    }
}

fn rectangle() -> RenderStep {
    draw(PrimitiveType::TriangleStrip, 4)
}

/// The pass that fills the target at `place`, each texel another colour.
fn filled(b: &mut Bench<'_>, target: Handle, place: AttachmentPlace) -> Result<RenderWork, Abort> {
    let steps = vec![
        RenderStep::Pipeline(state(b, "own_colored")?),
        RenderStep::fragment_buffer(b.floats(&FIRST)?, 0),
        rectangle(),
    ];
    let color = PassColor::cleared(target, [0.0; 4]).placed(place);
    Ok(RenderWork::Pass(
        RenderPass::clearing(vec![color]).drawing(steps),
    ))
}

fn read_through(texture: Handle, index: u32) -> RenderStep {
    RenderStep::FragmentTexture { texture, index }
}

fn places(b: &mut Bench<'_>) {
    #[derive(Clone, Copy)]
    enum Of {
        TwoTextures,
        TwoRectangles,
        BehindAWrite,
        SixteenRectangles,
        PastARectangle,
    }
    for (name, of) in [
        ("two-textures", Of::TwoTextures),
        ("two-rectangles", Of::TwoRectangles),
        ("behind-a-draw-that-writes-memory", Of::BehindAWrite),
        ("sixteen-rectangles", Of::SixteenRectangles),
        ("a-rectangle-then-past-it", Of::PastARectangle),
    ] {
        for (kind, viewed) in [("itself", false), ("a-view", true)] {
            b.row(&format!("{name}/{kind}"), |b| {
                let spec = TargetSpec::read(FORMAT, SIZE);
                let target = b.target(&spec.viewed())?;
                let read = match viewed {
                    true => b.view(
                        target,
                        &ViewRequest {
                            call: ViewCall::LevelsSlices,
                            format: FORMAT,
                            texture_type: TextureType::Type2D,
                            first_level: 0,
                            level_count: 1,
                            first_slice: 0,
                            slice_count: 1,
                            swizzle: TextureSwizzleChannels::DEFAULT,
                        },
                    )?,
                    false => target,
                };
                let notes = b.zeroed(4 * 16 * SIZE[1] as usize)?;
                let mut steps = Vec::new();
                match of {
                    Of::TwoTextures => steps.extend([
                        RenderStep::Pipeline(state(b, "own_two")?),
                        read_through(target, 0),
                        read_through(read, 1),
                        RenderStep::Scissor(columns(1, 7)),
                        rectangle(),
                    ]),
                    Of::TwoRectangles => steps.extend([
                        RenderStep::Pipeline(state(b, "own_two")?),
                        read_through(read, 0),
                        read_through(read, 1),
                        RenderStep::Scissor(columns(0, 3)),
                        rectangle(),
                        RenderStep::Scissor(columns(3, 8)),
                        rectangle(),
                    ]),
                    Of::SixteenRectangles => {
                        steps.extend([
                            RenderStep::Pipeline(state(b, "own_beside")?),
                            read_through(read, 0),
                        ]);
                        for at in 0..16 {
                            let half = ScissorBox::new(at / 2, 4 * (at % 2), 1, 4);
                            steps.extend([RenderStep::Scissor(half), rectangle()]);
                        }
                    }
                    Of::PastARectangle => steps.extend([
                        RenderStep::Pipeline(state(b, "own_under")?),
                        read_through(read, 0),
                        RenderStep::Scissor(columns(3, 5)),
                        rectangle(),
                        RenderStep::BarrierScope {
                            scope: BarrierScope::BUFFERS,
                            after: RenderStages::VERTEX,
                            before: RenderStages::VERTEX,
                        },
                        RenderStep::Pipeline(state(b, "own_beside")?),
                        RenderStep::Scissor(columns(5, 8)),
                        rectangle(),
                    ]),
                    Of::BehindAWrite => {
                        let beside = state(b, "own_beside")?;
                        steps.extend([
                            RenderStep::Pipeline(beside),
                            read_through(read, 0),
                            RenderStep::Scissor(columns(0, 3)),
                            rectangle(),
                            RenderStep::Pipeline(state(b, "own_noted")?),
                            RenderStep::fragment_buffer(b.floats(&SECOND)?, 0),
                            RenderStep::fragment_buffer(notes, 1),
                            RenderStep::Scissor(columns(3, 5)),
                            rectangle(),
                            RenderStep::Pipeline(beside),
                            RenderStep::Scissor(columns(5, 8)),
                            rectangle(),
                        ]);
                    }
                }
                let work = [
                    filled(b, target, AttachmentPlace::BASE)?,
                    RenderWork::Pass(
                        RenderPass::clearing(vec![PassColor::loaded(target)]).drawing(steps),
                    ),
                ];
                b.render(&work)?;
                b.shows_texels("drawn", target, SIZE, Element::F16, 4)?;
                if matches!(of, Of::BehindAWrite) {
                    let read = b.read(notes, 4 * 16 * SIZE[1] as usize)?;
                    b.shows("noted", read, Element::U32, 64);
                }
                Ok(())
            });
        }
    }
}

fn levels(b: &mut Bench<'_>) {
    const SIDE: u32 = 32;
    const LEVELS: u32 = 5;
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum In {
        Own,
        Heap,
        HeapOverAnother,
    }
    for (name, held) in [
        ("a-texture", In::Own),
        ("a-texture-of-a-heap", In::Heap),
        ("a-texture-over-another-of-a-heap", In::HeapOverAnother),
    ] {
        for (turns, twice) in [("once", false), ("twice", true)] {
            b.row(&format!("{name}/{turns}"), |b| {
                let mut spec =
                    TargetSpec::read(FORMAT, [SIDE; 2]).shaped(TargetShape::chain(LEVELS));
                let mut work = Vec::new();
                if held != In::Own {
                    let heap = b.heap(
                        &HeapSpec::placement(1 << 20, Storage::Private)
                            .tracked(HazardTrackingMode::Tracked),
                    )?;
                    if held == In::HeapOverAnother {
                        let under = b.target(&TargetSpec::read(FORMAT, SIZE).placed(heap, 0))?;
                        work.push(filled(b, under, AttachmentPlace::BASE)?);
                    }
                    spec = spec.placed(heap, 0);
                }
                let target = b.target(&spec)?;
                let from = state(b, "own_level")?;
                for _ in 0..1 + u32::from(twice) {
                    work.push(filled(b, target, AttachmentPlace::BASE)?);
                    for level in 1..LEVELS {
                        let color = PassColor::cleared(target, [0.0; 4])
                            .placed(AttachmentPlace::level(level));
                        let steps = vec![
                            RenderStep::Pipeline(from),
                            read_through(target, 0),
                            RenderStep::fragment_buffer(b.words(&[level - 1])?, 0),
                            rectangle(),
                        ];
                        work.push(RenderWork::Pass(
                            RenderPass::clearing(vec![color]).drawing(steps),
                        ));
                    }
                }
                b.render(&work)?;
                for level in 1..LEVELS {
                    let size = TargetShape::level_size([SIDE; 2], level);
                    let at = (ReadAt::new(level, 0), Plane::Whole);
                    let texels = b.texels_at(target, at, size, Element::F16, 4)?;
                    b.shows(&format!("level-{level}"), texels, Element::F16, 4 * size[0]);
                }
                Ok(())
            });
        }
    }
}

fn commands(b: &mut Bench<'_>) {
    const COMMANDS: u32 = 6;
    // Each execution's first command and count; a direct draw ahead of and behind them.
    let rows: [(&str, &[[u32; 2]], bool); 5] = [
        ("every-command", &[[0, COMMANDS]], false),
        ("two-in-the-middle", &[[2, 2]], false),
        ("none", &[[0, 0]], false),
        ("two-ranges", &[[0, 1], [4, 2]], false),
        ("between-draws", &[[1, 3]], true),
    ];
    for (name, ranges, between) in rows {
        b.row(name, |b| {
            let target = b.target(&TargetSpec::read(FORMAT, SIZE))?;
            let colors = [Some(ColorState::new(FORMAT))];
            let spec = RenderPipelineSpec::new("own_whole", "own_halved", &colors);
            let halved = b.pipeline(FIXTURE, &spec.for_indirect_commands())?;
            let descriptor = IcbDescriptor {
                command_types: IndirectCommandType::DRAW,
                inherit_pipeline_state: true,
                inherit_buffers: true,
                ..IcbDescriptor::new()
            };
            let one = EncodedCommand::Render(vec![RenderCommandStep::Draw {
                primitive: PrimitiveType::TriangleStrip,
                first: 0,
                count: 4,
                instances: 1,
                base_instance: 0,
            }]);
            let commands = b.commands(&descriptor, &vec![one; COMMANDS as usize])?;
            let range = b.words(ranges.as_flattened())?;
            // Metal leaves the encoder's state undefined behind an execution.
            let mut steps = Vec::new();
            if between {
                steps.extend([RenderStep::Pipeline(halved), rectangle()]);
            }
            for (at, _) in (0u64..).zip(ranges) {
                steps.extend([
                    RenderStep::Pipeline(halved),
                    RenderStep::ExecuteCommandsOfRange {
                        commands,
                        range,
                        offset: 8 * at,
                    },
                ]);
            }
            if between {
                steps.extend([RenderStep::Pipeline(halved), rectangle()]);
            }
            let color = PassColor::cleared(target, [64.0, 32.0, 16.0, 8.0]);
            b.render(&[RenderWork::Pass(
                RenderPass::clearing(vec![color]).drawing(steps),
            )])?;
            b.shows_texels("drawn", target, SIZE, Element::F16, 4)
        });
    }
}

fn sizes(b: &mut Bench<'_>) {
    const MOST: u32 = 80;
    /// The bytes between two sizes' words, which any Mac binds at.
    const SLOT: u32 = 512;
    let order: Vec<u32> = (1..=MOST).collect();
    let back: Vec<u32> = (1..=MOST).rev().collect();
    for (name, orders, apart) in [
        ("in-order", vec![&order], false),
        ("there-and-back", vec![&order, &back], false),
        ("each-in-its-own-command-buffer", vec![&order, &order], true),
    ] {
        b.row(name, |b| {
            let pipeline = b.kernel(FIXTURE, "own_ring")?;
            let outs = (orders.iter())
                .map(|_| b.zeroed((SLOT * MOST) as usize))
                .collect::<Result<Vec<_>, Abort>>()?;
            let mut pieces: Vec<Vec<ComputeStep>> = Vec::new();
            for (order, &out) in orders.iter().zip(&outs) {
                for (at, &size) in order.iter().enumerate() {
                    let offset = u64::from(SLOT * (size - 1));
                    pieces.push(vec![
                        ComputeStep::Pipeline(pipeline),
                        match apart || at == 0 {
                            true => ComputeStep::Buffer {
                                buffer: out,
                                offset,
                                index: 0,
                            },
                            false => ComputeStep::BufferOffset { offset, index: 0 },
                        },
                        ComputeStep::ThreadgroupMemory {
                            length: (4 * size).next_multiple_of(16),
                            index: 0,
                        },
                        ComputeStep::DispatchThreads {
                            grid: [MOST, 1, 1],
                            threads: [size, 1, 1],
                        },
                    ]);
                }
            }
            match apart {
                true => pieces.iter().try_for_each(|steps| b.compute(steps))?,
                false => {
                    // One state for the whole encoder.
                    let steps = pieces.into_iter().enumerate().flat_map(|(at, mut steps)| {
                        steps.drain(..usize::from(at > 0));
                        steps
                    });
                    b.compute(&steps.collect::<Vec<_>>())?;
                }
            }
            for (at, out) in outs.into_iter().enumerate() {
                let read = b.read(out, (SLOT * MOST) as usize)?;
                b.shows(&format!("words-{at}"), read, Element::U32, SLOT);
            }
            Ok(())
        });
    }
}
