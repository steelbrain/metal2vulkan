//! `passes-split-between-their-draws`: a render pass with a command between its draws that an
//! implementation may end its own pass at, and what the draws behind it find.
//!
//! The draws add their colour to the target and test and write one depth. Between the first and the
//! last two stands nothing, a memory barrier, an indirect command buffer's draw, both, a count of the
//! samples that pass, or a draw whose fragments discard and write memory. The attachments are kept,
//! not kept by their store action, or memoryless, of one sample or of four that the pass resolves: in
//! each the draws behind the command must blend over, and test against, what the ones before it left.
//!
//! Every colour is 0, 1 or 2 in a format of floats, every depth is exact, and every edge lies between
//! pixels, so no answer rests on how a GPU rounds.
//!
//! # Why this family is safe
//!
//! Each row is one pass of at most five triangles over a target of 32 by 16 texels. A memoryless
//! texture is used by its pass alone, and cleared by it.

use super::frame_steps::{adding, depth_state};
use crate::case::{Abort, Handle, STAGE_VERTEX};
use crate::degradation::Degradation;
use crate::indirect_commands::{EncodedCommand, IcbDescriptor, RenderCommandStep};
use crate::render::{
    ColorState, PassColor, PassDepth, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    ScissorBox, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::{Element, Value};
use crate::values::{StoreAction, VisibilityResultMode};
use metal2vulkan::metal::{
    BarrierScope, CompareFunction, IndirectCommandType, PixelFormat, PrimitiveType, RenderStages,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("passes-split-between-their-draws", split).announcing(&[
            Degradation::DeviceFragmentRuns,
            Degradation::HalfOutputPrecision,
        ]),
    ]
}

const DRAWS: &str = "smw_writers";
const COLOR: PixelFormat = PixelFormat::RGBA16Float;
const DEPTH: PixelFormat = PixelFormat::Depth32Float;
const SIZE: [u32; 2] = [32, 16];

/// How long the attachments' memory lives.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Lives {
    Kept,
    /// Dropped by the pass's store actions; a target of one sample is kept.
    NotKept,
    /// The same, over memoryless textures.
    Memoryless,
}

/// What stands between the draws.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Between {
    Nothing,
    Barrier,
    Commands,
    CommandsAndBarrier,
    Count,
    Store,
}

/// One draw: a rectangle at a depth, in whole channels.
struct Layer {
    over: ScissorBox,
    depth: f32,
    color: [u16; 4],
}

const ONE: u16 = 0x3c00;
const FIRST: Layer = Layer {
    over: ScissorBox::new(2, 1, 10, 9),
    depth: 0.25,
    color: [ONE, 0, 0, ONE],
};
/// The draw of the indirect command buffer, in the box of the draw behind it, or of the function that
/// writes memory.
const MIDDLE: Layer = Layer {
    over: ScissorBox::new(18, 7, 12, 7),
    depth: 0.4375,
    color: [0, ONE, ONE, 0],
};
/// Behind the first draw and the one between, and before both.
const LAST: [Layer; 2] = [
    Layer {
        over: ScissorBox::new(6, 4, 17, 9),
        depth: 0.5,
        color: [0, ONE, 0, ONE],
    },
    Layer {
        over: ScissorBox::new(9, 2, 13, 7),
        depth: 0.125,
        color: [ONE, 0, ONE, 0],
    },
];

/// The passing pixels' count at the start of the pass's visibility buffer, or none.
const fn counting(mode: VisibilityResultMode) -> RenderStep {
    RenderStep::VisibilityResultMode { mode, offset: 0 }
}

fn tint(b: &mut Bench<'_>, color: [u16; 4]) -> Result<Handle, Abort> {
    b.buffer(&color.map(u16::to_le_bytes).concat())
}

/// The steps that draw `layer` with the pipeline and the states that are set.
fn drawn(b: &mut Bench<'_>, layer: &Layer) -> Result<[RenderStep; 4], Abort> {
    Ok([
        RenderStep::vertex_buffer(b.floats(&[layer.depth])?, 0),
        RenderStep::fragment_buffer(tint(b, layer.color)?, 0),
        RenderStep::Scissor(layer.over),
        draw(PrimitiveType::Triangle, 3),
    ])
}

fn split(b: &mut Bench<'_>) {
    for (lives_name, lives) in [
        ("kept", Lives::Kept),
        ("not-kept", Lives::NotKept),
        ("memoryless", Lives::Memoryless),
    ] {
        for samples in [1, 4] {
            for (name, between) in [
                ("nothing", Between::Nothing),
                ("a-barrier", Between::Barrier),
                ("commands", Between::Commands),
                ("commands-and-a-barrier", Between::CommandsAndBarrier),
                ("a-count", Between::Count),
                ("a-draw-that-stores", Between::Store),
            ] {
                b.row(&format!("{lives_name}/{samples}-samples/{name}"), |b| {
                    row(b, lives, samples, between)
                });
            }
        }
    }
}

fn row(b: &mut Bench<'_>, lives: Lives, samples: u32, between: Between) -> Result<(), Abort> {
    let of_samples = |spec: TargetSpec| match samples {
        1 => spec,
        _ => spec.multisampled(samples),
    };
    let of_memory = |spec: TargetSpec| match lives {
        Lives::Memoryless => spec.memoryless(),
        _ => spec,
    };
    let target = b.target(&TargetSpec::read(COLOR, SIZE))?;
    let depth = b.target(&of_memory(of_samples(TargetSpec::plain(DEPTH, SIZE))))?;
    let blue = [0.0, 0.0, 1.0, 0.0];
    let color = match samples {
        1 => PassColor::cleared(target, blue),
        _ => {
            let held = b.target(&of_memory(of_samples(TargetSpec::plain(COLOR, SIZE))))?;
            let color = PassColor::cleared(held, blue).resolving(target);
            match lives {
                Lives::Kept => color,
                _ => color.stored(StoreAction::MultisampleResolve),
            }
        }
    };
    let depth = PassDepth::cleared(depth, 1.0).stored(match lives {
        Lives::Kept => StoreAction::Store,
        _ => StoreAction::DontCare,
    });
    let colors = [Some(adding(ColorState::new(COLOR)))];
    let spec = |fragment| {
        RenderPipelineSpec::new("smw_full", fragment, &colors)
            .multisampled(samples)
            .depth_stencil(Some(DEPTH), None)
    };
    let plain = b.pipeline(DRAWS, &spec("smw_plain"))?;
    let tests = depth_state(b, CompareFunction::Less, true)?;
    let mut steps = vec![
        RenderStep::Pipeline(plain),
        RenderStep::DepthStencilState(tests),
    ];
    steps.extend(drawn(b, &FIRST)?);
    let words = b.zeroed(16)?;
    // What the draws behind the command set anew: a state it replaced, and no box that holds.
    let (mut behind, mut boxed) = (None, None);
    if matches!(between, Between::Commands | Between::CommandsAndBarrier) {
        let state = b.pipeline(DRAWS, &spec("smw_plain").for_indirect_commands())?;
        let (at, color) = (b.floats(&[MIDDLE.depth])?, tint(b, MIDDLE.color)?);
        let mut descriptor = IcbDescriptor::new();
        descriptor.command_types = IndirectCommandType::DRAW;
        descriptor.max_vertex_buffer_bind_count = 1;
        descriptor.max_fragment_buffer_bind_count = 1;
        let command = EncodedCommand::Render(vec![
            RenderCommandStep::Pipeline(state),
            RenderCommandStep::VertexBuffer {
                buffer: at,
                offset: 0,
                index: 0,
            },
            RenderCommandStep::FragmentBuffer {
                buffer: color,
                offset: 0,
                index: 0,
            },
            RenderCommandStep::Draw {
                primitive: PrimitiveType::Triangle,
                first: 0,
                count: 3,
                instances: 1,
                base_instance: 0,
            },
        ]);
        let commands = b.commands(&descriptor, &[command])?;
        steps.extend([at, color].map(|buffer| RenderStep::UseBuffer {
            buffer,
            write: false,
            stages: STAGE_VERTEX | crate::case::STAGE_FRAGMENT,
        }));
        steps.extend([
            RenderStep::Scissor(LAST[0].over),
            RenderStep::ExecuteCommands {
                commands,
                first: 0,
                count: 1,
            },
        ]);
        // The encoder's pipeline state is the commands' choice now, and its box is not.
        (behind, boxed) = (Some(state), Some(LAST[0].over));
    }
    if matches!(between, Between::Barrier | Between::CommandsAndBarrier) {
        steps.push(RenderStep::BarrierScope {
            scope: BarrierScope::BUFFERS,
            after: RenderStages::VERTEX,
            before: RenderStages::VERTEX,
        });
    }
    match between {
        Between::Count => steps.push(counting(VisibilityResultMode::Counting)),
        Between::Store => {
            steps.push(RenderStep::Pipeline(b.pipeline(DRAWS, &spec("smw_store"))?));
            steps.push(RenderStep::fragment_buffer(words, 1));
            steps.extend(drawn(b, &MIDDLE)?);
            behind = Some(plain);
        }
        _ => {}
    }
    steps.extend(behind.map(RenderStep::Pipeline));
    for layer in &LAST {
        let steps_of = drawn(b, layer)?.into_iter();
        steps.extend(steps_of.filter(|step| match step {
            RenderStep::Scissor(over) => boxed != Some(*over),
            _ => true,
        }));
        boxed = None;
    }
    let mut pass = RenderPass::clearing(vec![color]).with_depth(depth);
    if between == Between::Count {
        steps.push(counting(VisibilityResultMode::Disabled));
        pass = pass.counting_into(words);
    }
    b.render(&[RenderWork::Pass(pass.drawing(steps))])?;
    b.shows_texels("target", target, SIZE, Element::F16, 4)?;
    match between {
        Between::Count => {
            let count = b.read(words, 8)?;
            b.shows("samples", count, Element::U64, 1);
        }
        // How often a fragment runs over four samples is the device's.
        Between::Store => {
            let runs = b.read(words, 4)?;
            match samples {
                1 => b.shows("runs", runs, Element::U32, 1),
                _ => b.shows_value("ran", Value::Bool(runs != [0; 4])),
            }
        }
        _ => {}
    }
    Ok(())
}
