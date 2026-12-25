//! Executions of an indirect command buffer between changes of what its commands take from the
//! encoder: the render state no command may set, and the buffers and the pipeline of a buffer that
//! inherits them.
//!
//! - `indirect-commands-between-state-changes`: cull mode and winding, stencil references, the
//!   blend colour, viewports and scissors.
//! - `indirect-commands-between-depth-changes`: depth/stencil states with depths laid by commands,
//!   and the depth bias.
//! - `indirect-commands-between-binding-changes`: buffers inherited by commands that each set a
//!   pipeline, and pipelines inherited by commands that each set their buffers.
//!
//! A row is one pass over a target of eight strips. It takes turns (`Turn`): each states the
//! row's render state whole and then executes commands or draws the same itself. Metal does not say
//! what an encoder holds behind an execution, so no turn rests on what one before it set. Command
//! `n` fills strip `n % 8` with the first or, from 8 on, the second of the strip's two colours.
//!
//! [`super::indirect_command_depth`] sets a scissor and a viewport once before one execution, and
//! binds the buffers and the pipeline its commands inherit once.
//!
//! Four rows execute one command at a time (`Fills::Each`), since Metal's own answer to longer
//! ranges between their state changes is not steady. Of 150 runs of such rows on an Apple M3 Max
//! under macOS 27.0.1, 27 differed where the depth/stencil state changed, 41 where the stencil
//! references did and 2 where the scissor did; where the viewport changed all 150 were alike and not
//! what the same commands draw in executions of one. Those drew alike every time. The other rows keep
//! their ranges.
//!
//! Every colour is a code of its format and every edge lies between pixels. No command sets a render
//! state, and none sets a pipeline in a buffer that inherits it, which end Metal's process. Every
//! pipeline is made with `supportIndirectCommandBuffers`.

use super::surface_composites::{FIXTURE, FORMAT, SIZE, WHOLE};
use crate::case::{Abort, Handle};
use crate::indirect_commands::{EncodedCommand, IcbDescriptor, RenderCommandStep};
use crate::render::{
    Blend, BlendColorChannels, ColorState, DepthBiasValues, PassColor, PassDepth, PassStencil,
    RenderPass, RenderPipelineSpec, RenderStep, RenderWork, ScissorBox, TargetSpec, ViewportRect,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::state::DepthStencilDescriptor;
use metal2vulkan::metal::{
    BlendFactor, ColorWriteMask, CompareFunction, CullMode, IndirectCommandType, PixelFormat,
    PrimitiveType, StencilOperation, Winding,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("indirect-commands-between-state-changes", states),
        Scene::new("indirect-commands-between-depth-changes", depths),
        Scene::new("indirect-commands-between-binding-changes", bindings),
    ]
}

/// The strips of the target, four texels wide each.
const STRIPS: u32 = 8;
/// The commands of a buffer: every strip in its first colour, then in its second.
const COMMANDS: u32 = 2 * STRIPS;
/// The bytes from one command's corners or colour to the next's.
const STRIDE: u64 = 16;

/// The corners of each command's strip, in clip space.
fn corners() -> Vec<f32> {
    (0..COMMANDS)
        .flat_map(|command| {
            let left = (command % STRIPS) as f32 * 0.25 - 1.0;
            [left, -1.0, left + 0.25, 1.0]
        })
        .collect()
}

/// Each command's colour, of codes no other holds.
fn colors() -> Vec<f32> {
    let code = |code: u32| code as f32 / 255.0;
    (0..COMMANDS)
        .flat_map(|command| {
            [
                code(15 + 15 * command),
                code(200 - 8 * command),
                code(60 + command),
                1.0,
            ]
        })
        .collect()
}

/// What a turn does once its state is set.
#[derive(Clone, Copy)]
enum Fills {
    /// `executeCommandsInBuffer:withRange:` of so many commands from the first.
    Commands(u32, u32),
    /// The same commands, each in an execution of its own.
    Each(u32, u32),
    /// The encoder's own draw of what the command of this number draws.
    Drawn(u32),
}
use Fills::{Commands, Drawn, Each};

/// One turn of a pass: the state it sets, whole, and what it fills under it.
type Turn = (Vec<RenderStep>, Fills);

/// What a pass draws with: the pipeline of the encoder's own draws, the commands, and the corners
/// and the colours.
struct Held {
    pipeline: Handle,
    commands: Handle,
    corners: Handle,
    colors: Handle,
}

/// The bindings of command `command`.
fn bound(held: &Held, command: u32) -> [RenderStep; 2] {
    let offset = u64::from(command) * STRIDE;
    [
        RenderStep::VertexBuffer {
            buffer: held.corners,
            offset,
            index: 0,
        },
        RenderStep::FragmentBuffer {
            buffer: held.colors,
            offset,
            index: 0,
        },
    ]
}

/// The steps of `turns`, the encoder's pipeline and bindings set in each. The colours are made
/// resident with the corners, as the commands' addresses name them to nothing.
fn steps(held: &Held, turns: &[Turn]) -> Vec<RenderStep> {
    let used = [
        (held.corners, crate::case::STAGE_VERTEX),
        (held.colors, crate::case::STAGE_FRAGMENT),
    ];
    let mut steps: Vec<RenderStep> = (used.into_iter())
        .map(|(buffer, stages)| RenderStep::UseBuffer {
            buffer,
            write: false,
            stages,
        })
        .collect();
    for (state, fills) in turns {
        steps.push(RenderStep::Pipeline(held.pipeline));
        steps.extend(state.iter().cloned());
        let execution = |first, count| RenderStep::ExecuteCommands {
            commands: held.commands,
            first: u64::from(first),
            count: u64::from(count),
        };
        match *fills {
            Commands(first, count) => steps.push(execution(first, count)),
            Each(first, count) => {
                steps.extend((first..first + count).map(|command| execution(command, 1)));
            }
            Drawn(command) => {
                steps.extend(bound(held, command));
                steps.push(draw(PrimitiveType::Triangle, 6));
            }
        }
    }
    steps
}

/// The draw of one command.
const FILL: RenderCommandStep = RenderCommandStep::Draw {
    primitive: PrimitiveType::Triangle,
    first: 0,
    count: 6,
    instances: 1,
    base_instance: 0,
};

/// A buffer's descriptor: plain draws with a buffer a stage.
fn descriptor() -> IcbDescriptor {
    IcbDescriptor {
        command_types: IndirectCommandType::DRAW,
        max_vertex_buffer_bind_count: 1,
        max_fragment_buffer_bind_count: 1,
        ..IcbDescriptor::new()
    }
}

/// The two calls that bind a command's own corners and colour.
fn own_buffers(corners: Handle, colors: Handle, command: u32) -> [RenderCommandStep; 2] {
    let offset = u64::from(command) * STRIDE;
    [
        RenderCommandStep::VertexBuffer {
            buffer: corners,
            offset,
            index: 0,
        },
        RenderCommandStep::FragmentBuffer {
            buffer: colors,
            offset,
            index: 0,
        },
    ]
}

/// The pipeline `spec` and the commands that each set it, their corners and their colour.
fn held(b: &mut Bench<'_>, spec: RenderPipelineSpec<'_>, colors: &[f32]) -> Result<Held, Abort> {
    let pipeline = b.pipeline(FIXTURE, &spec.for_indirect_commands())?;
    let corners = b.floats(&corners())?;
    let colors = b.floats(colors)?;
    let commands: Vec<EncodedCommand> = (0..COMMANDS)
        .map(|command| {
            let mut steps = vec![RenderCommandStep::Pipeline(pipeline)];
            steps.extend(own_buffers(corners, colors, command));
            steps.push(FILL);
            EncodedCommand::Render(steps)
        })
        .collect();
    let commands = b.commands(&descriptor(), &commands)?;
    Ok(Held {
        pipeline,
        commands,
        corners,
        colors,
    })
}

/// `pass` over a target cleared to black, and the target.
fn shown(
    b: &mut Bench<'_>,
    steps: Vec<RenderStep>,
    with: impl FnOnce(RenderPass) -> RenderPass,
) -> Result<(), Abort> {
    let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
    let color = PassColor::cleared(screen, [0.0, 0.0, 0.0, 1.0]);
    let pass = with(RenderPass::clearing(vec![color])).drawing(steps);
    b.render(&[RenderWork::Pass(pass)])?;
    b.shows_texels("screen", screen, SIZE, Element::U8, 4)
}

fn states(b: &mut Bench<'_>) {
    const PLAIN: [Option<ColorState>; 1] = [Some(ColorState::new(FORMAT))];
    let plain = || RenderPipelineSpec::new("tob_rect", "tob_solid", &PLAIN);
    b.row("cull-and-winding", |b| {
        let held = held(b, plain(), &colors())?;
        let under = |cull, winding| vec![RenderStep::Cull(cull), RenderStep::FrontFacing(winding)];
        let (cw, ccw) = (Winding::Clockwise, Winding::CounterClockwise);
        let turns = [
            (under(CullMode::None, cw), Commands(0, 1)),
            (under(CullMode::Back, cw), Commands(1, 1)),
            (under(CullMode::Back, ccw), Commands(2, 1)),
            (under(CullMode::Front, ccw), Commands(3, 1)),
            (under(CullMode::Front, ccw), Drawn(4)),
            (under(CullMode::Front, cw), Commands(5, 1)),
            (under(CullMode::Back, cw), Commands(8, 2)),
            (under(CullMode::Back, ccw), Drawn(6)),
            (under(CullMode::None, ccw), Commands(7, 1)),
        ];
        shown(b, steps(&held, &turns), |pass| pass)
    });
    b.row("stencil-references", |b| {
        let format = PixelFormat::Stencil8;
        let marks = b.target(&TargetSpec::plain(format, SIZE))?;
        let held = held(b, plain().depth_stencil(None, Some(format)), &colors())?;
        let mut faces = Vec::new();
        for (compare, passes) in [
            (CompareFunction::Always, StencilOperation::Replace),
            (CompareFunction::Equal, StencilOperation::Keep),
        ] {
            let mut state = DepthStencilDescriptor::default();
            for face in [&mut state.front_face_stencil, &mut state.back_face_stencil] {
                face.stencil_compare_function = compare;
                face.depth_stencil_pass_operation = passes;
            }
            faces.push(b.depth_state(&state)?);
        }
        let under = |state: usize, reference| {
            vec![
                RenderStep::DepthStencilState(faces[state]),
                RenderStep::StencilReference(reference),
            ]
        };
        // Every strip marked with its number, by commands and by the encoder's draws.
        let mut turns: Vec<Turn> = (0..STRIPS)
            .map(|strip| match strip % 3 {
                2 => (under(0, strip), Drawn(strip)),
                _ => (under(0, strip), Commands(strip, 1)),
            })
            .collect();
        turns.extend([
            (under(1, 2), Each(8, 8)),
            (under(1, 5), Each(8, 4)),
            (under(1, 6), Drawn(14)),
            (under(1, 4), Each(11, 3)),
            (
                vec![
                    RenderStep::DepthStencilState(faces[1]),
                    RenderStep::StencilReferences { front: 0, back: 7 },
                ],
                Each(8, 8),
            ),
        ]);
        let steps = steps(&held, &turns);
        shown(b, steps, |pass| {
            pass.with_stencil(PassStencil::cleared(marks, 0xff))
        })
    });
    b.row("blend-color", |b| {
        let scaled = Blend::added(BlendFactor::BlendColor, BlendFactor::Zero);
        let state = [Some(ColorState::new(FORMAT).blended(scaled))];
        let white = [1.0; 4 * COMMANDS as usize];
        let spec = RenderPipelineSpec::new("tob_rect", "tob_solid", &state);
        let held = held(b, spec, &white)?;
        let under = |codes: [u8; 4]| {
            let color = codes.map(|code| f32::from(code) / 255.0);
            vec![RenderStep::BlendColor(BlendColorChannels::new(color))]
        };
        let turns = [
            (under([255, 0, 0, 255]), Commands(0, 1)),
            (under([10, 200, 30, 40]), Commands(1, 2)),
            (under([90, 80, 70, 60]), Drawn(3)),
            (under([1, 2, 3, 4]), Commands(4, 1)),
            (under([0, 255, 0, 255]), Commands(5, 1)),
            (under([0, 0, 255, 128]), Drawn(6)),
            (under([33, 66, 99, 132]), Commands(15, 1)),
        ];
        shown(b, steps(&held, &turns), |pass| pass)
    });
    let viewport = |x: f64, y: f64, width: f64, height: f64| {
        RenderStep::Viewport(ViewportRect::new([x, y], [width, height]))
    };
    b.row("viewport", |b| {
        let held = held(b, plain(), &colors())?;
        let turns = [
            (vec![viewport(0.0, 0.0, 32.0, 5.0)], Each(0, 5)),
            (vec![viewport(0.0, 5.0, 32.0, 3.0)], Each(8, 3)),
            (vec![viewport(16.0, 5.0, 16.0, 3.0)], Drawn(3)),
            (vec![viewport(16.0, 9.0, 16.0, 7.0)], Each(0, 8)),
            (vec![viewport(0.0, 9.0, 32.0, 7.0)], Each(9, 2)),
        ];
        shown(b, steps(&held, &turns), |pass| pass)
    });
    b.row("scissor", |b| {
        let held = held(b, plain(), &colors())?;
        let under =
            |x, y, width, height| vec![RenderStep::Scissor(ScissorBox::new(x, y, width, height))];
        let turns = [
            (under(1, 0, 13, 4), Each(0, 8)),
            (under(3, 3, 22, 5), Each(8, 6)),
            (under(26, 1, 3, 9), Drawn(6)),
            (vec![RenderStep::Scissor(WHOLE)], Commands(7, 1)),
            (under(5, 11, 25, 2), Each(0, 16)),
        ];
        shown(b, steps(&held, &turns), |pass| pass)
    });
}

/// The viewport of the whole target whose near plane, where every strip lies, is at `depth`.
fn at_depth(depth: f64) -> RenderStep {
    super::frame_steps::at_depth(depth)
}

fn depths(b: &mut Bench<'_>) {
    const FORMAT_OF_DEPTH: PixelFormat = PixelFormat::Depth32Float;
    let colors_of = [Some(ColorState::new(FORMAT))];
    let spec = || {
        RenderPipelineSpec::new("tob_rect", "tob_solid", &colors_of)
            .depth_stencil(Some(FORMAT_OF_DEPTH), None)
    };
    b.row("depth-state", |b| {
        let depth = b.target(&TargetSpec::plain(FORMAT_OF_DEPTH, SIZE))?;
        let held = held(b, spec(), &colors())?;
        let mut state = |compare, writes| super::frame_steps::depth_state(b, compare, writes);
        let nearer = state(CompareFunction::Less, true)?;
        let any = state(CompareFunction::Always, false)?;
        let equal = state(CompareFunction::Equal, false)?;
        let farther = state(CompareFunction::Greater, true)?;
        let under = |state, depth| vec![RenderStep::DepthStencilState(state), at_depth(depth)];
        let turns = [
            (under(nearer, 0.5), Each(0, 8)),
            (under(nearer, 0.25), Commands(8, 1)),
            (under(nearer, 0.75), Commands(9, 1)),
            (under(any, 0.75), Commands(10, 1)),
            // Strip 2 kept the depth it had, and strip 0 has another.
            (under(equal, 0.5), Each(0, 3)),
            (under(equal, 0.5), Drawn(11)),
            (under(farther, 0.75), Each(12, 2)),
            (under(nearer, 0.625), Commands(4, 1)),
            (under(farther, 0.375), Drawn(14)),
            (under(nearer, 0.375), Each(8, 8)),
        ];
        shown(b, steps(&held, &turns), |pass| {
            pass.with_depth(PassDepth::cleared(depth, 1.0))
        })
    });
    b.row("depth-bias", |b| {
        let depth = b.target(&TargetSpec::plain(FORMAT_OF_DEPTH, SIZE))?;
        let held = held(b, spec(), &colors())?;
        let laid = super::frame_steps::depth_state(b, CompareFunction::Always, true)?;
        let nearer = super::frame_steps::depth_state(b, CompareFunction::Less, false)?;
        let under = |state, bias| {
            vec![
                RenderStep::DepthStencilState(state),
                at_depth(0.5),
                RenderStep::DepthBias(DepthBiasValues::new(bias, 0.0, 0.0)),
            ]
        };
        let turns = [
            (under(laid, 0.0), Commands(0, 8)),
            (under(nearer, 0.0), Commands(8, 1)),
            (under(nearer, -16.0), Commands(9, 1)),
            (under(nearer, 16.0), Commands(10, 1)),
            (under(nearer, -16.0), Drawn(11)),
            (under(nearer, 0.0), Commands(12, 1)),
            (under(nearer, 0.0), Drawn(13)),
            (under(nearer, -16.0), Commands(14, 2)),
        ];
        shown(b, steps(&held, &turns), |pass| {
            pass.with_depth(PassDepth::cleared(depth, 1.0))
        })
    });
}

fn bindings(b: &mut Bench<'_>) {
    // Two pipelines told apart by the channels they write.
    let masked = |mask| [Some(ColorState::new(FORMAT).masked(mask))];
    let (red, all) = (masked(ColorWriteMask::RED), masked(ColorWriteMask::ALL));
    let made = |b: &mut Bench<'_>| -> Result<[Handle; 2], Abort> {
        let mut pipeline = |state| {
            let spec = RenderPipelineSpec::new("tob_rect", "tob_solid", state);
            b.pipeline(FIXTURE, &spec.for_indirect_commands())
        };
        Ok([pipeline(&all)?, pipeline(&red)?])
    };
    b.row("buffers-inherited", |b| {
        let pipelines = made(b)?;
        let corners = b.floats(&corners())?;
        let colors = b.floats(&colors())?;
        let commands = pipelines.map(|pipeline| {
            EncodedCommand::Render(vec![RenderCommandStep::Pipeline(pipeline), FILL])
        });
        let descriptor = IcbDescriptor {
            inherit_buffers: true,
            ..descriptor()
        };
        let held = Held {
            pipeline: pipelines[0],
            commands: b.commands(&descriptor, &commands)?,
            corners,
            colors,
        };
        // Which strip's bindings the encoder holds, and which of the two commands runs under them.
        let turns = [
            (0, Commands(0, 1)),
            (1, Commands(1, 1)),
            (10, Commands(0, 1)),
            (3, Drawn(3)),
            (12, Commands(1, 1)),
            (5, Commands(0, 2)),
            (14, Commands(1, 1)),
            (7, Commands(0, 1)),
        ]
        .map(|(strip, fills)| (bound(&held, strip).to_vec(), fills));
        shown(b, steps(&held, &turns), |pass| pass)
    });
    b.row("pipeline-inherited", |b| {
        let pipelines = made(b)?;
        let corners = b.floats(&corners())?;
        let colors = b.floats(&colors())?;
        let commands: Vec<EncodedCommand> = (0..COMMANDS)
            .map(|command| {
                let mut steps = own_buffers(corners, colors, command).to_vec();
                steps.push(FILL);
                EncodedCommand::Render(steps)
            })
            .collect();
        let descriptor = IcbDescriptor {
            inherit_pipeline_state: true,
            ..descriptor()
        };
        let held = Held {
            pipeline: pipelines[0],
            commands: b.commands(&descriptor, &commands)?,
            corners,
            colors,
        };
        let turns = [
            (0, Commands(0, 2)),
            (1, Commands(2, 1)),
            (1, Commands(9, 1)),
            (0, Drawn(3)),
            (0, Commands(12, 1)),
            (1, Drawn(5)),
            (1, Commands(6, 2)),
            (0, Commands(15, 1)),
        ]
        .map(|(pipeline, fills): (usize, Fills)| {
            (vec![RenderStep::Pipeline(pipelines[pipeline])], fills)
        });
        shown(b, steps(&held, &turns), |pass| pass)
    });
}
