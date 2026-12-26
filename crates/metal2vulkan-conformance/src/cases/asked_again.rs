//! More questions the suite's probes asked Metal once, each as a program whose answer is replayed.
//!
//! - `float-targets-blended-with-infinities`: the sums, minimums and maximums of eight sources and
//!   eight destinations in float targets, the two infinities among them. A sum of both is not drawn.
//! - `commands-written-on-another-queue`: a render and a compute command that kernels of a second
//!   queue encode anew each turn, run by the first queue, in an event's order.
//! - `commands-set-again-behind-their-execution`: render commands the host gives another primitive
//!   type or another state between an execution's encoding and its commit, and commands of the
//!   host's beside a kernel that encodes or copies others.
//! - `commands-made-for-none`: an indirect command buffer of no command, and its size.
//! - `resolved-into-a-texture-only-read`: four samples resolved into a texture whose usage names no
//!   render target, then drawn from and copied out.
//!
//! Every sum is exact in its format, and no edge passes through a pixel's centre.
//!
//! # Why this family is safe
//!
//! Each command is a blit, a dispatch of four threads at most or a draw over the target. A command
//! buffer waits for a value that another of the same call signals.

use super::frame_steps::{filled, over_words, CORNERS};
use super::frame_targets::{drawing, pass};
use super::surface_composites::FIXTURE;
use crate::case::{Abort, ArgumentSlot, STAGE_FRAGMENT, STAGE_VERTEX};
use crate::degradation::Degradation;
use crate::indirect_commands::{EncodedCommand, IcbDescriptor, RenderCommandStep};
use crate::render::{
    Blend, ColorState, PassColor, Queued, RenderPipelineSpec, RenderStep, RenderWork, ScissorBox,
    StageFunction, TargetSpec,
};
use crate::scene::{Bench, Scene};
use crate::transcript::Element;
use crate::values::StoreAction;
use metal2vulkan::metal::{
    BlendFactor, BlendOperation, IndirectCommandType, PixelFormat, PrimitiveType,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("float-targets-blended-with-infinities", infinities),
        Scene::new("commands-written-on-another-queue", other_queue).announcing(&[
            Degradation::HalfOutputFastMathBlend,
            Degradation::DevicePointSize,
        ]),
        Scene::new("commands-made-for-none", none),
        Scene::new("resolved-into-a-texture-only-read", only_read),
        Scene::new("commands-set-again-behind-their-execution", set_again),
    ]
}

const SIZE: [u32; 2] = [16, 8];

fn infinities(b: &mut Bench<'_>) {
    /// A row a source, a column a destination.
    const VALUES: [f32; 8] = [
        0.0,
        1.0,
        -2.5,
        0.5,
        f32::INFINITY,
        f32::NEG_INFINITY,
        3.0,
        0.25,
    ];
    const CELLS: [u32; 2] = [8, 8];
    let one = (BlendFactor::One, BlendFactor::One);
    for (form, format, element, lanes) in [
        ("r32float", PixelFormat::R32Float, Element::F32, 1),
        ("rg32float", PixelFormat::RG32Float, Element::F32, 2),
        ("rgba32float", PixelFormat::RGBA32Float, Element::F32, 4),
        ("r16float", PixelFormat::R16Float, Element::F16, 1),
        ("rgba16float", PixelFormat::RGBA16Float, Element::F16, 4),
    ] {
        for (name, operation) in [
            ("sum", BlendOperation::Add),
            ("minimum", BlendOperation::Min),
            ("maximum", BlendOperation::Max),
        ] {
            b.row(&format!("{form}/{name}"), |b| {
                let target = b.target(&TargetSpec::read(format, CELLS))?;
                let equation = (one.0, one.1, operation);
                let state = ColorState::new(format);
                let blend = state.blended(Blend::separate(equation, equation));
                let mut made = Vec::new();
                for state in [state, blend] {
                    let colors = [Some(state)];
                    let spec = RenderPipelineSpec::new("tob_rect", "tob_solid", &colors);
                    made.push(b.pipeline(FIXTURE, &spec)?);
                }
                let mut steps = vec![
                    RenderStep::Pipeline(made[0]),
                    RenderStep::vertex_buffer(b.floats(&CORNERS)?, 0),
                ];
                for (x, value) in (0u64..).zip(VALUES) {
                    steps.extend(filled(b, [value; 4], ScissorBox::new(x, 0, 1, 8))?);
                }
                steps.push(RenderStep::Pipeline(made[1]));
                for (y, source) in (0u64..).zip(VALUES) {
                    for (x, held) in (0u64..).zip(VALUES) {
                        // The sum of the two infinities is a NaN, whose bits are the device's.
                        if operation == BlendOperation::Add && (source + held).is_nan() {
                            continue;
                        }
                        steps.extend(filled(b, [source; 4], ScissorBox::new(x, y, 1, 1))?);
                    }
                }
                let color = PassColor::cleared(target, [9.0; 4]);
                b.render(&[pass(vec![color], None, steps)])?;
                b.shows_texels("stored", target, CELLS, element, lanes)
            });
        }
    }
}

fn other_queue(b: &mut Bench<'_>) {
    const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
    for (order, ahead) in [("in-order", false), ("second-queue-first", true)] {
        // A triangle, encoded at another place each turn.
        b.row(&format!("{order}/draws"), |b| {
            const ENCODES: &str = "shader_programs/counted_forms";
            const DRAWS: &str = "shader_programs/attachment_texels";
            let encode = b.kernel(ENCODES, "cf_encode")?;
            let colors = [Some(ColorState::new(FORMAT))];
            let green = StageFunction::of(b.library("icb_routed_writes")?, "irw_fragment");
            let spec = RenderPipelineSpec::of(StageFunction::named("at_box"), Some(green), &colors);
            let pipeline = b.pipeline(DRAWS, &spec.for_indirect_commands())?;
            let descriptor = IcbDescriptor {
                command_types: IndirectCommandType::DRAW,
                inherit_pipeline_state: true,
                max_vertex_buffer_bind_count: 1,
                ..IcbDescriptor::new()
            };
            let commands = b.commands(&descriptor, &[EncodedCommand::Render(Vec::new())])?;
            let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
            let mut turns = Vec::new();
            let mut targets = Vec::new();
            for x in [-0.75, 0.25, -0.25] {
                let place = b.floats(&[x, -1.0, x + 0.5, 1.0, 0.0, 0.0, 0.0, 0.0])?;
                let target = b.target(&TargetSpec::read(FORMAT, SIZE))?;
                let steps = vec![
                    RenderStep::Pipeline(pipeline),
                    RenderStep::UseBuffer {
                        buffer: place,
                        write: false,
                        stages: STAGE_VERTEX,
                    },
                    RenderStep::ExecuteCommands {
                        commands,
                        first: 0,
                        count: 1,
                    },
                ];
                let color = PassColor::cleared(target, [1.0, 0.0, 0.0, 1.0]);
                turns.push([
                    over_words(encode, vec![(table, 0), (place, 0)], 1),
                    pass(vec![color], None, steps),
                ]);
                targets.push(target);
            }
            by_turns(b, turns, ahead)?;
            for (turn, target) in targets.into_iter().enumerate() {
                b.shows_texels(&format!("turn-{turn}"), target, SIZE, Element::U8, 4)?;
            }
            Ok(())
        });
        // A point of 4 pixels a side, the same.
        b.row(&format!("{order}/points"), |b| {
            const COMMANDS: &str = "icb_routed_writes";
            let encode = b.kernel(COMMANDS, "irw_encode_point")?;
            let colors = [Some(ColorState::new(FORMAT))];
            let spec = RenderPipelineSpec::new("irw_point_vertex", "irw_fragment", &colors);
            let pipeline = b.pipeline(COMMANDS, &spec.for_indirect_commands())?;
            let descriptor = IcbDescriptor {
                command_types: IndirectCommandType::DRAW,
                inherit_pipeline_state: true,
                max_vertex_buffer_bind_count: 1,
                ..IcbDescriptor::new()
            };
            let commands = b.commands(&descriptor, &[EncodedCommand::Render(Vec::new())])?;
            let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
            let mut turns = Vec::new();
            let mut targets = Vec::new();
            for [x, y] in [[3.0, 3.0], [11.0, 4.0], [6.0, 5.0]] {
                let place = b.floats(&[x / 8.0 - 1.0, 1.0 - y / 4.0, 0.0, 1.0])?;
                let target = b.target(&TargetSpec::read(FORMAT, SIZE))?;
                let steps = vec![
                    RenderStep::Pipeline(pipeline),
                    RenderStep::UseBuffer {
                        buffer: place,
                        write: false,
                        stages: STAGE_VERTEX,
                    },
                    RenderStep::ExecuteCommands {
                        commands,
                        first: 0,
                        count: 1,
                    },
                ];
                let color = PassColor::cleared(target, [1.0, 0.0, 0.0, 1.0]);
                turns.push([
                    over_words(encode, vec![(table, 0), (place, 0)], 1),
                    pass(vec![color], None, steps),
                ]);
                targets.push(target);
            }
            by_turns(b, turns, ahead)?;
            for (turn, target) in targets.into_iter().enumerate() {
                b.shows_texels(&format!("turn-{turn}"), target, SIZE, Element::U8, 4)?;
            }
            Ok(())
        });
        // Two commands more each turn, each turn's sums in a buffer of its own.
        b.row(&format!("{order}/dispatches"), |b| {
            const COMMANDS: &str = "icb_inherited_dispatches";
            const COUNT: u32 = 6;
            const LENGTH: usize = 4 * 257;
            let encode = b.kernel(COMMANDS, "cid_encode")?;
            let pipeline = b.kernel_for_commands(COMMANDS, "cid_count")?;
            let descriptor = IcbDescriptor {
                command_types: IndirectCommandType::CONCURRENT_DISPATCH,
                inherit_pipeline_state: true,
                inherit_buffers: true,
                ..IcbDescriptor::new()
            };
            let blank: Vec<EncodedCommand> = (0..COUNT)
                .map(|_| EncodedCommand::Compute(Vec::new()))
                .collect();
            let commands = b.commands(&descriptor, &blank)?;
            let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
            let input = b.words(&(0..256).map(|at| 3 * at + 1).collect::<Vec<u32>>())?;
            let bias = b.words(&[11])?;
            let mut turns = Vec::new();
            let mut sums = Vec::new();
            for turn in 1..=COUNT / 2 {
                let into = b.zeroed(LENGTH)?;
                let multiplier = b.words(&[turn])?;
                turns.push([
                    over_words(encode, vec![(table, 0)], 2 * turn),
                    RenderWork::InheritedComputeCommands {
                        pipeline,
                        buffers: vec![(input, 0), (into, 0), (multiplier, 0), (bias, 0)],
                        commands,
                        first: 0,
                        count: u64::from(COUNT),
                    },
                ]);
                sums.push(into);
            }
            by_turns(b, turns, ahead)?;
            for (turn, into) in sums.into_iter().enumerate() {
                let held = b.read(into, LENGTH)?;
                b.shows(
                    &format!("turn-{turn}/sum"),
                    held[..4].to_vec(),
                    Element::U32,
                    1,
                );
                b.shows(
                    &format!("turn-{turn}/counts"),
                    held[4..].to_vec(),
                    Element::U32,
                    64,
                );
            }
            Ok(())
        });
    }
}

/// Each of `turns`: its first piece on the second queue, then its second on the first, every
/// command buffer behind the one before it by an event. `ahead` commits the second queue's first.
fn by_turns(b: &mut Bench<'_>, turns: Vec<[RenderWork; 2]>, ahead: bool) -> Result<(), Abort> {
    let mut queued = Vec::new();
    for (at, piece) in (0u64..).zip(turns.into_iter().flatten()) {
        let mut work = Vec::new();
        if at > 0 {
            work.push(RenderWork::WaitForEvent(at));
        }
        work.extend([piece, RenderWork::SignalEvent(at + 1)]);
        queued.push(Queued {
            other: at % 2 == 0,
            work,
        });
    }
    if ahead {
        queued.sort_by_key(|queued| !queued.other);
    }
    b.render_on_queues(&queued)
}

fn none(b: &mut Bench<'_>) {
    b.row("draws", |b| {
        let descriptor = IcbDescriptor {
            command_types: IndirectCommandType::DRAW,
            inherit_pipeline_state: true,
            inherit_buffers: true,
            ..IcbDescriptor::new()
        };
        let commands = b.commands(&descriptor, &[])?;
        b.shows_command_count("size", commands)
    });
}

fn only_read(b: &mut Bench<'_>) {
    for (form, format, element, lanes) in [
        ("rgba8unorm", PixelFormat::RGBA8Unorm, Element::U8, 4),
        (
            "bgra8unorm-srgb",
            PixelFormat::BGRA8UnormSRGB,
            Element::U8,
            4,
        ),
        ("rgba16float", PixelFormat::RGBA16Float, Element::F16, 4),
        ("r32float", PixelFormat::R32Float, Element::F32, 1),
    ] {
        for (kind, written) in [("read", false), ("read-and-written", true)] {
            b.row(&format!("{form}/{kind}"), |b| {
                let samples = b.target(&TargetSpec::plain(format, SIZE).multisampled(4))?;
                let spec = TargetSpec::read(format, SIZE).unrendered();
                let resolved = b.target(&match written {
                    true => spec.written(),
                    false => spec,
                })?;
                let shown = b.target(&TargetSpec::read(format, SIZE))?;
                let colors = [Some(ColorState::new(format))];
                let solid = RenderPipelineSpec::new("tob_rect", "tob_solid", &colors);
                let solid = b.pipeline(FIXTURE, &solid.multisampled(4))?;
                let reads = RenderPipelineSpec::new("tob_rect", "tob_read", &colors);
                let reads = b.pipeline(FIXTURE, &reads)?;
                let corners = b.floats(&CORNERS)?;
                let mut work = Vec::new();
                for (color, over) in [
                    ([1.0, 0.0, 1.0, 1.0], ScissorBox::new(1, 1, 9, 5)),
                    ([0.0, 1.0, 1.0, 0.0], ScissorBox::new(6, 2, 9, 5)),
                ] {
                    let mut steps = vec![
                        RenderStep::Pipeline(solid),
                        RenderStep::vertex_buffer(corners, 0),
                    ];
                    steps.extend(filled(b, color, over)?);
                    let color = match work.is_empty() {
                        true => PassColor::cleared(samples, [0.0, 0.0, 0.0, 1.0]),
                        false => PassColor::loaded(samples),
                    };
                    let color = color
                        .resolving(resolved)
                        .stored(StoreAction::StoreAndMultisampleResolve);
                    work.push(pass(vec![color], None, steps));
                }
                let whole = ScissorBox::new(0, 0, SIZE[0].into(), SIZE[1].into());
                let draws = drawing((reads, corners), resolved, whole);
                let color = PassColor::cleared(shown, [0.0; 4]);
                work.push(pass(vec![color], None, draws));
                b.render(&work)?;
                b.shows_texels("resolved", resolved, SIZE, element, lanes)?;
                b.shows_texels("drawn-from", shown, SIZE, element, lanes)
            });
        }
    }
}

/// Draws of the host's own beside what an execution, a kernel's encoding or a kernel's copy asks of
/// the same buffer.
fn set_again(b: &mut Bench<'_>) {
    const DRAWS: &str = "shader_programs/attachment_texels";
    const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
    let (triangle, strip) = (PrimitiveType::Triangle, PrimitiveType::TriangleStrip);
    for name in [
        "another-type",
        "another-state",
        "beside-a-kernel-that-encodes",
        "beside-a-kernel-that-copies",
    ] {
        b.row(name, |b| {
            let own_state = name == "another-state";
            // The left half of the target, and the right.
            let places = [[-1.0, 0.0], [0.0, 1.0]]
                .map(|[from, to]| [from, -1.0, to, 1.0, 0.0, 0.0, 0.0, 0.0]);
            let places = [b.floats(&places[0])?, b.floats(&places[1])?];
            let colors = [Some(ColorState::new(FORMAT))];
            let color = b.floats(&[0.0, 1.0, 0.0, 1.0])?;
            let spec = RenderPipelineSpec::new("at_box", "at_color", &colors);
            let first = b.pipeline(DRAWS, &spec.for_indirect_commands())?;
            let descriptor = IcbDescriptor {
                command_types: IndirectCommandType::DRAW,
                inherit_pipeline_state: !own_state,
                max_vertex_buffer_bind_count: 1,
                max_fragment_buffer_bind_count: 1,
                ..IcbDescriptor::new()
            };
            let steps = |state, place, primitive, count| {
                let mut steps: Vec<RenderCommandStep> = Option::into_iter(state)
                    .map(RenderCommandStep::Pipeline)
                    .collect();
                steps.extend([
                    RenderCommandStep::VertexBuffer {
                        buffer: place,
                        offset: 0,
                        index: 0,
                    },
                    RenderCommandStep::FragmentBuffer {
                        buffer: color,
                        offset: 0,
                        index: 0,
                    },
                    RenderCommandStep::Draw {
                        primitive,
                        first: 0,
                        count,
                        instances: 1,
                        base_instance: 0,
                    },
                ]);
                steps
            };
            let state = own_state.then_some(first);
            let render = EncodedCommand::Render;
            let target = b.target(&TargetSpec::read(FORMAT, SIZE))?;
            let executed = |commands, count| {
                let mut steps = Vec::new();
                if !own_state {
                    steps.push(RenderStep::Pipeline(first));
                }
                for buffer in [places[0], places[1], color] {
                    steps.push(RenderStep::UseBuffer {
                        buffer,
                        write: false,
                        stages: STAGE_VERTEX | STAGE_FRAGMENT,
                    });
                }
                steps.push(RenderStep::ExecuteCommands {
                    commands,
                    first: 0,
                    count,
                });
                let color = PassColor::cleared(target, [1.0, 0.0, 0.0, 1.0]);
                pass(vec![color], None, steps)
            };
            let work = match name {
                "another-type" | "another-state" => {
                    let commands =
                        b.commands(&descriptor, &[render(steps(state, places[0], triangle, 3))])?;
                    let second = match own_state {
                        true => {
                            let half = RenderPipelineSpec::new("at_box", "at_half", &colors);
                            Some(b.pipeline(DRAWS, &half.for_indirect_commands())?)
                        }
                        false => None,
                    };
                    let (primitive, count) = match own_state {
                        true => (triangle, 3),
                        false => (strip, 4),
                    };
                    vec![
                        executed(commands, 1),
                        RenderWork::EncodeCommand {
                            commands,
                            at: 0,
                            command: render(steps(second, places[1], primitive, count)),
                        },
                    ]
                }
                "beside-a-kernel-that-encodes" => {
                    // The kernel encodes command 0, whose fragment buffer the host set.
                    let commands = b.commands(
                        &descriptor,
                        &[
                            render(steps(None, places[1], triangle, 3)),
                            render(steps(None, places[1], strip, 4)),
                        ],
                    )?;
                    let encode = b.kernel("shader_programs/counted_forms", "cf_encode")?;
                    let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
                    vec![
                        over_words(encode, vec![(table, 0), (places[0], 0)], 1),
                        executed(commands, 2),
                    ]
                }
                _ => {
                    let from =
                        b.commands(&descriptor, &[render(steps(None, places[1], strip, 4))])?;
                    let into = b.commands(
                        &descriptor,
                        &[
                            render(steps(None, places[0], triangle, 3)),
                            render(Vec::new()),
                        ],
                    )?;
                    let copies = b.kernel("icb_command_copies", "icb_copies_render")?;
                    let table =
                        b.arguments(&[ArgumentSlot::Commands(into), ArgumentSlot::Commands(from)])?;
                    let pairs = b.words(&[1, 0])?;
                    vec![
                        over_words(copies, vec![(table, 0), (pairs, 0)], 1),
                        executed(into, 2),
                    ]
                }
            };
            b.render(&work)?;
            b.shows_texels("drawn", target, SIZE, Element::U8, 4)
        });
    }
}
