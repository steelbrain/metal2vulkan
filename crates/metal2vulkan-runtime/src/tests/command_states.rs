//! What the CPU sets of an indirect command buffer's commands beside their records
//! (`crate::command_states`), on each device: their own pipeline state and their primitive type.

use std::sync::{Arc, Weak};

use metal2vulkan::metal::{IndexType, PrimitiveType};
use metal2vulkan::pipeline::{IndirectDrawLayout, RuntimeFact};

use crate::command_functions::Types;
use crate::command_records::{CommandRecords, RecordedDraw};
use crate::command_states::{CommandStates, Primitives, StripIndices, Uncommitted};
use crate::indirect::{CommandDraws, IndirectCommandType, Records};

/// The types of a function's draws that name `each`.
pub(crate) fn types(each: &[PrimitiveType]) -> Types {
    let mut types = Types::default();
    for &of in each {
        let fact = RuntimeFact::EncodedDraw {
            primitive_type: Some(of),
            indexed: false,
        };
        assert!(types.state(fact));
    }
    types
}

/// A buffer whose functions name one type for every draw, and whose CPU names none, runs its
/// commands once; of several types, or of one beside the CPU's, a run says each its commands may be
/// of. The CPU's reset of every command takes them back once nothing that may write them runs.
#[test]
fn a_run_s_types_are_the_cpu_s_and_the_functions() {
    use PrimitiveType::{Line, Point, Triangle, TriangleStrip};
    let states = CommandStates::new(4, true);
    let runs = || {
        (states.runs(&Uncommitted::of(0), 0..4).iter())
            .map(|run| {
                let several: Vec<_> = run.types().iter().map(|of| of.primitive_type).collect();
                match several.is_empty() {
                    true => (run.commands.clone(), vec![run.primitives.primitive_type]),
                    false => (run.commands.clone(), several),
                }
            })
            .collect::<Vec<_>>()
    };
    let by = Uncommitted::of(0);
    let join = |by: &Arc<Uncommitted>, each: &[PrimitiveType]| states.join_draws(by, types(each));
    assert!(matches!(join(&by, &[Triangle]), Ok(false)), "triangles");
    assert_eq!(runs(), [(0..4, vec![Triangle])]);
    assert!(!states.kept(), "triangles alone are kept nowhere");
    // A command the CPU gives another type may be the function's triangles.
    let cpu = |command, of| states.set_primitives((command, 4), Primitives::new(of));
    assert!(matches!(cpu(1, Line), Ok(true)));
    let beside = [
        (0..1, vec![Triangle]),
        (1..2, vec![Line, Triangle]),
        (2..4, vec![Triangle]),
    ];
    assert_eq!(runs(), beside);
    states.reset(0..4);
    let after = [(0..4, vec![Triangle])];
    assert_eq!(
        runs(),
        after,
        "the functions' triangles are what a reset is"
    );
    drop(by);
    states.reset(0..4);

    // Points alone: nothing drew a triangle.
    let by = Uncommitted::of(0);
    assert!(join(&by, &[Point]).is_ok());
    assert_eq!(runs(), [(0..4, vec![Point])]);
    assert!(join(&by, &[TriangleStrip]).is_ok());
    assert_eq!(runs(), [(0..4, vec![Point, TriangleStrip])]);
    assert!(cpu(2, Triangle).is_ok());
    assert_eq!(runs(), [(0..4, vec![Triangle, Point, TriangleStrip])]);
    // Another command buffer that may run after the functions was encoded without a new type.
    let other = Uncommitted::of(0);
    assert_eq!(states.runs(&other, 0..1).len(), 1);
    assert!(join(&by, &[Point]).is_ok(), "one it was encoded with");
    assert!(join(&by, &[Line]).is_err(), "one it was encoded without");
    drop(other);
    assert!(join(&by, &[Line]).is_ok());
    drop(by);
    states.reset(0..4);
    assert_eq!(runs(), [(0..4, vec![Triangle])]);
}

/// What a function copies of commands goes to the buffer it writes: the types and the barrier of
/// the ones it may copy, for each of its commands; a copy of an indexed strip is executed under no
/// index buffer, so it is refused; and a reset of every command takes the copies back.
#[test]
fn a_function_s_copies_take_what_the_cpu_set() {
    use PrimitiveType::{Point, Triangle, TriangleStrip};
    let (from, into) = (CommandStates::new(4, true), CommandStates::new(2, true));
    let by = Uncommitted::of(0);
    let copy = || into.takes_copies(&by, &from.draws_copied_from(&by));
    let types = || {
        let runs = into.runs(&by, 0..2);
        (runs.iter())
            .map(|run| {
                let several: Vec<_> = run.types().iter().map(|of| of.primitive_type).collect();
                (run.commands.clone(), run.barrier, several)
            })
            .collect::<Vec<_>>()
    };
    let none = Primitives::new(Triangle);
    assert!(matches!(
        from.set_primitives((3, 4), none.clone()),
        Ok(false)
    ));
    assert!(matches!(copy(), Ok(false)), "nothing beside the records");
    assert!(!into.kept(), "a copy of triangles is kept nowhere");
    assert_eq!(types(), [(0..2, false, vec![])]);

    assert!(from.set_primitives((1, 4), Primitives::new(Point)).is_err());
    drop(by);
    let by = Uncommitted::of(0);
    let copy = || into.takes_copies(&by, &from.draws_copied_from(&by));
    assert!(from.set_primitives((1, 4), Primitives::new(Point)).is_ok());
    assert!(matches!(copy(), Ok(true)), "the first thing it keeps");
    let two = into.runs(&by, 0..2);
    let several = |run: &crate::command_states::Run| -> Vec<_> {
        run.types().iter().map(|of| of.primitive_type).collect()
    };
    assert_eq!(
        two.iter().map(several).collect::<Vec<_>>(),
        [vec![Triangle, Point]]
    );
    assert!(!into.read_first(&(0..2)));
    drop(by);

    let by = Uncommitted::of(0);
    let copy = || into.takes_copies(&by, &from.draws_copied_from(&by));
    assert!(from.set_barrier((2, 4), true).is_ok());
    assert!(copy().is_ok());
    let waits = into.runs(&by, 0..2);
    let barriers: Vec<_> = (waits.iter())
        .map(|run| (run.commands.clone(), run.barrier))
        .collect();
    assert_eq!(barriers, [(0..1, true), (1..2, true)]);
    drop(by);

    let by = Uncommitted::of(0);
    let strip = Primitives {
        indices: Some(StripIndices::of(IndexType::UInt16, Weak::new(), 0).0),
        ..Primitives::new(TriangleStrip)
    };
    assert!(from.set_primitives((0, 4), strip).is_ok());
    assert!((into.takes_copies(&by, &from.draws_copied_from(&by))).is_ok());
    assert!(into.strips() && into.read_first(&(1..2)) && !into.chosen(&(1..2)));
    drop(by);
    into.reset(0..2);
    assert!(!into.read_first(&(0..2)), "after a reset");
}

/// A command read back names the type its record does and the strides it was bound with, whatever
/// the CPU keeps of it: a function may have encoded it.
#[test]
fn a_command_read_back_names_its_record_s_type_and_strides() {
    let layout = IndirectDrawLayout::new(2, 1).expect("a layout");
    let layout = layout.with_strides(true);
    let mut record = layout.reset_command(0, 0);
    let mut put = |at: u32, word: u32| {
        record[at as usize..][..4].copy_from_slice(&word.to_le_bytes());
    };
    put(layout.vertex_stride(1), 24);
    put(layout.plain_draw(), 5);
    put(layout.plain_draw() + 4, 1);
    // The strips' words lie behind the one command copied.
    record.extend([1, 0, 0, 0].into_iter().flat_map(u32::to_le_bytes));
    let draws = CommandDraws::of(IndirectCommandType::DRAW).expect("draws");
    let states = CommandStates::new(1, true);
    let runs = states.snapshot(&Uncommitted::of(0), 0..1);
    let records = CommandRecords::new(
        (Records::Draws(layout), draws, 0),
        (0..1, runs),
        (Vec::new(), None),
    );
    let commands = records.commands(&record).expect("a record");
    assert_eq!(commands[0].vertex_strides, [0, 24]);
    let Some(RecordedDraw::Primitives { primitive_type, .. }) = commands[0].draw else {
        panic!("{:?}", commands[0].draw);
    };
    assert_eq!(primitive_type, PrimitiveType::LineStrip);
}

/// A command a command buffer not yet committed executes keeps its type, however many other command
/// buffers executed the buffer's commands since, whose reads the buffer's list does not keep.
#[test]
fn a_command_is_held_by_the_command_buffers_not_yet_committed_alone() {
    let states = CommandStates::new(4, true);
    let live = Uncommitted::of(0);
    assert_eq!(states.runs(&live, 0..2).len(), 1);
    for _ in 0..1_000 {
        let committed = Uncommitted::of(0);
        for range in [0..4, 1..2, 0..4] {
            assert_eq!(states.runs(&committed, range).len(), 1);
        }
    }
    let listed = states.listed();
    assert!(listed <= 16, "{listed} reads listed for one command buffer");
    let points = || Primitives::new(PrimitiveType::Point);
    let set = |command| states.set_primitives((command, 4), points());
    assert!(set(1).is_err(), "a command the live command buffer reads");
    assert!(matches!(set(3), Ok(true)), "a command it does not read");
    drop(live);
    assert!(matches!(set(1), Ok(false)), "after its commit");
    assert_eq!(states.runs(&Uncommitted::of(0), 0..4).len(), 4);
}

/// An execution of a range looks at its commands once, however many follow with no command changed;
/// each way of changing one has the next execution look again, and it runs what the commands are
/// then. Another range, and a copy's reading of the same one, are their own.
#[test]
fn an_unchanged_range_is_gathered_once() {
    let [states, other] = [(); 2].map(|()| CommandStates::new(8, true));
    let runs = |range| states.runs(&Uncommitted::of(0), range).len();
    assert!(states.set_barrier((2, 8), true).is_ok());
    for _ in 0..3 {
        assert_eq!(runs(0..8), 2);
    }
    assert_eq!(states.looked(), 8, "three executions of one range");
    let points = || Primitives::new(PrimitiveType::Point);
    let copy = || {
        let by = Uncommitted::of(0);
        CommandStates::copy(&by, &other, 0..1, (&states, 8), 4)
    };
    let changes: [(&str, usize, &dyn Fn()); 5] = [
        ("a barrier", 3, &|| {
            assert!(states.set_barrier((4, 8), true).is_ok());
        }),
        ("a type", 5, &|| {
            assert!(states.set_primitives((5, 8), points()).is_ok());
        }),
        ("a function's lines", 5, &|| {
            let lines = types(&[PrimitiveType::Line]);
            assert!(states.join_draws(&Uncommitted::of(0), lines).is_ok());
        }),
        ("a copy", 4, &|| assert!(copy().is_ok())),
        ("a reset", 1, &|| states.reset(0..8)),
    ];
    for (what, want, change) in changes {
        let before = states.looked();
        change();
        for _ in 0..2 {
            assert_eq!(runs(0..8), want, "{what}");
        }
        assert_eq!(states.looked(), before + 8, "{what}");
    }
    let before = states.looked();
    assert_eq!(runs(0..4), 1);
    assert_eq!(states.snapshot(&Uncommitted::of(0), 0..4).len(), 1);
    assert_eq!(states.looked(), before + 8, "another range, and a copy's");
}

/// Strips whose indices one binding does not read, of two types or in two 4 GiB parts of a block, are
/// two runs, and a strip with no indices is one of either; what is no strip binds none. A command
/// keeps what its strip binds while a command buffer not yet committed executes it.
#[test]
fn an_execution_run_s_strips_read_one_index_buffer() {
    let states = CommandStates::new(7, true);
    let of = |primitive_type, indices: Option<(IndexType, u64)>| Primitives {
        primitive_type,
        indices: indices.map(|(ty, place)| StripIndices::of(ty, Weak::new(), place).0),
    };
    const FAR: u64 = 1 << 32;
    let (half, word) = (IndexType::UInt16, IndexType::UInt32);
    let strip = PrimitiveType::TriangleStrip;
    for (command, primitive_type, indices) in [
        (0, strip, None),
        (1, strip, Some((half, 6))),
        (2, strip, Some((half, 512))),
        (3, strip, None),
        (4, strip, Some((word, 512))),
        (5, strip, Some((word, FAR + 4))),
        (6, PrimitiveType::Line, None),
    ] {
        let primitives = of(primitive_type, indices);
        assert!(states.set_primitives((command, 7), primitives).is_ok());
    }
    let live = Uncommitted::of(0);
    let runs: Vec<_> = (states.runs(&live, 0..7).iter())
        .map(|run| {
            let indices = run.primitives.indices.as_ref();
            (run.commands.clone(), indices.map(StripIndices::binding))
        })
        .collect();
    let wanted = [
        (0..4, Some((half, 0))),
        (4..5, Some((word, 0))),
        (5..6, Some((word, FAR))),
        (6..7, None),
    ];
    assert_eq!(runs, wanted);
    let set = |ty, place| states.set_primitives((1, 7), of(strip, Some((ty, place))));
    assert!(matches!(set(half, 8), Ok(false)), "the binding it has");
    assert!(set(word, 8).is_err(), "another, of a command executed");
    drop(live);
    assert!(set(word, 8).is_ok(), "after its commit");
    assert_eq!(states.runs(&Uncommitted::of(0), 1..4).len(), 2);
}

/// A strip's first index in what its execution binds counts from the binding's offset, a multiple of
/// 4 GiB, wherever in a block its indices lie, and never passes 2^31.
#[test]
fn a_strip_s_first_index_never_overflows() {
    const GIB: u64 = 1 << 30;
    for (ty, place, at, first) in [
        (IndexType::UInt16, 0, 0, 0),
        (IndexType::UInt16, 6, 0, 3),
        (IndexType::UInt32, 12, 0, 3),
        (IndexType::UInt16, 4 * GIB - 2, 0, (1 << 31) - 1),
        (IndexType::UInt32, 4 * GIB - 4, 0, (1 << 30) - 1),
        (IndexType::UInt16, 4 * GIB, 4 * GIB, 0),
        (IndexType::UInt32, 23 * GIB + 8, 20 * GIB, 3 * (1 << 28) + 2),
    ] {
        let (indices, index) = StripIndices::of(ty, Weak::new(), place);
        assert_eq!((indices.binding(), index), ((ty, at), first), "{place}");
    }
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use std::ops::Range;

    use metal2vulkan::metal::ColorWriteMask;
    use metal2vulkan_devtools::engine_dir;

    use crate::command_functions::undeclared_copies;
    use crate::tests::command::on_device::{finished, ran, shared_event, within};
    use crate::tests::draw::on_device::{
        floats, library, pass, read, stage, state, target, Buffers,
    };
    use crate::tests::indirect::on_device::{
        commands, descriptor, direct, drawn, each_form, encode, encode_on_cpu, first, flagged,
        generates, kernel, marks, ok, quad, want, words, Scene, N,
    };
    use crate::tests::skips::skipped;
    use crate::{
        BlitCommandEncoder, Buffer, ColorAttachmentDescriptor, CullMode, Device, DispatchType,
        Error, Gap, IndexBuffer, IndexType, IndirectCommandBuffer, IndirectCommandBufferDescriptor,
        IndirectCommandType, IndirectCommandsKind, Library, PixelFormat, PrimitiveType,
        RecordedDraw, Refusal, RenderCommandEncoder, RenderPipelineDescriptor, RenderPipelineState,
        Resource, ResourceUsage, TextureUsage,
    };

    /// Commands of indexed draws that set their own pipeline state.
    fn own() -> IndirectCommandBufferDescriptor {
        let mut d = descriptor(3, 1);
        d.inherit_pipeline_state = false;
        d
    }

    /// The scene's state, writing the channels of `mask`.
    fn masked(
        name: &str,
        device: &Device,
        library: &Library,
        mask: ColorWriteMask,
    ) -> RenderPipelineState {
        let mut d = RenderPipelineDescriptor::new(stage(library, "icb_indexed_vertex"));
        d.fragment = Some(stage(library, "icb_indexed_fragment"));
        let mut color = ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint);
        color.write_mask = mask;
        d.color_attachments[0] = Some(color);
        d.support_indirect_command_buffers = true;
        state(name, device, &d)
    }

    /// The scene's two states: all four channels, and red alone.
    fn states(name: &str, device: &Device, library: &Library) -> [RenderPipelineState; 2] {
        [
            masked(name, device, library, ColorWriteMask::ALL),
            masked(name, device, library, ColorWriteMask::RED),
        ]
    }

    /// Sets command `i`'s state to `states[of[i]]`.
    fn set(
        name: &str,
        commands: &IndirectCommandBuffer,
        states: &[RenderPipelineState; 2],
        of: &[usize],
    ) {
        for (i, &at) in (0..).zip(of) {
            let command = ok(name, commands.indirect_render_command(i));
            ok(name, command.set_render_pipeline_state(&states[at]));
        }
    }

    /// The commands of `range` drawn direct, each with its state of `states[of[i]]`.
    fn each_direct(
        name: &str,
        e: &mut RenderCommandEncoder,
        s: &Scene,
        states: &[RenderPipelineState; 2],
        of: &[usize],
        range: Range<u32>,
    ) {
        for i in range {
            ok(name, e.set_render_pipeline_state(&states[of[i as usize]]));
            direct(name, e, (s, &s.xy, 0), i, 4 * i as i32);
        }
    }

    /// Four commands a kernel encodes, whose states the CPU set, draw as their draws direct each
    /// with its state: one execution a run of neighbouring commands of one state, over every range
    /// the CPU gives and every range a buffer holds, one past the commands' end among them, under
    /// one rendering interruption for a buffer's range. A direct draw after them draws with the
    /// encoder's own state, which an encoder that set none needs none of.
    #[test]
    fn every_device_draws_commands_with_their_own_states() {
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        each_form(|name, _, device| {
            let Some(commands) = commands(name, &device, &own(), N) else {
                return;
            };
            let states = states(name, &device, &indexed);
            let encoder = kernel(name, &device, &indexed, "icb_indexed_16");
            let mut buffers = Buffers::new(&device);
            let s = Scene::new(&device, &mut buffers, &commands);
            encode(name, &device, &encoder, &commands, (&s, &s.xy, 0), N);
            let metrics = || {
                let m = device.counters().metrics();
                [
                    m.indirect_executions,
                    m.indirect_state_runs,
                    m.rendering_interrupts,
                ]
            };
            let since = |before: [u64; 3]| {
                let after = metrics();
                [0, 1, 2].map(|at| after[at] - before[at])
            };
            for (of, runs) in [([0, 0, 0, 0], 1), ([0, 1, 1, 0], 3), ([1, 0, 1, 0], 4)] {
                set(name, &commands, &states, &of);
                for (first, end) in [(0, N), (1, 3), (0, 1), (2, N), (3, 3)] {
                    let within = (first..end)
                        .zip(first + 1..end)
                        .filter(|&(a, b)| of[a as usize] != of[b as usize])
                        .count() as u64
                        + u64::from(first < end);
                    let before = metrics();
                    let executed = drawn(name, &device, &states[1], |e| {
                        ok(name, e.execute_commands_in_buffer(&commands, first..end))
                    });
                    assert_eq!(
                        since(before),
                        [1, within, 0],
                        "{name}: {of:?} {first}..{end}"
                    );
                    let wanted = drawn(name, &device, &states[1], |e| {
                        each_direct(name, e, &s, &states, &of, first..end)
                    });
                    assert_eq!(
                        executed, wanted,
                        "{name}: {of:?}, commands {first} to {end}"
                    );
                    let of_range: Vec<u32> = (first..end).collect();
                    assert_eq!(marks(name, &executed), want(&of_range), "{name}: {of:?}");
                }
                for (location, length) in [(0, N), (1, 2), (2, 1), (3, 9), (0, 0), (N, 1)] {
                    let range = buffers.of(&device, &words(&[location, length]));
                    let before = metrics();
                    let executed = drawn(name, &device, &states[1], |e| {
                        ok(
                            name,
                            e.execute_commands_in_buffer_with_range(&commands, &range, 0),
                        )
                    });
                    let [executions, drew, interrupts] = since(before);
                    assert_eq!((executions, drew), (1, runs), "{name}: {of:?}");
                    assert!(
                        interrupts <= 1,
                        "{name}: {of:?}: {interrupts} interruptions"
                    );
                    let end = location.saturating_add(length).min(N);
                    let wanted = drawn(name, &device, &states[1], |e| {
                        each_direct(name, e, &s, &states, &of, location.min(end)..end)
                    });
                    assert_eq!(
                        executed, wanted,
                        "{name}: {of:?}, the range {location} for {length} a buffer holds"
                    );
                }
            }
            // The encoder's own state draws after an execution, and one that has none executes.
            let of = [0, 1, 1, 0];
            set(name, &commands, &states, &of);
            let mixed = drawn(name, &device, &states[1], |e| {
                ok(name, e.execute_commands_in_buffer(&commands, 0..3));
                direct(name, e, (&s, &s.xy, 0), 3, 12);
            });
            let wanted = drawn(name, &device, &states[1], |e| {
                each_direct(name, e, &s, &states, &[0, 1, 1, 1], 0..N)
            });
            assert_eq!(mixed, wanted, "{name}: a direct draw after an execution");
            let color = target(
                &device,
                PixelFormat::RGBA32Uint,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut e = ok(
                name,
                command_buffer.render_command_encoder(&pass(&color, None)),
            );
            e.set_cull_mode(CullMode::None);
            ok(name, e.execute_commands_in_buffer(&commands, 0..N));
            match e.draw_primitives(crate::PrimitiveType::Triangle, 0, 3, 1, 0) {
                Err(Error::Refused(Refusal::NoPipeline)) => {}
                other => panic!("{name}: a draw with no state after an execution: {other:?}"),
            }
            e.end_encoding();
            ran(name, &command_buffer);
            let wanted = drawn(name, &device, &states[1], |e| {
                each_direct(name, e, &s, &states, &of, 0..N)
            });
            assert_eq!(read(&color, 16), wanted, "{name}: an encoder with no state");
            println!("{name}: commands of two states draw as their draws direct, a run a state");
        });
    }

    /// A command whose record a function resets, or encodes again, and a command a blit resets,
    /// keep the state the CPU set: encoded again with no state set, each draws with it, in the
    /// middle of a range whose states change there. The CPU's reset leaves a command no state, and
    /// the commands around it one run.
    #[test]
    fn every_device_keeps_a_command_s_state_past_the_gpu_s_encoding() {
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        let extras = library(&engine_dir().join("icb_indexed_extras.ll"));
        each_form(|name, _, device| {
            let Some(commands) = commands(name, &device, &own(), N) else {
                return;
            };
            let states = states(name, &device, &indexed);
            let encoder = kernel(name, &device, &indexed, "icb_indexed_16");
            let resetter = kernel(name, &device, &extras, "icb_extras_reset");
            let mut buffers = Buffers::new(&device);
            let s = Scene::new(&device, &mut buffers, &commands);
            let of = [0, 1, 0, 0];
            set(name, &commands, &states, &of);
            let all = || {
                drawn(name, &device, &states[1], |e| {
                    ok(name, e.execute_commands_in_buffer(&commands, 0..N))
                })
            };
            let directly = |drawing: &[u32]| {
                drawn(name, &device, &states[1], |e| {
                    for &i in drawing {
                        each_direct(name, e, &s, &states, &of, i..i + 1);
                    }
                })
            };
            encode(name, &device, &encoder, &commands, (&s, &s.xy, 0), N);
            assert_eq!(
                all(),
                directly(&[0, 1, 2, 3]),
                "{name}: encoded after the states"
            );
            // A function resets command 1, whose state alone is red's, and encodes all again.
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut e = ok(
                name,
                command_buffer.compute_command_encoder(DispatchType::Serial),
            );
            ok(name, e.set_compute_pipeline_state(&resetter));
            ok(name, e.set_buffer(Some(&s.arguments), 0, 0));
            let first = buffers.of(&device, &words(&[1]));
            ok(name, e.set_buffer(Some(&first), 0, 1));
            let written = Resource::IndirectCommandBuffer(&commands);
            ok(name, e.use_resource(written, ResourceUsage::WRITE));
            ok(name, e.dispatch_threadgroups([1, 1, 1], [1, 1, 1]));
            e.end_encoding();
            ran(name, &command_buffer);
            assert_eq!(
                all(),
                directly(&[0, 2, 3]),
                "{name}: command 1 reset by a function"
            );
            encode(name, &device, &encoder, &commands, (&s, &s.xy, 0), N);
            assert_eq!(all(), directly(&[0, 1, 2, 3]), "{name}: encoded again");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut blit = ok(name, command_buffer.blit_command_encoder());
            ok(name, blit.reset_commands_in_buffer(&commands, 1..3));
            blit.end_encoding();
            ran(name, &command_buffer);
            assert_eq!(
                all(),
                directly(&[0, 3]),
                "{name}: commands 1 and 2 reset by a blit"
            );
            encode(name, &device, &encoder, &commands, (&s, &s.xy, 0), N);
            assert_eq!(
                all(),
                directly(&[0, 1, 2, 3]),
                "{name}: encoded after the blit"
            );
            // The CPU's reset takes the state too: the commands around the reset one, of one
            // state, are one run past it.
            ok(name, commands.reset(1..2));
            let runs = device.counters().metrics().indirect_state_runs;
            assert_eq!(
                all(),
                directly(&[0, 2, 3]),
                "{name}: command 1 reset by the CPU"
            );
            let ran = device.counters().metrics().indirect_state_runs - runs;
            assert_eq!(ran, 1, "{name}: a command with no state ends no run");
            println!("{name}: commands keep the states the CPU set past the GPU's encoding");
        });
    }

    /// A command buffer keeps the states its executions draw with until it completes. Held at a value
    /// the host has yet to set, it takes no others: the program may give them and set the value
    /// then, and Metal would draw with those. With the value set it can run, and draws with the
    /// first states though the program then set others and dropped its handles of the first.
    #[test]
    fn every_device_keeps_the_states_of_an_execution_until_it_completes() {
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        each_form(|name, _, device| {
            let Some(commands) = commands(name, &device, &own(), N) else {
                return;
            };
            let encoder = kernel(name, &device, &indexed, "icb_indexed_16");
            let mut buffers = Buffers::new(&device);
            let s = Scene::new(&device, &mut buffers, &commands);
            encode(name, &device, &encoder, &commands, (&s, &s.xy, 0), N);
            let of = [0, 1, 1, 0];
            let first = states(name, &device, &indexed);
            let wanted = drawn(name, &device, &first[0], |e| {
                each_direct(name, e, &s, &first, &of, 0..N)
            });
            set(name, &commands, &first, &of);
            let release = shared_event(&device);
            let color = target(
                &device,
                PixelFormat::RGBA32Uint,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            (command_buffer.encode_wait_for_event(release.as_event(), 1)).expect("a wait");
            let mut e = ok(
                name,
                command_buffer.render_command_encoder(&pass(&color, None)),
            );
            e.set_cull_mode(CullMode::None);
            ok(name, e.execute_commands_in_buffer(&commands, 0..N));
            e.end_encoding();
            command_buffer.commit().expect("a commit");
            let held: Vec<_> = first.iter().map(RenderPipelineState::watched).collect();
            let others = [
                masked(name, &device, &indexed, ColorWriteMask::GREEN),
                masked(name, &device, &indexed, ColorWriteMask::BLUE),
            ];
            let own = ok(name, commands.indirect_render_command(0));
            match own.set_render_pipeline_state(&others[0]) {
                Err(Error::Unsupported(Gap::IndirectCommandBuffers {
                    kind: IndirectCommandsKind::StateAfterExecution,
                })) => {}
                other => panic!("{name}: a state behind the commit: {other:?}"),
            }
            ok(name, own.set_render_pipeline_state(&first[0]));
            let work = &device.core().work;
            work.pause();
            release.set_signaled_value(1);
            set(name, &commands, &others, &of);
            drop(first);
            assert!(
                held.iter().all(|state| state.strong_count() > 0),
                "{name}: the command buffer keeps the states it draws with"
            );
            work.resume();
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            assert_eq!(read(&color, 16), wanted, "{name}: the first states' draws");
            drop(command_buffer);
            within("the states' ends", || {
                held.iter().all(|state| state.strong_count() == 0)
            });
            println!("{name}: an execution in flight kept states the program let go of");
        });
    }

    /// What of a command's own state is refused, each by its cause: a state on a command that
    /// inherits the encoder's; one made without `supportIndirectCommandBuffers`; another state
    /// than a command has while a command buffer not yet committed executes it, where the same one
    /// is taken and any is once the command buffer is committed or let go; a copy between a buffer
    /// that inherits and one that does not; a function's copy by an encoder that declares no buffer,
    /// while commands with a state live. An execution of copies of commands of two states is taken.
    #[test]
    fn every_device_refuses_a_command_s_state_by_its_cause() {
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        let copier = library(&engine_dir().join("icb_command_copies.ll"));
        each_form(|name, _, device| {
            let Some(commands) = commands(name, &device, &own(), N) else {
                return;
            };
            let refused =
                |answer: Result<(), Error>, kind: IndirectCommandsKind, what: &str| match answer {
                    Err(Error::Unsupported(Gap::IndirectCommandBuffers { kind: found }))
                        if found == kind => {}
                    other => panic!("{name}: {what}: {other:?}"),
                };
            let inheriting = ok(
                name,
                device.new_indirect_command_buffer(&descriptor(3, 1), N),
            );
            let states = states(name, &device, &indexed);
            match ok(name, inheriting.indirect_render_command(0))
                .set_render_pipeline_state(&states[0])
            {
                Err(Error::Refused(Refusal::InheritedPipelineState)) => {}
                other => panic!("{name}: a state on a command that inherits one: {other:?}"),
            }
            let mut d = RenderPipelineDescriptor::new(stage(&indexed, "icb_indexed_vertex"));
            d.fragment = Some(stage(&indexed, "icb_indexed_fragment"));
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
            let unflagged = state(name, &device, &d);
            refused(
                ok(name, commands.indirect_render_command(0)).set_render_pipeline_state(&unflagged),
                IndirectCommandsKind::UnflaggedState,
                "a state made without supportIndirectCommandBuffers",
            );
            set(name, &commands, &states, &[0; N as usize]);
            let color = target(
                &device,
                PixelFormat::RGBA32Uint,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            for committed in [true, false] {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut e = ok(
                    name,
                    command_buffer.render_command_encoder(&pass(&color, None)),
                );
                ok(name, e.execute_commands_in_buffer(&commands, 0..2));
                let at = |i| ok(name, commands.indirect_render_command(i));
                let after = IndirectCommandsKind::StateAfterExecution;
                refused(
                    at(1).set_render_pipeline_state(&states[1]),
                    after,
                    "another state after an execution was encoded",
                );
                ok(name, at(1).set_render_pipeline_state(&states[0]));
                at(1).reset();
                refused(
                    at(1).set_render_pipeline_state(&states[1]),
                    after,
                    "another state after a reset past an execution",
                );
                ok(name, at(2).set_render_pipeline_state(&states[1]));
                e.end_encoding();
                match committed {
                    true => ran(name, &command_buffer),
                    false => drop(command_buffer),
                }
                ok(name, at(1).set_render_pipeline_state(&states[1]));
                set(name, &commands, &states, &[0; N as usize]);
            }
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut blit = ok(name, command_buffer.blit_command_encoder());
            for (from, to) in [(&commands, &inheriting), (&inheriting, &commands)] {
                match blit.copy_indirect_command_buffer(from, 0..1, to, 0) {
                    Err(Error::Refused(Refusal::CommandStates)) => {}
                    other => panic!("{name}: a copy between two ways of state: {other:?}"),
                }
            }
            blit.end_encoding();
            ran(name, &command_buffer);
            // A function's copy of commands of two states: an encoder that declares no buffer is
            // refused it while such commands live, and one that does takes it; which of the states
            // a command has then only the GPU knows, and an execution waits for it (`chosen_states`).
            set(name, &commands, &states, &[0, 1, 0, 1]);
            let copy = kernel(name, &device, &copier, "icb_copies_render");
            let into = ok(name, device.new_indirect_command_buffer(&own(), N));
            let mut ids = into.gpu_resource_id().to_le_bytes().to_vec();
            ids.extend(commands.gpu_resource_id().to_le_bytes());
            let mut buffers = Buffers::new(&device);
            let ids = buffers.of(&device, &ids);
            let copies = buffers.of(&device, &words(&[0, 1]));
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut e = ok(
                name,
                command_buffer.compute_command_encoder(DispatchType::Serial),
            );
            ok(name, e.set_compute_pipeline_state(&copy));
            ok(name, e.set_buffer(Some(&ids), 0, 0));
            ok(name, e.set_buffer(Some(&copies), 0, 1));
            let one = [1, 1, 1];
            refused(
                e.dispatch_threads(one, one),
                IndirectCommandsKind::UndeclaredCommands,
                "a function's copy, no buffer declared, while own states live",
            );
            for (commands, usage) in [
                (&commands, ResourceUsage::READ),
                (&into, ResourceUsage::WRITE),
            ] {
                let used = Resource::IndirectCommandBuffer(commands);
                ok(name, e.use_resource(used, usage));
            }
            ok(name, e.dispatch_threads(one, one));
            e.end_encoding();
            let mut e = ok(
                name,
                command_buffer.render_command_encoder(&pass(&color, None)),
            );
            ok(name, e.execute_commands_in_buffer(&into, 0..1));
            e.end_encoding();
            let trips = || device.counters().metrics().indirect_state_trips;
            let before = trips();
            ran(name, &command_buffer);
            assert_eq!(trips() - before, 1, "{name}: commands of either state");
            let refused = command_buffer.take_refused_executions();
            assert!(refused.is_empty(), "{name}: {refused:?}");
            drop(command_buffer);
            // A reset of every command, once nothing may write them, takes the copies back.
            ok(name, into.reset(0..N));
            ok(name, into.indirect_render_command(0))
                .set_render_pipeline_state(&states[1])
                .expect("a state");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut e = ok(
                name,
                command_buffer.render_command_encoder(&pass(&color, None)),
            );
            ok(name, e.execute_commands_in_buffer(&into, 0..1));
            e.end_encoding();
            ran(name, &command_buffer);
            println!("{name}: a command's own state is refused by its cause");
        });
    }

    /// A kernel that copies commands, in an encoder that declares no buffer, is refused while a
    /// buffer of its own program, or of the device's own handle or the consumer's, holds commands
    /// with states of their own, and taken while only another program's does.
    #[test]
    fn every_device_takes_a_program_s_copies_beside_another_s_commands() {
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        let copier = library(&engine_dir().join("icb_command_copies.ll"));
        each_form(|name, _, device| {
            let (holder, other) = (device.for_program(), device.for_program());
            let states = states(name, &device, &indexed);
            let Some(held) = commands(name, &holder, &own(), N) else {
                return;
            };
            set(name, &held, &states, &[0, 1, 0, 1]);
            // The copy of a command that holds no state, encoded and run by a queue of `of`'s.
            let copies = |of: &Device| {
                let copy = kernel(name, of, &copier, "icb_copies_render");
                let [into, from] = [(); 2]
                    .map(|()| ok(name, of.new_indirect_command_buffer(&descriptor(3, 1), N)));
                let mut ids = into.gpu_resource_id().to_le_bytes().to_vec();
                ids.extend(from.gpu_resource_id().to_le_bytes());
                let mut buffers = Buffers::new(of);
                let (ids, pairs) = (buffers.of(of, &ids), buffers.of(of, &words(&[0, 1])));
                let queue = of.new_command_queue(1).expect("a queue");
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut e = ok(
                    name,
                    command_buffer.compute_command_encoder(DispatchType::Serial),
                );
                ok(name, e.set_compute_pipeline_state(&copy));
                ok(name, e.set_buffer(Some(&ids), 0, 0));
                ok(name, e.set_buffer(Some(&pairs), 0, 1));
                let taken = match e.dispatch_threads([1, 1, 1], [1, 1, 1]) {
                    Ok(()) => true,
                    Err(Error::Unsupported(Gap::IndirectCommandBuffers {
                        kind: IndirectCommandsKind::UndeclaredCommands,
                    })) => false,
                    other => panic!("{name}: a copy, no buffer declared: {other:?}"),
                };
                e.end_encoding();
                ran(name, &command_buffer);
                taken
            };
            let host = device.for_host();
            let of = [&holder, &other, &device, &host];
            let taken = || of.map(&copies);
            assert_eq!(
                taken(),
                [false, true, false, false],
                "{name}: one program's"
            );
            drop(held);
            assert_eq!(taken(), [true; 4], "{name}: none");
            for everybody in [&device, &host] {
                let held = commands(name, everybody, &own(), N).expect("commands");
                set(name, &held, &states, &[0, 1, 0, 1]);
                assert_eq!(taken(), [false; 4], "{name}: every program's");
                drop(held);
            }
            assert_eq!(taken(), [true; 4], "{name}: none again");
        });
    }

    /// A blit's copy gives each command its source's state: executed later in the same command
    /// buffer, and in a later one, the copies draw as the commands they copy, and what the same
    /// command buffer executed before the copy drew with the states it then had. A copy of another
    /// state over a command another command buffer not yet committed executes is refused.
    #[test]
    fn every_device_copies_commands_with_their_states() {
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        each_form(|name, _, device| {
            let Some(from) = commands(name, &device, &own(), N) else {
                return;
            };
            let into = ok(name, device.new_indirect_command_buffer(&own(), N));
            let states = states(name, &device, &indexed);
            let encoder = kernel(name, &device, &indexed, "icb_indexed_16");
            let mut buffers = Buffers::new(&device);
            let s = Scene::new(&device, &mut buffers, &from);
            encode(name, &device, &encoder, &from, (&s, &s.xy, 0), N);
            let s_into = Scene::new(&device, &mut buffers, &into);
            encode(name, &device, &encoder, &into, (&s_into, &s.xy, 0), N);
            set(name, &from, &states, &[1, 1, 0, 1]);
            set(name, &into, &states, &[0; N as usize]);
            let colors = [(); 2].map(|()| {
                target(
                    &device,
                    PixelFormat::RGBA32Uint,
                    TextureUsage::RENDER_TARGET,
                )
            });
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            for (at, color) in colors.iter().enumerate() {
                if at == 1 {
                    let mut blit = ok(name, command_buffer.blit_command_encoder());
                    ok(
                        name,
                        blit.copy_indirect_command_buffer(&from, 0..3, &into, 0),
                    );
                    blit.end_encoding();
                }
                let mut e = ok(
                    name,
                    command_buffer.render_command_encoder(&pass(color, None)),
                );
                e.set_cull_mode(CullMode::None);
                ok(name, e.execute_commands_in_buffer(&into, 0..N));
                e.end_encoding();
            }
            let other = queue.command_buffer().expect("a command buffer");
            let mut blit = ok(name, other.blit_command_encoder());
            match blit.copy_indirect_command_buffer(&from, 2..3, &into, 0) {
                Err(Error::Unsupported(Gap::IndirectCommandBuffers {
                    kind: IndirectCommandsKind::StateAfterExecution,
                })) => {}
                answer => panic!("{name}: a copy over an uncommitted execution: {answer:?}"),
            }
            blit.end_encoding();
            ran(name, &command_buffer);
            ran(name, &other);
            for (color, of) in colors.iter().zip([[0, 0, 0, 0], [1, 1, 0, 0]]) {
                let wanted = drawn(name, &device, &states[0], |e| {
                    each_direct(name, e, &s, &states, &of, 0..N)
                });
                assert_eq!(read(color, 16), wanted, "{name}: the states {of:?}");
            }
            let later = drawn(name, &device, &states[0], |e| {
                ok(name, e.execute_commands_in_buffer(&into, 0..N))
            });
            assert_eq!(
                later,
                read(&colors[1], 16),
                "{name}: a later command buffer"
            );
            println!("{name}: a blit's copies of commands drew with their states");
        });
    }

    /// The scene's band `i` as a direct draw or a command's: bands 0 and 2 four vertices with no
    /// index buffer, a triangle strip and a line strip, bands 1 and 3 six indices, lines and
    /// triangles.
    const TYPES: [PrimitiveType; N as usize] = [
        PrimitiveType::TriangleStrip,
        PrimitiveType::Line,
        PrimitiveType::LineStrip,
        PrimitiveType::Triangle,
    ];

    /// Commands of plain and indexed draws that inherit the encoder's pipeline state.
    fn typed() -> IndirectCommandBufferDescriptor {
        let mut d = descriptor(3, 1);
        d.command_types = IndirectCommandType::DRAW | IndirectCommandType::DRAW_INDEXED;
        d
    }

    /// The scene's indices of band `i`.
    fn band(s: &Scene, i: u32) -> IndexBuffer<'_> {
        IndexBuffer {
            buffer: &s.indices,
            offset: 2 * u64::from(first(i)),
            index_type: IndexType::UInt16,
        }
    }

    /// Command `i` of `commands` encoded by the CPU: the scene's buffers and band `i`'s draw.
    fn encode_band(name: &str, commands: &IndirectCommandBuffer, s: &Scene, i: u32) {
        encode_on_cpu(name, commands, s, i, true);
        let command = ok(name, commands.indirect_render_command(i));
        let (of, base) = (TYPES[i as usize], 4 * i);
        let encoded = match i % 2 {
            0 => command.draw_primitives(of, base, 4, 1, i),
            _ => command.draw_indexed_primitives(of, 6, band(s, i), 1, base as i32, i),
        };
        ok(name, encoded);
    }

    /// Band `i` drawn direct.
    fn direct_band(name: &str, e: &mut RenderCommandEncoder, s: &Scene, i: u32) {
        let own = 4 * u64::from(i);
        ok(name, e.set_vertex_buffer(Some(&s.marks), own, 0));
        ok(name, e.set_vertex_buffer(Some(&s.frame), 0, 1));
        ok(name, e.set_vertex_buffer(Some(&s.xy), 0, 2));
        ok(name, e.set_fragment_buffer(Some(&s.tints), own, 0));
        let (of, base) = (TYPES[i as usize], 4 * i);
        let drew = match i % 2 {
            0 => e.draw_primitives(of, base, 4, 1, i),
            _ => e.draw_indexed_primitives(of, 6, band(s, i), 1, base as i32, i),
        };
        ok(name, drew);
    }

    /// Commands the CPU encodes of a triangle strip, lines, a line strip and triangles draw as
    /// their draws direct, a run a type: over ranges the CPU gives and one a buffer holds, copied
    /// by a blit into another buffer, and, encoded again as triangles, in one execution. An
    /// indexed strip draws so too, and indexed strips that restart and plain ones in turn, each of
    /// two instances past its own first vertex and instance, are one run that draws what their
    /// draws direct do, of one form or the other.
    #[test]
    fn every_device_draws_commands_of_several_primitive_types() {
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        each_form(|name, _, device| {
            let Some(commands) = commands(name, &device, &typed(), N) else {
                return;
            };
            let state = flagged(
                name,
                &device,
                &indexed,
                ("icb_indexed_vertex", "icb_indexed_fragment"),
            );
            let mut buffers = Buffers::new(&device);
            let s = Scene::new(&device, &mut buffers, &commands);
            for i in 0..N {
                encode_band(name, &commands, &s, i);
            }
            let runs = || device.counters().metrics().indirect_state_runs;
            let executed = |of: &IndirectCommandBuffer, range: Range<u32>| {
                drawn(name, &device, &state, |e| {
                    ok(name, e.execute_commands_in_buffer(of, range))
                })
            };
            let directly = |range: Range<u32>| {
                drawn(name, &device, &state, |e| {
                    range.for_each(|i| direct_band(name, e, &s, i))
                })
            };
            for (range, of) in [(0..N, 4), (1..3, 2), (2..3, 0)] {
                let before = runs();
                let drew = executed(&commands, range.clone());
                assert_eq!(runs() - before, of, "{name}: the runs of {range:?}");
                assert_eq!(drew, directly(range.clone()), "{name}: {range:?}");
            }
            let held = buffers.of(&device, &words(&[1, 2]));
            let drew = drawn(name, &device, &state, |e| {
                ok(
                    name,
                    e.execute_commands_in_buffer_with_range(&commands, &held, 0),
                )
            });
            assert_eq!(drew, directly(1..3), "{name}: the range a buffer holds");
            let copy = ok(name, device.new_indirect_command_buffer(&typed(), N));
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut blit = ok(name, command_buffer.blit_command_encoder());
            ok(
                name,
                blit.copy_indirect_command_buffer(&commands, 0..N, &copy, 0),
            );
            blit.end_encoding();
            ran(name, &command_buffer);
            assert_eq!(executed(&copy, 0..N), directly(0..N), "{name}: copied");
            // A barrier begins a run, and changes no texel here: no draw wrote memory.
            let last = ok(name, copy.indirect_render_command(3));
            ok(
                name,
                copy.indirect_render_command(1)
                    .and_then(|c| c.clear_barrier()),
            );
            ok(name, last.draw_primitives(TYPES[2], 12, 4, 1, 3));
            for (barrier, of) in [(false, 3), (true, 4), (false, 3)] {
                let set = match barrier {
                    true => last.set_barrier(),
                    false => last.clear_barrier(),
                };
                ok(name, set);
                let before = runs();
                let drew = executed(&copy, 0..N);
                assert_eq!(runs() - before, of, "{name}: a barrier's run");
                let wanted = drawn(name, &device, &state, |e| {
                    (0..3).for_each(|i| direct_band(name, e, &s, i));
                    ok(name, e.set_vertex_buffer(Some(&s.marks), 12, 0));
                    ok(name, e.set_fragment_buffer(Some(&s.tints), 12, 0));
                    ok(name, e.draw_primitives(TYPES[2], 12, 4, 1, 3));
                });
                assert_eq!(drew, wanted, "{name}: a barrier {barrier}");
            }
            // An indexed strip.
            let command = ok(name, commands.indirect_render_command(3));
            let strip = PrimitiveType::TriangleStrip;
            let encoded = command.draw_indexed_primitives(strip, 4, band(&s, 3), 1, 12, 3);
            ok(name, encoded);
            let wanted = drawn(name, &device, &state, |e| {
                (0..3).for_each(|i| direct_band(name, e, &s, i));
                ok(name, e.set_vertex_buffer(Some(&s.marks), 12, 0));
                ok(name, e.set_fragment_buffer(Some(&s.tints), 12, 0));
                let drew = e.draw_indexed_primitives(strip, 4, band(&s, 3), 1, 12, 3);
                ok(name, drew);
            });
            assert_eq!(executed(&commands, 0..N), wanted, "{name}: a strip");
            // Plain strips and indexed ones that restart in turn.
            let halves = [0u16, 1, 2, u16::MAX, 2, 1, 3].map(u16::to_le_bytes);
            let restarted = buffers.of(&device, halves.as_flattened());
            let restarted = IndexBuffer {
                buffer: &restarted,
                offset: 0,
                index_type: IndexType::UInt16,
            };
            for i in 0..N {
                encode_on_cpu(name, &commands, &s, i, true);
                let command = ok(name, commands.indirect_render_command(i));
                let encoded = match i % 2 {
                    0 => command.draw_primitives(strip, 4 * i, 4, 2, i),
                    _ => command.draw_indexed_primitives(strip, 7, restarted, 2, 4 * i as i32, i),
                };
                ok(name, encoded);
            }
            let directly = |range: Range<u32>| {
                drawn(name, &device, &state, |e| {
                    for i in range {
                        let own = 4 * u64::from(i);
                        ok(name, e.set_vertex_buffer(Some(&s.marks), own, 0));
                        ok(name, e.set_vertex_buffer(Some(&s.frame), 0, 1));
                        ok(name, e.set_vertex_buffer(Some(&s.xy), 0, 2));
                        ok(name, e.set_fragment_buffer(Some(&s.tints), own, 0));
                        let drew = match i % 2 {
                            0 => e.draw_primitives(strip, 4 * i, 4, 2, i),
                            _ => e.draw_indexed_primitives(strip, 7, restarted, 2, 4 * i as i32, i),
                        };
                        ok(name, drew);
                    }
                })
            };
            let over = || device.counters().metrics().indirect_record_draws;
            let of_all: Vec<u32> = (0..N).collect();
            let before = (runs(), over());
            let drew = executed(&commands, 0..N);
            assert_eq!(runs(), before.0, "{name}: strips in turn are one run");
            let twice = match generates(name, &device) {
                true => 0,
                false => 2 * u64::from(N),
            };
            assert_eq!(over() - before.1, twice, "{name}: draws over the records");
            assert_eq!(marks(name, &drew), want(&of_all), "{name}: strips in turn");
            assert_eq!(drew, directly(0..N), "{name}: strips in turn");
            let ranged = drawn(name, &device, &state, |e| {
                let range = e.execute_commands_in_buffer_with_range(&commands, &held, 0);
                ok(name, range);
            });
            assert_eq!(ranged, directly(1..3), "{name}: a range of strips in turn");
            // Triangles again, and one execution.
            (0..N).for_each(|i| encode_on_cpu(name, &commands, &s, i, true));
            let before = runs();
            let drew = executed(&commands, 0..N);
            assert_eq!(runs(), before, "{name}: commands of triangles are one run");
            assert_eq!(marks(name, &drew), want(&of_all), "{name}: triangles");
            println!("{name}: commands of several primitive types draw as their draws direct");
        });
    }

    /// The indices of four strips, each a band's two triangles whole: no restart, a restart in
    /// 16-bit indices and one in 32-bit ones, and the 16-bit restart index as a vertex of 32-bit
    /// ones, the band's last corner again ([`far_corners`]).
    const STRIPS: [(IndexType, &[u32]); N as usize] = [
        (IndexType::UInt16, &[0, 1, 2, 3]),
        (IndexType::UInt16, &[0, 1, 2, 0xffff, 2, 1, 3]),
        (IndexType::UInt32, &[0, 1, 2, 0xffff_ffff, 2, 1, 3]),
        (IndexType::UInt32, &[0, 1, 2, 0xffff]),
    ];

    /// The bands' corners, four vertices each from vertex `4 * band` on, and each band's last one
    /// at vertex `4 * band + 0xffff` too.
    fn far_corners() -> Vec<u8> {
        let corners: Vec<f32> = (0..N).flat_map(quad).collect();
        let mut xy = vec![0.0; 2 * (0xffff + 4 * N as usize)];
        xy[..corners.len()].copy_from_slice(&corners);
        for band in 0..N as usize {
            let last = 2 * (4 * band + 3);
            let far = 2 * (4 * band + 0xffff);
            xy[far..far + 2].copy_from_slice(&corners[last..last + 2]);
        }
        floats(&xy)
    }

    /// A strip a command's indices restart: at the all-ones index of their own type and at no
    /// other, whatever index buffer the encoder bound before the execution, none or one of the
    /// other type; and an indexed draw after the execution reads the buffer it names, the one the
    /// draw before the execution bound. Neighbouring strips of one index type are one run, over a
    /// range the CPU gives and one a buffer holds, by generated commands or over the records.
    #[test]
    fn every_device_restarts_a_command_s_strip_at_its_own_indices() {
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        each_form(|name, _, device| {
            let Some(commands) = commands(name, &device, &descriptor(3, 1), N) else {
                return;
            };
            let state = flagged(
                name,
                &device,
                &indexed,
                ("icb_indexed_vertex", "icb_indexed_fragment"),
            );
            let mut buffers = Buffers::sized(&device, 1 << 20);
            let s = Scene::new(&device, &mut buffers, &commands);
            let xy = buffers.of(&device, &far_corners());
            let indices: Vec<Buffer> = STRIPS
                .iter()
                .map(|&(ty, indices)| match ty {
                    IndexType::UInt16 => {
                        let halves = indices.iter().flat_map(|&i| (i as u16).to_le_bytes());
                        buffers.of(&device, &halves.collect::<Vec<u8>>())
                    }
                    IndexType::UInt32 => buffers.of(&device, &words(indices)),
                })
                .collect();
            let strip = |of: u32| {
                let (index_type, data) = STRIPS[of as usize];
                let buffer = &indices[of as usize];
                let bound = IndexBuffer {
                    buffer,
                    offset: 0,
                    index_type,
                };
                (data.len() as u32, bound)
            };
            let drew_over = || device.counters().metrics().indirect_record_draws;
            let of = PrimitiveType::TriangleStrip;
            let generated = generates(name, &device);
            let before = drew_over();
            for i in 0..N {
                encode_on_cpu(name, &commands, &s, i, true);
                let command = ok(name, commands.indirect_render_command(i));
                ok(name, command.set_vertex_buffer(Some(&xy), 0, 2));
                let (count, bound) = strip(i);
                let encoded = command.draw_indexed_primitives(of, count, bound, 1, 4 * i as i32, i);
                ok(name, encoded);
            }
            let runs = || device.counters().metrics().indirect_state_runs;
            let ran = runs();
            let whole = drawn(name, &device, &state, |e| {
                ok(name, e.execute_commands_in_buffer(&commands, 0..N))
            });
            let ran = runs() - ran;
            // Strip `of` over band `band`, direct.
            let direct = |e: &mut RenderCommandEncoder, of: u32, band: u32| {
                let own = 4 * u64::from(band);
                ok(name, e.set_vertex_buffer(Some(&s.marks), own, 0));
                ok(name, e.set_vertex_buffer(Some(&s.frame), 0, 1));
                ok(name, e.set_vertex_buffer(Some(&xy), 0, 2));
                ok(name, e.set_fragment_buffer(Some(&s.tints), own, 0));
                let (count, bound) = strip(of);
                let (of, base) = (PrimitiveType::TriangleStrip, 4 * band as i32);
                ok(
                    name,
                    e.draw_indexed_primitives(of, count, bound, 1, base, band),
                );
            };
            let directly = |draws: &[(u32, u32)]| {
                drawn(name, &device, &state, |e| {
                    draws.iter().for_each(|&(of, band)| direct(e, of, band))
                })
            };
            for i in 0..N {
                let wanted = directly(&[(i, i)]);
                assert_eq!(marks(name, &wanted), want(&[i]), "{name}: strip {i} direct");
                let alone = drawn(name, &device, &state, |e| {
                    ok(name, e.execute_commands_in_buffer(&commands, i..i + 1))
                });
                assert_eq!(alone, wanted, "{name}: strip {i} alone");
                // A strip of the other type before the execution, and after it over another band.
                let (other, band) = ((i + 2) % N, (i + 1) % N);
                let between = drawn(name, &device, &state, |e| {
                    direct(e, other, other);
                    ok(name, e.execute_commands_in_buffer(&commands, i..i + 1));
                    direct(e, other, band);
                });
                let wanted = directly(&[(other, other), (i, i), (other, band)]);
                assert_eq!(between, wanted, "{name}: strip {i} between two draws");
            }
            let wanted = directly(&[(0, 0), (1, 1), (2, 2), (3, 3)]);
            assert_eq!(whole, wanted, "{name}: the four strips");
            let held = buffers.of(&device, &words(&[1, 2]));
            let drew = drawn(name, &device, &state, |e| {
                ok(
                    name,
                    e.execute_commands_in_buffer_with_range(&commands, &held, 0),
                )
            });
            let wanted = directly(&[(1, 1), (2, 2)]);
            assert_eq!(drew, wanted, "{name}: the range a buffer holds");
            assert_eq!(ran, 2, "{name}: a run an index type");
            let over = drew_over() > before;
            assert_eq!(over, !generated, "{name}: the form that drew");
            println!("{name}: commands' strips restart at their own indices");
        });
    }

    /// A strip's index buffer goes where its command goes: indices past the first of a buffer, of
    /// two buffers of one block in one run and of two blocks in two, draw as the draws direct,
    /// where a blit copied the commands into another buffer too, and over a range a buffer holds. A
    /// command encoded again as a list draws the list, one reset by the CPU or by a blit nothing,
    /// and one whose index buffer's block went nothing, and faults nothing: the command keeps no
    /// block.
    #[test]
    fn every_device_draws_a_command_s_strip_from_its_index_buffer() {
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        each_form(|name, _, device| {
            let made = || commands(name, &device, &descriptor(3, 1), N);
            let (Some(commands), Some(copy)) = (made(), made()) else {
                return;
            };
            let state = flagged(
                name,
                &device,
                &indexed,
                ("icb_indexed_vertex", "icb_indexed_fragment"),
            );
            let mut near = Buffers::new(&device);
            let mut far = Buffers::new(&device);
            let s = Scene::new(&device, &mut near, &commands);
            // A restarted strip after `PAD` indices of another corner.
            const PAD: usize = 3;
            const STRIP: [u32; 7] = [0, 1, 2, u32::MAX, 2, 1, 3];
            fn bound(buffer: &Buffer, index_type: IndexType) -> IndexBuffer<'_> {
                let size = match index_type {
                    IndexType::UInt16 => 2,
                    IndexType::UInt32 => 4,
                };
                IndexBuffer {
                    buffer,
                    offset: size * PAD as u64,
                    index_type,
                }
            }
            let padded = [&[1; PAD][..], &STRIP].concat();
            let halves: Vec<u8> = (padded.iter())
                .flat_map(|&index| (index as u16).to_le_bytes())
                .collect();
            let of = [
                (near.of(&device, &halves), IndexType::UInt16),
                (near.of(&device, &halves), IndexType::UInt16),
                (far.of(&device, &halves), IndexType::UInt16),
                (near.of(&device, &words(&padded)), IndexType::UInt32),
            ];
            let strip = PrimitiveType::TriangleStrip;
            let count = STRIP.len() as u32;
            let encode = |i: u32, (buffer, index_type): (&Buffer, IndexType)| {
                encode_on_cpu(name, &commands, &s, i, true);
                let command = ok(name, commands.indirect_render_command(i));
                let bound = bound(buffer, index_type);
                let base = 4 * i as i32;
                ok(
                    name,
                    command.draw_indexed_primitives(strip, count, bound, 1, base, i),
                );
            };
            (0..N).for_each(|i| encode(i, (&of[i as usize].0, of[i as usize].1)));
            let executed = |of: &IndirectCommandBuffer, range: Range<u32>| {
                drawn(name, &device, &state, |e| {
                    ok(name, e.execute_commands_in_buffer(of, range))
                })
            };
            let directly = |range: Range<u32>| {
                drawn(name, &device, &state, |e| {
                    for i in range {
                        let own = 4 * u64::from(i);
                        ok(name, e.set_vertex_buffer(Some(&s.marks), own, 0));
                        ok(name, e.set_vertex_buffer(Some(&s.frame), 0, 1));
                        ok(name, e.set_vertex_buffer(Some(&s.xy), 0, 2));
                        ok(name, e.set_fragment_buffer(Some(&s.tints), own, 0));
                        let (buffer, index_type) = &of[i as usize];
                        let bound = bound(buffer, *index_type);
                        let base = 4 * i as i32;
                        ok(
                            name,
                            e.draw_indexed_primitives(strip, count, bound, 1, base, i),
                        );
                    }
                })
            };
            let runs = || device.counters().metrics().indirect_state_runs;
            let every: Vec<u32> = (0..N).collect();
            let before = runs();
            let drew = executed(&commands, 0..N);
            assert_eq!(
                runs() - before,
                3,
                "{name}: a run a block and an index type"
            );
            assert_eq!(drew, directly(0..N), "{name}: the strips");
            assert_eq!(marks(name, &drew), want(&every), "{name}: the strips");
            let blit = |body: &dyn Fn(&mut BlitCommandEncoder)| {
                let queue = device.new_command_queue(4).expect("a queue");
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut blit = ok(name, command_buffer.blit_command_encoder());
                body(&mut blit);
                blit.end_encoding();
                ran(name, &command_buffer);
            };
            blit(&|blit| {
                let copied = blit.copy_indirect_command_buffer(&commands, 0..N, &copy, 0);
                ok(name, copied);
                ok(name, blit.optimize_indirect_command_buffer(&copy, 0..N));
            });
            assert_eq!(executed(&copy, 0..N), directly(0..N), "{name}: copied");
            let held = near.of(&device, &words(&[1, 2]));
            let ranged = drawn(name, &device, &state, |e| {
                let range = e.execute_commands_in_buffer_with_range(&copy, &held, 0);
                ok(name, range);
            });
            assert_eq!(ranged, directly(1..3), "{name}: the range a buffer holds");
            // Another encoding, and the resets.
            encode_on_cpu(name, &commands, &s, 0, true);
            ok(name, commands.reset(1..2));
            blit(&|blit| ok(name, blit.reset_commands_in_buffer(&commands, 2..3)));
            let drew = marks(name, &executed(&commands, 0..N));
            assert_eq!(drew, want(&[0, 3]), "{name}: a list, two resets, a strip");
            // An index buffer whose block goes before the execution is encoded.
            let mut gone = Buffers::new(&device);
            encode(1, (&gone.of(&device, &halves), IndexType::UInt16));
            drop(gone);
            let drew = marks(name, &executed(&commands, 0..N));
            assert_eq!(drew, want(&[0, 3]), "{name}: an index buffer gone");
            println!("{name}: commands' strips read their own index buffers");
        });
    }

    /// What of a command's primitive type and strides is refused, each by its cause: another type
    /// while a command buffer not yet committed executes the command, where the same one is taken,
    /// and lines are beside writes the CPU declared of the buffer; a function's copy of commands
    /// while the buffer lives, by an encoder that declares none; and a stride on a command of a buffer made without support for one.
    #[test]
    fn every_device_refuses_a_command_s_primitive_type_by_its_cause() {
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        each_form(|name, _, device| {
            let Some(commands) = commands(name, &device, &typed(), N) else {
                return;
            };
            let refused =
                |answer: Result<(), Error>, kind: IndirectCommandsKind, what: &str| match answer {
                    Err(Error::Unsupported(Gap::IndirectCommandBuffers { kind: found }))
                        if found == kind => {}
                    other => panic!("{name}: {what}: {other:?}"),
                };
            let state = flagged(
                name,
                &device,
                &indexed,
                ("icb_indexed_vertex", "icb_indexed_fragment"),
            );
            let mut buffers = Buffers::new(&device);
            let s = Scene::new(&device, &mut buffers, &commands);
            let draw = |i: u32, of| {
                let command = ok(name, commands.indirect_render_command(i));
                command.draw_primitives(of, 4 * i, 4, 1, i)
            };
            let write = |e: &mut crate::ComputeCommandEncoder| {
                let written = Resource::IndirectCommandBuffer(&commands);
                e.use_resource(written, ResourceUsage::WRITE)
            };
            let queue = device.new_command_queue(4).expect("a queue");
            {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut e = ok(
                    name,
                    command_buffer.compute_command_encoder(DispatchType::Serial),
                );
                ok(name, write(&mut e));
                ok(name, draw(1, PrimitiveType::Triangle));
                ok(name, undeclared_copies(device.program()));
                ok(name, draw(1, PrimitiveType::Line));
                e.end_encoding();
                ran(name, &command_buffer);
            }
            encode_band(name, &commands, &s, 1);
            refused(
                undeclared_copies(device.program()),
                IndirectCommandsKind::UndeclaredCommands,
                "a function's copy beside lines, no buffer declared",
            );
            {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut e = ok(
                    name,
                    command_buffer.compute_command_encoder(DispatchType::Serial),
                );
                ok(name, write(&mut e));
                ok(name, commands.reset(1..2));
                e.end_encoding();
                ran(name, &command_buffer);
            }
            let color = target(
                &device,
                PixelFormat::RGBA32Uint,
                TextureUsage::RENDER_TARGET,
            );
            {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut e = ok(
                    name,
                    command_buffer.render_command_encoder(&pass(&color, None)),
                );
                ok(name, e.set_render_pipeline_state(&state));
                ok(name, e.execute_commands_in_buffer(&commands, 0..2));
                refused(
                    draw(1, PrimitiveType::Line),
                    IndirectCommandsKind::StateAfterExecution,
                    "lines after an execution was encoded",
                );
                ok(name, draw(1, PrimitiveType::Triangle));
                ok(name, draw(2, PrimitiveType::Line));
                e.end_encoding();
                ran(name, &command_buffer);
            }
            ok(name, draw(1, PrimitiveType::Line));
            let command = ok(name, commands.indirect_render_command(0));
            match command.set_vertex_buffer_with_attribute_stride(Some(&s.xy), 0, 8, 2) {
                Err(Error::Refused(Refusal::CommandAttributeStride)) => {}
                other => panic!("{name}: a stride with no support for one: {other:?}"),
            }
            drop((command, commands));
            println!("{name}: a command's primitive type is refused by its cause");
        });
    }

    /// Commands read back through a buffer hold what their encodings stated, on either form: the
    /// CPU's of four primitive types and a barrier, copied and moved within a buffer too, as a function's of indexed triangles, copied by
    /// a blit; a command reset, by the CPU or by a blit, has no draw; and a slot nothing binds has
    /// no address. Bytes of another length are refused.
    #[test]
    fn every_device_reads_commands_back() {
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        each_form(|name, _, device| {
            let Some(commands) = commands(name, &device, &typed(), N) else {
                return;
            };
            let mut buffers = Buffers::new(&device);
            let s = Scene::new(&device, &mut buffers, &commands);
            let queue = device.new_command_queue(4).expect("a queue");
            // The commands of `range`, copied to byte 16 of a buffer after `before` was recorded.
            let read = |commands: &IndirectCommandBuffer,
                        range: Range<u32>,
                        before: &dyn Fn(&mut crate::BlitCommandEncoder)| {
                let length = commands.records_length(range.len() as u32);
                let mut own = Buffers::sized(&device, 16 + length);
                let into = own.of(&device, &vec![0xee; 16 + length as usize]);
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut blit = ok(name, command_buffer.blit_command_encoder());
                before(&mut blit);
                let records = ok(
                    name,
                    blit.copy_indirect_commands_to_buffer(commands, range, &into, 16),
                );
                blit.end_encoding();
                ran(name, &command_buffer);
                let contents = into.contents().expect("a Shared buffer");
                let bytes: Vec<u8> = (16..16 + records.length() as usize)
                    // SAFETY: the byte lies in the buffer, which no GPU work uses any more.
                    .map(|at| unsafe { contents.add(at).read_volatile() })
                    .collect();
                assert!(
                    records.commands(&bytes[1..]).is_err(),
                    "{name}: short bytes"
                );
                assert!(
                    matches!(
                        records.dispatches(&bytes).err(),
                        Some(Error::Refused(Refusal::CommandKind))
                    ),
                    "{name}: draws read as dispatches"
                );
                ok(name, records.commands(&bytes))
            };
            let bound = |i: u32| {
                let at = |buffer: &crate::Buffer, offset| Some(buffer.gpu_address() + offset);
                let own = 4 * u64::from(i);
                (
                    vec![at(&s.marks, own), at(&s.frame, 0), at(&s.xy, 0)],
                    vec![at(&s.tints, own)],
                )
            };
            let nothing = |_: &mut crate::BlitCommandEncoder| {};
            // None encoded.
            for command in read(&commands, 0..N, &nothing) {
                assert_eq!(command.draw, None, "{name}: a command never encoded");
                assert_eq!(command.vertex_buffers, [None; 3], "{name}");
                assert_eq!(command.fragment_buffers, [None], "{name}");
            }
            for i in 0..N {
                encode_band(name, &commands, &s, i);
            }
            let last = ok(name, commands.indirect_render_command(3));
            ok(name, last.set_barrier());
            let want = |i: u32| match i % 2 {
                0 => RecordedDraw::Primitives {
                    primitive_type: TYPES[i as usize],
                    vertex_start: 4 * i,
                    vertex_count: 4,
                    instance_count: 1,
                    base_instance: i,
                },
                _ => RecordedDraw::IndexedPrimitives {
                    primitive_type: TYPES[i as usize],
                    index_count: 6,
                    index_type: IndexType::UInt16,
                    indices: Some(s.indices.gpu_address() + 2 * u64::from(first(i))),
                    instance_count: 1,
                    base_vertex: 4 * i as i32,
                    base_instance: i,
                },
            };
            for range in [0..N, 1..3] {
                let read = read(&commands, range.clone(), &nothing);
                assert_eq!(read.len(), range.len(), "{name}");
                for (i, command) in range.zip(read) {
                    assert_eq!(command.draw, Some(want(i)), "{name}: command {i}");
                    let (vertex, fragment) = bound(i);
                    assert_eq!(command.vertex_buffers, vertex, "{name}: command {i}");
                    assert_eq!(command.fragment_buffers, fragment, "{name}: command {i}");
                    assert_eq!(command.vertex_strides, [0; 3], "{name}: command {i}");
                    assert_eq!(command.barrier, i == 3, "{name}: command {i}");
                    assert!(command.render_pipeline_state.is_none(), "{name}");
                }
            }
            // Copied into a longer buffer, then there one place on, over themselves.
            let moved = ok(name, device.new_indirect_command_buffer(&typed(), N + 2));
            let copied = read(&moved, 0..N + 2, &|blit| {
                let copy = blit.copy_indirect_command_buffer(&commands, 0..N, &moved, 1);
                ok(name, copy);
                let on = blit.copy_indirect_command_buffer(&moved, 1..N + 1, &moved, 2);
                ok(name, on);
            });
            let draws: Vec<_> = copied.into_iter().map(|command| command.draw).collect();
            let wanted = [None, Some(want(0))];
            let wanted = Vec::from_iter(wanted.into_iter().chain((0..N).map(|i| Some(want(i)))));
            assert_eq!(draws, wanted, "{name}: commands copied, then moved");
            // Reset by the CPU, and by a blit before the copy.
            ok(name, commands.reset(0..1));
            let reset = read(&commands, 0..N, &|blit| {
                ok(name, blit.reset_commands_in_buffer(&commands, 2..3))
            });
            let drew: Vec<bool> = reset.iter().map(|command| command.draw.is_some()).collect();
            assert_eq!(
                drew,
                [false, true, false, true],
                "{name}: two commands reset"
            );
            // A function's commands, copied by a blit into another buffer first.
            let own = ok(name, device.new_indirect_command_buffer(&own(), N));
            let copy = ok(name, device.new_indirect_command_buffer(&self::own(), N));
            let encoder = kernel(name, &device, &indexed, "icb_indexed_16");
            let s = Scene::new(&device, &mut buffers, &own);
            encode(name, &device, &encoder, &own, (&s, &s.xy, 0), N);
            let states = states(name, &device, &indexed);
            set(name, &own, &states, &[0, 1, 0, 1]);
            let copied = read(&copy, 0..N, &|blit| {
                ok(
                    name,
                    blit.copy_indirect_command_buffer(&own, 0..N, &copy, 0),
                )
            });
            for (i, command) in (0..N).zip(copied) {
                let wanted = RecordedDraw::IndexedPrimitives {
                    primitive_type: PrimitiveType::Triangle,
                    index_count: 6,
                    index_type: IndexType::UInt16,
                    indices: Some(s.indices.gpu_address() + 2 * u64::from(first(i))),
                    instance_count: 1,
                    base_vertex: 4 * i as i32,
                    base_instance: i,
                };
                assert_eq!(command.draw, Some(wanted), "{name}: a function's {i}");
                let state = command.render_pipeline_state.expect("a state");
                assert!(state.is(&states[i as usize % 2]), "{name}: its state {i}");
            }
            println!("{name}: commands read back hold what their encodings stated");
        });
    }

    /// A patch draw read back states the control points of each patch the CPU's call gave, beside
    /// its counts and addresses.
    #[test]
    fn every_device_reads_a_patch_draw_and_its_control_points_back() {
        use crate::{CommandFactors, CommandPatches};
        each_form(|name, _, device| {
            let stages = (device.core().indirect.as_ref())
                .is_some_and(|indirect| indirect.limits.tessellation_stages);
            if !stages {
                skipped(name, "no patch draws of indirect command buffers");
                return;
            }
            let mut d = descriptor(1, 0);
            d.command_types = IndirectCommandType::DRAW_PATCHES;
            let commands = ok(name, device.new_indirect_command_buffer(&d, 2));
            let length = commands.records_length(2);
            let mut buffers = Buffers::sized(&device, length.max(64));
            let factors = buffers.of(&device, &[0; 64]);
            let into = buffers.of(&device, &vec![0; length as usize]);
            let patches = |at: u32| CommandPatches {
                number_of_patch_control_points: [4, 32][at as usize],
                patch_start: at,
                patch_count: 1,
                instance_count: 2,
                base_instance: 3,
            };
            for at in 0..2 {
                let command = ok(name, commands.indirect_render_command(at));
                let factors = CommandFactors {
                    buffer: &factors,
                    offset: 4,
                    instance_stride: 0,
                };
                ok(name, command.draw_patches(patches(at), None, factors));
            }
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut blit = ok(name, command_buffer.blit_command_encoder());
            let records = blit.copy_indirect_commands_to_buffer(&commands, 0..2, &into, 0);
            let records = ok(name, records);
            blit.end_encoding();
            ran(name, &command_buffer);
            let contents = into.contents().expect("a Shared buffer");
            // SAFETY: the buffer's bytes, which no GPU work uses any more.
            let bytes = unsafe { std::slice::from_raw_parts(contents.as_ptr(), length as usize) };
            let read = ok(name, records.commands(bytes));
            for (at, command) in (0..2).zip(read) {
                let stated = patches(at);
                let wanted = RecordedDraw::Patches {
                    number_of_patch_control_points: stated.number_of_patch_control_points,
                    patch_start: at,
                    patch_count: 1,
                    instance_count: 2,
                    base_instance: 3,
                    factors: Some(factors.gpu_address() + 4),
                    patch_indices: None,
                    control_point_indices: None,
                };
                assert_eq!(command.draw, Some(wanted), "{name}: command {at}");
            }
        });
    }

    /// A command's state read back is the state object it was set, a clone's too, and none of
    /// another made of the same descriptor; a kernel's states compare alike.
    #[test]
    fn every_device_knows_the_state_a_command_gives_back() {
        let indexed = library(&engine_dir().join("icb_merged_indexed.ll"));
        each_form(|name, _, device| {
            let [encoder, other] =
                [(); 2].map(|()| kernel(name, &device, &indexed, "icb_indexed_16"));
            assert!(encoder.is(&encoder.clone()), "{name}: a kernel's clone");
            assert!(!encoder.is(&other), "{name}: a kernel's second state");
            let Some(commands) = commands(name, &device, &own(), N) else {
                return;
            };
            let made = [(); 2].map(|()| masked(name, &device, &indexed, ColorWriteMask::ALL));
            assert!(made[0].is(&made[0].clone()), "{name}: a clone");
            assert!(!made[0].is(&made[1]), "{name}: a second state");
            let of = [0, 1, 1, 0];
            set(name, &commands, &made, &of);
            let length = commands.records_length(N);
            let mut buffers = Buffers::sized(&device, length);
            let into = buffers.of(&device, &vec![0; length as usize]);
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut blit = ok(name, command_buffer.blit_command_encoder());
            let records = ok(
                name,
                blit.copy_indirect_commands_to_buffer(&commands, 0..N, &into, 0),
            );
            blit.end_encoding();
            ran(name, &command_buffer);
            let contents = into.contents().expect("a Shared buffer");
            // SAFETY: the buffer's bytes, which no GPU work uses any more.
            let bytes = unsafe { std::slice::from_raw_parts(contents.as_ptr(), length as usize) };
            let read = ok(name, records.commands(bytes));
            assert_eq!(read.len(), of.len(), "{name}");
            for (command, &at) in read.iter().zip(&of) {
                let state = command.render_pipeline_state.as_ref().expect("a state");
                assert!(state.is(&made[at]), "{name}: the state set");
                assert!(!state.is(&made[1 - at]), "{name}: the other");
            }
            println!("{name}: a command gives back the state it was set");
        });
    }
}
