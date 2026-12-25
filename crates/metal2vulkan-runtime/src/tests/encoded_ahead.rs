//! Command buffers a consumer records before its program commits, as one that decodes and records a
//! long encoder ahead of the commit does, under a device cfg on every device of the cfg's kind, in
//! the two-copy form too: a compute dispatch, a blit copy and a render pass recorded on one thread,
//! while another commits command buffers of the same queue ahead of it, that use its textures first.
//! Its work runs at its commit's place, over what they left, and takes the bytes a program wrote
//! into a Managed buffer after the record; one dropped with no commit leaves nothing behind; and a
//! wait on a fence, recorded so, waits for the updates committed before it alone.

#![cfg(any(m2v_gpu, m2v_cpu_icd))]

use crate::tests::command::on_device::{
    behind_busy, each_device, each_device_in_both_forms, finished, ran, within, Arena, PATIENCE,
};
use crate::tests::compute::on_device::add;
use crate::tests::draw::on_device::{
    bytes_of, descriptor, examples, pass, rgba8, state, vertices, Buffers, BLUE, SIDE,
};
use crate::tests::managed::on_device::{kernel, new_managed, write};
use crate::{
    Block, Buffer, BufferLayout, CommandBuffer, CommandBufferStatus, CommandQueue,
    ComputePipelineState, Device, DispatchType, Fence, Gauges, LoadAction, MemoryClass,
    PrimitiveType, RenderPipelineState, ScissorRect, StorageMode, Texture, TextureDescriptor,
    TexturePlace, TextureType, TextureUsage,
};
use metal2vulkan::metal::PixelFormat;
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

/// The bytes of a texture, and of a row of it.
const TEXELS: usize = (SIDE * SIDE * 4) as usize;
const ROW: u64 = SIDE as u64 * 4;
/// The bytes of a Managed buffer.
const LEN: u64 = 256;

/// The states and streams every record uses.
struct Kit {
    add: ComputePipelineState,
    draw: RenderPipelineState,
    positions: Buffer,
    colors: Buffer,
    zero: Buffer,
}

/// What one record uses, all of it new.
struct Used {
    managed: Buffer,
    /// What the dispatch writes, what the blit copies out of `copied`, what is read of `drawn`.
    outs: [Buffer; 3],
    copied: Texture,
    drawn: Texture,
    _block: Block,
}

/// A Private texture that commands copy and a pass renders, never used.
fn texture(device: &Device) -> Texture {
    let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, SIDE, SIDE);
    d.usage = TextureUsage::RENDER_TARGET;
    d.storage_mode = StorageMode::Private;
    (device.new_texture_for_views(&d)).expect("a texture")
}

/// How a texture's bytes lie in a buffer: packed.
fn packed() -> BufferLayout {
    BufferLayout {
        offset: 0,
        bytes_per_row: ROW,
        bytes_per_image: 0,
    }
}

/// The bytes command buffer `turn` of the other thread's copies into a texture.
fn pattern(turn: u8) -> Vec<u8> {
    (0..TEXELS)
        .map(|at| at as u8 ^ 0x51u8.wrapping_mul(turn + 1))
        .collect()
}

impl Used {
    fn new(name: &str, device: &Device, arena: &mut Arena) -> Used {
        let block = (device.take_block(MemoryClass::Shared, LEN)).expect("a block");
        let first = (device.new_buffer(block.id, 0, LEN, None)).expect("a buffer");
        write(&first, 0, &[0x11; LEN as usize]);
        let managed = (new_managed(device, block.id, 0, LEN, LEN))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        Used {
            managed,
            outs: [(); 3].map(|()| arena.buffer()),
            copied: texture(device),
            drawn: texture(device),
            _block: block,
        }
    }

    /// Records the three encoders into a command buffer of `queue`, which no commit follows: the
    /// kernel copies the Managed buffer into the first output, the blit `copied` into the second,
    /// and the pass draws over the left half of `drawn`, whose other texels it loads.
    fn record(&self, name: &str, queue: &CommandQueue, kit: &Kit) -> CommandBuffer {
        let command_buffer = queue.command_buffer().expect("a command buffer");
        kernel(
            &command_buffer,
            &kit.add,
            [&self.managed, &kit.zero, &self.outs[0]],
        );
        copy_out(&command_buffer, &self.copied, &self.outs[1]);
        let mut over = pass(&self.drawn, None);
        over.color_attachments[0].load_action = LoadAction::Load;
        let mut encoder = (command_buffer.render_command_encoder(&over))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        (encoder.set_render_pipeline_state(&kit.draw)).expect("a state");
        (encoder.set_vertex_buffer(Some(&kit.positions), 0, 0)).expect("a buffer");
        (encoder.set_vertex_buffer(Some(&kit.colors), 0, 1)).expect("a buffer");
        encoder.set_scissor_rect(ScissorRect {
            x: 0,
            y: 0,
            width: u64::from(SIDE / 2),
            height: u64::from(SIDE),
        });
        (encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0)).expect("a draw");
        encoder.end_encoding();
        command_buffer
    }
}

/// Copies the whole of `texture` into `into`.
fn copy_out(command_buffer: &CommandBuffer, texture: &Texture, into: &Buffer) {
    let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
    let place = TexturePlace::default();
    (encoder.copy_from_texture_to_buffer(texture, place, [SIDE, SIDE, 1], into, packed()))
        .expect("a copy");
    encoder.end_encoding();
}

/// Commits a command buffer of `queue` that copies `from` over the whole of `textures`.
fn copy_in(queue: &CommandQueue, from: &Buffer, textures: &[&Texture]) -> CommandBuffer {
    let command_buffer = queue.command_buffer().expect("a command buffer");
    let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
    for texture in textures {
        let place = TexturePlace::default();
        (encoder.copy_from_buffer(from, packed(), [SIDE, SIDE, 1], texture, place))
            .expect("a copy");
    }
    encoder.end_encoding();
    command_buffer.commit().expect("a commit");
    command_buffer
}

/// Runs `body` on every device in both forms with the states and the streams.
fn each(body: impl Fn(&str, &Device, &Kit, &mut Arena, &mut Buffers)) {
    let library = examples();
    let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
    each_device_in_both_forms(|name, _, device| {
        let mut buffers = Buffers::new(&device);
        let mut arena = Arena::new(&device);
        let (positions, colors) = vertices(&device, &mut buffers);
        let kit = Kit {
            add: add(&device),
            draw: state(name, &device, &d),
            positions,
            colors,
            zero: arena.buffer(),
        };
        body(name, &device, &kit, &mut arena, &mut buffers);
    });
}

/// A command buffer recorded on one thread and committed on another after three others of its
/// queue, committed and completed between, that make the first use of its textures: its blit reads
/// the last bytes they copied into a texture, its pass draws over the last they copied into another
/// and keeps the texels it does not cover, and its dispatch reads what the program wrote into a
/// Managed buffer, and named, once the record had ended.
#[test]
fn every_device_runs_a_record_at_its_commit_s_place_among_another_thread_s() {
    each(|name, device, kit, arena, buffers| {
        let queue = device.new_command_queue(4).expect("a queue");
        for round in 0..8u8 {
            let used = Used::new(name, device, arena);
            let from = [0, 1, 2].map(|turn| buffers.of(device, &pattern(turn + 3 * round)));
            let recorded = used.record(name, &queue, kit);
            write(&used.managed, 0, &[0x22 + round; LEN as usize]);
            (used.managed.did_modify_range(0, LEN)).expect("the range named");
            thread::scope(|scope| {
                let other = scope.spawn(|| {
                    // The first uses both textures, the second one, the third both.
                    let both = [&used.copied, &used.drawn];
                    let others = [
                        copy_in(&queue, &from[0], &both),
                        copy_in(&queue, &from[1], &both[..1]),
                        copy_in(&queue, &from[2], &both),
                    ];
                    for command_buffer in &others {
                        finished(name, command_buffer);
                        assert_eq!(command_buffer.error(), None, "{name}");
                    }
                    ran(name, &recorded);
                });
                other.join().expect("the other thread");
            });
            let last = pattern(2 + 3 * round);
            let reader = queue.command_buffer().expect("a command buffer");
            copy_out(&reader, &used.drawn, &used.outs[2]);
            ran(name, &reader);
            let [taken, copied, drawn] = used.outs.each_ref().map(bytes_of);
            assert!(
                taken == [0x22 + round; LEN as usize],
                "{name}: round {round}: the Managed bytes: {:#x}",
                taken[0]
            );
            assert!(copied == last, "{name}: round {round}: the blit's texture");
            let blue = rgba8(BLUE);
            for (at, texel) in drawn.as_chunks::<4>().0.iter().enumerate() {
                let want = match at as u32 % SIDE < SIDE / 2 {
                    true => &blue[..],
                    false => &last[4 * at..4 * at + 4],
                };
                assert_eq!(texel, want, "{name}: round {round}: texel {at} of the pass");
            }
        }
        println!("encoded ahead: {name}: 8 records, each committed after three others");
    });
}

/// Of [`live`], the command buffers alive and the Vulkan ones in use.
const COMMAND_BUFFERS: usize = 4;
const RECORDING: usize = 6;

/// Those of [`live`] that count what waits to be released: 0 on a device at rest.
const RETIRING: std::ops::Range<usize> = 7..11;

/// The gauges of live objects a record that no commit follows may move.
fn live(device: &Device) -> [u64; 11] {
    let Gauges {
        handles_out,
        buffers,
        textures,
        attachment_views,
        command_buffers,
        descriptor_slots,
        recorder_command_buffers,
        idle_recorder_command_buffers,
        releases_waiting,
        frees_in_flight,
        unsubmitted_command_buffers,
        releases_behind_unsubmitted,
        ..
    } = device.counters().gauges();
    [
        handles_out,
        buffers,
        textures,
        attachment_views,
        command_buffers,
        descriptor_slots,
        recorder_command_buffers.saturating_sub(idle_recorder_command_buffers),
        releases_waiting,
        frees_in_flight,
        unsubmitted_command_buffers,
        releases_behind_unsubmitted,
    ]
}

/// The same record dropped with no commit, on a queue of one place, with everything it alone used:
/// the queue's next command buffer comes with no wait and runs, and every live gauge is back where
/// it was.
#[test]
fn every_device_forgets_a_record_no_commit_follows() {
    each(|name, device, kit, arena, buffers| {
        let queue = device.new_command_queue(1).expect("a queue");
        let from = buffers.of(device, &pattern(0));
        let out = arena.buffer();
        let kept = texture(device);
        let work = || {
            // Bounded: a place the dropped record still held would keep this call waiting.
            let (made, answer) = mpsc::channel();
            let next = queue.clone();
            thread::spawn(move || {
                let _ = made.send(next.command_buffer());
            });
            let command_buffer = (answer.recv_timeout(PATIENCE))
                .unwrap_or_else(|_| panic!("{name}: the queue's place is not free"))
                .expect("a command buffer");
            let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
            let place = TexturePlace::default();
            (encoder.copy_from_buffer(&from, packed(), [SIDE, SIDE, 1], &kept, place))
                .expect("a copy");
            encoder.end_encoding();
            copy_out(&command_buffer, &kept, &out);
            ran(name, &command_buffer);
            assert!(bytes_of(&out) == pattern(0), "{name}: later work");
        };
        work();
        within("the first work's release", || {
            let live = live(device);
            [live[COMMAND_BUFFERS], live[RECORDING]] == [0; 2] && live[RETIRING] == [0; 4]
        });
        let base = live(device);
        for round in 0..6 {
            let used = Used::new(name, device, arena);
            let recorded = used.record(name, &queue, kit);
            write(&used.managed, 0, &[0x33; LEN as usize]);
            (used.managed.did_modify_range(0, LEN)).expect("the range named");
            // What it uses goes ahead of it or behind it.
            match round % 2 {
                0 => drop((used, recorded)),
                _ => drop((recorded, used)),
            }
            work();
            let deadline = Instant::now() + PATIENCE;
            while live(device) != base {
                let now = live(device);
                assert!(
                    Instant::now() < deadline,
                    "{name}: round {round}: the gauges {now:?}, not {base:?}"
                );
                thread::sleep(Duration::from_millis(1));
            }
        }
        println!("encoded ahead: {name}: 6 records dropped, the gauges back at {base:?}");
    });
}

/// A command buffer of a new queue with one encoder, which waits on `fence` and then copies `copy`'s
/// first buffer into its second, or, without one, does nothing for the GPU.
fn waits(device: &Device, fence: &Fence, copy: Option<[&Buffer; 2]>) -> CommandBuffer {
    let queue = device.new_command_queue(1).expect("a queue");
    let command_buffer = queue.command_buffer().expect("a command buffer");
    match copy {
        Some([from, to]) => {
            let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
            encoder.wait_for_fence(fence).expect("a wait");
            (encoder.copy_from_buffer_to_buffer(from, 0, to, 0, LEN)).expect("a copy");
            encoder.end_encoding();
        }
        None => {
            let mut encoder =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            encoder.wait_for_fence(fence).expect("a wait");
            encoder.end_encoding();
        }
    }
    command_buffer
}

/// What a wait on a fence waits for is settled at the commits, not at the records: an encoder that
/// updates a fence after a fill, and two of other queues that wait on it, one that copies the
/// filled bytes and one with nothing for the GPU, recorded on another thread, the waits ahead of
/// the update or after it, then committed in either order. Committed after the update, which waits
/// behind busy work, neither wait completes before it and the copy reads the fill; committed before
/// it, both complete with the update not committed, and the copy reads what was there.
#[test]
fn every_device_settles_a_fence_s_wait_at_the_commits_not_the_records() {
    each_device(|name, _, device| {
        for (waits_first, update_first) in
            [(true, true), (true, false), (false, true), (false, false)]
        {
            let case = format!(
                "{name}: waits recorded {}, committed {}",
                if waits_first { "first" } else { "last" },
                if update_first { "last" } else { "first" },
            );
            let mut arena = Arena::new(&device);
            let [written, copy] = [(); 2].map(|()| arena.buffer());
            write(&written, 0, &[0x11; LEN as usize]);
            let fence = device.new_fence();
            let queue = device.new_command_queue(8).expect("a queue");
            let update = || {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
                (encoder.fill_buffer(&written, 0..LEN, 0x5a)).expect("a fill");
                encoder.update_fence(&fence).expect("an update");
                encoder.end_encoding();
                command_buffer
            };
            let waiting = || {
                [
                    waits(&device, &fence, Some([&written, &copy])),
                    waits(&device, &fence, None),
                ]
            };
            let (update, waiting) = thread::scope(|scope| {
                let records = scope.spawn(|| match waits_first {
                    true => {
                        let waiting = waiting();
                        (update(), waiting)
                    }
                    false => (update(), waiting()),
                });
                records.join().expect("the recording thread")
            });
            let ended = |command_buffer: &CommandBuffer| {
                command_buffer.status() == CommandBufferStatus::Completed
            };
            match update_first {
                true => behind_busy(&case, &device, &queue, |busy, _, _| {
                    update.commit().expect("a commit");
                    within(&case, || update.status() != CommandBufferStatus::Committed);
                    for command_buffer in &waiting {
                        command_buffer.commit().expect("a commit");
                    }
                    thread::sleep(Duration::from_millis(50));
                    assert!(
                        !waiting.iter().any(ended),
                        "{case}: a wait completed before the update ran"
                    );
                    busy.open();
                    for command_buffer in &waiting {
                        finished(&case, command_buffer);
                        assert_eq!(command_buffer.error(), None, "{case}");
                        assert!(ended(&update), "{case}: the update after the wait");
                    }
                }),
                false => {
                    for command_buffer in &waiting {
                        ran(&case, command_buffer);
                    }
                    assert_eq!(update.status(), CommandBufferStatus::NotEnqueued, "{case}");
                    ran(&case, &update);
                }
            }
            let read = if update_first { 0x5a } else { 0x11 };
            assert!(
                bytes_of(&copy) == [read; LEN as usize],
                "{case}: the copy read {:#x}",
                bytes_of(&copy)[0]
            );
            assert!(
                bytes_of(&written) == [0x5a; LEN as usize],
                "{case}: the fill"
            );
        }
        println!("encoded ahead: {name}: a fence's update and waits in 4 orders");
    });
}
