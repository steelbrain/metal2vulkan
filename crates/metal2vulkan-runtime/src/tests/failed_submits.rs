//! A `vkQueueSubmit2` of the submit thread's that answers out of memory, under a device cfg on
//! every device of the cfg's kind, through the tests' stand-in for that answer
//! (`Stands::fail_submits`, `Stands::pass_submits`): Vulkan leaves everything the call names as it
//! was, and the device lives but in the last test.
//!
//! - A texture over a Private buffer, or over a Managed buffer's device copy, in an image of its
//!   own, which the failed command buffer was to clear whole, still owes its copy in: its next
//!   read finds the buffer's bytes.
//! - A copy between a Managed buffer's device copy and such a texture that a withdrawn command
//!   buffer was to make for a write submitted before it is owed still: the next reader makes it.

use crate::device::lock;
use crate::submit::IN_FLIGHT;
use crate::tests::allocation_retries::{beside_a_late_maker, holds, idle};
use crate::tests::command::on_device::{
    behind_busy, each_device, each_device_in_both_forms, each_device_with, fill, finished,
    private_heap, shared_event, stocked, within, word, Arena, Busy, BODY_RUN, PATIENCE,
};
use crate::tests::draw::on_device::{put, texels_of};
use crate::tests::skips::other_form;
use crate::texture::TextureObject;
use crate::{
    AllocationId, AllocationInfo, BlockMappings, Buffer, BufferLayout, ClearColor, CommandBuffer,
    CommandBufferError, CommandBufferStatus, CommandQueue, Device, DeviceOptions, IndexClass,
    LoadAction, MemoryClass, Metrics, PixelFormat, Region, RenderPassDescriptor, SharedEvent,
    StorageMode, StoreAction, TextureDescriptor, TexturePlace, TextureType, TextureUsage,
};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::Arc;
use std::time::Instant;

fn queue(device: &Device) -> CommandQueue {
    device.new_command_queue(64).expect("a queue")
}

/// Commits `command_buffer`, waits for it to complete or end, and answers its error.
fn run(name: &str, command_buffer: &CommandBuffer) -> Option<CommandBufferError> {
    // A retry can still submit the commands. A withdrawal sends only the runtime's work.
    let (tx, rx) = std::sync::mpsc::channel();
    command_buffer
        .add_submitted_handler(move |_| tx.send(()).expect("the receiver lives"))
        .expect("a submitted handler");
    command_buffer.commit().expect("a commit");
    finished(name, command_buffer);
    let error = command_buffer.error();
    assert_eq!(
        rx.try_recv().is_ok(),
        error.is_none(),
        "{name}: submitted here"
    );
    error
}

/// The retries and the command buffers out of memory counted from `before` to now.
fn counted(device: &Device, before: &Metrics) -> (u64, u64) {
    let now = device.counters().metrics();
    (
        now.submit_retries - before.submit_retries,
        now.command_buffers_out_of_memory - before.command_buffers_out_of_memory,
    )
}

/// The line each test prints: what it saw, and the counters from `before` to now.
fn report(name: &str, device: &Device, before: &Metrics, saw: &str) {
    let (retries, out_of_memory) = counted(device, before);
    println!(
        "failed submit: {name}: {saw}: submit_retries +{retries}, \
         command_buffers_out_of_memory +{out_of_memory}"
    );
}

/// One failed `vkQueueSubmit2`: the retry goes, the fill lands, one retry and no command buffer
/// out of memory counted, and the device lives.
#[test]
fn a_submission_failed_once_for_memory_goes_on_its_retry() {
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        let target = arena.buffer();
        let queue = queue(&device);
        let core = device.core();
        let before = device.counters().metrics();
        core.stands.fail_submits.store(1, Relaxed);
        let command_buffer = queue.command_buffer().expect("a command buffer");
        fill(&command_buffer, &target, 7);
        assert_eq!(run(name, &command_buffer), None, "{name}: completed");
        assert_eq!(
            core.stands.fail_submits.load(Relaxed),
            0,
            "{name}: the call failed"
        );
        assert_eq!(word(&target), 7, "{name}: the fill ran");
        assert_eq!(
            counted(&device, &before),
            (1, 0),
            "{name}: (retries, out of memory)"
        );
        assert_eq!(device.loss(), None, "{name}: the device lives");
        report(name, &device, &before, "retried once, and the retry went");
        drop((command_buffer, queue, target, arena, device));
    });
}

/// One failed `vkQueueSubmit2` while the block-maker thread is late past any wait for it
/// ([`beside_a_late_maker`]), an allocation of the pool idle: the submit thread has freed it by the
/// time the command buffer completed.
#[test]
fn a_submission_s_retry_frees_idle_memory_while_the_block_maker_is_late() {
    each_device(|name, _, device| {
        let core = device.core();
        let mut arena = Arena::new(&device);
        let target = arena.buffer();
        let queue = queue(&device);
        let stocked = stocked(core);
        let class = MemoryClass::Shared;
        let allocation = idle(name, &device, class, 2 * class.block_len());
        let before = device.counters().metrics();
        core.stands.fail_submits.store(1, Relaxed);
        let (error, kept) = beside_a_late_maker(name, &device, || {
            let command_buffer = queue.command_buffer().expect("a command buffer");
            fill(&command_buffer, &target, 7);
            (
                run(name, &command_buffer),
                holds(&device, class, allocation),
            )
        });
        assert_eq!((error, word(&target)), (None, 7), "{name}: the fill ran");
        assert_eq!(
            counted(&device, &before),
            (1, 0),
            "{name}: (retries, out of memory)"
        );
        assert!(
            !kept,
            "{name}: the idle allocation kept through the retry, the block-maker thread late"
        );
        report(
            name,
            &device,
            &before,
            "idle memory freed with the block-maker thread late",
        );
        drop((stocked, queue, target, arena));
    });
}

/// The consumer's hooks, whose unmap panics on the submit thread; the others' panic would end a
/// thread the device needs, so there it does nothing.
#[derive(Default)]
struct PanicsOnSubmit(AtomicBool);

impl BlockMappings for PanicsOnSubmit {
    fn map(&self, _: &AllocationInfo) -> bool {
        true
    }

    fn unmap(&self, _: AllocationId) {
        if std::thread::current().name() == Some("m2v-submit") {
            self.0.store(true, Relaxed);
            panic!("the consumer's unmap hook panics on the submit thread");
        }
    }
}

/// One failed `vkQueueSubmit2`, an allocation of the pool idle, whose unmap, the consumer's hook,
/// panics as the submit thread frees it ahead of the retry: the pool stops and keeps the
/// allocation for teardown, and the submit thread goes on, so the retry goes and the command
/// buffer completes.
#[test]
fn a_panic_of_the_unmap_hook_ahead_of_a_submission_s_retry_leaves_the_submit_thread_running() {
    let hook = Arc::new(PanicsOnSubmit::default());
    let options = || DeviceOptions {
        block_mappings: Some(Arc::clone(&hook) as Arc<dyn BlockMappings>),
        ..DeviceOptions::default()
    };
    each_device_with(options, |name, _, device| {
        hook.0.store(false, Relaxed);
        let core = device.core();
        let mut arena = Arena::new(&device);
        let target = arena.buffer();
        let queue = queue(&device);
        let stocked = stocked(core);
        let class = MemoryClass::Shared;
        let allocation = idle(name, &device, class, 2 * class.block_len());
        core.stands.fail_submits.store(1, Relaxed);
        let command_buffer = queue.command_buffer().expect("a command buffer");
        fill(&command_buffer, &target, 7);
        let error = run(name, &command_buffer);
        assert_eq!((error, word(&target)), (None, 7), "{name}: the fill ran");
        assert_eq!(
            (
                hook.0.load(Relaxed),
                core.pool.stopped(),
                holds(&device, class, allocation)
            ),
            (true, true, true),
            "{name}: (the hook panicked, the pool stopped, the allocation kept)"
        );
        println!("failed submit: {name}: the unmap hook's panic ended at the retry");
        drop((stocked, command_buffer, queue, target, arena));
    });
}

/// Two failed calls: the command buffer ends `OutOfMemory` with no GPU times, never having run
/// its fill or its signal, while the upload of its commit, a host write into a texture, runs; the
/// event keeps its value, the device lives, and a later command buffer's fill and signal land.
#[test]
fn a_submission_failed_twice_for_memory_ends_its_command_buffer() {
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        let (target, later_target) = (arena.buffer(), arena.buffer());
        let queue = queue(&device);
        let event = shared_event(&device);
        let side = 4;
        let d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, side, side);
        (device.grant_indices(IndexClass::Texture, 4096, 1)).expect("a grant");
        let texture =
            (device.new_texture(&d, Some(4096))).unwrap_or_else(|e| panic!("{name}: {e}"));
        let written: Vec<u8> = (0..side * side * 4).map(|at| (at * 7 + 3) as u8).collect();
        put(&texture, 0, 0, &written);
        let core = device.core();
        let before = device.counters().metrics();
        core.stands.fail_submits.store(2, Relaxed);
        let failed = queue.command_buffer().expect("a command buffer");
        fill(&failed, &target, 7);
        (failed.encode_signal_event(event.as_event(), 5)).expect("a signal");
        assert_eq!(
            run(name, &failed),
            Some(CommandBufferError::OutOfMemory),
            "{name}: out of memory"
        );
        assert_eq!(
            core.stands.fail_submits.load(Relaxed),
            0,
            "{name}: both calls failed"
        );
        assert_eq!(
            counted(&device, &before),
            (1, 1),
            "{name}: (retries, out of memory)"
        );
        assert_eq!(device.loss(), None, "{name}: the device lives");
        assert_eq!(
            (failed.gpu_start_time(), failed.gpu_end_time()),
            (0, 0),
            "{name}: no GPU times"
        );
        assert_eq!(word(&target), 0, "{name}: the fill never ran");
        assert_eq!(event.signaled_value(), 0, "{name}: the signal never ran");
        let read = texels_of(&texture, 0, 0, written.len());
        assert_eq!(read, written, "{name}: the upload of the commit ran");
        let later = queue.command_buffer().expect("a command buffer");
        fill(&later, &later_target, 9);
        (later.encode_signal_event(event.as_event(), 6)).expect("a signal");
        assert_eq!(
            run(name, &later),
            None,
            "{name}: a later command buffer completes"
        );
        assert_eq!(word(&later_target), 9, "{name}: its fill ran");
        within(name, || event.signaled_value() == 6);
        report(
            name,
            &device,
            &before,
            "out of memory twice, the device alive",
        );
        drop((
            failed,
            later,
            texture,
            event,
            queue,
            target,
            later_target,
            arena,
            device,
        ));
    });
}

/// A group of three fills held behind busy work and sent member by member, a part each: the first
/// part's call goes, the second's fails, and so does its retry. The first member completes; the
/// second and the third, of the parts from the one that failed, end `OutOfMemory`, their fills
/// never run; five calls in all (the first part's, the second's, its retry, and the runtime's own
/// call for each of the two parts left). The first member's retirement resets both queries of its
/// pair of timestamps, which its part wrote; the other two wrote none, their commands withdrawn
/// (`submit::withdraw`), and their retirements reset none: the validation layer reports a reset
/// of a query not available while other work naming its pool is pending (`times::reset`).
#[test]
fn a_group_sent_apart_ends_the_members_from_its_failed_part() {
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        let targets = [arena.buffer(), arena.buffer(), arena.buffer()];
        let queue = queue(&device);
        let members: Vec<CommandBuffer> = (targets.iter().zip(1..))
            .map(|(target, word)| {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                fill(&command_buffer, target, word);
                command_buffer
            })
            .collect();
        let core = device.core();
        let (mut before, mut calls) = (device.counters().metrics(), 0);
        let (tx, rx) = std::sync::mpsc::channel();
        for (index, member) in members.iter().enumerate() {
            let tx = tx.clone();
            member
                .add_submitted_handler(move |_| tx.send(index).expect("the receiver lives"))
                .expect("a submitted handler");
        }
        behind_busy(name, &device, &queue, |busy, _, _| {
            for member in &members {
                member.commit().expect("a commit");
            }
            for member in &members {
                within(name, || member.status() != CommandBufferStatus::Committed);
            }
            assert_eq!(core.work.pending().0, 0, "{name}: no upload left to send");
            // A long run seen before the group goes: it goes member by member.
            members[0].queue().ran(1_000_000_000);
            before = device.counters().metrics();
            core.stands.pass_submits.store(1, Relaxed);
            core.stands.fail_submits.store(2, Relaxed);
            busy.open();
            for member in &members {
                finished(name, member);
            }
            calls = device.counters().metrics().submissions - before.submissions;
        });
        let errors: Vec<_> = members.iter().map(CommandBuffer::error).collect();
        let out = Some(CommandBufferError::OutOfMemory);
        assert_eq!(errors, [None, out, out], "{name}: the members' errors");
        assert_eq!(
            rx.try_iter().collect::<Vec<_>>(),
            [0],
            "{name}: only the first went"
        );
        let reset: Vec<_> = members.iter().map(CommandBuffer::queries_reset).collect();
        println!("failed submit: {name}: the queries each member's retirement reset {reset:?}");
        assert_eq!(
            reset,
            [Some(2), Some(0), Some(0)],
            "{name}: the queries each member's retirement reset: both of the first's pair, none of \
             a withdrawn one's"
        );
        let words: Vec<_> = targets.iter().map(word).collect();
        assert_eq!(
            words,
            [1, 0, 0],
            "{name}: the first member's fill alone ran"
        );
        assert_eq!(calls, 5, "{name}: the calls");
        assert_eq!(
            counted(&device, &before),
            (1, 2),
            "{name}: (retries, out of memory)"
        );
        assert_eq!(device.loss(), None, "{name}: the device lives");
        report(
            name,
            &device,
            &before,
            &format!("the members from the failed part ended out of memory, {calls} calls"),
        );
        drop((members, queue, targets, arena, device));
    });
}

/// A command buffer of a fill, a wait for an event and a second fill, its two parts submitted
/// apart, of which one is withdrawn: the first where `first`, the event never set, else the second,
/// once the first ran. It ends `OutOfMemory`, and its retirement resets the queries of its pair
/// that a submission wrote: none, or the start, which the first part wrote. One written and not
/// reset would be written again by the next command buffer that takes the pair
/// (`VUID-vkCmdWriteTimestamp2-None-03864`).
fn a_part_withdrawn(first: bool) {
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        let (a, b) = (arena.buffer(), arena.buffer());
        let (queue, event) = (queue(&device), shared_event(&device));
        let core = device.core();
        let command_buffer = queue.command_buffer().expect("a command buffer");
        fill(&command_buffer, &a, 1);
        (command_buffer.encode_wait_for_event(event.as_event(), 1)).expect("a wait");
        fill(&command_buffer, &b, 2);
        if first {
            core.stands.fail_submits.store(2, Relaxed);
        }
        command_buffer.commit().expect("a commit");
        if !first {
            within("the first part's fill", || word(&a) == 1);
            core.stands.fail_submits.store(2, Relaxed);
            event.set_signaled_value(1);
        }
        finished(name, &command_buffer);
        assert_eq!(
            (
                command_buffer.error(),
                core.stands.fail_submits.load(Relaxed),
                word(&a),
                word(&b)
            ),
            (
                Some(CommandBufferError::OutOfMemory),
                0,
                u32::from(!first),
                0
            ),
            "{name}: (its error, calls still to fail, the first fill, the second)"
        );
        let reset = command_buffer.queries_reset();
        println!("{name}: its retirement reset {reset:?} of its queries");
        assert_eq!(
            reset,
            Some(u32::from(!first)),
            "{name}: the queries its retirement reset"
        );
        drop((command_buffer, event, queue, a, b, arena, device));
    });
}

#[test]
fn a_withdrawn_last_part_leaves_its_first_part_s_query_to_reset() {
    a_part_withdrawn(false);
}

#[test]
fn a_withdrawn_first_part_leaves_no_query_to_reset() {
    a_part_withdrawn(true);
}

/// A new texture whose only write is the failed command buffer's pass reads zero after it: the
/// texture's move home and its zeroing are the upload of the commit, which runs, and no write the
/// command buffer was to make marks it written.
#[test]
fn a_new_texture_the_failed_command_buffer_wrote_reads_zero() {
    each_device(|name, _, device| {
        let side = 8;
        let mut d =
            TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, side, side);
        d.usage = TextureUsage::RENDER_TARGET;
        let queue = queue(&device);
        (device.grant_indices(IndexClass::Texture, 4096, 1)).expect("a grant");
        let texture =
            (device.new_texture(&d, Some(4096))).unwrap_or_else(|e| panic!("{name}: {e}"));
        let core = device.core();
        let before = device.counters().metrics();
        core.stands.fail_submits.store(2, Relaxed);
        let failed = queue.command_buffer().expect("a command buffer");
        let mut pass = RenderPassDescriptor::default();
        let color = &mut pass.color_attachments[0];
        color.texture = Some(texture.clone());
        color.load_action = LoadAction::Clear;
        color.clear_color = ClearColor::new(1.0, 1.0, 1.0, 1.0);
        color.store_action = StoreAction::Store;
        (failed.render_command_encoder(&pass))
            .unwrap_or_else(|e| panic!("{name}: a pass: {e}"))
            .end_encoding();
        assert_eq!(
            run(name, &failed),
            Some(CommandBufferError::OutOfMemory),
            "{name}: out of memory"
        );
        assert_eq!(device.loss(), None, "{name}: the device lives");
        let whole = Region {
            origin: [0; 3],
            size: [side, side, 1],
        };
        let mut read = vec![0xa5; (side * side * 4) as usize];
        (texture.get_bytes(&mut read, u64::from(side) * 4, 0, whole, 0, 0))
            .unwrap_or_else(|e| panic!("{name}: a host read: {e}"));
        assert!(read.iter().all(|&byte| byte == 0), "{name}: zero: {read:?}");
        let saw = "the texture the failed pass was to clear reads zero";
        report(name, &device, &before, saw);
        drop((failed, texture, queue, device));
    });
}

/// T, a heap texture placed over a heap buffer B's bytes, is unmoved. The failed command buffer
/// fills B, then copies into T, whose move from undefined goes in place, before the copy, after
/// B's fill. Both its calls fail: the runtime records T's move in its place, counted as a heap
/// move, so a later command buffer's copy out of T, which moves nothing, finds T in its home
/// layout, which the layer checks.
#[test]
fn a_heap_texture_the_failed_command_buffer_moved_in_place_is_moved_for_its_next_read() {
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        let (source, out) = (arena.buffer(), arena.buffer());
        let (block, heap) = private_heap(name, &device);
        let side = 8;
        let mut d =
            TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, side, side);
        d.storage_mode = StorageMode::Private;
        let fit =
            (device.heap_texture_size_and_align(&d)).unwrap_or_else(|e| panic!("{name}: {e}"));
        let b = (device.new_heap_buffer(heap, 0, fit.size.next_multiple_of(4)))
            .unwrap_or_else(|e| panic!("{name}: B: {e}"));
        let t = (device.new_heap_texture_for_views(&d, heap, 0))
            .unwrap_or_else(|e| panic!("{name}: T: {e}"));
        let queue = queue(&device);
        let moves = || device.counters().metrics().heap_moves;
        let layout = BufferLayout {
            offset: 0,
            bytes_per_row: u64::from(side) * 4,
            bytes_per_image: 0,
        };
        let place = TexturePlace {
            slice: 0,
            level: 0,
            origin: [0; 3],
        };
        let size = [side, side, 1];
        let (start, before) = (moves(), device.counters().metrics());
        let failed = queue.command_buffer().expect("a command buffer");
        let mut blit = failed.blit_command_encoder().expect("a blit encoder");
        (blit.fill_buffer(&b, 0..b.length(), 0xa5)).unwrap_or_else(|e| panic!("{name}: {e}"));
        (blit.copy_from_buffer(&source, layout, size, &t, place))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        blit.end_encoding();
        assert_eq!(failed.alias_checks_for_test(), [0], "{name}: no check");
        let in_place = failed.metrics_for_test().heap_moves - start;
        assert_eq!(in_place, 1, "{name}: T's move in place");
        device.core().stands.fail_submits.store(2, Relaxed);
        assert_eq!(
            run(name, &failed),
            Some(CommandBufferError::OutOfMemory),
            "{name}: out of memory"
        );
        assert_eq!(moves() - start, 2, "{name}: and the runtime's move of T");
        let later = queue.command_buffer().expect("a command buffer");
        let mut blit = later.blit_command_encoder().expect("a blit encoder");
        (blit.copy_from_texture_to_buffer(&t, place, size, &out, layout))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        blit.end_encoding();
        assert_eq!(run(name, &later), None, "{name}: the read completes");
        assert_eq!(moves() - start, 2, "{name}: the read moves nothing");
        assert_eq!(device.loss(), None, "{name}: the device lives");
        let saw = format!(
            "the heap texture moved in the failed one's place, heap_moves +{}",
            moves() - start
        );
        report(name, &device, &before, &saw);
        drop((failed, later, t, b, source, out, arena, queue));
        (device.release_block(block)).unwrap_or_else(|e| panic!("{name}: {e}"));
    });
}

/// The length of a buffer a texture lies over: past its last row at any pitch it takes.
const OVER_LEN: u64 = 65_536;

/// A texture over `buffer` in an image of its own (its pitch one no linear image takes). Twice: a
/// fill of the buffer, then a pass that clears the texture whole, whose calls fail: it ends
/// `OutOfMemory`, and the texture's next read finds the fill's bytes, whose copy in the clear was
/// to spare.
fn a_withdrawn_clear_leaves_the_copy_in_owed(name: &str, device: &Device, buffer: &Buffer) {
    const WIDTH: u32 = 16;
    const HEIGHT: u32 = 4;
    const ROW: u64 = WIDTH as u64 * 4;
    let mut arena = Arena::new(device);
    let out = arena.buffer();
    let queue = queue(device);
    let align = (device.minimum_linear_texture_alignment(PixelFormat::RGBA8Unorm))
        .unwrap_or_else(|e| panic!("{name}: {e}"));
    let pitch = ROW.next_multiple_of(align) + align;
    (device.grant_indices(IndexClass::Texture, 4096, 1)).expect("a grant");
    let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, WIDTH, HEIGHT);
    d.usage = TextureUsage::RENDER_TARGET;
    let texture = (buffer.new_texture(&d, Some(4096), 0, pitch))
        .unwrap_or_else(|e| panic!("{name}: a texture over the buffer: {e}"));
    assert!(
        texture.copied_over().is_some(),
        "{name}: an image of its own"
    );
    let before = device.counters().metrics();
    for byte in [0x5a, 0xb7] {
        let filled = queue.command_buffer().expect("a command buffer");
        let mut blit = filled.blit_command_encoder().expect("a blit encoder");
        (blit.fill_buffer(buffer, 0..buffer.length(), byte))
            .unwrap_or_else(|e| panic!("{name}: a fill: {e}"));
        blit.end_encoding();
        assert_eq!(run(name, &filled), None, "{name}: the fill");
        let failed = queue.command_buffer().expect("a command buffer");
        let mut pass = RenderPassDescriptor::default();
        let color = &mut pass.color_attachments[0];
        color.texture = Some(texture.clone());
        color.load_action = LoadAction::Clear;
        color.clear_color = ClearColor::new(1.0, 1.0, 1.0, 1.0);
        color.store_action = StoreAction::Store;
        (failed.render_command_encoder(&pass))
            .unwrap_or_else(|e| panic!("{name}: a pass: {e}"))
            .end_encoding();
        device.core().stands.fail_submits.store(2, Relaxed);
        assert_eq!(
            run(name, &failed),
            Some(CommandBufferError::OutOfMemory),
            "{name}: out of memory"
        );
        let read = queue.command_buffer().expect("a command buffer");
        let mut blit = read.blit_command_encoder().expect("a blit encoder");
        let layout = BufferLayout {
            offset: 0,
            bytes_per_row: ROW,
            bytes_per_image: 0,
        };
        let (place, size) = (TexturePlace::default(), [WIDTH, HEIGHT, 1]);
        (blit.copy_from_texture_to_buffer(&texture, place, size, &out, layout))
            .unwrap_or_else(|e| panic!("{name}: a read: {e}"));
        blit.end_encoding();
        assert_eq!(run(name, &read), None, "{name}: the read");
        let contents = out.contents().expect("a Shared buffer");
        let len = (ROW * u64::from(HEIGHT)) as usize;
        // SAFETY: the buffer holds the rows, and the copy into it completed.
        let texels = unsafe { std::slice::from_raw_parts(contents.as_ptr(), len) };
        assert!(
            texels.iter().all(|&texel| texel == byte),
            "{name}: the buffer's {byte:#x}: {texels:x?}"
        );
    }
    assert_eq!(device.loss(), None, "{name}: the device lives");
    let saw = "a texture over a buffer reads its bytes after a clear withdrawn";
    report(name, device, &before, saw);
}

#[test]
fn a_texture_over_a_private_buffer_a_withdrawn_clear_was_to_write_reads_its_bytes() {
    each_device(|name, _, device| {
        let block = (device.take_block(MemoryClass::Private, OVER_LEN))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let buffer = (device.new_buffer(block.id, 0, OVER_LEN, Some(0)))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        a_withdrawn_clear_leaves_the_copy_in_owed(name, &device, &buffer);
    });
}

#[test]
fn a_texture_over_a_managed_buffer_a_withdrawn_clear_was_to_write_reads_its_bytes() {
    each_device_in_both_forms(|name, _, device| {
        if device.has_unified_memory() {
            other_form(name, "unified memory: no copy of a Managed buffer");
            return;
        }
        let take =
            |class| (device.take_block(class, OVER_LEN)).unwrap_or_else(|e| panic!("{name}: {e}"));
        let (shared, private) = (take(MemoryClass::Shared), take(MemoryClass::Private));
        let copy = Some((private.id, 0));
        let buffer = (device.new_managed_buffer((shared.id, 0), copy, OVER_LEN, 0))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        a_withdrawn_clear_leaves_the_copy_in_owed(name, &device, &buffer);
    });
}

/// A Managed buffer and a texture over it in an image of its own, and two command buffers that go
/// in one submission, a part each: the first writes one of the two, the second reads the other,
/// whose copy goes ahead of its commands. The second part's call fails, and so does its retry: the
/// second command buffer ends `OutOfMemory`, and a third reads the first one's bytes in the other.
#[test]
fn a_copy_a_withdrawn_reader_of_a_managed_texture_was_to_make_is_owed_still() {
    each_device_in_both_forms(|name, _, device| {
        if device.has_unified_memory() {
            other_form(name, "unified memory: no copy of a Managed buffer");
            return;
        }
        const WIDTH: u32 = 16;
        const HEIGHT: u32 = 4;
        const ROW: u64 = WIDTH as u64 * 4;
        let take =
            |class| (device.take_block(class, OVER_LEN)).unwrap_or_else(|e| panic!("{name}: {e}"));
        let (shared, private) = (take(MemoryClass::Shared), take(MemoryClass::Private));
        let copy = Some((private.id, 0));
        let buffer = (device.new_managed_buffer((shared.id, 0), copy, OVER_LEN, 0))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let align = (device.minimum_linear_texture_alignment(PixelFormat::RGBA8Unorm))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let pitch = ROW.next_multiple_of(align) + align;
        (device.grant_indices(IndexClass::Texture, 4096, 1)).expect("a grant");
        let mut d =
            TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, WIDTH, HEIGHT);
        d.usage = TextureUsage::RENDER_TARGET;
        let texture = (buffer.new_texture(&d, Some(4096), 0, pitch))
            .unwrap_or_else(|e| panic!("{name}: a texture over the buffer: {e}"));
        assert!(
            texture.managed_over().is_some(),
            "{name}: an image of its own"
        );
        let mut arena = Arena::new(&device);
        let (source, out) = (arena.buffer(), arena.buffer());
        let queue = queue(&device);
        let (place, size) = (TexturePlace::default(), [WIDTH, HEIGHT, 1]);
        let layout = |bytes_per_row| BufferLayout {
            offset: 0,
            bytes_per_row,
            bytes_per_image: 0,
        };
        let blit = |encode: &dyn Fn(&mut crate::BlitCommandEncoder) -> Result<(), crate::Error>| {
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
            encode(&mut encoder).unwrap_or_else(|e| panic!("{name}: {e}"));
            encoder.end_encoding();
            command_buffer
        };
        let fill_of = |target: &Buffer, byte: u8| {
            let command_buffer = blit(&|e| e.fill_buffer(target, 0..target.length(), byte));
            assert_eq!(run(name, &command_buffer), None, "{name}: a fill");
        };
        let through_texture =
            || blit(&|e| e.copy_from_texture_to_buffer(&texture, place, size, &out, layout(ROW)));
        // The first row of the buffer, which is the texture's.
        let through_buffer = || blit(&|e| e.copy_from_buffer_to_buffer(&buffer, 0, &out, 0, ROW));
        // The copy in owed from the making, taken.
        assert_eq!(run(name, &through_texture()), None, "{name}: a first read");
        let core = device.core();
        for (what, byte) in [("the texture", 0x2e_u8), ("the buffer", 0x91)] {
            fill_of(&source, byte);
            let first = match what {
                "the texture" => {
                    blit(&|e| e.copy_from_buffer(&source, layout(ROW), size, &texture, place))
                }
                _ => blit(&|e| e.fill_buffer(&buffer, 0..OVER_LEN, byte)),
            };
            let reads = || match what {
                "the texture" => through_buffer(),
                _ => through_texture(),
            };
            let second = reads();
            behind_busy(name, &device, &queue, |busy, _, _| {
                for member in [&first, &second] {
                    member.commit().expect("a commit");
                }
                for member in [&first, &second] {
                    within(name, || member.status() != CommandBufferStatus::Committed);
                }
                // A long run seen before the group goes: it goes member by member.
                first.queue().ran(1_000_000_000);
                core.stands.pass_submits.store(1, Relaxed);
                core.stands.fail_submits.store(2, Relaxed);
                busy.open();
                for member in [&first, &second] {
                    finished(name, member);
                }
            });
            assert_eq!(
                (first.error(), second.error()),
                (None, Some(CommandBufferError::OutOfMemory)),
                "{name}: {what} written: the members' errors"
            );
            fill_of(&out, 0);
            assert_eq!(run(name, &reads()), None, "{name}: a later read");
            let contents = out.contents().expect("a Shared buffer");
            // SAFETY: the buffer holds a row, and the copy into it completed.
            let row = unsafe { std::slice::from_raw_parts(contents.as_ptr(), ROW as usize) };
            assert!(
                row.iter().all(|&held| held == byte),
                "{name}: {what} written: {row:x?}"
            );
            println!("failed submit: {name}: {what} written, the copy its reader lost made after");
        }
        assert_eq!(device.loss(), None, "{name}: the device lives");
        drop((texture, buffer, source, out, queue, arena));
        for block in [shared, private] {
            (device.release_block(block)).unwrap_or_else(|e| panic!("{name}: {e}"));
        }
    });
}

/// What [`handled`]'s handlers tell: the command buffer's number, and whether its completed handler
/// ran, or its scheduled one.
type Ran = (usize, bool);

/// A command buffer of `queue` that fills `target`, once `event` reaches 1 where it waits for one,
/// not committed, whose scheduled and completed handlers tell `ran` its `number`.
fn handled(
    queue: &CommandQueue,
    event: Option<&SharedEvent>,
    target: &Buffer,
    number: usize,
    ran: &std::sync::mpsc::Sender<Ran>,
) -> CommandBuffer {
    let command_buffer = queue.command_buffer().expect("a command buffer");
    if let Some(event) = event {
        (command_buffer.encode_wait_for_event(event.as_event(), 1)).expect("a wait");
    }
    fill(&command_buffer, target, 7);
    let (scheduled, completed) = (ran.clone(), ran.clone());
    (command_buffer.add_scheduled_handler(move |_| {
        let _ = scheduled.send((number, false));
    }))
    .expect("a scheduled handler");
    (command_buffer.add_completed_handler(move |_| {
        let _ = completed.send((number, true));
    }))
    .expect("a completed handler");
    command_buffer
}

/// Three failed calls lose the device. Command buffers committed as that submission is handed over,
/// before the submit thread's pass looks for more, two of its queue and one of another, go in no
/// submission: each ends `DeviceLost`, not in flight, and the calls counted are the lost
/// submission's three. Each runs its scheduled handler, then its completed one, and those of one
/// queue complete in their order, behind the one that met the loss.
#[test]
fn what_is_committed_as_a_pass_loses_the_device_is_not_submitted() {
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        let target = arena.buffer();
        let queues = [queue(&device), queue(&device)];
        let core = device.core();
        let (send, receive) = std::sync::mpsc::channel();
        let made =
            |queue: &CommandQueue, number: usize| handled(queue, None, &target, number, &send);
        let failed = made(&queues[0], 0);
        let after = Arc::new([1, 2, 3].map(|number| made(&queues[number / 3], number)));
        let before = device.counters().metrics().submissions;
        let (commits, once) = (Arc::clone(&after), AtomicBool::new(true));
        *lock(&core.work.handed_over) = Some(Arc::new(move || {
            if once.swap(false, Relaxed) {
                for command_buffer in &*commits {
                    (command_buffer.commit()).expect("a commit after the loss");
                }
            }
        }));
        core.stands.fail_submits.store(3, Relaxed);
        failed.commit().expect("a commit");
        finished(name, &failed);
        within(name, || {
            (after.iter()).all(|one| one.status() == CommandBufferStatus::Error)
        });
        *lock(&core.work.handed_over) = None;
        assert!(device.loss().is_some(), "{name}: the device is lost");
        for (one, number) in after.iter().zip(1..) {
            finished(name, one);
            assert_eq!(
                one.error(),
                Some(CommandBufferError::DeviceLost { in_flight: false }),
                "{name}: command buffer {number}, committed after the loss"
            );
        }
        let calls = device.counters().metrics().submissions - before;
        assert_eq!(calls, 3, "{name}: vkQueueSubmit2 calls");
        let ran: Vec<(usize, bool)> = receive.try_iter().collect();
        let of = |numbers: &[usize]| -> Vec<(usize, bool)> {
            (ran.iter().copied())
                .filter(|(number, _)| numbers.contains(number))
                .collect()
        };
        for number in 0..4 {
            let both = [(number, false), (number, true)];
            assert_eq!(of(&[number]), both, "{name}: its handlers, of {ran:?}");
        }
        let completed: Vec<usize> = (of(&[0, 1, 2]).into_iter())
            .filter_map(|(number, completed)| completed.then_some(number))
            .collect();
        assert_eq!(completed, [0, 1, 2], "{name}: one queue's, of {ran:?}");
        println!("failed submit: {name}: lost after {calls} calls, none for what came after");
        drop((failed, after, queues, target, arena, device));
    });
}

/// Two queues each hold a group of two command buffers for room, behind busy work, and one behind
/// it that waits for an event nothing signals. The device stops, and the first group's submission,
/// in the stop's own pass, loses it: every command buffer ends `DeviceLost`, those of the other
/// group and the two waiting ones as never in flight, and every handler runs, each scheduled one
/// before its completed one, before the stop is over.
#[test]
fn a_stop_whose_pass_loses_the_device_ends_every_queue_s_held_group() {
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        let target = arena.buffer();
        let queues = [queue(&device), queue(&device)];
        let core = device.core();
        let never = shared_event(&device);
        for queue in &queues {
            let probe = queue.command_buffer().expect("a command buffer");
            fill(&probe, &target, 1);
            probe.commit().expect("a commit");
            finished(name, &probe);
            probe.queue().set_run_for_test(BODY_RUN);
        }
        let mut busy = Busy::new(&device);
        for queue in &queues {
            for _ in 0..IN_FLIGHT {
                busy.commit(name, queue);
            }
        }
        let (send, receive) = std::sync::mpsc::channel();
        // Three of each queue's: 0 to 2 the first's, 3 to 5 the second's.
        let held: Vec<CommandBuffer> = (0..6)
            .map(|number| {
                let waits = (number % 3 == 2).then_some(&never);
                handled(&queues[number / 3], waits, &target, number, &send)
            })
            .collect();
        for command_buffer in &held {
            command_buffer.commit().expect("a commit");
        }
        within(name, || {
            (held.iter().zip(0..)).all(|(one, number)| {
                let waits = number % 3 == 2;
                waits || one.status() == CommandBufferStatus::Scheduled
            })
        });
        for of in [&held[0], &held[3]] {
            assert!(core.work.in_flight(of.queue()).1, "{name}: a group held");
        }
        core.work.pause();
        core.stands.fail_submits.store(3, Relaxed);
        busy.open();
        let began = Instant::now();
        device.quiesce(PATIENCE);
        assert!(began.elapsed() < PATIENCE, "{name}: the threads ended");
        assert!(device.loss().is_some(), "{name}: the device is lost");
        for (one, number) in held.iter().zip(0..) {
            finished(name, one);
            let error = one.error();
            match number {
                0..3 => assert!(
                    matches!(error, Some(CommandBufferError::DeviceLost { .. })),
                    "{name}: command buffer {number}: {error:?}"
                ),
                _ => assert_eq!(
                    error,
                    Some(CommandBufferError::DeviceLost { in_flight: false }),
                    "{name}: command buffer {number}"
                ),
            }
        }
        let ran: Vec<Ran> = receive.try_iter().collect();
        for number in 0..6 {
            let own = ran.iter().copied().filter(|&(one, _)| one == number);
            assert_eq!(
                own.collect::<Vec<_>>(),
                [(number, false), (number, true)],
                "{name}: its handlers, of {ran:?}"
            );
        }
        println!(
            "failed submit: {name}: lost in the stop's pass, {} ended",
            held.len()
        );
        drop((held, busy, never, queues, target, arena, device));
    });
}
