//! A `vkQueueSubmit2` of the submit thread's that answers out of memory, under a device cfg on
//! every device of the cfg's kind, through the tests' stand-in for that answer
//! (`Core::fail_submits`, `Core::pass_submits`): Vulkan leaves everything the call names as it
//! was, and the device lives.
//!
//! - One failed call: the submit thread waits for the work before it, has the block-maker thread
//!   free its idle allocations, and makes the call once more, which goes: the command buffer
//!   completes, one retry counted.
//! - Two failed calls: the command buffer never runs and ends `OutOfMemory`, the device not lost;
//!   the upload of its commit runs (a host write into a texture before the commit reads back),
//!   its fill of a buffer does not, its event keeps its value, and a later command buffer's fill
//!   and signal land.
//! - A group sent member by member whose second part's calls fail: the first member completes,
//!   the second and the third end `OutOfMemory`.
//! - A new texture the failed command buffer alone was to write reads zero: its move home and its
//!   zeroing are the runtime's upload, which runs.
//! - A heap texture placed over a buffer's bytes, which the failed command buffer was to write
//!   after a fill of the buffer, moving it from undefined in place: the runtime moves it in the
//!   failed command buffer's place, so a later command buffer's read finds it in its home layout,
//!   under the layer.
//! - A texture over a Private buffer, or over a Managed buffer's device copy, in an image of its
//!   own, which the failed command buffer was to clear whole, still owes its copy in: its next
//!   read finds the buffer's bytes.

use crate::tests::command::on_device::{
    behind_busy, each_device, each_device_in_both_forms, fill, finished, shared_event, within,
    word, Arena,
};
use crate::tests::labels::Label;
use crate::texture::TextureObject;
use crate::{
    Buffer, BufferLayout, ClearColor, CommandBuffer, CommandBufferError, CommandBufferStatus,
    CommandQueue, Device, HeapRange, HostBytes, IndexClass, LoadAction, MemoryClass, Metrics,
    PixelFormat, Region, RenderPassDescriptor, StorageMode, StoreAction, TextureDescriptor,
    TexturePlace, TextureType, TextureUsage,
};
use std::sync::atomic::Ordering::Relaxed;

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
    each_device(Label::FailedSubmitRetried, |name, _, device| {
        let mut arena = Arena::new(&device);
        let target = arena.buffer();
        let queue = queue(&device);
        let core = device.core();
        let before = device.counters().metrics();
        core.fail_submits.store(1, Relaxed);
        let command_buffer = queue.command_buffer().expect("a command buffer");
        fill(&command_buffer, &target, 7);
        assert_eq!(run(name, &command_buffer), None, "{name}: completed");
        assert_eq!(
            core.fail_submits.load(Relaxed),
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

/// Two failed calls: the command buffer ends `OutOfMemory` with no GPU times, never having run
/// its fill or its signal, while the upload of its commit, a host write into a texture, runs; the
/// event keeps its value, the device lives, and a later command buffer's fill and signal land.
#[test]
fn a_submission_failed_twice_for_memory_ends_its_command_buffer() {
    each_device(Label::FailedSubmitTwice, |name, _, device| {
        let mut arena = Arena::new(&device);
        let (target, later_target) = (arena.buffer(), arena.buffer());
        let queue = queue(&device);
        let event = shared_event(&device);
        let side = 4;
        let d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, side, side);
        (device.grant_indices(IndexClass::Texture, 4096, 1)).expect("a grant");
        let texture =
            (device.new_texture(&d, Some(4096))).unwrap_or_else(|e| panic!("{name}: {e}"));
        let whole = Region {
            origin: [0; 3],
            size: [side, side, 1],
        };
        let row = u64::from(side) * 4;
        let written: Vec<u8> = (0..side * side * 4).map(|at| (at * 7 + 3) as u8).collect();
        (texture.replace_region(whole, 0, 0, HostBytes::from(&written[..]), row, 0))
            .unwrap_or_else(|e| panic!("{name}: a host write: {e}"));
        let core = device.core();
        let before = device.counters().metrics();
        core.fail_submits.store(2, Relaxed);
        let failed = queue.command_buffer().expect("a command buffer");
        fill(&failed, &target, 7);
        (failed.encode_signal_event(event.as_event(), 5)).expect("a signal");
        assert_eq!(
            run(name, &failed),
            Some(CommandBufferError::OutOfMemory),
            "{name}: out of memory"
        );
        assert_eq!(
            core.fail_submits.load(Relaxed),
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
        let mut read = vec![0; written.len()];
        (texture.get_bytes(&mut read, row, 0, whole, 0, 0))
            .unwrap_or_else(|e| panic!("{name}: a host read: {e}"));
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
    each_device(Label::FailedSubmitApart, |name, _, device| {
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
            core.pass_submits.store(1, Relaxed);
            core.fail_submits.store(2, Relaxed);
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

/// A new texture whose only write is the failed command buffer's pass reads zero after it: the
/// texture's move home and its zeroing are the upload of the commit, which runs, and no write the
/// command buffer was to make marks it written.
#[test]
fn a_new_texture_the_failed_command_buffer_wrote_reads_zero() {
    each_device(Label::FailedSubmitZero, |name, _, device| {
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
        core.fail_submits.store(2, Relaxed);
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
    each_device(Label::FailedSubmitHeap, |name, _, device| {
        let mut arena = Arena::new(&device);
        let (source, out) = (arena.buffer(), arena.buffer());
        let len = MemoryClass::Private.block_len();
        let block = (device.take_block(MemoryClass::Private, len))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let heap = HeapRange {
            block: block.id,
            offset: 0,
            len,
        };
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
        assert_eq!(moves() - start, 1, "{name}: T's move in place");
        device.core().fail_submits.store(2, Relaxed);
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
        device.core().fail_submits.store(2, Relaxed);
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
    each_device(Label::FailedSubmitPrivateOver, |name, _, device| {
        let block = (device.take_block(MemoryClass::Private, OVER_LEN))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let buffer = (device.new_buffer(block.id, 0, OVER_LEN, Some(0)))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        a_withdrawn_clear_leaves_the_copy_in_owed(name, &device, &buffer);
    });
}

#[test]
fn a_texture_over_a_managed_buffer_a_withdrawn_clear_was_to_write_reads_its_bytes() {
    each_device_in_both_forms(Label::FailedSubmitManagedOver, |name, _, device| {
        if device.has_unified_memory() {
            println!("{name}: one copy of a Managed buffer: its textures take the Shared rules");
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
