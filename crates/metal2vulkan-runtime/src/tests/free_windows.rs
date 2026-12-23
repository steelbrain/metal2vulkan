//! A free of an idle allocation of the pool under work that may reach past what it keeps
//! (`crate::command::Gpu::unbound`), and what else is given back under it, where another thread is
//! between two of its steps, under a device cfg on every device of the cfg's
//! kind. Each test holds the block-maker thread's makes ahead of need (`Pool::hold_ahead`) and the
//! idle clock (`Pool::hold_idle_clock`), so an idle allocation goes only at the test's asks to
//! free every idle allocation now (`Pool::free_idle_now`). A command buffer that waits on an event
//! and then reads a buffer of the allocation through a stored address (`argument_tier`'s
//! `read_through`), which no encoder call names, is held unsubmitted at its wait while the test
//! asks: the allocation stays in the pool until that command buffer retires, and then goes.
//!
//! - (a) The two blocks of a unit allocation come back on two threads at once: the first's
//!   give-back is held before the pool's lock (`GateAt::GiveBack`) while the reaching command
//!   buffer commits and the second comes back; the first's, the allocation's last, then makes it
//!   idle, and the allocation waits for that command buffer.
//! - (b) A texture's image goes by the later of its handles' waits (`Reaching::noted`): a view's
//!   drop notes its own before a command buffer that reads the texture through its resource ID
//!   commits, and the texture's drop, the image's last holder, after: the image's release waits in
//!   the queue for that command buffer.
//! - (c) A last image holder gives back what waits for less than the releases queued before it. The
//!   image's long block is reusable before the later work can run.
//! - (d) A texture view's last reader retired, and the block-maker thread has the view's index out
//!   of the queue, not yet vacated (`GateAt::Held`). The views still have to follow the index.
//! - (e) A command buffer's first part is submitted and still on the GPU, its second held at an
//!   event, as its queue is abandoned or the consumer reports a loss, which ends it: the
//!   allocation the first part reads waits for that part.
//! - (f) Textures released under a command buffer in flight are all handed on once it retired,
//!   before the block-maker thread frees idle memory (`GateAt::Window`).
//!
//! `llvm-as` assembles the fixtures; without it the tests skip visibly.

use crate::memory::GateAt;
use crate::reaper::Free;
use crate::tests::allocation_retries::{holds, idle, Nudge};
use crate::tests::argument_tier::on_device::{library, read_texture_through, read_through, state};
use crate::tests::command::on_device::{
    each_device, finished, shared_event, stocked, within, Busy, PATIENCE,
};
use crate::tests::labels::Label;
use crate::texture::TextureObject;
use crate::{
    AllocationId, CommandBuffer, CommandBufferError, CommandQueue, ComputePipelineState, Device,
    DeviceLoss, IndexClass, MemoryClass, PixelFormat, SharedEvent, Texture, TextureDescriptor,
    TextureType, TextureUsage,
};
use std::sync::mpsc;
use std::thread;
use std::time::Instant;

/// The bytes the reaching command buffer reads: `ab_address`'s 64 threads, a word each.
const READ: u64 = 256;

/// Abandons a queue as it drops, at a test's end or in its panic: a command buffer of it still
/// held at its event wait ends without running, so it never reads memory the test found freed,
/// and the device's teardown does not wait for it.
struct Abandon<'a>(&'a CommandQueue);

impl Drop for Abandon<'_> {
    fn drop(&mut self) {
        self.0.abandon();
    }
}

/// Commits on `queue` a command buffer that waits for `event`'s value 1, then reads the words at
/// device address `address` ([`read_through`]): it may reach past what it keeps, and the submit
/// side holds it at its wait until the event is set.
fn reaching(
    name: &str,
    device: &Device,
    read: &ComputePipelineState,
    queue: &CommandQueue,
    event: &SharedEvent,
    address: u64,
) -> CommandBuffer {
    let command_buffer = queue.command_buffer().expect("a command buffer");
    (command_buffer.encode_wait_for_event(event.as_event(), 1)).expect("a wait");
    let _out = read_through(name, device, read, &command_buffer, address);
    command_buffer.commit().expect("a commit");
    assert_eq!(
        device.core().pool.reaching.in_flight(),
        1,
        "{name}: the command buffer in flight that reaches past what it keeps"
    );
    command_buffer
}

/// Whether the pool still holds `allocation` of `class`, once the block-maker thread was asked to
/// free every idle allocation whose wait is over and answered.
fn kept(name: &str, device: &Device, class: MemoryClass, allocation: AllocationId) -> bool {
    assert!(
        device.core().pool.free_idle_now(Instant::now() + PATIENCE),
        "{name}: the block-maker thread's answer"
    );
    holds(device, class, allocation)
}

/// Each test's end: `allocation` kept while `command_buffer`, which reaches a block of it, is held
/// at its wait, and freed once `event` is set and that command buffer retired. `freed`: the
/// allocations freed as the test began.
fn kept_until_retired(
    name: &str,
    device: &Device,
    (class, allocation): (MemoryClass, AllocationId),
    command_buffer: &CommandBuffer,
    event: &SharedEvent,
    freed: u64,
) {
    let held = kept(name, device, class, allocation);
    let gone = device.counters().metrics().allocations_freed - freed;
    assert!(
        held,
        "{name}: the allocation freed under a command buffer in flight that reaches its block; \
         allocations_freed +{gone}"
    );
    event.set_signaled_value(1);
    finished(name, command_buffer);
    assert_eq!(
        command_buffer.error(),
        None,
        "{name}: the reaching command buffer"
    );
    assert_eq!(device.loss(), None, "{name}: the device");
    assert!(
        !kept(name, device, class, allocation),
        "{name}: the allocation kept once the reaching command buffer retired"
    );
    println!(
        "free windows: {name}: the allocation kept under the reaching command buffer, then freed"
    );
}

/// (a) Two blocks alone in a unit allocation, a later unit idle as the class's reserve, so the
/// idle rule weighs the first unit once it is idle. The first block's give-back, on a thread of
/// its own, is held before the pool's lock (`GateAt::GiveBack`); meanwhile a command buffer
/// that reads the second block by address alone commits and is held at its event wait, and the
/// second block comes back. The first's give-back then goes on and makes the unit idle. The unit
/// is still in the pool at the next ask's answer, and is freed once that command buffer retired.
#[test]
fn every_device_keeps_an_allocation_whose_two_blocks_came_back_at_once_under_reaching_work() {
    let Some(library) = library("ab_pointers") else {
        return;
    };
    each_device(Label::FreeWindowGiveBacks, |name, _, device| {
        let read = state(name, &device, &library, "ab_address");
        let pool = &device.core().pool;
        let _stocked = stocked(device.core());
        let class = MemoryClass::Private;
        let unit = class.block_len();
        let take = |len: u64| {
            (device.take_block(class, len)).unwrap_or_else(|error| panic!("{name}: {error}"))
        };
        let (first, second) = (take(READ), take(READ));
        let allocation = first.allocation;
        // A whole unit, which lands past the first unit, given back: the class's reserve.
        let spare = take(unit);
        let reserve = spare.allocation;
        (device.release_block(spare)).unwrap_or_else(|error| panic!("{name}: {error}"));
        let allocations = pool.allocations(class);
        let at = |id: AllocationId| (allocations.iter()).position(|&(of, ..)| of == id);
        let alone = (allocations.iter()).any(|&(id, _, live, _)| id == allocation && live == 2);
        assert!(
            second.allocation == allocation && alone && at(allocation) < at(reserve),
            "{name}: two blocks alone in a unit before the reserve {reserve:?}: {allocations:?}"
        );
        let queue = device.new_command_queue(1).expect("a queue");
        let event = shared_event(&device);
        let _abandon = Abandon(&queue);
        let buffer = (device.new_buffer(second.id, 0, READ, None))
            .unwrap_or_else(|error| panic!("{name}: a buffer in the second block: {error}"));
        let freed = device.counters().metrics().allocations_freed;
        let first_id = first.id;
        let command_buffer = thread::scope(|scope| {
            let (arrived, at_gate) = mpsc::channel();
            let (go, gate) = mpsc::channel::<()>();
            pool.gate(GateAt::GiveBack(first_id), (arrived, gate));
            let one = scope.spawn(|| device.release_block(first));
            (at_gate.recv_timeout(PATIENCE))
                .unwrap_or_else(|_| panic!("{name}: the first block's give-back at the gate"));
            let command_buffer =
                reaching(name, &device, &read, &queue, &event, buffer.gpu_address());
            let id = second.id;
            drop(buffer);
            (device.release_block(second))
                .unwrap_or_else(|error| panic!("{name}: the second block's release: {error}"));
            within("the second block given back", || pool.holds(id));
            drop(go);
            (one.join().expect("the first block's release"))
                .unwrap_or_else(|error| panic!("{name}: the first block's release: {error}"));
            within("the first block given back", || pool.holds(first_id));
            command_buffer
        });
        kept_until_retired(
            name,
            &device,
            (class, allocation),
            &command_buffer,
            &event,
            freed,
        );
    });
}

/// (b) A texture at index 1 and a view of it at index 2, nothing in flight and no release waiting.
/// The view drops on a thread of its own, notes what its image waits for, lets go of its image and
/// of its texture, and is held as its own image views' release begins (`GateAt::Release`).
/// Meanwhile a command buffer that reads the texture through its resource ID in an argument buffer
/// commits and is held at its event wait. The texture then drops, the image's last holder: its
/// index's release and the image's are in the queue, waiting for that command buffer, neither
/// handed on, and the command buffer completes once the event is set.
#[test]
fn every_device_keeps_an_image_whose_views_mark_crossed_a_commit_under_reaching_work() {
    let Some(library) = library("ab_tier2") else {
        return;
    };
    each_device(Label::FreeWindowMark, |name, _, device| {
        let read = state(name, &device, &library, "ab_read");
        let pool = &device.core().pool;
        drop(stocked(device.core()));
        let (texture, view, queue) = texture_and_view(name, &device);
        let id = texture.gpu_resource_id().to_bits();
        let event = shared_event(&device);
        let _abandon = Abandon(&queue);
        let (command_buffer, queued) = thread::scope(|scope| {
            let (gate, at_views, views) = channel();
            pool.gate(
                GateAt::Release(|object| matches!(object, Free::Views(_))),
                gate,
            );
            let one = scope.spawn(move || drop(view));
            (at_views.recv_timeout(PATIENCE))
                .unwrap_or_else(|_| panic!("{name}: the view's image views' release at its gate"));
            let command_buffer = queue.command_buffer().expect("a command buffer");
            (command_buffer.encode_wait_for_event(event.as_event(), 1)).expect("a wait");
            let _out = read_texture_through(name, &device, &read, &command_buffer, id);
            command_buffer.commit().expect("a commit");
            assert_eq!(
                pool.reaching.in_flight(),
                1,
                "{name}: the command buffer in flight that reaches past what it keeps"
            );
            drop(texture);
            pool.await_pass();
            let queued = pool.releases_queued();
            drop(views);
            one.join().expect("the view's drop");
            (command_buffer, queued)
        });
        assert_eq!(
            queued, 2,
            "{name}: the index's and the image's releases, under a command buffer in flight that \
             reaches both"
        );
        event.set_signaled_value(1);
        finished(name, &command_buffer);
        assert_eq!(
            command_buffer.error(),
            None,
            "{name}: the reaching command buffer"
        );
        assert_eq!(device.loss(), None, "{name}: the device");
        println!(
            "free windows: {name}: the image's release waited for the reaching command buffer"
        );
    });
}

/// (c) A texture released before the reaching commit, its image held by the test past it. Two
/// samplers released after that commit wait in the queue, and the image, let go of last, goes
/// ahead of them, as what it waits for is over.
#[test]
fn every_device_returns_a_late_image_before_a_later_commit_finishes() {
    use crate::tests::argument_tier::on_device::reach_by_address;
    use crate::{SamplerDescriptor, StorageMode};
    use std::sync::Arc;

    let Some(library) = library("ab_pointers") else {
        return;
    };
    each_device(Label::FreeWindowLateImage, |name, _, device| {
        let read = state(name, &device, &library, "ab_address");
        let pool = &device.core().pool;
        let counters = device.counters();
        let _stocked = stocked(device.core());
        let _textures = device.grant_indices(IndexClass::Texture, 4096, 2).unwrap();
        let _samplers = device.grant_indices(IndexClass::Sampler, 1, 2).unwrap();
        let first = device
            .new_sampler_state(&SamplerDescriptor::new(), 1)
            .unwrap();
        let second = device
            .new_sampler_state(&SamplerDescriptor::new(), 2)
            .unwrap();
        let mut d =
            TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA16Float, 1170, 2532);
        d.storage_mode = StorageMode::Memoryless;
        d.usage = TextureUsage::RENDER_TARGET;
        let texture = device.new_texture(&d, Some(4096)).unwrap();
        let (block, _) = texture.place().expect("a placed long texture");
        let image = texture.held_image();
        let queue = device.new_command_queue(1).expect("a queue");
        let carry = queue.command_buffer().expect("a command buffer");
        carry.commit().expect("a commit");
        finished(name, &carry);
        assert_eq!(carry.error(), None, "{name}: the texture's creation");
        drop(carry);
        drop(texture);
        // Its index is back, and the image's own release waits for its last holder, the test.
        within("the image's last holder", || {
            counters.gauges().releases_waiting == 1 && Arc::strong_count(&image) == 1
        });

        let event = shared_event(&device);
        let _abandon = Abandon(&queue);
        let later = queue.command_buffer().expect("a command buffer");
        (later.encode_wait_for_event(event.as_event(), 1)).expect("a wait");
        let _out = reach_by_address(name, &device, &read, &later);
        later.commit().expect("a commit");
        assert_eq!(pool.reaching.in_flight(), 1, "{name}: the reaching commit");
        drop(first);
        drop(second);
        assert!(!pool.holds(block), "{name}: the image is still held");
        drop(image);

        within("the earlier image's block returned", || pool.holds(block));
        assert!(counters.gauges().releases_waiting >= 2, "{name}: samplers");
        let before = counters.metrics();
        let _next = device.new_texture(&d, Some(4097)).unwrap();
        let after = counters.metrics();
        assert_eq!(after.private_long_reuses, before.private_long_reuses + 1);
        assert_eq!(
            after.texture_block_allocations.count,
            before.texture_block_allocations.count
        );
        assert_eq!(pool.reaching.in_flight(), 1, "{name}: still waiting");
        event.set_signaled_value(1);
        finished(name, &later);
        assert_eq!(later.error(), None, "{name}: the reaching command buffer");
        assert_eq!(device.loss(), None, "{name}: the device");
    });
}

/// (d) The block-maker thread holds the last queued index outside the lock, its reader retired,
/// before the view's image views reach the pool. They must still go through the queue.
#[test]
fn every_device_releases_views_after_the_index_taken_from_the_queue() {
    let Some(library) = library("ab_tier2") else {
        return;
    };
    each_device(Label::FreeWindowViews, |name, _, device| {
        let read = state(name, &device, &library, "ab_read");
        let pool = &device.core().pool;
        drop(stocked(device.core()));
        let (_texture, view, queue) = texture_and_view(name, &device);
        let event = shared_event(&device);
        let _abandon = Abandon(&queue);
        let cb = queue.command_buffer().expect("a command buffer");
        cb.encode_wait_for_event(event.as_event(), 1)
            .expect("a wait");
        let _out =
            read_texture_through(name, &device, &read, &cb, view.gpu_resource_id().to_bits());
        cb.commit().expect("a commit");
        assert_eq!(pool.reaching.in_flight(), 1);

        let (gate, at_held, held) = channel();
        pool.gate(GateAt::Held, gate);
        thread::scope(|scope| {
            let (gate, at_views, views) = channel();
            pool.gate(
                GateAt::Release(|object| matches!(object, Free::Views(_))),
                gate,
            );
            let releasing = scope.spawn(move || drop(view));
            at_views
                .recv_timeout(PATIENCE)
                .expect("views about to be released");
            assert_eq!(pool.releases_queued(), 1, "{name}: the index waits");
            event.set_signaled_value(1);
            finished(name, &cb);
            assert_eq!(cb.error(), None);
            assert!(matches!(
                pool.await_retired(Some(Instant::now() + PATIENCE), false),
                Ok(true)
            ));
            at_held
                .recv_timeout(PATIENCE)
                .expect("index out of the queue");
            assert_eq!(pool.releases_queued(), 0);
            drop(views);
            releasing.join().expect("the view's drop");
        });
        let queued = pool.releases_queued();
        drop(held);
        pool.await_pass();
        assert_eq!(queued, 1, "{name}: the views bypassed their index");
        assert_eq!(pool.releases_queued(), 0);
        within("the view freed and only its parent left", || {
            device.counters().gauges().textures == 1
        });
    });
}

/// (f) Eight textures let go of while a command buffer that may reach them is held at its event
/// wait, and an idle allocation an ask to free every one has the block-maker thread weigh. That
/// thread is held with the first release out of the queue (`GateAt::Held`) until the command buffer
/// retired, so every release is ready before it is let go, and again as it first weighs idle memory
/// (`GateAt::Window`), a free that can take long in the driver: no release still waits there.
#[test]
fn every_device_hands_on_every_ready_release_before_it_frees_idle_memory() {
    let Some(library) = library("ab_pointers") else {
        return;
    };
    each_device(Label::FreeWindowReady, |name, _, device| {
        let read = state(name, &device, &library, "ab_address");
        let pool = &device.core().pool;
        let _stocked = stocked(device.core());
        let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA32Float, 4, 4);
        d.usage = TextureUsage::SHADER_READ;
        let _grant = (device.grant_indices(IndexClass::Texture, 4096, 8))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let textures: Vec<_> = (4096..4104)
            .map(|index| {
                (device.new_texture(&d, Some(index)))
                    .unwrap_or_else(|error| panic!("{name}: a texture: {error}"))
            })
            .collect();
        let queue = device.new_command_queue(1).expect("a queue");
        // Carries and retires what the textures' making left in flight.
        let carry = queue.command_buffer().expect("a command buffer");
        carry.commit().expect("a commit");
        finished(name, &carry);
        assert_eq!(carry.error(), None, "{name}: the textures' making");
        drop(carry);
        let class = MemoryClass::Private;
        let block = (device.take_block(class, class.block_len()))
            .unwrap_or_else(|error| panic!("{name}: a block: {error}"));
        let buffer = (device.new_buffer(block.id, 0, READ, None))
            .unwrap_or_else(|error| panic!("{name}: a buffer in the block: {error}"));
        idle(name, &device, class, 2 * class.block_len());
        let event = shared_event(&device);
        let _abandon = Abandon(&queue);
        let _nudge = Nudge(pool);
        let command_buffer = reaching(name, &device, &read, &queue, &event, buffer.gpu_address());
        assert_eq!(pool.releases_queued(), 0, "{name}: releases waiting before");

        drop(textures);
        // A pass that looks at the oldest has it out of the queue.
        within("the releases in the queue", || pool.releases_queued() >= 8);
        let (gate, at_held, held) = channel();
        pool.gate(GateAt::Held, gate);
        event.set_signaled_value(1);
        finished(name, &command_buffer);
        assert_eq!(command_buffer.error(), None, "{name}: the command buffer");
        assert!(matches!(
            pool.await_retired(Some(Instant::now() + PATIENCE), false),
            Ok(true)
        ));
        (at_held.recv_timeout(PATIENCE)).expect("the first release out of the queue");
        let released = pool.releases_queued();
        assert!(
            released >= 7,
            "{name}: {released} releases behind the first"
        );
        let (gate, at_window, window) = channel();
        pool.gate(GateAt::Window, gate);
        let asks = pool.asks();
        let left = thread::scope(|scope| {
            let ask = scope.spawn(|| pool.free_idle_now(Instant::now() + PATIENCE));
            within("the ask", || pool.asks() > asks);
            drop(held);
            (at_window.recv_timeout(PATIENCE)).expect("a pass that weighs idle memory");
            let left = pool.releases_queued();
            drop(window);
            assert!(ask.join().expect("the ask"), "{name}: the ask answered");
            left
        });
        println!(
            "free windows: {name}: {released} releases ready behind the first; {left} still \
             waiting as idle memory is weighed"
        );
        assert_eq!(
            left, 0,
            "{name}: ready releases behind a free of idle memory"
        );
        assert_eq!(device.loss(), None, "{name}: the device");
        drop(buffer);
        (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: a release: {error}"));
    });
}

fn texture_and_view(name: &str, device: &Device) -> (Texture, Texture, CommandQueue) {
    let pool = &device.core().pool;
    let _grant = (device.grant_indices(IndexClass::Texture, 1, 2))
        .unwrap_or_else(|error| panic!("{name}: {error}"));
    let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA32Float, 1, 1);
    d.usage = TextureUsage::SHADER_READ;
    let texture =
        (device.new_texture(&d, Some(1))).unwrap_or_else(|error| panic!("{name}: {error}"));
    let view = (texture.new_texture_view(
        PixelFormat::RGBA32Float,
        TextureType::Type2D,
        0..1,
        0..1,
        Some(2),
    ))
    .unwrap_or_else(|error| panic!("{name}: a view: {error}"));
    let queue = device.new_command_queue(1).expect("a queue");
    // Carries and retires what the textures' making left in flight.
    let carry = queue.command_buffer().expect("a command buffer");
    carry.commit().expect("a commit");
    finished(name, &carry);
    assert_eq!(
        (pool.reaching.in_flight(), pool.releases_queued()),
        (0, 0),
        "{name}: command buffers in flight that reach past what they keep, releases waiting"
    );
    (texture, view, queue)
}

fn channel() -> (crate::memory::Gate, mpsc::Receiver<()>, mpsc::Sender<()>) {
    let (arrived, at) = mpsc::channel();
    let (go, gate) = mpsc::channel();
    ((arrived, gate), at, go)
}

/// (e) with `CommandQueue::abandon` ([`kept_past_an_early_end`]).
#[test]
fn every_device_keeps_what_the_submitted_part_of_an_abandoned_command_buffer_reaches() {
    let abandon = |_: &Device, queue: &CommandQueue| queue.abandon();
    kept_past_an_early_end(Label::FreeWindowAbandon, abandon, |error| {
        matches!(error, CommandBufferError::NotRun)
    });
}

/// (e) with a loss the consumer reports, whose driver still runs what it was given
/// ([`kept_past_an_early_end`]): `Device::report_loss` promises that nothing that work uses goes
/// back before it ended.
#[test]
fn every_device_keeps_what_the_submitted_part_of_a_command_buffer_a_reported_loss_ends_reaches() {
    let report = |device: &Device, _: &CommandQueue| {
        device.report_loss(DeviceLoss {
            call: "vkQueuePresentKHR",
            result: ash::vk::Result::ERROR_DEVICE_LOST,
            fault: None,
        });
    };
    kept_past_an_early_end(Label::FreeWindowReportedLoss, report, |error| {
        matches!(error, CommandBufferError::DeviceLost { .. })
    });
}

/// (e) A command buffer reads a block by address alone, waits for an event nothing signals, and
/// reads it again: its first part is submitted, behind the test's gate, and its second is not.
/// `ends` then ends it, with nothing of it left to submit, with an error `ended` takes. What waits
/// for the command buffers committed so far waits for that part still (`Reaching::over`), so the
/// block's allocation, given back then, stays in the pool until the gate opened and the part
/// completed.
fn kept_past_an_early_end(
    label: Label,
    ends: impl Fn(&Device, &CommandQueue),
    ended: impl Fn(&CommandBufferError) -> bool,
) {
    let Some(library) = library("ab_pointers") else {
        return;
    };
    each_device(label, |name, _, device| {
        let read = state(name, &device, &library, "ab_address");
        let core = device.core();
        let _stocked = stocked(core);
        let class = MemoryClass::Private;
        let block = (device.take_block(class, 2 * class.block_len()))
            .unwrap_or_else(|error| panic!("{name}: a block: {error}"));
        let allocation = block.allocation;
        let buffer = (device.new_buffer(block.id, 0, READ, None))
            .unwrap_or_else(|error| panic!("{name}: a buffer in the block: {error}"));
        let address = buffer.gpu_address();
        let (queue, never) = (
            device.new_command_queue(1).expect("a queue"),
            shared_event(&device),
        );
        let busy = Busy::new(&device);
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let _first = read_through(name, &device, &read, &command_buffer, address);
        (command_buffer.encode_wait_for_event(never.as_event(), 1)).expect("a wait");
        let _second = read_through(name, &device, &read, &command_buffer, address);
        let submissions = || device.counters().metrics().submissions;
        let before = submissions();
        command_buffer.commit().expect("a commit");
        within("the first part submitted", || submissions() > before);
        let (reaching, noted) = (&core.pool.reaching, core.pool.reaching.noted());
        assert!(reaching.unsubmitted(noted), "{name}: a part to come");
        ends(&device, &queue);
        within("the command buffer's end", || !reaching.unsubmitted(noted));
        // Read before the block goes back: where it is over, nothing below runs, and the memory the
        // GPU reads stays.
        assert!(
            !reaching.over(noted),
            "{name}: what is given back waits for the part on the GPU"
        );
        drop(buffer);
        (device.release_block(block))
            .unwrap_or_else(|error| panic!("{name}: the block's release: {error}"));
        let held = kept(name, &device, class, allocation);
        busy.open();
        assert!(
            held,
            "{name}: the allocation freed under the part on the GPU"
        );
        finished(name, &command_buffer);
        let error = command_buffer.error();
        assert!(
            error.as_ref().is_some_and(&ended),
            "{name}: the command buffer ended early: {error:?}"
        );
        assert!(
            !kept(name, &device, class, allocation),
            "{name}: the allocation kept once the part completed"
        );
        println!("free windows: {name}: {label}: the allocation kept until the part completed");
    });
}
