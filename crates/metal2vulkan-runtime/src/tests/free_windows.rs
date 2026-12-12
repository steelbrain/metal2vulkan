//! A free of an idle allocation of the pool under work that may reach past what it keeps
//! (`crate::command::Unbound`), where another thread moves the allocation while a step that
//! decides its free has the pool's lock dropped, under a device cfg on every device of the cfg's
//! kind. Each test holds the block-maker thread's makes ahead of need (`Pool::hold_ahead`) and the
//! idle clock (`Pool::hold_idle_clock`), so an idle allocation goes only at the test's asks to
//! free every idle allocation now (`Pool::free_idle_now`). A command buffer that waits on an event
//! and then reads a buffer of the allocation through a stored address (`argument_tier`'s
//! `read_through`), which no encoder call names, is held unsubmitted at its wait while the test
//! asks: the allocation stays in the pool until that command buffer retires, and then goes.
//!
//! - (a) A take lands in an idle allocation, and its block comes back after the reaching command
//!   buffer's commit, while the block-maker thread's pass has the pool's lock dropped to learn
//!   whether the allocation's wait is over (held there by the test's gate, `Pool::gate_window`):
//!   the allocation waits for that command buffer, not for the wait the pass read before the take.
//! - (b) The two blocks of a unit allocation come back on two threads at once: the first's
//!   give-back is held before the pool's lock (`Pool::gate_give_back`) while the reaching command
//!   buffer commits and the second comes back; the first's, the allocation's last, then makes it
//!   idle, and the allocation waits for that command buffer.
//!
//! `llvm-as` assembles the fixture; without it the tests skip visibly.

use crate::tests::allocation_retries::{holds, idle, settle, Nudge};
use crate::tests::argument_tier::on_device::{library, read_through, state};
use crate::tests::command::on_device::{each_device, finished, shared_event, within, PATIENCE};
use crate::tests::labels::Label;
use crate::{
    AllocationId, CommandBuffer, CommandQueue, ComputePipelineState, Device, MemoryClass,
    SharedEvent,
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
        device.core().pool.unbound_in_flight(),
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

/// (a) An idle allocation of its own, weighed by the block-maker thread's pass for an ask to free
/// every idle allocation now, while the pass has the pool's lock dropped to learn whether the
/// allocation's wait is over (`Pool::gate_window`): a take lands in it, a command buffer that
/// reads the take's block by address alone commits and is held at its event wait, and the block
/// comes back. The pass let go, the allocation is still in the pool at the next ask's answer, and
/// is freed once that command buffer retired.
#[test]
fn every_device_keeps_an_allocation_a_take_came_and_went_in_while_its_free_was_weighed() {
    let Some(library) = library("ab_pointers") else {
        return;
    };
    each_device(Label::FreeWindowTake, |name, _, device| {
        let read = state(name, &device, &library, "ab_address");
        let pool = &device.core().pool;
        settle(&device);
        let class = MemoryClass::Private;
        let len = 2 * class.block_len();
        let _ahead = pool.hold_ahead();
        let _clock = pool.hold_idle_clock();
        let allocation = idle(name, &device, class, len);
        // The class weighed first holds no idle allocation but this one and its reserve, so the
        // pass's step at the gate weighs this one.
        let others: Vec<_> = (pool.allocations(class).into_iter())
            .filter(|&(id, _, live, _)| live == 0 && id != allocation)
            .collect();
        assert!(
            others.len() <= 1 && others.iter().all(|&(_, len, ..)| len == class.block_len()),
            "{name}: the class's other idle allocations, its reserve alone: {others:?}"
        );
        let queue = device.new_command_queue(1).expect("a queue");
        let event = shared_event(&device);
        let _abandon = Abandon(&queue);
        let _nudge = Nudge(pool);
        let freed = device.counters().metrics().allocations_freed;
        let command_buffer = thread::scope(|scope| {
            let (arrived, at_gate) = mpsc::channel();
            let (go, gate) = mpsc::channel::<()>();
            pool.gate_window((arrived, gate));
            let ask = scope.spawn(|| pool.free_idle_now(Instant::now() + PATIENCE));
            (at_gate.recv_timeout(PATIENCE))
                .unwrap_or_else(|_| panic!("{name}: the ask's pass at the gate"));
            let block = (device.take_block(class, len))
                .unwrap_or_else(|error| panic!("{name}: a take in the idle allocation: {error}"));
            assert_eq!(
                block.allocation, allocation,
                "{name}: the take in the idle allocation"
            );
            let buffer = (device.new_buffer(block.id, 0, READ, None))
                .unwrap_or_else(|error| panic!("{name}: a buffer in the block: {error}"));
            let command_buffer =
                reaching(name, &device, &read, &queue, &event, buffer.gpu_address());
            let id = block.id;
            drop(buffer);
            (device.release_block(block))
                .unwrap_or_else(|error| panic!("{name}: the block's release: {error}"));
            within("the block given back", || pool.holds(id));
            drop(go);
            assert!(ask.join().expect("the ask"), "{name}: the ask answered");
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

/// (b) Two blocks alone in a unit allocation, a later unit idle as the class's reserve, so the
/// idle rule weighs the first unit once it is idle. The first block's give-back, on a thread of
/// its own, is held before the pool's lock (`Pool::gate_give_back`); meanwhile a command buffer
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
        settle(&device);
        let class = MemoryClass::Private;
        let unit = class.block_len();
        let _ahead = pool.hold_ahead();
        let _clock = pool.hold_idle_clock();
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
            pool.gate_give_back(first_id, (arrived, gate));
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
