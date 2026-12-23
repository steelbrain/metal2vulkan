//! The orders a command buffer's completion and completed handlers keep, and a commit's time,
//! under a device cfg on every device of the cfg's kind.
//!
//! - **Across queues, after a GPU wait.** A command buffer whose work waited on the GPU for an
//!   event another queue's command buffer signals at its end completes after it: the signaller's
//!   status reads `Completed` once the waiter's wait returns and in each of the waiter's handlers,
//!   and the signaller's first handler starts before any of the waiter's.
//! - **Within a command buffer, a queue, and across queues.** A command buffer's status reads
//!   `Completed` in its handlers, its first handler returns before its second starts, and
//!   `wait_until_completed` returns after its handlers returned; an earlier command buffer's
//!   handlers returned before a later one's of its queue start; and a command buffer that waited on
//!   the GPU for another queue's signal starts its handlers after the signaller's first returned,
//!   reading it `Completed`.
//! - **A handler's signal.** A command buffer whose completed handler sets the value a later
//!   command buffer of its queue waits for completes, its handler runs, and the later one, held
//!   on the host until then, completes.
//! - **A handler beside later work.** A command buffer's completed handler runs while a later one
//!   of another queue, submitted behind it, still runs on the GPU.
//! - **Handlers before recycling.** A command buffer's completed handlers begin before its command
//!   pool is reset, and a later command buffer's of its round after the earlier ones' were.
//! - **A wait before a later command buffer's handlers.** A wait for one of a round's command
//!   buffers returns once its own handlers returned, before a later one's handlers begin: a thread
//!   that holds a lock a later command buffer's completed handler takes returns from its wait.
//! - **What a wait returns after.** A wait returns once what the command buffer used went back:
//!   a run of commit and wait takes one recorder and one timestamp pair, and its gauges hold from
//!   its 100th wait to its 200th.
//! - **Behind a submission not yet handed over.** A command buffer with no GPU work completes
//!   after its queue's earlier one, whatever moment the GPU completed that one at.
//! - **As the device stops, and at a loss.** What a stop never ran completes after its queue's
//!   work still on the GPU, and behind a fence's update there where it waits on the fence; and what
//!   is committed to a lost device after its queue's submissions that were in flight at the loss.
//! - **The commit.** Metal's `commit` returns at once, and so does the runtime's while other queues
//!   are in use: no commit of a run's 1,800, less the committing thread's wait for a CPU where the
//!   kernel counts it, takes [`STALL`] or more.
//!
//! Metal has no completion-seen handler: where a shape names one, it is a completed handler added
//! before the command buffer's other completed handler, so it is the first to run at its
//! completion.

use crate::submit::UNSEEN_JOINS;
use crate::tests::command::on_device::{
    each_device, fill, finished, shared_event, stocked, within, Arena, Busy, BODY_RUN, PATIENCE,
};
use crate::tests::labels::Label;
use crate::{
    host_time, Block, Buffer, CommandBuffer, CommandBufferError, CommandBufferStatus, CommandQueue,
    Device, DeviceLoss, DispatchType, Event, MemoryClass,
};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

/// The rounds of each shape of [`a_command_buffer_that_waited_for_another_queue_completes_after_it`].
const ROUNDS: u32 = 50;

/// The bytes the signaller fills: enough that its work is still running as the waiter's batch is
/// submitted, and the waiter's batch, a fill of 256 bytes, completes just after it.
const FILL: u64 = 16 << 20;

fn queue(device: &Device) -> CommandQueue {
    device.new_command_queue(64).expect("a queue")
}

/// A Private buffer of `length` bytes over a block of its own, which it is returned with.
fn private(device: &Device, length: u64) -> (Block, Buffer) {
    let block = (device.take_block(MemoryClass::Private, length)).expect("a Private block");
    let buffer = (device.new_buffer(block.id, 0, length, None)).expect("a buffer");
    (block, buffer)
}

/// Records a fill of the whole of `buffer` with `value` in a blit encoder of `command_buffer`.
fn blit_fill(command_buffer: &CommandBuffer, buffer: &Buffer, value: u8) {
    let mut blit = command_buffer
        .blit_command_encoder()
        .expect("a blit encoder");
    (blit.fill_buffer(buffer, 0..buffer.length(), value)).expect("a fill");
    blit.end_encoding();
}

/// Waits until `lines` reads `expected` or more, for at most [`PATIENCE`].
fn wait_for_lines(name: &str, expected: usize, lines: impl Fn() -> usize) {
    let deadline = Instant::now() + PATIENCE;
    while lines() < expected {
        assert!(Instant::now() < deadline, "{name}: a handler never ran");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// The handlers a command buffer of a shape carries.
#[derive(Clone, Copy, Debug)]
enum Handlers {
    /// A completed handler.
    Completed,
    /// A completion-seen handler alone.
    Seen,
    /// Both.
    Both,
}

impl Handlers {
    fn completed(self) -> bool {
        matches!(self, Handlers::Completed | Handlers::Both)
    }

    fn seen(self) -> bool {
        matches!(self, Handlers::Seen | Handlers::Both)
    }

    /// How many handlers it adds.
    fn count(self) -> usize {
        usize::from(self.completed()) + usize::from(self.seen())
    }
}

/// What a round's handlers saw, in the order they started: each one's command buffer, `'a'` or
/// `'b'`, whether it is a completion-seen handler, and the signaller's status as it started.
type Log = Arc<Mutex<Vec<(char, bool, CommandBufferStatus)>>>;

/// Add `handlers` to `buffer`, each logging `name` and `signaller`'s status as it starts: the
/// completion-seen one first.
fn log_handlers(
    buffer: &CommandBuffer,
    name: char,
    handlers: Handlers,
    signaller: &CommandBuffer,
    log: &Log,
) {
    for (wanted, seen) in [(handlers.seen(), true), (handlers.completed(), false)] {
        if !wanted {
            continue;
        }
        let (log, signaller) = (Arc::clone(log), signaller.clone());
        buffer
            .add_completed_handler(move |_| {
                let status = signaller.status();
                crate::device::lock(&log).push((name, seen, status));
            })
            .expect("a completed handler");
    }
}

/// The signaller: a fill of `big` on `queue`, then a signal of `event` to `value`.
fn signaller(queue: &CommandQueue, big: &Buffer, event: &Event, value: u64) -> CommandBuffer {
    let a = queue.command_buffer().expect("a command buffer");
    blit_fill(&a, big, value as u8);
    (a.encode_signal_event(event, value)).expect("a signal");
    a
}

/// The waiter: a wait for `event` to reach `value` on `queue`, then a fill of `word`.
fn waiter(queue: &CommandQueue, word: &Buffer, event: &Event, value: u64) -> CommandBuffer {
    let b = queue.command_buffer().expect("a command buffer");
    (b.encode_wait_for_event(event, value)).expect("a wait");
    blit_fill(&b, word, value as u8);
    b
}

/// Each commit order, kind of event and order of the two queues: B committed first, the event a
/// shared one and A on the queue made second.
fn shapes() -> impl Iterator<Item = (bool, bool, bool)> {
    let both = [false, true];
    both.into_iter().flat_map(move |b_first| {
        both.into_iter().flat_map(move |shared| {
            both.into_iter()
                .map(move |swapped| (b_first, shared, swapped))
        })
    })
}

/// What a round broke of Metal's order.
#[derive(Default)]
struct Broken {
    /// A's status was short of `Completed` as B's wait returned or one of B's handlers started.
    status: u32,
    /// One of B's handlers started before A's completion-seen handler.
    seen: u32,
    /// One of B's handlers started before A's completed handler, A having no completion-seen
    /// handler (counted, not a break).
    completed: u32,
}

/// One round: A on `of_a` fills `big` and signals `event` to `value` at its end, and B on `of_b`
/// waits for it on the GPU and fills `word`, each with its handlers, committed in that order or B
/// first. What it broke is added to `broken`.
fn round(
    name: &str,
    (of_a, of_b): (&CommandQueue, &CommandQueue),
    (big, word): (&Buffer, &Buffer),
    (event, value): (&Event, u64),
    (a_handlers, b_handlers): (Handlers, Handlers),
    (b_first, broken): (bool, &mut Broken),
) {
    let log: Log = Arc::default();
    let a = signaller(of_a, big, event, value);
    let b = waiter(of_b, word, event, value);
    log_handlers(&a, 'a', a_handlers, &a, &log);
    log_handlers(&b, 'b', b_handlers, &a, &log);
    let order = match b_first {
        false => [&a, &b],
        true => [&b, &a],
    };
    for buffer in order {
        buffer.commit().expect("a commit");
    }
    b.wait_until_completed().expect("a wait outside a handler");
    let a_completed = a.status() == CommandBufferStatus::Completed;
    a.wait_until_completed().expect("a wait outside a handler");
    // A wait returns once the handlers ran; the log is read once it holds every line.
    let expected = a_handlers.count() + b_handlers.count();
    wait_for_lines(name, expected, || crate::device::lock(&log).len());
    let log = crate::device::lock(&log);
    let completed = |&&(name, _, status): &&(char, bool, CommandBufferStatus)| {
        name == 'a' || status == CommandBufferStatus::Completed
    };
    broken.status += u32::from(!a_completed || !log.iter().all(|entry| completed(&entry)));
    let a_first = log[0].0 == 'a';
    match a_handlers.seen() {
        true => broken.seen += u32::from(!a_first || !log[0].1),
        false => broken.completed += u32::from(!a_first),
    }
}

/// Over [`ROUNDS`] rounds of each shape (the handlers of A and of B, and each of [`shapes`]), A on
/// one queue fills [`FILL`] bytes and signals the event at its end, and B on another waits for it
/// on the GPU ([`round`]): A's status reads `Completed` once B's wait returns and in each of B's
/// handlers, and A's completion-seen handler starts before any of B's.
#[test]
fn a_command_buffer_that_waited_for_another_queue_completes_after_it() {
    each_device(Label::CompletionOrder, |name, _, device| {
        let (first, second) = (queue(&device), queue(&device));
        let (big_block, big) = private(&device, FILL);
        let (word_block, word) = private(&device, 256);
        let shared = device.new_shared_event().expect("a shared event");
        let plain = device.new_event().expect("an event");
        let mut value = 0;
        let (mut overtaken, mut dispatched) = (Vec::new(), 0);
        for handlers in [
            (Handlers::Both, Handlers::Seen),
            (Handlers::Completed, Handlers::Seen),
            (Handlers::Completed, Handlers::Completed),
            (Handlers::Seen, Handlers::Seen),
            (Handlers::Both, Handlers::Both),
        ] {
            for (b_first, on_shared, swapped) in shapes() {
                let event = match on_shared {
                    true => shared.as_event(),
                    false => &plain,
                };
                let queues = match swapped {
                    false => (&first, &second),
                    true => (&second, &first),
                };
                let mut broken = Broken::default();
                for _ in 0..ROUNDS {
                    value += 1;
                    let shape = (b_first, &mut broken);
                    round(name, queues, (&big, &word), (event, value), handlers, shape);
                }
                dispatched += broken.completed;
                if broken.status + broken.seen > 0 {
                    overtaken.push(format!(
                        "A {:?}, B {:?}, B committed first {b_first}, shared event {on_shared}, \
                         queues swapped {swapped}: A not completed in {}, A's completion-seen \
                         handler after B's in {} of {ROUNDS}",
                        handlers.0, handlers.1, broken.status, broken.seen
                    ));
                }
            }
        }
        println!("{name}: B's handler first of two dispatched {dispatched}");
        assert!(
            overtaken.is_empty(),
            "{name}: B's handlers overtook A's: {overtaken:#?}"
        );
        drop((
            big, word, big_block, word_block, shared, plain, first, second, device,
        ));
    });
}

/// The rounds of each shape of
/// [`handlers_run_in_their_command_buffer_s_queue_s_and_signaller_s_order`].
const ORDER_ROUNDS: u64 = 40;

/// How long A's completed handler holds its thread.
const HOLD: Duration = Duration::from_millis(3);

/// One command buffer's log: the counter's value where each handler started and returned, and
/// where the test's wait for it returned; and the status it read of itself in its completion-seen
/// handler, and of `of` (A) in it.
#[derive(Clone, Copy, Debug, Default)]
struct Steps {
    seen: (u64, u64),
    completed: (u64, u64),
    waited: u64,
    own_status: Option<CommandBufferStatus>,
    a_status: Option<CommandBufferStatus>,
}

/// The shared counter and each command buffer's log.
#[derive(Default)]
struct OrderLog {
    counter: AtomicU64,
    steps: Mutex<[Steps; 3]>,
}

impl OrderLog {
    fn tick(&self) -> u64 {
        self.counter.fetch_add(1, Ordering::SeqCst) + 1
    }
}

/// A fill of `buffer` on `queue`, after a wait for `wait`'s event to reach its value where given,
/// with a completion-seen handler and a completed handler that log to `log` as command buffer
/// `index`, the completed one holding its thread `hold`; its completion-seen handler reads `a`'s
/// status too, where given.
fn logged(
    queue: &CommandQueue,
    buffer: &Buffer,
    (log, index): (&Arc<OrderLog>, usize),
    (hold, wait): (Duration, Option<(&Event, u64)>),
    a: Option<&CommandBuffer>,
) -> CommandBuffer {
    let command_buffer = queue.command_buffer().expect("a command buffer");
    if let Some((event, value)) = wait {
        (command_buffer.encode_wait_for_event(event, value)).expect("a wait");
    }
    blit_fill(&command_buffer, buffer, index as u8);
    let (seen_log, a) = (Arc::clone(log), a.cloned());
    command_buffer
        .add_completed_handler(move |own| {
            let start = seen_log.tick();
            let own_status = own.status();
            let a_status = a.as_ref().map(CommandBuffer::status);
            let end = seen_log.tick();
            let mut steps = crate::device::lock(&seen_log.steps);
            steps[index].seen = (start, end);
            steps[index].own_status = Some(own_status);
            steps[index].a_status = a_status;
        })
        .expect("a completed handler");
    let completed_log = Arc::clone(log);
    command_buffer
        .add_completed_handler(move |_| {
            let start = completed_log.tick();
            std::thread::sleep(hold);
            let end = completed_log.tick();
            crate::device::lock(&completed_log.steps)[index].completed = (start, end);
        })
        .expect("a completed handler");
    command_buffer
}

/// What a round broke of the orders (the module docs), by order.
#[derive(Debug, Default, PartialEq, Eq)]
struct OrderBroken {
    /// A status short of `Completed` in its own completion-seen handler, a completion-seen
    /// handler not returned before its completed handler started, or a wait that returned before
    /// its completed handler did.
    within: u32,
    /// B's completion-seen handler started before A's completed handler returned.
    queue: u32,
    /// C's completion-seen handler started before A's returned, or read A short of `Completed`.
    across: u32,
}

/// One round on `first` (A, B) and, with `gpu_wait`, `second` (C, waiting for A's signal of
/// `event` to `value`).
fn order_round(
    (first, second): (&CommandQueue, &CommandQueue),
    buffer: &Buffer,
    gpu_wait: Option<(&Event, u64)>,
    broken: &mut OrderBroken,
) {
    let log = Arc::new(OrderLog::default());
    let a = logged(first, buffer, (&log, 0), (HOLD, None), None);
    if let Some((event, value)) = gpu_wait {
        (a.encode_signal_event(event, value)).expect("a signal");
    }
    let b = logged(first, buffer, (&log, 1), (Duration::ZERO, None), None);
    let c = gpu_wait.map(|wait| {
        let shape = (Duration::ZERO, Some(wait));
        logged(second, buffer, (&log, 2), shape, Some(&a))
    });
    a.commit().expect("a commit");
    b.commit().expect("a commit");
    if let Some(c) = &c {
        c.commit().expect("a commit");
    }
    let buffers: Vec<(usize, &CommandBuffer)> = [Some(&a), Some(&b), c.as_ref()]
        .into_iter()
        .enumerate()
        .filter_map(|(index, buffer)| buffer.map(|buffer| (index, buffer)))
        .collect();
    for &(index, buffer) in &buffers {
        buffer
            .wait_until_completed()
            .expect("a wait outside a handler");
        let waited = log.tick();
        crate::device::lock(&log.steps)[index].waited = waited;
    }
    let steps = *crate::device::lock(&log.steps);
    for &(index, _) in &buffers {
        let s = steps[index];
        let ordered = s.own_status == Some(CommandBufferStatus::Completed)
            && s.seen.1 < s.completed.0
            && s.completed.1 < s.waited;
        broken.within += u32::from(!ordered);
    }
    let (a_steps, b_steps) = (steps[0], steps[1]);
    broken.queue += u32::from(b_steps.seen.0 < a_steps.completed.1);
    if c.is_some() {
        let c_steps = steps[2];
        let after = c_steps.seen.0 > a_steps.seen.1
            && c_steps.a_status == Some(CommandBufferStatus::Completed);
        broken.across += u32::from(!after);
    }
}

/// Over [`ORDER_ROUNDS`] rounds with no GPU wait and as many with one, every order of the module
/// docs holds: two queues; each round commits A then B on the first, A's completed handler holding
/// its thread [`HOLD`] so that B completes meanwhile, and, in the rounds with a GPU wait, C on the
/// second, which waits on the GPU for an event A signals at its end. Every handler logs where it
/// starts and returns on one counter, and each wait's return is logged after it.
#[test]
fn handlers_run_in_their_command_buffer_s_queue_s_and_signaller_s_order() {
    each_device(Label::HandlerOrders, |name, _, device| {
        let (first, second) = (queue(&device), queue(&device));
        let (block, buffer) = private(&device, 4096);
        let event = device.new_event().expect("an event");
        let mut broken = OrderBroken::default();
        for value in 1..=ORDER_ROUNDS {
            order_round((&first, &second), &buffer, None, &mut broken);
            let wait = Some((&event, value));
            order_round((&first, &second), &buffer, wait, &mut broken);
        }
        println!("{name}: HANDLER-ORDERS {broken:?}");
        assert_eq!(
            broken,
            OrderBroken::default(),
            "{name}: of {} rounds",
            2 * ORDER_ROUNDS
        );
        drop((buffer, block, event, first, second, device));
    });
}

/// A, whose completed handler sets a shared event's value, and B, committed after it on its
/// queue, which waits for that value: both complete, A first, its handler having set the value.
/// Metal runs A's completed handler once A completes, whatever waits behind it in its queue. It
/// passes because the submit thread holds B on the host, not on the device's queue, until the
/// value is set: A's handler, before it sets the value, finds B's queue held for it
/// (`Work::holding`, waiting up to [`PATIENCE`] for the submit thread to mark it), and the hold
/// is counted once in `Metrics::event_holds` as B goes. Past [`PATIENCE`], the test fails naming
/// what the submit and completion threads hold.
#[test]
fn a_completed_handler_sets_the_value_a_later_command_buffer_of_its_queue_waits_for() {
    each_device(Label::HandlerSetsLaterWait, |name, _, device| {
        let queue = queue(&device);
        let (block, buffer) = private(&device, 4096);
        let event = device.new_shared_event().expect("a shared event");
        let holds = || device.counters().metrics().event_holds.iter().sum::<u64>();
        let held_before = holds();
        let a = queue.command_buffer().expect("a command buffer");
        blit_fill(&a, &buffer, 1);
        let (signal, set) = (event.clone(), Arc::new(Mutex::new(None)));
        let (seen, core) = (Arc::clone(&set), Arc::clone(device.core()));
        a.add_completed_handler(move |cb| {
            let deadline = Instant::now() + PATIENCE;
            let mut holding = core.work.holding();
            while holding == 0 && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
                holding = core.work.holding();
            }
            signal.set_signaled_value(1);
            *seen.lock().expect("the handler's record") = Some((cb.status(), holding));
        })
        .expect("a completed handler");
        let b = queue.command_buffer().expect("a command buffer");
        b.encode_wait_for_event(event.as_event(), 1)
            .expect("a wait");
        blit_fill(&b, &buffer, 2);
        a.commit().expect("a commit");
        b.commit().expect("a commit");
        for (what, command_buffer) in [("A", &a), ("B", &b)] {
            let deadline = Instant::now() + PATIENCE;
            while !matches!(
                command_buffer.status(),
                CommandBufferStatus::Completed | CommandBufferStatus::Error
            ) {
                if Instant::now() >= deadline {
                    let core = device.core();
                    panic!(
                        "{name}: timed out waiting for {what}; the submit thread: {}; the \
                         completion thread: {}",
                        core.work.stall(),
                        core.done.stall(core)
                    );
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            finished(name, command_buffer);
        }
        println!("{name}: A and B completed");
        assert_eq!(
            (a.status(), a.error(), b.status(), b.error()),
            (
                CommandBufferStatus::Completed,
                None,
                CommandBufferStatus::Completed,
                None
            ),
            "{name}"
        );
        assert_eq!(
            *set.lock().expect("the handler's record"),
            Some((CommandBufferStatus::Completed, 1)),
            "{name}: A's handler ran, reading A completed and B's queue held for the value"
        );
        assert_eq!(event.signaled_value(), 1, "{name}");
        assert_eq!(holds() - held_before, 1, "{name}: B held once");
        drop((a, b, buffer, block, event, queue, device));
    });
}

/// The fills of the short command buffer of [`a_handler_runs_while_later_work_does`]'s rounds:
/// enough that it still runs as the long one behind it is submitted.
#[cfg(m2v_gpu)]
const SHORT_FILLS: u32 = 64;

/// The fills of the long one, which begins as the short one ends.
#[cfg(m2v_gpu)]
const LONG_FILLS: u32 = 16 * SHORT_FILLS;

/// The rounds [`a_handler_runs_while_later_work_does`] goes on to see, and the most it runs.
#[cfg(m2v_gpu)]
const LATER_SEEN: usize = 3;
#[cfg(m2v_gpu)]
const LATER_ROUNDS: u32 = 100;

/// A command buffer's completed handler runs once its own work ended, while a later command buffer
/// of another queue, submitted behind it, still runs on the GPU: Metal reports a command buffer at
/// its own end, whatever the device does after it. The completion thread reads a command buffer's
/// timestamps before its handlers, so a driver whose read of query results waits for the device to
/// idle would hold the handler for the later work's length (lavapipe's does, a known gap of the
/// runtime's README, so this runs on GPUs alone).
///
/// Each round commits a short command buffer on one queue and one of 16 times its fills on another,
/// each with a render pass ahead of its fills, so its GPU start time is theirs on every driver.
/// The short one's handler waits a quarter of the time the round before measured the long one's
/// fills to take, as the GPU may begin them a little after it reports the short one, and reads the
/// host's time and how the long one stands. A round shows the order where the long one had begun by
/// then, by its GPU start time, and is not completed; one whose long one had not begun, on a GPU
/// other work shares, shows nothing, nor does one whose handler the host ran late. The rounds go on
/// until [`LATER_SEEN`] of them show it, at most [`LATER_ROUNDS`]: a handler held for the later work
/// reads it completed in every one. How many it took is printed.
#[cfg(m2v_gpu)]
#[test]
fn a_handler_runs_while_later_work_does() {
    use crate::tests::draw::on_device::{starts_with_a_pass, target};
    use crate::{PixelFormat, TextureUsage};
    each_device(Label::HandlerBeforeLaterWork, |name, _, device| {
        let (block, buffer) = private(&device, FILL);
        let color = target(
            &device,
            PixelFormat::RGBA8Unorm,
            TextureUsage::RENDER_TARGET,
        );
        let (first, second) = (queue(&device), queue(&device));
        // What the short one's handler waits, and the rounds by what they show: the long one
        // running, not begun, completed.
        let mut wait = 0;
        let (mut running, mut unbegun, mut completed) = (0, 0, 0);
        for round in 0..LATER_ROUNDS {
            let short = first.command_buffer().expect("a command buffer");
            let long = second.command_buffer().expect("a command buffer");
            for (command_buffer, fills) in [(&short, SHORT_FILLS), (&long, LONG_FILLS)] {
                starts_with_a_pass(command_buffer, &color);
                for fill in 0..fills {
                    blit_fill(command_buffer, &buffer, (round + fill) as u8);
                }
            }
            let (ended, ends) = mpsc::channel();
            let (seen, of) = (ended.clone(), long.clone());
            short
                .add_completed_handler(move |_| {
                    let ran = host_time();
                    std::thread::sleep(Duration::from_nanos(wait));
                    let _ = seen.send(('a', of.status(), ran, host_time()));
                })
                .expect("a completed handler");
            long.add_completed_handler(move |cb| {
                let _ = ended.send(('b', cb.status(), host_time(), host_time()));
            })
            .expect("a completed handler");
            let committed = host_time();
            short.commit().expect("a commit");
            long.commit().expect("a commit");
            let next = || ends.recv_timeout(PATIENCE).expect("a completed handler");
            let ((who, status, short_ran, looked), (_, _, long_ran, _)) = (next(), next());
            finished(name, &short);
            finished(name, &long);
            assert_eq!(
                who, 'a',
                "{name}: round {round}: the long one's handler ran first"
            );
            let ms = |from: u64, to: u64| to.saturating_sub(from) as f64 / 1e6;
            let run = |cb: &CommandBuffer| ms(cb.gpu_start_time(), cb.gpu_end_time());
            println!(
                "{name}: HANDLER-LATE round {round}: the short one ran {:.2} ms and the long one \
                 {:.2} ms on the GPU; their handlers ran {:.2} and {:.2} ms after the first commit, \
                 the long one {status:?} {:.2} ms into the short one's",
                run(&short),
                run(&long),
                ms(committed, short_ran),
                ms(committed, long_ran),
                ms(short_ran, looked),
            );
            match (long.gpu_start_time() < looked, status) {
                (true, CommandBufferStatus::Scheduled) => running += 1,
                (true, CommandBufferStatus::Completed) => completed += 1,
                (true, status) => panic!("{name}: round {round}: the long one, begun, {status:?}"),
                (false, _) => unbegun += 1,
            }
            if running == LATER_SEEN {
                break;
            }
            wait = long.gpu_end_time().saturating_sub(long.gpu_start_time()) / 4;
        }
        println!(
            "{name}: HANDLER-LATE {running} rounds had the long one running, {unbegun} not begun, \
             {completed} completed"
        );
        assert_eq!(
            running, LATER_SEEN,
            "{name}: rounds whose long command buffer ran as the short one's handler did, beside \
             {unbegun} where it had not begun and {completed} where it had completed"
        );
        drop((buffer, block, color, first, second, device));
    });
}

/// How many rounds the busy queue runs in [`a_commit_returns_while_other_queues_are_waited_for`].
const COMMIT_ROUNDS: usize = 600;

/// The command buffers of a round, committed back to back.
const IN_FLIGHT: usize = 3;

/// The fills' sizes, in turn over the rounds: their GPU times move each signal's moment.
const SIZES: [u64; 7] = [
    4 << 10,
    16 << 10,
    64 << 10,
    256 << 10,
    1 << 20,
    4 << 20,
    8 << 20,
];

/// The longest a commit may take, less the committing thread's wait for a CPU.
const STALL: Duration = Duration::from_millis(50);

/// Four queues, three of them idle and in use, the fourth the one each round commits on, and the
/// buffer the rounds fill: [`CommitRounds::round`] runs one round.
struct CommitRounds {
    queues: Vec<CommandQueue>,
    buffer: Buffer,
    _block: Block,
}

impl CommitRounds {
    fn new(name: &str, device: &Device) -> CommitRounds {
        let (block, buffer) = private(device, SIZES[SIZES.len() - 1]);
        let queues: Vec<CommandQueue> = (0..4).map(|_| queue(device)).collect();
        let rounds = CommitRounds {
            queues,
            buffer,
            _block: block,
        };
        // Each idle queue runs one first.
        for (value, queue) in rounds.queues[1..].iter().enumerate() {
            let command_buffer = rounds.fill(queue, SIZES[0], value as u8);
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.status(), CommandBufferStatus::Completed);
        }
        rounds
    }

    /// A short command buffer of `queue`: one fill of `size` bytes of `value`.
    fn fill(&self, queue: &CommandQueue, size: u64, value: u8) -> CommandBuffer {
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut blit = command_buffer
            .blit_command_encoder()
            .expect("a blit encoder");
        (blit.fill_buffer(&self.buffer, 0..size, value)).expect("a fill");
        blit.end_encoding();
        command_buffer
    }

    /// Round `round`: [`IN_FLIGHT`] fills of its size committed back to back on the busy queue,
    /// each with a completed handler that notes the time, then a wait for each; each commit's
    /// time and the committing thread's wait for a CPU meanwhile ([`timed_commit`]).
    fn round(&self, name: &str, round: usize) -> Vec<(Duration, Duration)> {
        let size = SIZES[round % SIZES.len()];
        let command_buffers: Vec<(CommandBuffer, Arc<Mutex<Option<u64>>>)> = (0..IN_FLIGHT)
            .map(|_| {
                let command_buffer = self.fill(&self.queues[0], size, round as u8);
                let handled = Arc::new(Mutex::new(None));
                let noted = Arc::clone(&handled);
                command_buffer
                    .add_completed_handler(move |_| {
                        *crate::device::lock(&noted) = Some(host_time());
                    })
                    .expect("a completed handler");
                (command_buffer, handled)
            })
            .collect();
        let commits: Vec<(Duration, Duration)> = command_buffers
            .iter()
            .map(|(command_buffer, _)| timed_commit(command_buffer))
            .collect();
        for (command_buffer, handled) in &command_buffers {
            finished(name, command_buffer);
            assert_eq!(command_buffer.status(), CommandBufferStatus::Completed);
            assert!(
                crate::device::lock(handled).is_some(),
                "{name}: its completed handler ran before its wait returned"
            );
        }
        commits
    }
}

/// The longest commit of a round's.
fn longest(commits: &[(Duration, Duration)]) -> Duration {
    (commits.iter().map(|&(commit, _)| commit).max()).expect("a round's commits")
}

/// `command_buffer`'s `commit`, timed: its wall time less the committing thread's wait for a CPU
/// meanwhile, and that wait. Linux counts each thread's wait: the second field of
/// `/proc/thread-self/schedstat`, "time spent waiting on a runqueue" in nanoseconds (the kernel's
/// `Documentation/scheduler/sched-stats.rst`); where it is not counted, the time is the wall time.
/// The instant is read before the count at the start and after it at the end, so a wait between
/// the two reads stays in the time, which never reads less than the call's time on a CPU and
/// blocked: a wait for a lock stays in it.
fn timed_commit(command_buffer: &CommandBuffer) -> (Duration, Duration) {
    let start = Instant::now();
    let before = run_queue_wait();
    command_buffer.commit().expect("a commit");
    let after = run_queue_wait();
    let wall = start.elapsed();
    let queued = match (before, after) {
        (Some(before), Some(after)) => after.saturating_sub(before),
        _ => Duration::ZERO,
    };
    (wall.saturating_sub(queued), queued)
}

/// The calling thread's wait for a CPU so far, where the kernel counts it ([`timed_commit`]).
fn run_queue_wait() -> Option<Duration> {
    let stat = std::fs::read_to_string("/proc/thread-self/schedstat").ok()?;
    let waited = stat.split_whitespace().nth(1)?.parse::<u64>().ok()?;
    Some(Duration::from_nanos(waited))
}

/// Over [`COMMIT_ROUNDS`] rounds of [`IN_FLIGHT`] fills committed back to back on one of four
/// queues, the other three idle and in use, no commit takes [`STALL`] or more, less the
/// committing thread's wait for a CPU where the kernel counts it. Where it counts none (macOS: no
/// `/proc`), a commit's time is its wall time, the host's preemption of the thread in it: there a
/// round with a commit that slow runs again, timed afresh, and the test fails only where a commit
/// of the round run again takes that long too. A summary of the commits' times and their waits
/// for a CPU is printed (`ROUNDS`), and each round with a commit that long (`SLOW-ROUND`).
#[test]
fn a_commit_returns_while_other_queues_are_waited_for() {
    each_device(Label::CommitReturns, |name, _, device| {
        let runner = CommitRounds::new(name, &device);
        let rounds: Vec<Vec<(Duration, Duration)>> = (0..COMMIT_ROUNDS)
            .map(|round| runner.round(name, round))
            .collect();
        for (n, commits) in rounds.iter().enumerate() {
            if longest(commits) >= STALL {
                println!("{name}: SLOW-ROUND {n}: (commit, wait for a CPU) {commits:?}");
            }
        }
        let summary = |mut sorted: Vec<Duration>| {
            sorted.sort();
            let at = |percent: usize| sorted[(sorted.len() - 1) * percent / 100];
            format!(
                "p50 {:?} p90 {:?} p99 {:?} max {:?}",
                at(50),
                at(90),
                at(99),
                sorted[sorted.len() - 1]
            )
        };
        let all = || rounds.iter().flatten();
        println!(
            "{name}: ROUNDS {COMMIT_ROUNDS}: commit time less the wait for a CPU: {}, {} at or \
             over {STALL:?}; the commits' waits for a CPU: {}",
            summary(all().map(|&(commit, _)| commit).collect()),
            all().filter(|&&(commit, _)| commit >= STALL).count(),
            summary(all().map(|&(_, queued)| queued).collect()),
        );
        // Where the kernel counts no wait for a CPU, a round with a commit that slow runs again,
        // timed afresh: held only where a commit takes that long again.
        let counted = run_queue_wait().is_some();
        let held: Vec<(usize, Duration, Option<Duration>)> = (rounds.iter().enumerate())
            .filter(|(_, commits)| longest(commits) >= STALL)
            .map(|(n, commits)| {
                let again = (!counted).then(|| longest(&runner.round(name, n)));
                (n, longest(commits), again)
            })
            .filter(|&(_, _, again)| again.is_none_or(|again| again >= STALL))
            .collect();
        assert!(
            held.is_empty(),
            "{name}: commits that took {STALL:?} or more, less the committing thread's wait for \
             a CPU where the kernel counts it, and again in the round run again where it does \
             not, where Metal's returns at once (round, longest, longest again): {held:?}. A \
             commit hands its command buffer to the submit thread: one this slow waited for a \
             lock or worked that long, not for a submission"
        );
        drop((runner, device));
    });
}

/// A round's completed handlers begin before any command pool of it is reset: with the submit
/// thread paused ([`Work::pause`](crate::submit::Work::pause)), as many short command buffers of
/// one queue (its expected run [`BODY_RUN`]) as a group takes while none of its queue's retires
/// ([`UNSEEN_JOINS`]) are committed, each a fill with a completed handler that reads how many
/// command pool resets have begun. Resumed, the thread sends them in one submission, so one round
/// retires them, and each handler reads what the first did: the reset of a long command buffer's
/// pool takes as long as its commands are many, and no later one's handlers stand behind it. The
/// round then resets all of them.
#[test]
fn every_device_runs_a_round_s_handlers_before_it_resets_a_command_pool() {
    each_device(Label::CompletionRecycle, |name, _, device| {
        let (block, buffer) = private(&device, 256);
        let queue = queue(&device);
        let probe = queue.command_buffer().expect("a command buffer");
        probe.queue().set_run_for_test(BODY_RUN);
        drop(probe);
        let core = device.core();
        let given = core.work.assigned().len();
        let reads = Arc::new(Mutex::new(Vec::new()));
        core.work.pause();
        let work: Vec<CommandBuffer> = (1..=UNSEEN_JOINS)
            .map(|value| {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                blit_fill(&command_buffer, &buffer, value as u8);
                let (reads, core) = (Arc::clone(&reads), Arc::clone(core));
                (command_buffer.add_completed_handler(move |_| {
                    crate::device::lock(&reads).push(core.recorders.resets());
                }))
                .expect("a completed handler");
                command_buffer.commit().expect("a commit");
                command_buffer
            })
            .collect();
        core.work.resume();
        for command_buffer in &work {
            finished(name, command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
        }
        let values: Vec<u64> = (core.work.assigned().split_off(given).into_iter())
            .map(|(_, value)| value)
            .collect();
        assert!(
            values.len() == UNSEEN_JOINS && values.iter().all(|&value| value == values[0]),
            "{name}: the command buffers' progress values, one submission's: {values:?}"
        );
        let reads = crate::device::lock(&reads).clone();
        assert_eq!(reads.len(), UNSEEN_JOINS, "{name}: the handlers that ran");
        assert!(
            reads.iter().all(|&read| read == reads[0]),
            "{name}: the command pool resets each handler read as it began, in order: {reads:?}, \
             where none of the round's begins before its last handler returned"
        );
        let after = reads[0] + UNSEEN_JOINS as u64;
        within("the round's command pool resets", || {
            core.recorders.resets() >= after
        });
        drop((work, buffer, block, queue, device));
    });
}

/// A wait for a command buffer returns once its own handlers returned, before a later command
/// buffer of its round runs its handlers, as Metal's returns once its own handlers returned: with
/// the submit thread paused, two short fills of one queue are committed, the second with a
/// completed handler that takes a lock, as a program's handler may. Another thread takes that lock;
/// resumed, the submit thread sends both in one submission, so one round retires them, and once it
/// has, that thread waits for the first (a wait before would send the first at once, alone). The
/// wait must return within [`PATIENCE`], and the handler then takes the lock. Past [`PATIENCE`]
/// the handler stops trying, so the round ends and the test fails.
#[test]
fn every_device_s_wait_returns_before_a_later_command_buffer_s_handlers_in_its_round() {
    each_device(Label::CompletionWaitFirst, |name, _, device| {
        let (block, buffer) = private(&device, 256);
        let queue = queue(&device);
        let probe = queue.command_buffer().expect("a command buffer");
        probe.queue().set_run_for_test(BODY_RUN);
        drop(probe);
        let core = device.core();
        let given = core.work.assigned().len();
        let held = Arc::new(Mutex::new(()));
        let (gave_up, took) = (
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicBool::new(false)),
        );
        core.work.pause();
        let first = queue.command_buffer().expect("a command buffer");
        blit_fill(&first, &buffer, 1);
        first.commit().expect("a commit");
        let second = queue.command_buffer().expect("a command buffer");
        blit_fill(&second, &buffer, 2);
        let (lock, stop, taken) = (Arc::clone(&held), Arc::clone(&gave_up), Arc::clone(&took));
        (second.add_completed_handler(move |_| {
            while !stop.load(Ordering::SeqCst) {
                if lock.try_lock().is_ok() {
                    taken.store(true, Ordering::SeqCst);
                    return;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        }))
        .expect("a completed handler");
        second.commit().expect("a commit");
        let (holding, holds) = mpsc::channel();
        let (go, goes) = mpsc::channel::<()>();
        let (returned, returns) = mpsc::channel();
        let waiter = {
            let (lock, first) = (Arc::clone(&held), first.clone());
            std::thread::spawn(move || {
                let guard = crate::device::lock(&lock);
                holding.send(()).expect("the test listens");
                goes.recv().expect("the test says go");
                let waited = first.wait_until_completed();
                // The test may have stopped listening past its patience.
                let _ = returned.send(waited);
                drop(guard);
            })
        };
        holds.recv().expect("the waiter holds the lock");
        core.work.resume();
        within("the submission of both", || {
            core.work.assigned().len() >= given + 2
        });
        go.send(()).expect("the waiter listens");
        let waited = returns.recv_timeout(PATIENCE);
        if waited.is_err() {
            gave_up.store(true, Ordering::SeqCst);
        }
        waiter.join().expect("the waiter");
        finished(name, &second);
        let values: Vec<u64> = (core.work.assigned().split_off(given).into_iter())
            .map(|(_, value)| value)
            .collect();
        assert!(
            values.len() == 2 && values[0] == values[1],
            "{name}: the command buffers' progress values, one submission's: {values:?}"
        );
        assert!(
            matches!(waited, Ok(Ok(()))),
            "{name}: the wait for the first command buffer, while the waiter held a lock the \
             second's completed handler of the same round takes, answered {waited:?} within \
             {PATIENCE:?}, where Metal's returns once the first's own handlers returned"
        );
        assert!(
            took.load(Ordering::SeqCst),
            "{name}: the second's handler took the lock"
        );
        assert_eq!((first.error(), second.error()), (None, None), "{name}");
        drop((first, second, buffer, block, queue, device));
    });
}

/// A wait returns once the timestamp pair of the command buffer went back, so a commit right after
/// it takes that one; the recorder goes back after the wait, at the end of the round, which the next
/// round begins behind, so the next commit takes that recorder or one other. Over 200 rounds of one
/// short fill, committed and waited for, the device makes at most two recorders and carves one pair,
/// and its gauges, read once the recorder is back, are the same after the 100th wait and the 200th
/// where it made as many by both.
#[test]
fn every_device_s_commit_and_wait_takes_two_recorders_and_one_pair() {
    each_device(Label::CompletionWaitLoop, |name, _, device| {
        let (block, buffer) = private(&device, 256);
        let queue = queue(&device);
        let core = device.core();
        // The unit the block-maker thread makes after the block's take is made, and nothing idle
        // goes: the gauges move with the rounds alone.
        let held = stocked(core);
        let (made, carved) = (core.recorders.made(), core.stamps.carved());
        let taken = || (core.recorders.made() - made, core.stamps.carved() - carved);
        let mut hundredth = None;
        for round in 1..=200_u32 {
            let command_buffer = queue.command_buffer().expect("a command buffer");
            blit_fill(&command_buffer, &buffer, round as u8);
            command_buffer.commit().expect("a commit");
            (command_buffer.wait_until_completed()).expect("a wait");
            assert_eq!(command_buffer.error(), None, "{name}");
            if round % 100 == 0 {
                within("the wait's recorder", || {
                    core.recorders.idle_buffers().len() as u64 == core.recorders.made()
                });
            }
            if round == 100 {
                hundredth = Some((taken(), core.counters.gauges()));
            }
        }
        let (at_100, gauges_100) = hundredth.expect("100 rounds");
        let (at_200, gauges_200) = (taken(), core.counters.gauges());
        println!(
            "commit and wait: {name}: recorders made and pairs carved, by the 100th wait \
             {at_100:?}, by the 200th {at_200:?}"
        );
        assert!(
            at_200.0 <= 2 && at_200.1 <= 1 && at_100.1 == at_200.1,
            "{name}: recorders made and pairs carved over 200 rounds of commit and wait, by the \
             100th wait {at_100:?} and by the 200th {at_200:?}, past the two recorders the waits \
             take in turn and the one pair each gave back"
        );
        assert!(
            at_100.0 != at_200.0 || gauges_100 == gauges_200,
            "{name}: the gauges after the 100th wait and the 200th: {gauges_100:?}, {gauges_200:?}"
        );
        drop(held);
        drop((buffer, block, queue, device));
    });
}

/// `N` command buffers of `queue`, empty and not committed, each with a completed handler that
/// sends its place among them to `ran`.
fn numbered<const N: usize>(queue: &CommandQueue, ran: &mpsc::Sender<usize>) -> [CommandBuffer; N] {
    std::array::from_fn(|number| {
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let ran = ran.clone();
        (command_buffer.add_completed_handler(move |_| {
            let _ = ran.send(number);
        }))
        .expect("a completed handler");
        command_buffer
    })
}

/// A command buffer in flight behind the gate, and one behind it held whole at an event nothing
/// signals: the device stops, which ends the second `NotRun`. It completes only once the gate opened and
/// the first completed.
#[test]
fn what_a_stop_never_ran_completes_behind_its_queue_s_work_in_flight() {
    each_device(Label::CompletionStopOrder, |name, _, device| {
        let mut arena = Arena::new(&device);
        let target = arena.buffer();
        let (queue, never) = (queue(&device), shared_event(&device));
        let core = device.core();
        let (send, receive) = mpsc::channel();
        let busy = Busy::new(&device);
        let [runs, held] = numbered(&queue, &send);
        fill(&runs, &target, 1);
        let before = device.counters().metrics().submissions;
        runs.commit().expect("a commit");
        within(name, || device.counters().metrics().submissions > before);
        (held.encode_wait_for_event(never.as_event(), 1)).expect("a wait");
        fill(&held, &target, 2);
        held.commit().expect("a commit");
        std::thread::scope(|scope| {
            scope.spawn(|| device.quiesce(PATIENCE));
            within(name, || core.work.lock().submits_no_more());
            // Time for a thread that would complete it now to do so.
            std::thread::sleep(Duration::from_millis(100));
            let ran: Vec<usize> = receive.try_iter().collect();
            assert!(ran.is_empty(), "{name}: {ran:?} completed behind the gate");
            busy.open();
        });
        finished(name, &runs);
        finished(name, &held);
        assert_eq!(
            (runs.error(), held.error()),
            (None, Some(CommandBufferError::NotRun)),
            "{name}"
        );
        let ran: Vec<usize> = receive.try_iter().collect();
        println!("completion order: {name}: as the device stops {ran:?}");
        assert_eq!(ran, [0, 1], "{name}: the order they completed in");
        drop((runs, held, busy, never, queue, target, arena, device));
    });
}

/// A command buffer in flight behind the gate whose encoder updates a fence, and, of another queue
/// and with nothing for the GPU, one that waits on that fence, behind one enqueued and never
/// committed: the device stops, which ends the wait `NotRun`. It completes only once the gate opened
/// and the update completed, as it would have with nothing ahead of it.
#[test]
fn a_fence_s_wait_a_stop_never_ran_completes_behind_the_update() {
    each_device(Label::CompletionStopFence, |name, _, device| {
        let mut arena = Arena::new(&device);
        let target = arena.buffer();
        let (updates, waits) = (queue(&device), queue(&device));
        let fence = device.new_fence();
        let core = device.core();
        let (send, receive) = mpsc::channel();
        let busy = Busy::new(&device);
        let [updater] = numbered(&updates, &send);
        let [ahead, waiter] = numbered(&waits, &send);
        let mut blit = (updater.blit_command_encoder()).expect("an encoder");
        blit.fill_buffer(&target, 0..64, 0x5a).expect("a fill");
        blit.update_fence(&fence).expect("an update");
        blit.end_encoding();
        let before = device.counters().metrics().submissions;
        updater.commit().expect("a commit");
        within(name, || device.counters().metrics().submissions > before);
        ahead.enqueue().expect("an enqueue");
        let mut compute =
            (waiter.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
        compute.wait_for_fence(&fence).expect("a wait");
        compute.end_encoding();
        waiter.commit().expect("a commit");
        std::thread::scope(|scope| {
            scope.spawn(|| device.quiesce(PATIENCE));
            within(name, || core.work.lock().submits_no_more());
            // Time for a thread that would complete it now to do so.
            std::thread::sleep(Duration::from_millis(100));
            let ran: Vec<usize> = receive.try_iter().collect();
            assert!(ran.is_empty(), "{name}: {ran:?} completed behind the gate");
            busy.open();
        });
        finished(name, &updater);
        finished(name, &waiter);
        assert_eq!(
            (updater.error(), waiter.error()),
            (None, Some(CommandBufferError::NotRun)),
            "{name}"
        );
        let ran: Vec<usize> = receive.try_iter().collect();
        println!("completion order: {name}: a fence's wait as the device stops {ran:?}");
        assert_eq!(ran, [0, 1], "{name}: the update, then the wait");
        drop((
            updater, ahead, waiter, busy, fence, updates, waits, target, arena, device,
        ));
    });
}

/// The consumer reports a loss while a second command buffer's `vkQueueSubmit2` has not returned
/// yet, the first behind the gate: the completion side waits for the device to go idle for the
/// first alone. A third, committed to the lost device during that wait, once the submit thread
/// ended its work, completes behind both.
#[test]
fn what_is_committed_to_a_lost_device_completes_behind_its_queue_s_last_submission() {
    each_device(Label::CompletionLossOrder, |name, _, device| {
        let mut arena = Arena::new(&device);
        let target = arena.buffer();
        let queue = queue(&device);
        let core = device.core();
        let (send, receive) = mpsc::channel();
        let busy = Busy::new(&device);
        let [first, second, third] = numbered(&queue, &send);
        for command_buffer in [&first, &second, &third] {
            fill(command_buffer, &target, 1);
        }
        let submissions = || device.counters().metrics().submissions;
        let before = submissions();
        first.commit().expect("a commit");
        within(name, || submissions() > before);
        within(name, || core.done.stall(core).contains("waits on the GPU"));
        core.stands.late_submits.store(300, Ordering::Relaxed);
        second.commit().expect("a commit");
        within(name, || submissions() > before + 1);
        device.report_loss(DeviceLoss {
            call: "vkQueuePresentKHR",
            result: ash::vk::Result::ERROR_DEVICE_LOST,
            fault: None,
        });
        within(name, || core.work.lock().submits_no_more());
        core.stands.late_submits.store(0, Ordering::Relaxed);
        third.commit().expect("a commit after the loss");
        within(name, || {
            let state = core.done.stall(core);
            state.contains("among 2 retirees, 1 ended") || state.contains("among 3 retirees")
        });
        busy.open();
        for command_buffer in [&first, &second, &third] {
            finished(name, command_buffer);
        }
        let ran: Vec<usize> = receive.try_iter().collect();
        println!("completion order: {name}: at a loss {ran:?}");
        assert_eq!(ran, [0, 1, 2], "{name}: the order they completed in");
        drop((first, second, third, busy, queue, target, arena, device));
    });
}

/// The GPU completes a command buffer while its submission has not yet reached the completion side,
/// as its submitted handler has not returned, and a round reads the progress of that submission for
/// two others, of queues of their own, that it retires. An empty command buffer committed then on
/// the first one's queue completes behind it all the same.
#[test]
fn an_empty_command_buffer_completes_behind_one_the_gpu_completed_before_its_hand_over() {
    each_device(Label::CompletionHandOver, |name, _, device| {
        let mut arena = Arena::new(&device);
        let target = arena.buffer();
        let core = device.core();
        let submissions = || device.counters().metrics().submissions;
        // A handler that says it began and waits until the test lets it go.
        let gate = || {
            let ((began, begins), (go, goes)) = (mpsc::channel(), mpsc::channel::<()>());
            let handler = move |_: &CommandBuffer| {
                let _ = began.send(());
                let _ = goes.recv_timeout(PATIENCE);
            };
            (begins, go, handler)
        };
        let others: [CommandQueue; 3] = std::array::from_fn(|_| queue(&device));
        let other = |at: usize| {
            let command_buffer = others[at].command_buffer().expect("a command buffer");
            fill(&command_buffer, &target, 1);
            command_buffer
        };
        // The first holds the round it retires in, so the next one finds both others in flight.
        let (holds, let_round_go, handler) = gate();
        let holding = other(0);
        (holding.add_completed_handler(handler)).expect("a completed handler");
        holding.commit().expect("a commit");
        (holds.recv_timeout(PATIENCE)).expect("the first round's handler");
        let (retires, let_second_go, handler) = gate();
        let pair = [other(1), other(2)];
        (pair[0].add_completed_handler(handler)).expect("a completed handler");
        for command_buffer in &pair {
            let before = submissions();
            command_buffer.commit().expect("a commit");
            within(name, || submissions() > before);
        }

        let (send, receive) = mpsc::channel();
        let queue = queue(&device);
        let [runs, empty] = numbered(&queue, &send);
        fill(&runs, &target, 2);
        let (submitted, let_hand_over, handler) = gate();
        (runs.add_submitted_handler(handler)).expect("a submitted handler");
        runs.commit().expect("a commit");
        (submitted.recv_timeout(PATIENCE)).expect("the submitted handler");
        let (_, value) = *core.work.assigned().last().expect("the submission's value");
        within(name, || {
            crate::complete::reached_by_wait(core, value) == Ok(true)
        });
        // The round that retires the pair reads the progress of the one not handed over.
        let_round_go.send(()).expect("the first round's handler");
        (retires.recv_timeout(PATIENCE)).expect("the second round's handler");
        let_hand_over.send(()).expect("the submitted handler");
        within(name, || core.done.stall(core).contains("among 1 retirees"));
        empty.commit().expect("a commit");
        within(name, || {
            let state = core.done.stall(core);
            state.contains("among 1 retirees, 1 ended") || state.contains("among 2 retirees")
        });
        let_second_go.send(()).expect("the second round's handler");
        for command_buffer in [&holding, &pair[0], &pair[1], &runs, &empty] {
            finished(name, command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
        }
        let ran: Vec<usize> = receive.try_iter().collect();
        println!("completion order: {name}: behind a late hand-over {ran:?}");
        assert_eq!(ran, [0, 1], "{name}: the order they completed in");
        drop((holding, pair, runs, empty, queue, others, target, arena));
        drop(device);
    });
}
