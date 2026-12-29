//! The completion side's threads (`crate::complete`), under a device cfg on every device of the
//! cfg's kind: with work in flight the completion thread waits on one semaphore and sleeps in that
//! wait; a listener a host value reaches, and a command buffer with nothing for the GPU on an idle
//! queue, run at once on a standby meanwhile; no handler runs beside another of its queue, and no
//! listener beside another, each in the order one thread gave (`handler_lines` has the handlers that
//! stay); the
//! device answers a loss before the host thread ends what it lost; a device that completes nothing
//! is asked by a submission whether it is lost, and one that completes work never; the device's last
//! handle dropped in a listener on the host thread is torn down by the reaper; a handler or a
//! listener that panics ends no thread; and a wait for an idle device in a handler is refused where
//! work is committed during it. On macOS the threads that run handlers and listeners have the
//! user-initiated class.
//!
//! The GPU work stays pending while a test looks: a [`Busy`] gate submitted ahead of it holds every
//! later command of the device's one `VkQueue` until the test opens it.

use crate::device::lock;
use crate::memory::GateAt;
use crate::tests::command::on_device::{
    each_device, fill, finished, shared_event, within, Arena, Busy, PATIENCE,
};
use crate::tests::skips::skipped;
use crate::{
    Buffer, CommandBuffer, CommandBufferError, CommandBufferStatus, CommandQueue, Device, Error,
    Gauges, Refusal, SharedEvent,
};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

const COMPLETION: &str = "m2v-complete";
const HOST: &str = "m2v-host";

/// Whether `thread` is the name of a standby of the completion side: the host thread, or one
/// started for a handler.
fn stands_by(thread: &str) -> bool {
    [HOST, "m2v-standby"].contains(&thread)
}

fn queue(device: &Device) -> CommandQueue {
    device.new_command_queue(64).expect("a queue")
}

/// Commits `command_buffer` and returns once its submission is counted.
pub(crate) fn submitted(name: &str, device: &Device, command_buffer: &CommandBuffer) {
    let before = device.counters().metrics().submissions;
    command_buffer.commit().expect("a commit");
    within(name, || device.counters().metrics().submissions > before);
}

pub(crate) fn done(command_buffer: &CommandBuffer) -> bool {
    matches!(
        command_buffer.status(),
        CommandBufferStatus::Completed | CommandBufferStatus::Error
    )
}

fn thread_name() -> String {
    (std::thread::current().name().unwrap_or("unnamed")).to_owned()
}

/// The calling thread's CPU time so far, where the OS counts a thread's.
#[cfg(unix)]
fn cpu_time() -> Option<Duration> {
    let mut when = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `when` is a timespec the call writes.
    let answered = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut when) };
    (answered == 0).then(|| Duration::new(when.tv_sec as u64, when.tv_nsec as u32))
}

#[cfg(not(unix))]
fn cpu_time() -> Option<Duration> {
    None
}

/// With three queues' work in flight behind the gate, each command buffer signalling a shared event
/// with a listener, the completion thread waits on the progress semaphore alone, and sleeps: over
/// half a second it uses less than a tenth of it of CPU time, read on that thread in a completed
/// handler before and after. Both are printed. A handler or a listener kept from its thread for
/// 10 ms, as on a loaded host, gives the lead to a standby: the two readings are then of two threads,
/// so the CPU time is not compared, and the test says so.
#[test]
fn the_completion_thread_sleeps_on_one_semaphore() {
    const HELD: Duration = Duration::from_millis(500);
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        let target = arena.buffer();
        let (send, receive) = mpsc::channel();
        let clocked = |queue: &CommandQueue, event: &SharedEvent| {
            let command_buffer = queue.command_buffer().expect("a command buffer");
            fill(&command_buffer, &target, 1);
            (command_buffer.encode_signal_event(event.as_event(), 1)).expect("a signal");
            event.notify_listener(1, |_| ()).expect("a listener");
            let send = send.clone();
            (command_buffer.add_completed_handler(move |_| {
                let thread = std::thread::current().id();
                let _ = send.send((thread, thread_name(), cpu_time()));
            }))
            .expect("a handler");
            submitted(name, &device, &command_buffer);
            command_buffer
        };
        let queues = [queue(&device), queue(&device), queue(&device)];
        let events = [(); 4].map(|()| shared_event(&device));
        let first = clocked(&queues[0], &events[3]);
        let completes = |thread: &str| thread == COMPLETION || stands_by(thread);
        let (led, thread, before) = receive.recv_timeout(PATIENCE).expect("the first handler");
        assert!(completes(&thread), "{name}: {thread}");
        finished(name, &first);
        let busy = Busy::new(&device);
        let held: Vec<_> = (queues.iter().zip(&events))
            .map(|(queue, event)| clocked(queue, event))
            .collect();
        within(name, || device.core().done.gpu_wait().is_some());
        std::thread::sleep(HELD);
        busy.open();
        let (leads, thread, after) = receive.recv_timeout(PATIENCE).expect("a held handler");
        assert!(completes(&thread), "{name}: {thread}");
        for command_buffer in &held {
            finished(name, command_buffer);
        }
        let used =
            (before.zip(after).filter(|_| led == leads)).map(|(before, after)| after - before);
        let waits = device.counters().event_reads();
        println!(
            "{name}: {} semaphores in {} GPU waits of the completion thread, at most {} in one; \
             CPU time of that thread over a wait of {HELD:?}: {used:?}",
            waits.semaphores, waits.wakes, waits.most_semaphores,
        );
        if led != leads {
            skipped(name, "the CPU time: a standby took the lead");
        }
        assert!(waits.wakes > 0, "{name}: it waited on the GPU");
        assert_eq!(waits.most_semaphores, 1, "{name}: in one wait");
        if let Some(used) = used {
            assert!(
                used < HELD / 10,
                "{name}: {used:?} of CPU time in a wait of {HELD:?}"
            );
        }
        drop((first, held, busy, queues, events, target, arena, device));
    });
}

/// The wait on the GPU the completion thread woke from says what that reached: work that completes
/// one submission at a time retires with no further call, with a signal of an event one counter
/// read, which tells a lost device's answer, and submissions in flight together take at most a
/// counter read and a wait more for each time it woke.
#[test]
fn a_completion_asks_the_driver_once() {
    const ONES: u64 = 50;
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        let target = arena.buffer();
        let work = queue(&device);
        let event = shared_event(&device);
        let filled = |signals: Option<u64>| {
            let command_buffer = work.command_buffer().expect("a command buffer");
            fill(&command_buffer, &target, 1);
            if let Some(value) = signals {
                (command_buffer.encode_signal_event(event.as_event(), value)).expect("a signal");
            }
            command_buffer
        };
        let counted = || {
            let wakes = device.counters().event_reads().wakes;
            (device.core().done.asks(), wakes)
        };
        let run = |command_buffer: &CommandBuffer| {
            submitted(name, &device, command_buffer);
            finished(name, command_buffer);
        };
        run(&filled(None));
        let (asked, woke) = counted();
        (0..ONES).for_each(|_| run(&filled(None)));
        let (asks, wakes) = counted();
        let (asks, wakes) = (asks - asked, wakes - woke);
        println!("{name}: {ONES} one at a time: {asks} calls beside {wakes} waits");
        assert_eq!(asks, 0, "{name}: one at a time");
        let (asked, woke) = counted();
        (1..=ONES).for_each(|value| run(&filled(Some(value))));
        let (asks, wakes) = counted();
        let (asks, wakes) = (asks - asked, wakes - woke);
        println!("{name}: {ONES} signals one at a time: {asks} calls beside {wakes} waits");
        assert!(asks <= wakes, "{name}: {asks} calls for {wakes} waits");
        for signals in [false, true] {
            let (asked, woke) = counted();
            for round in 0..ONES {
                let busy = Busy::new(&device);
                let held = [1, 2].map(|at| filled(signals.then_some(ONES + 2 * round + at)));
                held.iter().for_each(|held| submitted(name, &device, held));
                busy.open();
                held.iter().for_each(|held| finished(name, held));
            }
            let (asks, wakes) = counted();
            let (asks, wakes) = (asks - asked, wakes - woke);
            println!(
                "{name}: {ONES} pairs in flight, signals {signals}: {asks} calls beside {wakes} waits"
            );
            assert!(asks <= 2 * wakes, "{name}: {asks} calls for {wakes} waits");
        }
        drop((work, event, target, arena, device));
    });
}

/// A command buffer that retires with no thread waiting for a place in its queue, and a signal seen
/// complete, submitted or set by the host with no host wait asleep, wake nothing; a wait for either
/// is woken.
#[test]
fn a_completion_wakes_no_thread_where_none_waits() {
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        let target = arena.buffer();
        let work = device.new_command_queue(1).expect("a queue");
        let event = shared_event(&device);
        let inner = Arc::clone(event.as_event().inner());
        let signals = |value| {
            let command_buffer = work.command_buffer().expect("a command buffer");
            fill(&command_buffer, &target, 1);
            (command_buffer.encode_signal_event(event.as_event(), value)).expect("a signal");
            command_buffer
        };
        for value in 1..=20 {
            let command_buffer = signals(2 * value);
            submitted(name, &device, &command_buffer);
            finished(name, &command_buffer);
            within(name, || event.signaled_value() == 2 * value);
            event.set_signaled_value(2 * value + 1);
        }
        let woken = (work.wakes_for_test(), inner.wakes_for_test());
        println!("{name}: 20 that retire, 40 values: {woken:?} wakes with nobody waiting");
        assert_eq!(woken, (0, 0), "{name}: wakes with nobody waiting");
        std::thread::scope(|threads| {
            let waited = threads.spawn(|| event.wait_until_signaled_value(100, PATIENCE));
            within(name, || inner.waits_for_test() == 1);
            event.set_signaled_value(100);
            let reached = waited.join().expect("no panic").expect("a wait");
            assert!(reached, "{name}: the event's value");
            let busy = Busy::new(&device);
            let held = signals(200);
            submitted(name, &device, &held);
            let placed = threads.spawn(|| work.command_buffer().map(drop));
            within(name, || work.waiting_for_test() == 1);
            busy.open();
            (placed.join().expect("no panic")).expect("a place");
            finished(name, &held);
        });
        assert!(
            work.wakes_for_test() == 1 && inner.wakes_for_test() >= 1,
            "{name}: woken"
        );
        drop((inner, work, event, target, arena, device));
    });
}

/// A thread that begins to wait as what it waits for comes is woken, or finds it: over many turns, a
/// place in a queue given back, and an event's value the host sets, at every moment of the other
/// thread's way to sleep. A wake that looked for waiters before the change, or a waiter counted after
/// its look, sleeps past one of them for good.
#[test]
fn a_wait_that_begins_as_its_wake_comes_ends() {
    const TURNS: u64 = 20_000;
    each_device(|name, _, device| {
        let work = device.new_command_queue(1).expect("a queue");
        let event = shared_event(&device);
        let (go, begins) = mpsc::channel::<u64>();
        let (ended, ends) = mpsc::channel();
        std::thread::scope(|threads| {
            let (work, event) = (&work, &event);
            threads.spawn(move || {
                for turn in begins {
                    let placed = work.command_buffer().expect("a command buffer");
                    let reached = event
                        .wait_until_signaled_value(turn, PATIENCE)
                        .expect("a wait");
                    if ended.send((placed, reached)).is_err() {
                        return;
                    }
                }
            });
            let mut held = Some(work.command_buffer().expect("a command buffer"));
            for turn in 1..=TURNS {
                go.send(turn).expect("the other thread");
                (0..turn % 512).for_each(|_| std::hint::spin_loop());
                drop(held.take());
                (0..turn % 509).for_each(|_| std::hint::spin_loop());
                event.set_signaled_value(turn);
                let Ok((placed, reached)) = ends.recv_timeout(2 * PATIENCE) else {
                    // Which wakes whoever waits for a place.
                    device.quiesce(PATIENCE);
                    panic!("{name}: turn {turn}: no place");
                };
                assert!(reached, "{name}: turn {turn}: the event's value");
                held = Some(placed);
            }
            drop((held, go));
        });
        drop((work, event, device));
    });
}

/// A loss ends the waits it leaves nothing to meet: a host wait for a value no signal gives, while a
/// signal of its event is pending, and a wait for the place of a queue the lost work holds.
#[test]
fn a_loss_ends_the_waits_asleep() {
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        let target = arena.buffer();
        let work = device.new_command_queue(1).expect("a queue");
        let event = shared_event(&device);
        let busy = Busy::new(&device);
        let held = work.command_buffer().expect("a command buffer");
        fill(&held, &target, 1);
        (held.encode_signal_event(event.as_event(), 1)).expect("a signal");
        submitted(name, &device, &held);
        let (ends, ended) = mpsc::channel();
        let (waited, says) = (event.clone(), ends.clone());
        let waits = std::thread::spawn(move || {
            let reached = waited.wait_until_signaled_value(2, PATIENCE);
            let _ = says.send(("a value", reached.is_ok_and(|reached| !reached)));
        });
        let queue = work.clone();
        let places = std::thread::spawn(move || {
            drop(queue.command_buffer());
            let _ = ends.send(("a place", true));
        });
        let inner = event.as_event().inner();
        within(name, || {
            inner.waits_for_test() == 1 && work.waiting_for_test() == 1
        });
        device.report_loss(crate::DeviceLoss {
            call: "vkQueuePresentKHR",
            result: ash::vk::Result::ERROR_DEVICE_LOST,
            fault: None,
        });
        busy.open();
        for _ in 0..2 {
            // Well before the value's own time limit.
            let (what, right) = (ended.recv_timeout(PATIENCE / 2))
                .unwrap_or_else(|_| panic!("{name}: a wait goes on past the loss"));
            assert!(right, "{name}: the wait for {what}");
        }
        waits.join().expect("no panic");
        places.join().expect("no panic");
        finished(name, &held);
        drop((held, busy, work, event, target, arena, device));
    });
}

/// With a fill in flight behind the gate, what only the host makes due waits for nothing of the
/// GPU's: a listener posted at a value the host already set, one whose value the host then sets,
/// and a command buffer with nothing for the GPU on an idle queue each run on a standby while
/// the gate still holds the fill, and the completion thread has not left its wait until the gate
/// opened. The fill's own handler then runs on whichever thread reads its completion first: a
/// standby looks again after a round that ran a handler, and may see it there.
#[test]
fn what_the_host_makes_due_runs_while_the_gpu_is_held() {
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        let target = arena.buffer();
        let (work, idle) = (queue(&device), queue(&device));
        let event = shared_event(&device);
        let (send, receive) = mpsc::channel();
        let busy = Busy::new(&device);
        let held = work.command_buffer().expect("a command buffer");
        fill(&held, &target, 1);
        let ran = send.clone();
        (held.add_completed_handler(move |_| {
            let _ = ran.send((0, thread_name()));
        }))
        .expect("a handler");
        submitted(name, &device, &held);
        within(name, || device.core().done.gpu_wait().is_some());
        let wakes = device.counters().event_reads().wakes;
        let heard = |value: u64| {
            let ran = send.clone();
            (event.notify_listener(value, move |value| {
                let _ = ran.send((value, thread_name()));
            }))
            .expect("a listener");
        };
        let next = |what: &str| {
            (receive.recv_timeout(PATIENCE))
                .unwrap_or_else(|_| panic!("{name}: {what} did not run while the GPU was held"))
        };
        let beside = |what: &str| {
            let (value, thread) = next(what);
            assert!(stands_by(&thread), "{name}: {what} on {thread}");
            value
        };
        event.set_signaled_value(1);
        heard(1);
        assert_eq!(beside("a listener"), 1, "{name}");
        heard(2);
        event.set_signaled_value(2);
        assert_eq!(beside("a listener"), 2, "{name}");
        let empty = idle.command_buffer().expect("a command buffer");
        let ran = send.clone();
        (empty.add_completed_handler(move |_| {
            let _ = ran.send((3, thread_name()));
        }))
        .expect("a handler");
        empty.commit().expect("a commit");
        assert_eq!(beside("a handler"), 3, "{name}");
        finished(name, &empty);
        assert!(!done(&held), "{name}: the gate still holds the fill");
        assert_eq!(
            device.counters().event_reads().wakes,
            wakes,
            "{name}: the completion thread left its wait"
        );
        busy.open();
        let (value, thread) = next("the held handler");
        assert_eq!(value, 0, "{name}");
        assert!(
            thread == COMPLETION || stands_by(&thread),
            "{name}: {thread}"
        );
        finished(name, &held);
        drop((held, empty, busy, work, idle, event, target, arena, device));
    });
}

/// The completion thread's GPU wait fails (the tests' stand-in, `Stands::fail_gpu_waits`) while the
/// host thread is about to run a round for a listener, having found that thread waiting
/// (`GateAt::HostRound`), and the round runs as the loss's report is read (`GateAt::LossReport`),
/// before the device answers the loss. The GPU completed the command buffer in flight, which the
/// round completes: none ends `DeviceLost` before `Device::loss` answers. A later one does, after.
#[test]
fn a_loss_is_answered_before_the_host_thread_ends_what_it_lost() {
    each_device(|name, _, device| {
        let core = device.core();
        let mut arena = Arena::new(&device);
        let target = arena.buffer();
        let queue = queue(&device);
        let waker = shared_event(&device);
        (waker.notify_listener(1, |_| ())).expect("a listener");
        let gate = |at| {
            let ((arrived, arrives), (go, goes)) = (mpsc::channel(), mpsc::channel::<()>());
            core.pool.gate(at, (arrived, goes));
            (arrives, go)
        };
        let [runs, later] = std::array::from_fn(|_| {
            let command_buffer = queue.command_buffer().expect("a command buffer");
            fill(&command_buffer, &target, 1);
            command_buffer
        });
        let (host, host_goes) = gate(GateAt::HostRound);
        let (report, report_goes) = gate(GateAt::LossReport);
        let busy = Busy::new(&device);
        submitted(name, &device, &runs);
        within(name, || core.done.gpu_wait().is_some());
        waker.set_signaled_value(1);
        (host.recv_timeout(PATIENCE))
            .unwrap_or_else(|_| panic!("{name}: the host thread at its gate"));
        core.stands.fail_gpu_waits.store(1, SeqCst);
        busy.open();
        (report.recv_timeout(PATIENCE))
            .unwrap_or_else(|_| panic!("{name}: the loss's report at its gate"));
        host_goes.send(()).expect("the host thread at its gate");
        within(name, || done(&runs));
        let seen = (runs.status(), runs.error(), device.loss().is_some());
        report_goes.send(()).expect("the report at its gate");
        assert_eq!(
            seen,
            (CommandBufferStatus::Completed, None, false),
            "{name}: as the loss's report was read, the command buffer the GPU completed (its \
             status, its error, whether the device answered a loss)"
        );
        within(name, || device.loss().is_some());
        later.commit().expect("a commit");
        finished(name, &later);
        assert_eq!(
            later.error(),
            Some(CommandBufferError::DeviceLost { in_flight: false }),
            "{name}"
        );
        println!("host thread: {name}: {seen:?} before {:?}", device.loss());
        drop((runs, later, busy, queue, waker, target, arena, device));
    });
}

/// A command buffer the gate holds on the GPU, and nothing committed after it: the runtime asks the
/// device whether it is lost by a submission of its own, and asks again, and a device that tells
/// its loss to such a call alone (the tests' stand-in, `Stands::lose_asks`) is lost by it with the
/// gate still closed. No ask is among the submissions counted, and none comes before 5 s with
/// nothing completed. Once the gate opens the command buffer ends `DeviceLost` in flight.
///
/// A device that runs the held work with the gate closed has nothing in flight to ask about, and
/// the test says so: Metal 4 ends a queue's wait for an event nothing signals after 4 s, with no
/// error (macOS 27.0.1 on an Apple M3 Max), and KosmicKrisp's timeline semaphores are such events.
#[test]
fn a_device_that_completes_nothing_is_asked_whether_it_is_lost() {
    each_device(|name, _, device| {
        let core = device.core();
        let mut arena = Arena::new(&device);
        let target = arena.buffer();
        let queue = queue(&device);
        let busy = Busy::new(&device);
        let held = queue.command_buffer().expect("a command buffer");
        fill(&held, &target, 1);
        let began = Instant::now();
        submitted(name, &device, &held);
        let before = device.counters().metrics();
        let asked = || device.counters().metrics().loss_asks > before.loss_asks;
        within("the first ask", || asked() || done(&held));
        let first = began.elapsed();
        if !asked() {
            return skipped(
                name,
                format_args!("ran the work behind a closed gate after {first:?}"),
            );
        }
        assert!(first >= Duration::from_secs(5), "{name}: after {first:?}");
        assert_eq!(device.loss(), None, "{name}: the ask went");
        core.stands.lose_asks.store(true, SeqCst);
        within("the loss the next ask meets", || device.loss().is_some());
        let lost = device.loss().map(|loss| (loss.call, loss.result));
        assert_eq!(
            lost,
            Some(("vkQueueSubmit2", ash::vk::Result::ERROR_DEVICE_LOST)),
            "{name}"
        );
        assert!(!done(&held), "{name}: the gate holds the fill");
        assert_eq!(
            device.counters().metrics().submissions,
            before.submissions,
            "{name}: no submission of the work's"
        );
        busy.open();
        finished(name, &held);
        assert_eq!(
            held.error(),
            Some(CommandBufferError::DeviceLost { in_flight: true }),
            "{name}"
        );
        println!("loss ask: {name}: the first after {first:?}, the loss at the next");
        drop((held, busy, queue, target, arena, device));
    });
}

/// For 11 s a command buffer behind a gate that opens after 400 ms, then the next, so one completes
/// every 400 ms and the completion thread waits on the GPU nearly all the time: the runtime never
/// asks the device whether it is lost.
#[test]
fn a_device_that_keeps_completing_work_is_never_asked_whether_it_is_lost() {
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        let target = arena.buffer();
        let queue = queue(&device);
        let (began, mut completed) = (Instant::now(), 0);
        while began.elapsed() < Duration::from_secs(11) {
            let busy = Busy::new(&device);
            let command_buffer = queue.command_buffer().expect("a command buffer");
            fill(&command_buffer, &target, 1);
            submitted(name, &device, &command_buffer);
            std::thread::sleep(Duration::from_millis(400));
            assert!(!done(&command_buffer), "{name}: the gate holds the fill");
            busy.open();
            finished(name, &command_buffer);
            completed += 1;
        }
        assert_eq!(device.counters().metrics().loss_asks, 0, "{name}");
        println!("loss ask: {name}: none in 11 s, {completed} command buffers completed");
        drop((queue, target, arena, device));
    });
}

/// What the handlers and listeners of a test ran, in their order, each with its thread, and whether
/// one began while another of its line ran: line 0 the listeners', each other a queue's.
#[derive(Default)]
struct Turns {
    ran: Mutex<Vec<(String, String)>>,
    running: [AtomicBool; 3],
    overlapped: AtomicBool,
}

impl Turns {
    /// From a handler or a listener of the line `line`: `what` begins, runs `body` and ends.
    fn turn(&self, line: usize, what: String, body: impl FnOnce()) {
        if self.running[line].swap(true, SeqCst) {
            self.overlapped.store(true, SeqCst);
        }
        crate::device::lock(&self.ran).push((what, thread_name()));
        body();
        self.running[line].store(false, SeqCst);
    }

    fn what(&self) -> Vec<String> {
        (crate::device::lock(&self.ran).iter())
            .map(|(what, _)| what.clone())
            .collect()
    }

    /// Where `what` came.
    fn at(&self, name: &str, what: &str) -> usize {
        (self.what().iter().position(|ran| ran == what))
            .unwrap_or_else(|| panic!("{name}: {what} did not run: {:?}", self.what()))
    }
}

/// A command buffer of `queue`, the `at`th, which fills `target`, with a completed handler in the
/// line `line`, and which signals `event` to 1 where there is one, with a listener on it.
fn turned(
    turns: &Arc<Turns>,
    (line, queue, target): (usize, &CommandQueue, &Buffer),
    at: usize,
    event: Option<&SharedEvent>,
    body: impl FnOnce() + Send + 'static,
) -> CommandBuffer {
    let command_buffer = queue.command_buffer().expect("a command buffer");
    fill(&command_buffer, target, 1);
    let ran = Arc::clone(turns);
    (command_buffer
        .add_completed_handler(move |_| ran.turn(line, format!("the handler of {at}"), body)))
    .expect("a handler");
    if let Some(event) = event {
        let ran = Arc::clone(turns);
        (event.notify_listener(1, move |_| {
            ran.turn(0, format!("the listener of {at}"), || ())
        }))
        .expect("a listener");
        (command_buffer.encode_signal_event(event.as_event(), 1)).expect("a signal");
    }
    command_buffer
}

/// Work due on several threads at one moment keeps each line's order, one at a time.
///
/// First with a standby inside a listener: behind the gate, command buffer 1, and 2 of another
/// queue, which signals an event with a listener; the host sets another event, whose listener holds
/// the standby as the gate opens. Both complete with their handlers run while it does, and 2's
/// listener runs once it returns.
///
/// Then 200 times with nothing held: 1 and 2 committed on one queue and 3 on another, and the
/// host's event set after them, each at once, so the threads meet as they may. No handler begins
/// while another of its queue runs, nor a listener while another does, and 1's handler runs before
/// 2's. How many ran on each thread is printed.
#[test]
fn what_is_due_on_several_threads_runs_one_at_a_time_in_each_line() {
    each_device(|name, _, device| {
        let core = device.core();
        let mut arena = Arena::new(&device);
        let target = arena.buffer();
        let (work, other) = (queue(&device), queue(&device));
        let kept = |turns: &Turns| {
            assert!(
                !turns.overlapped.load(SeqCst),
                "{name}: two of a line at once: {:?}",
                turns.what()
            );
        };

        // A standby inside a listener.
        let turns = Arc::new(Turns::default());
        let (signalled, set) = (shared_event(&device), shared_event(&device));
        let busy = Busy::new(&device);
        let first = turned(&turns, (1, &work, &target), 1, None, || ());
        let second = turned(&turns, (2, &other, &target), 2, Some(&signalled), || ());
        submitted(name, &device, &first);
        submitted(name, &device, &second);
        within(name, || core.done.gpu_wait().is_some());
        let (go, held) = mpsc::channel::<()>();
        let ran = Arc::clone(&turns);
        (set.notify_listener(1, move |_| {
            ran.turn(0, "the host's listener".to_owned(), || {
                let _ = held.recv_timeout(PATIENCE);
            });
        }))
        .expect("a listener");
        set.set_signaled_value(1);
        within(name, || turns.what() == ["the host's listener"]);
        busy.open();
        finished(name, &first);
        finished(name, &second);
        // Time for a thread that would run 2's listener to do so.
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(turns.what().len(), 3, "{name}: {:?}", turns.what());
        for handler in ["the handler of 1", "the handler of 2"] {
            turns.at(name, handler);
        }
        go.send(()).expect("the listener waits");
        within(name, || turns.what().len() == 4);
        assert_eq!(turns.at(name, "the listener of 2"), 3, "{name}");
        let thread = crate::device::lock(&turns.ran)[0].1.clone();
        assert!(stands_by(&thread), "{name}: the listener on {thread}");
        kept(&turns);

        // Nothing held.
        let mut beside = 0;
        for _ in 0..200 {
            let turns = Arc::new(Turns::default());
            let (signalled, set) = (shared_event(&device), shared_event(&device));
            let [one, two, three] = [
                turned(&turns, (1, &work, &target), 1, None, || ()),
                turned(&turns, (1, &work, &target), 2, Some(&signalled), || ()),
                turned(&turns, (2, &other, &target), 3, None, || ()),
            ];
            let ran = Arc::clone(&turns);
            (set.notify_listener(1, move |_| {
                ran.turn(0, "the host's listener".to_owned(), || ())
            }))
            .expect("a listener");
            for command_buffer in [&one, &two, &three] {
                command_buffer.commit().expect("a commit");
            }
            set.set_signaled_value(1);
            for command_buffer in [&two, &three] {
                finished(name, command_buffer);
            }
            within(name, || turns.what().len() == 5);
            kept(&turns);
            assert!(
                turns.at(name, "the handler of 1") < turns.at(name, "the handler of 2"),
                "{name}: {:?}",
                turns.what()
            );
            beside += (crate::device::lock(&turns.ran).iter())
                .filter(|(_, thread)| stands_by(thread))
                .count();
        }
        println!("{name}: {beside} of 1000 handlers and listeners ran on a standby");
        drop((first, second, busy, signalled, set, work, other));
        drop((target, arena, device));
    });
}

/// The device's last handle dropped in a listener on the host thread, with a command buffer in
/// flight whose completion waits for that round: the reaper tears the device down once the listener
/// returns, the command buffer completes with its handler run, both threads end, and every gauge
/// reads zero.
#[test]
fn the_last_handle_dropped_on_the_host_thread_ends_both_threads() {
    each_device(|name, instance, device| {
        let counters = device.counters();
        let work = queue(&device);
        let event = shared_event(&device);
        let busy = Busy::new(&device);
        let ran = Arc::new(AtomicBool::new(false));
        let command_buffer = work.command_buffer().expect("a command buffer");
        let handled = Arc::clone(&ran);
        (command_buffer.add_completed_handler(move |_| handled.store(true, SeqCst)))
            .expect("a handler");
        let signalled = shared_event(&device);
        (command_buffer.encode_signal_event(signalled.as_event(), 1)).expect("a signal");
        submitted(name, &device, &command_buffer);
        within(name, || device.core().done.gpu_wait().is_some());
        let (inside, entered) = mpsc::channel();
        let (go, held) = mpsc::channel::<()>();
        let handles = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&handles);
        let (waker, last) = (event.clone(), device);
        (event.notify_listener(1, move |_| {
            let _ = inside.send(thread_name());
            let _ = held.recv_timeout(PATIENCE);
            seen.store(last.handles(), SeqCst);
            drop(last);
        }))
        .expect("a listener");
        waker.set_signaled_value(1);
        assert_eq!(
            entered.recv_timeout(PATIENCE).as_deref(),
            Ok(HOST),
            "{name}: the listener's thread"
        );
        busy.open();
        drop((busy, work, signalled, waker, event));
        go.send(()).expect("the listener waits");
        assert!(
            instance.wait_until_devices_torn_down(PATIENCE),
            "{name}: torn down on the reaper"
        );
        assert_eq!(handles.load(SeqCst), 1, "{name}: the last handle");
        finished(name, &command_buffer);
        assert_eq!(command_buffer.error(), None, "{name}: it ran");
        assert!(ran.load(SeqCst), "{name}: its handler ran");
        assert_eq!(
            counters.gauges(),
            Gauges::default(),
            "{name}: every gauge zero, no thread's slot held"
        );
    });
}

/// On macOS a scheduled handler, a completed handler and a listener the host's value reaches while
/// the completion thread waits on the GPU, so the submit thread, the completion thread and the host
/// thread, each run at the user-initiated quality-of-service class.
#[cfg(target_os = "macos")]
#[test]
fn the_threads_that_run_handlers_have_the_user_initiated_class() {
    fn class() -> (String, u32) {
        let (mut class, mut priority) = (libc::qos_class_t::QOS_CLASS_UNSPECIFIED, 0);
        // SAFETY: the calling thread's handle is live, and both answers outlive the call.
        let read = unsafe {
            libc::pthread_get_qos_class_np(libc::pthread_self(), &mut class, &mut priority)
        };
        assert_eq!(read, 0, "the thread's class");
        (thread_name(), class as u32)
    }
    each_device(|name, _, device| {
        let queue = queue(&device);
        let (send, receive) = mpsc::channel();
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let says = send.clone();
        (command_buffer.add_scheduled_handler(move |_| {
            let _ = says.send(class());
        }))
        .expect("a scheduled handler");
        let says = send.clone();
        (command_buffer.add_completed_handler(move |_| {
            let _ = says.send(class());
        }))
        .expect("a completed handler");
        let mut arena = Arena::new(&device);
        let target = arena.buffer();
        fill(&command_buffer, &target, 1);
        let busy = Busy::new(&device);
        submitted(name, &device, &command_buffer);
        within(name, || device.core().done.gpu_wait().is_some());
        let event = shared_event(&device);
        (event.notify_listener(1, move |_| {
            let _ = send.send(class());
        }))
        .expect("a listener");
        event.set_signaled_value(1);
        let next = || receive.recv_timeout(PATIENCE).expect("a handler");
        let (scheduled, heard) = (next(), next());
        busy.open();
        let completed = next();
        finished(name, &command_buffer);
        let wanted = libc::qos_class_t::QOS_CLASS_USER_INITIATED as u32;
        for (thread, class) in [scheduled, heard, completed] {
            assert!(
                thread == COMPLETION || stands_by(&thread),
                "{name}: {thread}"
            );
            assert_eq!(class, wanted, "{name}: the class of {thread}");
        }
        println!("{name}: three handlers at the user-initiated class");
        drop((busy, event, command_buffer, queue, target, arena, device));
    });
}

/// A scheduled handler, a completed handler and a listener that panic each end there: the process's
/// panic hook runs on the runtime's own thread, by its name, the handlers after them run, both
/// waits for their command buffer return, and so do both for the next one.
#[test]
fn a_panicking_handler_ends_no_thread() {
    const MEANT: &str = "a panic this test means";
    let threads = Arc::new(Mutex::new(Vec::new()));
    let (hooked, before) = (Arc::clone(&threads), std::panic::take_hook());
    std::panic::set_hook(Box::new(move |info| {
        match info.payload().downcast_ref::<&str>() {
            Some(&MEANT) => lock(&hooked).push(thread_name()),
            _ => before(info),
        }
    }));
    each_device(|name, _, device| {
        /// The two waits' answers, asked on a thread of their own; None where one never returns.
        fn waits(command_buffer: &CommandBuffer) -> Option<[Result<(), Error>; 2]> {
            let (answers, answered) = mpsc::channel();
            let waited = command_buffer.clone();
            std::thread::spawn(move || {
                let scheduled = waited.wait_until_scheduled();
                let _ = answers.send([scheduled, waited.wait_until_completed()]);
            });
            answered.recv_timeout(PATIENCE).ok()
        }

        let queue = queue(&device);
        let event = shared_event(&device);
        let ran = Arc::new(Mutex::new(Vec::new()));
        let runs = |what: &'static str| {
            let ran = Arc::clone(&ran);
            move || lock(&ran).push(what)
        };
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let (scheduled, completed, heard) = (runs("scheduled"), runs("completed"), runs("heard"));
        (command_buffer.add_scheduled_handler(|_| std::panic::panic_any(MEANT)))
            .expect("a handler");
        (command_buffer.add_scheduled_handler(move |_| scheduled())).expect("a handler");
        (command_buffer.add_completed_handler(|_| std::panic::panic_any(MEANT)))
            .expect("a handler");
        (command_buffer.add_completed_handler(move |_| completed())).expect("a handler");
        (event.notify_listener(1, |_| std::panic::panic_any(MEANT))).expect("a listener");
        (event.notify_listener(2, move |_| heard())).expect("a listener");
        (command_buffer.encode_signal_event(event.as_event(), 1)).expect("a signal");
        command_buffer.commit().expect("a commit");
        let first = waits(&command_buffer);
        let next = queue.command_buffer().expect("a command buffer");
        (next.encode_signal_event(event.as_event(), 2)).expect("a signal");
        next.commit().expect("a commit");
        let second = waits(&next);
        let answers = [first, second];
        if !(answers.iter()).all(|both| matches!(both, Some([Ok(()), Ok(())]))) {
            // A thread these drops wait for has ended: kept, so the test ends.
            std::mem::forget((next, command_buffer, event, queue, device));
            panic!("{name}: the two waits of each command buffer: {answers:?}");
        }
        within(name, || lock(&ran).len() == 3);
        assert_eq!(
            *lock(&ran),
            ["scheduled", "completed", "heard"],
            "{name}: the handlers after them"
        );
        assert_eq!(
            (command_buffer.error(), next.error()),
            (None, None),
            "{name}"
        );
        let threads: Vec<_> = lock(&threads).drain(..).collect();
        println!("{name}: the hook ran on {threads:?}");
        assert_eq!(threads.len(), 3, "{name}: a hook for each panic");
        assert!(
            (threads.iter()).all(|thread| thread == COMPLETION || stands_by(thread)),
            "{name}: {threads:?}"
        );
    });
}

/// A wait for an idle device in a completed handler, begun with nothing in flight and held there by
/// the test's gate (`GateAt::Retired`) while another thread commits a command buffer: it is refused
/// with `WaitOnOwnThread`, as one begun after that commit is, never false at its timeout.
#[test]
fn a_wait_for_an_idle_device_in_a_handler_refuses_work_committed_during_it() {
    each_device(|name, _, device| {
        let (queue, event) = (queue(&device), shared_event(&device));
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let (answers, answered) = mpsc::channel();
        let waited = device.clone();
        (command_buffer.add_completed_handler(move |_| {
            let _ = answers.send(waited.wait_idle(Duration::from_secs(2)));
        }))
        .expect("a handler");
        let held = queue.command_buffer().expect("a command buffer");
        (held.encode_wait_for_event(event.as_event(), 1)).expect("a wait");
        let (arrives, arrived) = mpsc::channel();
        let (go, gate) = mpsc::channel();
        (device.core().pool).gate(GateAt::Retired, (arrives, gate));
        command_buffer.commit().expect("a commit");
        (arrived.recv_timeout(PATIENCE)).expect("the handler's wait begins");
        assert_eq!(device.core().pool.in_flight(), 0, "{name}: none in flight");
        held.commit().expect("a commit");
        go.send(()).expect("the wait is held");
        let answer = answered.recv_timeout(PATIENCE);
        event.set_signaled_value(1);
        finished(name, &held);
        assert!(
            matches!(answer, Ok(Err(Error::Refused(Refusal::WaitOnOwnThread)))),
            "{name}: {answer:?}"
        );
        drop((held, command_buffer, event, queue, device));
    });
}
