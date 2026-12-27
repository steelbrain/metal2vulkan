//! Handlers that do not return (`crate::complete`'s lines), under a device cfg on every device of
//! the cfg's kind: a scheduled or a completed handler that stays holds back its own queue's
//! scheduled and completed handlers alone, and a listener that stays the other listeners alone; a
//! submitted handler, on the submit thread, is in no such line, comes before its command buffer's
//! completed ones, commits, and is refused what it would wait for; as many as the
//! completion side has threads but one may stay at once, and past that nothing completes until one
//! returns; the device's last handle dropped while a handler stays waits for it; handlers of several
//! queues that block at random run each queue's in order, one at a time; one handed over as its
//! queue's line ends is not lost; a wait returns once its queue's line ended, so that line holds back
//! nothing committed after it; a program with nothing to hold back wakes no thread to watch its
//! handlers; a wait inside a handler for what the completion side does has a standby lead at once;
//! one for the GPU alone needs no round; and a scheduled handler runs while the thread that
//! retires what completed is inside the driver.

use crate::complete::COMPLETION_THREADS;
use crate::counters::os_thread_id;
use crate::memory::GateAt;
use crate::tests::command::on_device::{
    each_device, fill, finished, shared_event, within, word, Arena, PATIENCE,
};
use crate::tests::completion_threads::done;
use crate::tests::devices_of_the_cfgs_kind;
use crate::tests::surface::on_device::exports;
use crate::{
    CommandBuffer, CommandBufferStatus, CommandQueue, Device, DeviceOptions, Error, ExportHandle,
    Gauges, HostBytes, IndexClass, PixelFormat, Refusal, Region, TextureDescriptor, TextureType,
};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

/// How long a test looks for what must not come.
const NOT_COMING: Duration = Duration::from_millis(200);

/// The kind of a handler in its queue's line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Scheduled,
    Completed,
}

const KINDS: [Kind; 2] = [Kind::Scheduled, Kind::Completed];

fn queue(device: &Device) -> CommandQueue {
    device.new_command_queue(64).expect("a queue")
}

/// Adds `handler` to `command_buffer` as one of `kind`.
fn add(
    command_buffer: &CommandBuffer,
    kind: Kind,
    handler: impl FnOnce(&CommandBuffer) + Send + 'static,
) {
    match kind {
        Kind::Scheduled => command_buffer.add_scheduled_handler(handler),
        Kind::Completed => command_buffer.add_completed_handler(handler),
    }
    .expect("a handler");
}

/// A gate at `at` ([`GateAt`]): what tells that a thread arrived, and what lets it go.
fn gate(device: &Device, at: GateAt) -> (mpsc::Receiver<()>, mpsc::Sender<()>) {
    let ((arrived, arrives), (go, goes)) = (mpsc::channel(), mpsc::channel());
    device.core().pool.gate(at, (arrived, goes));
    (arrives, go)
}

/// A handler that stays until it is let go, or [`PATIENCE`] is over.
struct Stays {
    entered: mpsc::Receiver<()>,
    release: mpsc::Sender<()>,
}

impl Stays {
    /// The handler's body, and what the test holds of it.
    fn new() -> (Stays, impl FnOnce() + Send + 'static) {
        let ((enters, entered), (release, goes)) = (mpsc::channel(), mpsc::channel::<()>());
        let body = move || {
            let _ = enters.send(());
            let _ = goes.recv_timeout(PATIENCE);
        };
        (Stays { entered, release }, body)
    }

    /// Commits `command_buffer` with such a handler of `kind`, and returns once it is inside.
    fn commit(command_buffer: &CommandBuffer, kind: Kind) -> Stays {
        let (stays, body) = Stays::new();
        add(command_buffer, kind, move |_| body());
        command_buffer.commit().expect("a commit");
        stays.inside();
        stays
    }

    fn inside(&self) {
        (self.entered.recv_timeout(PATIENCE)).expect("the handler that stays is inside");
    }

    fn let_go(self) {
        self.release.send(()).expect("the handler still stays");
    }
}

/// While a handler of each kind stays, the queue's later command buffer runs on the GPU and stays
/// `Committed` with no handler run, and four command buffers of another queue, one after another,
/// complete with each of their handlers. Let go, the queue's handlers run in its order.
#[test]
fn a_handler_that_stays_holds_back_its_own_queue_alone() {
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        for kind in KINDS {
            let (blocked, other) = (queue(&device), queue(&device));
            let [target, beside] = [(); 2].map(|()| arena.buffer());
            let ran = Arc::new(Mutex::new(Vec::new()));
            let logs = |command_buffer: &CommandBuffer, word: &'static str| {
                for kind in KINDS {
                    let ran = ran.clone();
                    add(command_buffer, kind, move |_| {
                        ran.lock().expect("the log").push((word, kind));
                    });
                }
            };
            let first = blocked.command_buffer().expect("a command buffer");
            fill(&first, &beside, 1);
            let stays = Stays::commit(&first, kind);
            let later = blocked.command_buffer().expect("a command buffer");
            fill(&later, &target, 7);
            logs(&later, "later");
            later.commit().expect("a commit");
            within("the later command buffer's work", || word(&target) == 7);
            for at in 0..4 {
                let command_buffer = other.command_buffer().expect("a command buffer");
                fill(&command_buffer, &beside, at);
                logs(&command_buffer, "other");
                command_buffer.commit().expect("a commit");
                finished(name, &command_buffer);
            }
            std::thread::sleep(NOT_COMING);
            assert_eq!(
                later.status(),
                CommandBufferStatus::Committed,
                "{name}: {kind:?}: behind the handler that stays"
            );
            let of = |word: &str| -> Vec<Kind> {
                let ran = ran.lock().expect("the log");
                let ran = ran.iter().filter(|(of, _)| *of == word);
                ran.map(|&(_, kind)| kind).collect()
            };
            assert_eq!(of("other"), KINDS.repeat(4), "{name}: {kind:?}");
            assert_eq!(of("later"), [], "{name}: {kind:?}");
            stays.let_go();
            finished(name, &later);
            assert_eq!(of("later"), KINDS, "{name}: {kind:?}");
            assert!(done(&first), "{name}: {kind:?}");
        }
    });
}

/// While a handler of each kind stays, the submitted handler of the queue's next command buffer
/// runs, and that of an empty one behind it: the submit thread runs them, in no line.
#[test]
fn a_submitted_handler_runs_beside_a_handler_that_stays() {
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        let (target, beside) = (arena.buffer(), arena.buffer());
        for kind in KINDS {
            let work = queue(&device);
            let first = work.command_buffer().expect("a command buffer");
            fill(&first, &beside, 1);
            let stays = Stays::commit(&first, kind);
            let (tells, told) = mpsc::channel();
            let later = [false, true].map(|empty| {
                let command_buffer = work.command_buffer().expect("a command buffer");
                if !empty {
                    fill(&command_buffer, &target, 7);
                }
                let tells = tells.clone();
                (command_buffer.add_submitted_handler(move |own| {
                    let _ = tells.send((empty, own.status()));
                }))
                .expect("a handler");
                command_buffer.commit().expect("a commit");
                command_buffer
            });
            for empty in [false, true] {
                assert_eq!(
                    told.recv_timeout(PATIENCE),
                    Ok((empty, CommandBufferStatus::Committed)),
                    "{name}: {kind:?}: beside the handler that stays"
                );
            }
            stays.let_go();
            for command_buffer in &later {
                finished(name, command_buffer);
            }
            assert!(done(&first), "{name}: {kind:?}");
        }
    });
}

/// 300 command buffers of two queues, committed in bursts, one in three empty: the submitted
/// handlers of each run once, in the order added, before its completed one.
#[test]
fn a_submitted_handler_runs_before_the_completed_ones() {
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        let (target, queues) = (arena.buffer(), [(); 2].map(|()| queue(&device)));
        for burst in 0..50 {
            let committed: Vec<_> = (0..6)
                .map(|at: usize| {
                    let command_buffer = queues[at % 2].command_buffer().expect("a command buffer");
                    if at % 3 != 2 {
                        fill(&command_buffer, &target, at as u32);
                    }
                    let ran = Arc::new(Mutex::new(Vec::new()));
                    let logs = |word: &'static str| {
                        let ran = ran.clone();
                        move |_: &CommandBuffer| ran.lock().expect("the log").push(word)
                    };
                    let added = [
                        command_buffer.add_submitted_handler(logs("first")),
                        command_buffer.add_completed_handler(logs("completed")),
                        command_buffer.add_submitted_handler(logs("second")),
                    ];
                    assert!(added.iter().all(Result::is_ok), "{name}: {added:?}");
                    command_buffer.commit().expect("a commit");
                    (command_buffer, ran)
                })
                .collect();
            for (at, (command_buffer, ran)) in committed.iter().enumerate() {
                finished(name, command_buffer);
                let ran = ran.lock().expect("the log");
                assert_eq!(
                    *ran,
                    ["first", "second", "completed"],
                    "{name}: {burst} {at}"
                );
            }
        }
    });
}

/// A submitted handler commits to its own queue and to another, whose copy sees what its command
/// buffer wrote, and gives a texture its bytes; a handler of one of those commits again.
#[test]
fn a_submitted_handler_commits() {
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        let [written, read, own, last] = [(); 4].map(|()| arena.buffer());
        let texture = device
            .new_texture_for_views(&TextureDescriptor::new(
                TextureType::Type2D,
                PixelFormat::RGBA8Unorm,
                1,
                1,
            ))
            .expect("a texture");
        let (writer, reader) = (queue(&device), queue(&device));
        for empty in [false, true] {
            let first = writer.command_buffer().expect("a command buffer");
            let before = writer.command_buffer().expect("a command buffer");
            let word_of = 0x5a5a_0001 + u32::from(empty);
            fill(if empty { &before } else { &first }, &written, word_of);
            if empty {
                before.commit().expect("a commit");
            }
            let (tells, told) = mpsc::channel();
            let given = (writer.clone(), reader.clone(), texture.clone());
            let buffers = (written.clone(), read.clone(), own.clone(), last.clone());
            (first.add_submitted_handler(move |_| {
                let (writer, reader, texture) = given;
                let (written, read, own, last) = buffers;
                let copy = reader.command_buffer().expect("a command buffer");
                let mut blit = copy.blit_command_encoder().expect("an encoder");
                (blit.copy_from_buffer_to_buffer(&written, 0, &read, 0, 256)).expect("a copy");
                blit.end_encoding();
                let next = writer.command_buffer().expect("a command buffer");
                fill(&next, &own, word_of);
                let again = tells.clone();
                (copy.add_submitted_handler(move |_| {
                    let then = writer.command_buffer().expect("a command buffer");
                    fill(&then, &last, word_of);
                    let committed = then.commit();
                    let _ = again.send((then, committed));
                }))
                .expect("a handler");
                let region = Region {
                    origin: [0; 3],
                    size: [1; 3],
                };
                let bytes = word_of.to_le_bytes();
                (texture.replace_region(region, 0, 0, HostBytes::from(&bytes[..]), 4, 4))
                    .expect("its bytes");
                for command_buffer in [copy, next] {
                    let committed = command_buffer.commit();
                    let _ = tells.send((command_buffer, committed));
                }
            }))
            .expect("a handler");
            first.commit().expect("a commit");
            for _ in 0..3 {
                let (command_buffer, committed) =
                    (told.recv_timeout(PATIENCE)).expect("a commit of a handler's");
                assert_eq!(committed.ok(), Some(()), "{name}: empty {empty}");
                finished(name, &command_buffer);
                assert_eq!(command_buffer.error(), None, "{name}: empty {empty}");
            }
            finished(name, &first);
            let words = [&read, &own, &last].map(word);
            assert_eq!(words, [word_of; 3], "{name}: empty {empty}");
            let mut bytes = [0; 4];
            let region = Region {
                origin: [0; 3],
                size: [1; 3],
            };
            (texture.get_bytes(&mut bytes, 4, 4, region, 0, 0)).expect("its bytes");
            assert_eq!(bytes, word_of.to_le_bytes(), "{name}: empty {empty}");
        }
    });
}

/// In a submitted handler each call that would wait is refused at once, whichever queue it waits
/// for, and one with nothing to wait for answers.
#[test]
fn a_wait_in_a_submitted_handler_is_refused() {
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        let target = arena.buffer();
        let texture = device
            .new_texture_for_views(&TextureDescriptor::new(
                TextureType::Type2D,
                PixelFormat::RGBA8Unorm,
                1,
                1,
            ))
            .expect("a texture");
        let (work, other, full) = (
            queue(&device),
            queue(&device),
            device.new_command_queue(1).expect("a queue"),
        );
        let taken = full.command_buffer().expect("a command buffer");
        let event = shared_event(&device);
        event.set_signaled_value(1);
        let ran = other.command_buffer().expect("a command buffer");
        fill(&ran, &target, 1);
        ran.commit().expect("a commit");
        finished(name, &ran);
        for empty in [false, true] {
            let command_buffer = work.command_buffer().expect("a command buffer");
            if !empty {
                fill(&command_buffer, &target, 2);
            }
            let (answers, answered) = mpsc::channel();
            let (device_in, event_in, ran_in) = (device.clone(), event.clone(), ran.clone());
            let (other_in, full_in, texture_in) = (other.clone(), full.clone(), texture.clone());
            (command_buffer.add_submitted_handler(move |own| {
                let beside = other_in.command_buffer().expect("a command buffer");
                let mut bytes = [0; 4];
                let region = Region {
                    origin: [0; 3],
                    size: [1; 3],
                };
                let signaled = |value, timeout| {
                    (event_in.wait_until_signaled_value(value, timeout)).map(|met| met as u8)
                };
                let done = |answer: Result<(), Error>| answer.map(|()| 2);
                let _ = answers.send([
                    ("its own", done(own.wait_until_completed())),
                    ("one enqueued", done(beside.wait_until_scheduled())),
                    ("another's commit", done(beside.commit())),
                    ("another's", done(beside.wait_until_completed())),
                    ("a place", full_in.command_buffer().map(|_| 2)),
                    ("idle", (device_in.wait_idle(PATIENCE)).map(u8::from)),
                    ("the copies", done(device_in.settle_managed_copies())),
                    ("a value", signaled(2, PATIENCE)),
                    (
                        "a readback",
                        done(texture_in.get_bytes(&mut bytes, 4, 4, region, 0, 0)),
                    ),
                    ("one completed", done(ran_in.wait_until_completed())),
                    ("one scheduled", done(ran_in.wait_until_scheduled())),
                    ("a value met", signaled(1, PATIENCE)),
                    ("a value, no time", signaled(2, Duration::ZERO)),
                ]);
            }))
            .expect("a handler");
            command_buffer.commit().expect("a commit");
            let answers = answered.recv_timeout(PATIENCE).expect("the answers");
            for (at, (call, answer)) in answers.iter().enumerate() {
                let refused = matches!(answer, Err(Error::Refused(Refusal::WaitOnOwnThread)));
                let expected = match at {
                    2 | 9 | 10 => Some(2),
                    11 => Some(1),
                    12 => Some(0),
                    _ => None,
                };
                let met = match expected {
                    Some(expected) => matches!(answer, Ok(got) if *got == expected),
                    None => refused,
                };
                assert!(met, "{name}: empty {empty}: {call}: {answer:?}");
            }
            finished(name, &command_buffer);
        }
        drop(taken);
    });
}

/// A device ends behind a submitted handler of its own: one that quiesces it is told false at once,
/// and one that drops its last handle returns before the teardown, which the reaper runs.
#[test]
fn a_device_ends_behind_its_submitted_handler() {
    for quiesces in [true, false] {
        each_device(|name, _, device| {
            let counters = device.counters();
            let command_buffer = queue(&device).command_buffer().expect("a command buffer");
            let (answers, answered) = mpsc::channel();
            let (go, goes) = mpsc::channel::<()>();
            let held = device.clone();
            (command_buffer.add_submitted_handler(move |_| {
                let _ = goes.recv_timeout(PATIENCE);
                let answer = quiesces.then(|| held.quiesce(PATIENCE * 10));
                drop(held);
                let _ = answers.send(answer);
            }))
            .expect("a handler");
            command_buffer.commit().expect("a commit");
            if quiesces {
                go.send(()).expect("the handler waits");
                assert_eq!(answered.recv_timeout(PATIENCE), Ok(Some(false)), "{name}");
                finished(name, &command_buffer);
                drop((command_buffer, device));
            } else {
                drop((command_buffer, device));
                go.send(()).expect("the handler waits");
                assert_eq!(answered.recv_timeout(PATIENCE), Ok(None), "{name}");
            }
            within("the teardown", || counters.gauges() == Gauges::default());
        });
    }
}

/// A command buffer's scheduled handler runs where the handler before it, which held its queue's
/// line, returns at the moment the submit thread hands it over (`GateAt::Telling`).
#[test]
fn a_scheduled_handler_handed_over_as_its_queue_s_line_ends_runs() {
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        let (target, work) = (arena.buffer(), queue(&device));
        let first = work.command_buffer().expect("a command buffer");
        fill(&first, &target, 1);
        let stays = Stays::commit(&first, Kind::Completed);
        let next = work.command_buffer().expect("a command buffer");
        fill(&next, &target, 2);
        let (ran, runs) = mpsc::channel();
        add(&next, Kind::Scheduled, move |_| {
            let _ = ran.send(());
        });
        let ((arrived, arrives), (go, goes)) = (mpsc::channel(), mpsc::channel());
        (device.core().pool).gate(GateAt::Telling, (arrived, goes));
        next.commit().expect("a commit");
        (arrives.recv_timeout(PATIENCE)).expect("the submit thread at its gate");
        stays.let_go();
        within("the line's end", || !first.queue().in_line.load(SeqCst));
        go.send(()).expect("the submit thread at its gate");
        (runs.recv_timeout(PATIENCE)).unwrap_or_else(|_| panic!("{name}: its handler was dropped"));
        finished(name, &next);
        finished(name, &first);
    });
}

/// Once a wait for a command buffer returned, its handlers hold back nothing its queue is given
/// next, whichever thread ran them and however long that takes to come back: held where its handler
/// returned (`GateAt::Returned`), the wait does not return before it is let go, or, where it does,
/// another queue's command buffer that waited on the GPU for the next one reads that one `Completed`
/// in its handler. So after a completed handler and its `wait_until_completed`, and after a scheduled
/// one and its `wait_until_scheduled`. The handler waits for a third queue's work, so another thread
/// leads by then and takes what comes due while its own is held.
#[test]
fn a_wait_returns_once_its_queue_s_line_ended() {
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        let (target, aside) = (arena.buffer(), arena.buffer());
        for kind in [Kind::Completed, Kind::Scheduled] {
            let (work, other, third) = (queue(&device), queue(&device), queue(&device));
            let beside = third.command_buffer().expect("a command buffer");
            fill(&beside, &aside, 1);
            let first = work.command_buffer().expect("a command buffer");
            fill(&first, &target, 1);
            add(&first, kind, move |_| {
                beside.commit().expect("a commit in a handler");
                (beside.wait_until_completed()).expect("a wait for another queue's");
            });
            let (arrives, go) = gate(&device, GateAt::Returned);
            first.commit().expect("a commit");
            (arrives.recv_timeout(PATIENCE)).expect("the thread whose handler returned");
            let (says, returned) = mpsc::channel();
            let waits = first.clone();
            let waiter = std::thread::spawn(move || {
                let waited = match kind {
                    Kind::Scheduled => waits.wait_until_scheduled(),
                    _ => waits.wait_until_completed(),
                };
                let _ = says.send(waited.is_ok());
            });
            // Let go now where the wait stands behind the thread, else once the pair ran.
            let early = returned.recv_timeout(NOT_COMING).is_ok();
            let mut go = Some(go);
            if !early {
                let _ = go.take().expect("not let go yet").send(());
                assert_eq!(
                    returned.recv_timeout(PATIENCE),
                    Ok(true),
                    "{name}: {kind:?}"
                );
            }
            let event = device.new_event().expect("an event");
            let next = work.command_buffer().expect("a command buffer");
            fill(&next, &target, 2);
            (next.encode_signal_event(&event, 1)).expect("a signal");
            let waited = other.command_buffer().expect("a command buffer");
            (waited.encode_wait_for_event(&event, 1)).expect("a wait");
            fill(&waited, &target, 3);
            let (reads, read) = mpsc::channel();
            let signaller = next.clone();
            add(&waited, Kind::Completed, move |_| {
                let _ = reads.send(signaller.status());
            });
            next.commit().expect("a commit");
            waited.commit().expect("a commit");
            let status = read.recv_timeout(PATIENCE);
            if let Some(go) = go {
                let _ = go.send(());
            }
            waiter.join().expect("the waiter");
            finished(name, &next);
            finished(name, &waited);
            assert_eq!(
                status,
                Ok(CommandBufferStatus::Completed),
                "{name}: {kind:?}: the signaller, as the waiter's handler reads it; the wait \
                 returned beside the thread that ran the handler: {early}"
            );
            assert!(
                !early,
                "{name}: {kind:?}: the wait returned before the line ended"
            );
        }
    });
}

/// While a listener stays, command buffers complete with their handlers and another listener whose
/// value is reached does not run; let go, it runs.
#[test]
fn a_listener_that_stays_holds_back_the_other_listeners_alone() {
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        let (target, work) = (arena.buffer(), queue(&device));
        let events = [(); 2].map(|()| shared_event(&device));
        let (stays, body) = Stays::new();
        (events[0].notify_listener(1, move |_| body())).expect("a listener");
        let heard = Arc::new(AtomicBool::new(false));
        let hears = heard.clone();
        (events[1].notify_listener(1, move |_| hears.store(true, SeqCst))).expect("a listener");
        events[0].set_signaled_value(1);
        stays.inside();
        events[1].set_signaled_value(1);
        for at in 0..4 {
            let command_buffer = work.command_buffer().expect("a command buffer");
            fill(&command_buffer, &target, at);
            add(&command_buffer, Kind::Scheduled, |_| ());
            add(&command_buffer, Kind::Completed, |_| ());
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
        }
        std::thread::sleep(NOT_COMING);
        assert!(!heard.load(SeqCst), "{name}: beside the one that stays");
        stays.let_go();
        within("the other listener", || heard.load(SeqCst));
    });
}

/// Handlers of 63 queues stay, one of each kind in turn, and another queue's command buffer
/// completes; with a 64th that stays it does not until one of them returns. Once all have, every
/// command buffer completes, the threads started for them end, and `Gauges::threads` lists the ones
/// left.
#[test]
fn as_many_handlers_stay_as_there_are_threads_but_one() {
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        let (target, work) = (arena.buffer(), queue(&device));
        assert_eq!(threads(&device), 2, "{name}: as it is made");
        let commits = |queue: &CommandQueue| {
            let command_buffer = queue.command_buffer().expect("a command buffer");
            fill(&command_buffer, &target, 1);
            command_buffer
        };
        let blocks = |at: usize| {
            let command_buffer = commits(&queue(&device));
            let stays = Stays::commit(&command_buffer, KINDS[at % KINDS.len()]);
            (command_buffer, stays)
        };
        let most = COMPLETION_THREADS as usize;
        let mut held: Vec<_> = (0..most - 1).map(blocks).collect();
        let beside = commits(&work);
        beside.commit().expect("a commit");
        finished(name, &beside);
        assert_eq!(threads(&device), u64::from(COMPLETION_THREADS), "{name}");
        held.push(blocks(most - 1));
        let behind = commits(&work);
        behind.commit().expect("a commit");
        std::thread::sleep(NOT_COMING);
        assert!(!done(&behind), "{name}: past the most threads");
        let (first, stays) = held.swap_remove(0);
        stays.let_go();
        finished(name, &behind);
        finished(name, &first);
        for (command_buffer, stays) in held {
            stays.let_go();
            finished(name, &command_buffer);
        }
        within("the threads to end", || threads(&device) == 2);
        // Whichever of the threads are left, `Gauges::threads` lists them, though it has slots for few
        // of those there were.
        let listed = || device.counters().gauges().threads;
        within("the slots of those left", || {
            listed().iter().filter(|&&id| id != 0).count() == 6
        });
        // A slot is cleared before its thread can be gone, so an id listed whose thread the system
        // no longer has is listed no more. Each is asked for by itself: a reading of the whole
        // directory leaves out threads that live where others end meanwhile.
        let gone = |id: u64| !std::path::Path::new(&format!("/proc/self/task/{id}")).exists();
        if cfg!(target_os = "linux") {
            for id in (listed().into_iter()).filter(|&id| id != 0 && gone(id)) {
                let after = listed();
                assert!(
                    !after.contains(&id),
                    "{name}: {after:?} lists {id}, a thread that ended"
                );
            }
        }
    });
}

/// A thread of the completion side that found every slot of `Gauges::threads` held as it started,
/// and joins the side only once a thread with a slot has left it, takes that slot.
#[test]
fn a_thread_that_joins_behind_one_that_left_is_listed() {
    each_device(|name, _, device| {
        let (core, counters) = (device.core(), device.counters());
        let listed = || counters.gauges().threads;
        let full = listed();
        if full.contains(&0) {
            // An OS whose thread ids the runtime does not read.
            return assert_eq!(full, [0; 6], "{name}: a slot free as the device is made");
        }
        // Counted as the side's, as every thread of it is ahead of its start.
        let start = |body: Box<dyn FnOnce() + Send>| {
            assert!(core.done.one_more(&counters), "{name}: one more");
            crate::device::start(std::thread::Builder::new(), &counters, body).expect("a thread")
        };
        let ((joins, joined), (go, goes)) = (mpsc::channel(), mpsc::channel::<()>());
        let (side, counts) = (Arc::clone(core), counters.clone());
        let late = start(Box::new(move || {
            let _ = goes.recv_timeout(PATIENCE);
            side.done.joins(&counts);
            let _ = joins.send(os_thread_id());
            let _ = goes.recv_timeout(PATIENCE);
            side.done.leaves(&counts);
        }));
        // The one that leaves has the slot of a thread of the device's, which takes it again below.
        let (side, counts) = (Arc::clone(core), counters.clone());
        let leaver = start(Box::new(move || {
            counts.slot_of(full[0], os_thread_id());
            side.done.leaves(&counts);
        }));
        leaver.join().expect("the thread that leaves");
        go.send(()).expect("the late thread waits");
        let id = joined.recv_timeout(PATIENCE).expect("it joined");
        let after = listed();
        go.send(()).expect("the late thread waits");
        late.join().expect("the late thread");
        counters.slot_of(0, full[0]);
        assert!(
            after.contains(&id),
            "{name}: {after:?} leaves out {id}, which stays"
        );
        assert_eq!(listed(), full, "{name}: the device's own again");
    });
}

/// A new device has its two threads of the completion side counted as it is given to the program,
/// whether or not the system has run either yet, so gauges read then and later are equal while
/// nothing is asked of the device.
#[test]
fn a_new_device_counts_its_two_completion_threads_at_once() {
    let instance = crate::tests::validation::instance(&[]);
    for (name, physical) in &devices_of_the_cfgs_kind(&instance) {
        for _ in 0..8 {
            let device = Device::new(physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_eq!(threads(&device), 2, "{name}");
        }
    }
}

/// The threads of the completion side of `device`.
fn threads(device: &Device) -> u64 {
    device.counters().gauges().completion_threads
}

/// The device's last handle dropped on the test's thread while a handler of each kind stays, and
/// while a listener does: the drop returns once the handler has, and every gauge reads zero.
#[test]
fn a_device_dropped_with_a_handler_that_stays_waits_for_it() {
    const HELD: Duration = Duration::from_millis(300);
    for kind in KINDS.map(Some).into_iter().chain([None]) {
        each_device(|name, _, device| {
            let counters = device.counters();
            let stays = match kind {
                Some(kind) => {
                    let command_buffer = queue(&device).command_buffer().expect("a buffer");
                    Stays::commit(&command_buffer, kind)
                }
                None => {
                    let event = shared_event(&device);
                    let (stays, body) = Stays::new();
                    (event.notify_listener(1, move |_| body())).expect("a listener");
                    event.set_signaled_value(1);
                    stays.inside();
                    stays
                }
            };
            let began = Instant::now();
            let lets_go = std::thread::spawn(move || {
                std::thread::sleep(HELD);
                stays.let_go();
            });
            drop(device);
            let took = began.elapsed();
            lets_go.join().expect("the handler was let go");
            assert!(took >= HELD, "{name}: {kind:?}: the drop took {took:?}");
            within("the teardown", || counters.gauges() == Gauges::default());
        });
    }
}

/// 200 rounds of six queues, each committing two command buffers of two handlers that block for
/// 0 to 25 ms by a fixed sequence: every queue's handlers run in its order, never two at once, a
/// wait returns after its command buffer's handlers, and nothing is left: the threads are those
/// there were, and the gauges of rounds 100 and 200 are the same.
#[test]
fn handlers_that_block_at_random_run_each_queue_s_in_order() {
    const QUEUES: usize = 6;
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        let queues: Vec<_> = (0..QUEUES)
            .map(|_| (queue(&device), arena.buffer(), Ran::default()))
            .collect();
        let mut random = 0x9e37_79b9_u32;
        let mut settled = Vec::new();
        for round in 0..200 {
            let mut committed = Vec::new();
            for buffer in 0..2 {
                for (queue, target, ran) in &queues {
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    fill(&command_buffer, target, round);
                    let mut ends = 0;
                    for (at, kind) in KINDS.into_iter().enumerate() {
                        random ^= random << 13;
                        random ^= random >> 17;
                        random ^= random << 5;
                        // One in eight blocks, for up to two and a half of the standby's waits.
                        let nanos = u64::from(random >> 3) % 25_000_000;
                        let blocks = Duration::from_nanos(nanos * u64::from(random % 8 == 0));
                        let place =
                            (buffer * KINDS.len() + at) + (round as usize * 2 * KINDS.len());
                        ends = place + 1;
                        let ran = ran.clone();
                        add(&command_buffer, kind, move |_| ran.inside(place, blocks));
                    }
                    command_buffer.commit().expect("a commit");
                    committed.push((command_buffer, ran.clone(), ends));
                }
            }
            for (command_buffer, ran, ends) in &committed {
                command_buffer.wait_until_completed().expect("a wait");
                assert_eq!(command_buffer.error(), None, "{name}: round {round}");
                assert!(ran.completed.load(SeqCst) >= *ends, "{name}: round {round}");
            }
            drop(committed);
            if round % 100 == 99 {
                within("the threads to end", || threads(&device) == 2);
                let gauges = device.counters().gauges();
                settled.push([
                    gauges.command_buffers,
                    gauges.events,
                    gauges.releases_waiting,
                ]);
            }
        }
        for (.., ran) in &queues {
            assert_eq!(
                ran.wrong.load(SeqCst),
                0,
                "{name}: handlers out of order or at once"
            );
        }
        assert_eq!(settled[0], settled[1], "{name}: rounds 100 and 200");
    });
}

/// What one queue's handlers saw.
#[derive(Clone, Default)]
struct Ran {
    inside: Arc<AtomicBool>,
    completed: Arc<AtomicUsize>,
    wrong: Arc<AtomicUsize>,
}

impl Ran {
    /// The queue's handler of place `place`, which blocks for `blocks`. The scheduled handler
    /// of a command buffer may run before or after the completed handler of the one before
    /// it, so a place counts as wrong where it is one a command buffer apart.
    fn inside(&self, place: usize, blocks: Duration) {
        if self.inside.swap(true, SeqCst) {
            self.wrong.fetch_add(1, SeqCst);
        }
        if !blocks.is_zero() {
            std::thread::sleep(blocks);
        }
        let ran = self.completed.fetch_add(1, SeqCst);
        if ran.abs_diff(place) > KINDS.len() {
            self.wrong.fetch_add(1, SeqCst);
        }
        self.inside.store(false, SeqCst);
    }
}

/// A program that commits one command buffer with a completed handler at a time and waits for it
/// has nothing to hold back: no standby is woken to watch a handler, however long it takes.
#[test]
fn a_handler_with_nothing_behind_it_is_not_watched() {
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        let (target, work) = (arena.buffer(), queue(&device));
        for at in 0..20 {
            let command_buffer = work.command_buffer().expect("a command buffer");
            fill(&command_buffer, &target, at);
            add(&command_buffer, Kind::Completed, |_| {
                std::thread::sleep(Duration::from_millis(1));
            });
            command_buffer.commit().expect("a commit");
            command_buffer.wait_until_completed().expect("a wait");
            // The wait returns a moment before the thread leaves the handler's place.
            within("the handler's end", || !device.core().done.inside_one());
        }
        assert_eq!(device.core().done.watches(), 0, "{name}");
    });
}

/// A completed handler that commits a command buffer of another queue and waits for it is back
/// though no standby would lead for it staying inside (`Done::stays`: ten minutes here in the place
/// of `complete::STAYS`): it gives the lead up as its wait begins. One of its own queue it commits signals an
/// event whose wait inside the handler ends too, though that command buffer completes only once the
/// handler returned.
#[test]
fn a_wait_inside_a_handler_gives_the_lead_up_at_once() {
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        let (target, beside) = (arena.buffer(), arena.buffer());
        let (work, other) = (queue(&device), queue(&device));
        let never = 10 * 60 * 1000;
        (device.core().done.stays).store(never, std::sync::atomic::Ordering::Relaxed);
        for at in 1..=20 {
            let command_buffer = work.command_buffer().expect("a command buffer");
            fill(&command_buffer, &target, at);
            let next = work.command_buffer().expect("a command buffer");
            let event = shared_event(&device);
            (next.encode_signal_event(event.as_event(), 1)).expect("a signal");
            let waited = other.command_buffer().expect("a command buffer");
            fill(&waited, &beside, at);
            let (says, said) = mpsc::channel();
            let inside = next.clone();
            add(&command_buffer, Kind::Completed, move |_| {
                waited.commit().expect("a commit in a handler");
                (waited.wait_until_completed()).expect("a wait for another queue's");
                inside.commit().expect("a commit in a handler");
                let signalled = event.wait_until_signaled_value(1, PATIENCE);
                let _ = says.send((signalled, inside.status()));
            });
            command_buffer.commit().expect("a commit");
            let (signalled, status) =
                (said.recv_timeout(PATIENCE)).expect("the handler's waits end");
            assert_eq!(signalled.ok(), Some(true), "{name}: its own queue's signal");
            assert_eq!(status, CommandBufferStatus::Committed, "{name}: behind it");
            finished(name, &next);
        }
        assert_eq!((word(&target), word(&beside)), (20, 20), "{name}");
    });
}

/// The thread that takes a completed command buffer reads its timestamps from the driver, which may
/// answer late: lavapipe waits for the whole device to be idle first. Held there, before the read,
/// another queue's scheduled handler runs all the same; what that command buffer's own completion
/// makes due comes only behind the handlers of the one being read.
#[test]
fn a_scheduled_handler_waits_for_no_read_from_the_driver() {
    each_device(|name, _, device| {
        let mut arena = Arena::new(&device);
        let (target, beside) = (arena.buffer(), arena.buffer());
        let (read, other) = (queue(&device), queue(&device));
        let log = Arc::new(Mutex::new(Vec::new()));
        let logs = |command_buffer: &CommandBuffer, kind: Kind, word: &'static str| {
            let log = log.clone();
            add(command_buffer, kind, move |_| {
                log.lock().expect("the log").push(word);
            });
        };
        let (arrived, goes) = gate(&device, GateAt::Reading);
        let first = read.command_buffer().expect("a command buffer");
        fill(&first, &target, 3);
        logs(&first, Kind::Completed, "first completed");
        first.commit().expect("a commit");
        (arrived.recv_timeout(PATIENCE)).expect("the thread at its read");
        for at in 0..2 {
            let later = other.command_buffer().expect("a command buffer");
            fill(&later, &beside, at + 1);
            logs(&later, Kind::Scheduled, "scheduled");
            logs(&later, Kind::Completed, "later completed");
            later.commit().expect("a commit");
            within("a scheduled handler beside a read", || {
                log.lock().expect("the log").len() == at as usize + 1
            });
            assert_eq!(later.status(), CommandBufferStatus::Scheduled, "{name}");
        }
        within("the later command buffers' work", || word(&beside) == 2);
        std::thread::sleep(NOT_COMING);
        assert_eq!(
            first.status(),
            CommandBufferStatus::Scheduled,
            "{name}: held"
        );
        goes.send(()).expect("the thread waits there");
        within("every handler", || log.lock().expect("the log").len() == 5);
        let told = ["scheduled"; 2].into_iter().chain(["first completed"]);
        let all: Vec<_> = told.chain(["later completed"; 2]).collect();
        assert_eq!(*log.lock().expect("the log"), all, "{name}: in their order");
        finished(name, &first);
    });
}

/// A handler that makes an exported block and waits until it is the other API's to write, and makes a
/// texture, writes its bytes and reads them back, needs nothing of the completion side: each call
/// returns while the handler itself holds every round back.
#[test]
fn a_handler_s_wait_for_the_gpu_needs_no_round() {
    each_device(|name, _, device| {
        let handle = ExportHandle::ALL
            .into_iter()
            .find(|&handle| exports(&device, handle));
        let _grant = (device.grant_indices(IndexClass::Texture, 1, 1)).expect("an index");
        let work = queue(&device);
        let command_buffer = work.command_buffer().expect("a command buffer");
        let (says, said) = mpsc::channel();
        let inside = device.clone();
        add(&command_buffer, Kind::Completed, move |_| {
            let rounds = inside.core().done.hold_rounds();
            if let Some(handle) = handle {
                let (block, _export) =
                    (inside.new_exported_block(handle, 1 << 16)).expect("a block");
                block.wait_until_ready().expect("its making's end");
            }
            let texture =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 4, 4);
            let texture = inside.new_texture(&texture, Some(1)).expect("a texture");
            let whole = Region {
                origin: [0; 3],
                size: [4, 4, 1],
            };
            let (wrote, mut read) = ([0x5a_u8; 64], [0_u8; 64]);
            (texture.replace_region(whole, 0, 0, HostBytes::from(&wrote[..]), 16, 64))
                .expect("a write");
            (texture.get_bytes(&mut read, 16, 64, whole, 0, 0)).expect("a read");
            drop(rounds);
            let _ = says.send(read == wrote);
        });
        command_buffer.commit().expect("a commit");
        let read = said.recv_timeout(PATIENCE);
        assert_eq!(
            read,
            Ok(true),
            "{name}: the handler's calls return, the bytes read"
        );
        println!("{name}: exported as {handle:?}");
        finished(name, &command_buffer);
    });
}
