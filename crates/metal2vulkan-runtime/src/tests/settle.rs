//! What an import of host memory waits for before its memory is freed and its release runs
//! (`crate::settle`), under a device cfg on every device of the cfg's kind that imports host
//! memory: a completed submission begun after its making, the work's own or, where none followed
//! it, one of the runtime's.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::device::Core;
    use crate::memory::Release;
    use crate::tests::command::on_device::{each_device, finished, within, Busy};
    use crate::tests::devices_of_the_cfgs_kind;
    use crate::tests::import::on_device::{free, host_memory, releasing};
    use crate::tests::labels::Label;
    use crate::{
        Block, Buffer, CommandBuffer, CommandQueue, Device, DeviceLoss, DeviceOptions, MemoryClass,
    };
    use ash::vk;
    use std::alloc::Layout;
    use std::ptr::NonNull;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Weak};
    use std::thread;
    use std::time::Duration;

    /// How long a release that must wait is given to run too early.
    const EARLY: Duration = Duration::from_millis(100);

    /// The test's memory, which it frees once the release ran.
    type Mapping = (NonNull<u8>, Layout);

    /// The length of the tests' imports on `device`: 64 KiB, or the device's alignment where that
    /// is longer. None, printed, where it imports no host memory.
    fn length(test: &str, name: &str, device: &Device) -> Option<(u64, u64)> {
        let Some(&(_, alignment)) = device.core().imports.host.as_ref() else {
            println!("{test}: {name}: imports no host memory; not run");
            return None;
        };
        Some(((64u64 << 10).next_multiple_of(alignment), alignment))
    }

    /// An import of `len` new bytes, whose release is `release`.
    fn import(
        name: &str,
        device: &Device,
        (len, alignment): (u64, u64),
        release: Option<Release>,
    ) -> (Block, Mapping) {
        let (pointer, mapping) = host_memory(len, alignment);
        // SAFETY: the memory is the test's, allocated until it frees it after the release.
        let (block, _) = unsafe { device.import_host_memory(pointer, len, release) }
            .unwrap_or_else(|error| panic!("{name}: an import: {error}"));
        (block, mapping)
    }

    /// A command buffer committed on `queue` that fills `target`.
    fn filled(queue: &CommandQueue, target: &Buffer) -> CommandBuffer {
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
        encoder.fill_buffer(target, 0..4096, 0x5a).expect("a fill");
        encoder.end_encoding();
        command_buffer.commit().expect("a commit");
        command_buffer
    }

    fn settles(device: &Device) -> u64 {
        device.counters().metrics().import_settles
    }

    /// An import given back with no work on the device before it or after it: the runtime makes one
    /// submission of its own at the give-back, not counted among the work's, and the release runs
    /// on the block-maker thread, no later than the tests' patience, with nothing else submitted.
    #[test]
    fn every_device_settles_an_unused_import_at_its_give_back() {
        each_device(Label::SettleOwn, |name, _, device| {
            let Some(shape) = length("settle", name, &device) else {
                return;
            };
            let before = device.counters().metrics();
            for round in 1..=3 {
                let thread = Arc::new(AtomicBool::new(false));
                let ran = Arc::new(AtomicBool::new(false));
                let (on, set) = (Arc::clone(&thread), Arc::clone(&ran));
                let release: Release = Box::new(move || {
                    let current = thread::current();
                    on.store(
                        current.name().is_some_and(|name| name == "m2v-blocks"),
                        Ordering::SeqCst,
                    );
                    set.store(true, Ordering::SeqCst);
                });
                let (block, mapping) = import(name, &device, shape, Some(release));
                assert_eq!(
                    settles(&device),
                    round - 1,
                    "{name}: none before a give-back"
                );
                drop(block);
                within("the unused import's release", || ran.load(Ordering::SeqCst));
                assert!(
                    thread.load(Ordering::SeqCst),
                    "{name}: the release ran on another thread than the block-maker's"
                );
                assert_eq!(settles(&device), round, "{name}: one submission each");
                free(mapping);
            }
            let after = device.counters().metrics();
            assert_eq!(
                (after.submissions, after.runtime_command_buffers),
                (before.submissions, before.runtime_command_buffers),
                "{name}: none of the runtime's own counts as the work's"
            );
            println!("settle: {name}: 3 unused imports, one submission of the runtime's own each");
        });
    }

    /// An import given back while the queue holds work: made before a submission in flight, that
    /// submission settles it and the runtime makes none; made after it, the runtime's own is made
    /// at the give-back, and completes behind it. Neither release runs before the work in flight
    /// is let go, though nothing of it uses the imports.
    #[test]
    fn every_device_holds_an_unused_import_until_a_submission_after_its_making_completed() {
        each_device(Label::SettleHeldWork, |name, _, device| {
            let Some(shape) = length("settle behind work", name, &device) else {
                return;
            };
            let other = (device.take_block(MemoryClass::Shared, 4096)).expect("a Shared block");
            let target = (device.new_buffer(other.id, 0, 4096, None)).expect("a buffer");
            let queue = device.new_command_queue(4).expect("a queue");
            let (first_release, first_ran) = releasing();
            let (first, first_mapping) = import(name, &device, shape, first_release);
            let busy = Busy::new(&device);
            let before = device.counters().metrics().submissions;
            let work = filled(&queue, &target);
            within("the fill's submission", || {
                device.counters().metrics().submissions > before
            });
            drop(first);
            thread::sleep(EARLY);
            assert!(
                !first_ran.load(Ordering::SeqCst),
                "{name}: released before the submission after its making completed"
            );
            assert_eq!(
                settles(&device),
                0,
                "{name}: the work's submission settles it"
            );
            let (second_release, second_ran) = releasing();
            let (second, second_mapping) = import(name, &device, shape, second_release);
            drop(second);
            thread::sleep(EARLY);
            assert!(
                !second_ran.load(Ordering::SeqCst),
                "{name}: released before a submission after its making completed"
            );
            busy.open();
            within("both releases", || {
                first_ran.load(Ordering::SeqCst) && second_ran.load(Ordering::SeqCst)
            });
            finished(name, &work);
            assert_eq!(work.error(), None, "{name}");
            let metrics = device.counters().metrics();
            // The work in flight as the second was made never counts, whenever it completes.
            assert_eq!(
                metrics.import_settles, 1,
                "{name}: one of the runtime's own"
            );
            assert_eq!(
                (
                    metrics.imports_held,
                    metrics.imports_held_max,
                    metrics.imports_held_bytes_max
                ),
                (2, 2, 2 * shape.0),
                "{name}: both held, at once, and their bytes"
            );
            free(first_mapping);
            free(second_mapping);
            drop((busy, work, queue, target, other));
            println!("settle: {name}: held behind work in flight, one submission for the second");
        });
    }

    /// A submission follows an import by its `vkQueueSubmit2`, not by its commit: a command buffer
    /// committed before an import was made, held for an event's value and submitted after it, settles
    /// it. The runtime makes no submission of its own, and the release waits for that one.
    #[test]
    fn every_device_judges_a_submission_after_an_import_by_its_call_not_its_commit() {
        each_device(Label::SettleByCall, |name, _, device| {
            let Some(shape) = length("settle by call", name, &device) else {
                return;
            };
            let other = (device.take_block(MemoryClass::Shared, 4096)).expect("a Shared block");
            let target = (device.new_buffer(other.id, 0, 4096, None)).expect("a buffer");
            let queue = device.new_command_queue(4).expect("a queue");
            let event = device.new_shared_event().expect("a shared event");
            let submissions = || device.counters().metrics().submissions;
            let before = submissions();
            let work = queue.command_buffer().expect("a command buffer");
            (work.encode_wait_for_event(event.as_event(), 1)).expect("a wait");
            let mut encoder = work.blit_command_encoder().expect("an encoder");
            encoder.fill_buffer(&target, 0..4096, 0x5a).expect("a fill");
            encoder.end_encoding();
            work.commit().expect("a commit");
            let (release, ran) = releasing();
            let (block, mapping) = import(name, &device, shape, release);
            let busy = Busy::new(&device);
            assert_eq!(submissions(), before, "{name}: held for the event's value");
            event.set_signaled_value(1);
            within("the fill's submission", || submissions() > before);
            drop(block);
            thread::sleep(EARLY);
            assert!(
                !ran.load(Ordering::SeqCst),
                "{name}: released before the submission after its making completed"
            );
            busy.open();
            within("the release", || ran.load(Ordering::SeqCst));
            finished(name, &work);
            assert_eq!(work.error(), None, "{name}");
            assert_eq!(
                settles(&device),
                0,
                "{name}: the work's submission settles it"
            );
            free(mapping);
            drop((busy, work, event, queue, target, other));
            println!("settle: {name}: work committed before the import and submitted after it");
        });
    }

    /// Imports the GPU used take no submission of the runtime's own: 50 imports, each filled by a
    /// command buffer that completes, then given back, all released with none made.
    #[test]
    fn every_device_makes_no_submission_for_imports_its_work_used() {
        each_device(Label::SettleUsed, |name, _, device| {
            const IMPORTS: u64 = 50;
            let Some(shape) = length("settle used", name, &device) else {
                return;
            };
            let queue = device.new_command_queue(4).expect("a queue");
            let (submissions, start) = (device.counters().metrics().submissions, settles(&device));
            for _ in 0..IMPORTS {
                let (release, ran) = releasing();
                let (block, mapping) = import(name, &device, shape, release);
                let buffer = (device.new_buffer(block.id, 0, shape.0, None)).expect("a buffer");
                let work = filled(&queue, &buffer);
                finished(name, &work);
                assert_eq!(work.error(), None, "{name}");
                drop((work, buffer, block));
                within("a used import's release", || ran.load(Ordering::SeqCst));
                free(mapping);
            }
            assert_eq!(
                (
                    device.counters().metrics().submissions - submissions,
                    settles(&device) - start,
                    device.counters().metrics().imports_held
                ),
                (IMPORTS, 0, 0),
                "{name}: the work's submissions, the runtime's own, and the imports held"
            );
            println!("settle: {name}: {IMPORTS} used imports, no submission of the runtime's own");
        });
    }

    /// Bursts of unused imports. 64 made and then given back share the runtime's submission: at
    /// most 2 are made (the thread may meet the first while the others are still coming), one
    /// where the queue is held for them. Then 4,000 one after another, each given back at once,
    /// with nothing on the queue: what the device holds waiting does not grow with the count. The
    /// most held, of the imports and of their bytes, is printed.
    #[test]
    fn every_device_shares_a_submission_among_unused_imports_and_bounds_what_waits() {
        each_device(Label::SettleBurst, |name, _, device| {
            const SHARED: u64 = 64;
            const BURST: u64 = 4_000;
            let Some(shape) = length("settle burst", name, &device) else {
                return;
            };
            let counters = device.counters();
            let ran = Arc::new(AtomicU64::new(0));
            let release = || -> Option<Release> {
                let ran = Arc::clone(&ran);
                Some(Box::new(move || {
                    ran.fetch_add(1, Ordering::SeqCst);
                }))
            };
            let made: Vec<_> = (0..SHARED)
                .map(|_| import(name, &device, shape, release()))
                .collect();
            let (blocks, mappings): (Vec<_>, Vec<_>) = made.into_iter().unzip();
            drop(blocks);
            within("the shared releases", || {
                ran.load(Ordering::SeqCst) == SHARED
            });
            assert_eq!(settles(&device), 1, "{name}: {SHARED} imports share one");
            let metrics = counters.metrics();
            // One given back after the submission completed is not held.
            let (held, most) = (metrics.imports_held, metrics.imports_held_max);
            assert!(
                1 <= most && most <= held && held <= SHARED,
                "{name}: {held} held, at most {most} at once"
            );
            assert_eq!(metrics.imports_held_bytes_max, most * shape.0, "{name}");
            mappings.into_iter().for_each(free);

            ran.store(0, Ordering::SeqCst);
            let (pointer, mapping) = host_memory(shape.0, shape.1);
            let mut halfway = 0;
            for index in 0..BURST {
                // SAFETY: the memory is the test's, allocated until it frees it after the last
                // release; it is imported many times at once, and nothing reads or writes it.
                let (block, _) = unsafe { device.import_host_memory(pointer, shape.0, release()) }
                    .unwrap_or_else(|error| panic!("{name}: import {index}: {error}"));
                drop(block);
                if index == BURST / 2 {
                    halfway = counters.metrics().imports_held_max;
                }
            }
            within("the burst's releases", || {
                ran.load(Ordering::SeqCst) == BURST
            });
            free(mapping);
            let metrics = counters.metrics();
            println!(
                "settle: {name}: {BURST} unused imports of {} bytes one after another: at most {} \
                 held at once ({halfway} in the first half), {} bytes, {} submissions of the \
                 runtime's own",
                shape.0,
                metrics.imports_held_max,
                metrics.imports_held_bytes_max,
                metrics.import_settles - 1
            );
            let gauges = counters.gauges();
            assert_eq!(
                (
                    gauges.imports,
                    gauges.releases_waiting,
                    gauges.unfreed_bytes
                ),
                (0, 0, 0),
                "{name}: nothing is left"
            );
        });
    }

    /// Where the runtime's own submission fails for want of memory, the import is held, and the
    /// block-maker thread makes the submission again: the release runs once that one completed.
    #[test]
    fn every_device_settles_an_unused_import_again_after_a_submission_short_of_memory() {
        each_device(Label::SettleRefused, |name, _, device| {
            let Some(shape) = length("settle refused", name, &device) else {
                return;
            };
            let fails = &device.core().stands.fail_submits;
            fails.store(3, Ordering::Relaxed);
            let (release, ran) = releasing();
            let (block, mapping) = import(name, &device, shape, release);
            drop(block);
            within("the release", || ran.load(Ordering::SeqCst));
            assert_eq!(
                (fails.load(Ordering::Relaxed), settles(&device)),
                (0, 1),
                "{name}: the submissions left to fail, and those that settled the import"
            );
            free(mapping);
            println!("settle: {name}: settled by the fourth submission, three short of memory");
        });
    }

    /// As [`every_device_settles_an_unused_import_again_after_a_submission_short_of_memory`], for
    /// an import left to a quiesce, on the calling thread; and at the device's drop, where every
    /// submission fails so, the release runs all the same.
    #[test]
    fn every_device_ends_with_its_imports_settled_again_where_memory_was_short() {
        each_device(Label::SettleRefusedAtTheEnd, |name, instance, device| {
            let Some(shape) = length("settle refused at the end", name, &device) else {
                return;
            };
            let (ran, mappings) = left_waiting(name, &device, shape);
            let fails = &device.core().stands.fail_submits;
            let before = settles(&device);
            fails.store(3, Ordering::Relaxed);
            assert!(device.quiesce(Duration::from_secs(30)), "{name}: a quiesce");
            assert!(ran.load(Ordering::SeqCst), "{name}: the release ran");
            assert_eq!(
                (fails.load(Ordering::Relaxed), settles(&device) - before),
                (0, 1),
                "{name}: the submissions left to fail, and those that settled the import"
            );
            mappings.into_iter().for_each(free);
            drop(device);

            let (_, physical) = (devices_of_the_cfgs_kind(instance).into_iter())
                .find(|(each, _)| each == name)
                .unwrap_or_else(|| panic!("{name}: the device again"));
            let device = Device::new(&physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (ran, mappings) = left_waiting(name, &device, shape);
            (device.core().stands.fail_submits).store(u32::MAX, Ordering::Relaxed);
            drop(device);
            assert!(
                ran.load(Ordering::SeqCst),
                "{name}: the release had not run as the drop returned"
            );
            mappings.into_iter().for_each(free);
            println!("settle: {name}: settled again at a quiesce, and given up at a drop");
        });
    }

    /// A lost device gives an unused import back at once, with no submission of the runtime's own,
    /// though work it never finished is on the queue.
    #[test]
    fn every_device_releases_an_unused_import_of_a_lost_device_at_once() {
        each_device(Label::SettleLost, |name, _, device| {
            let Some(shape) = length("settle lost", name, &device) else {
                return;
            };
            let (release, ran) = releasing();
            let (block, mapping) = import(name, &device, shape, release);
            device.report_loss(DeviceLoss {
                call: "vkQueuePresentKHR",
                result: vk::Result::ERROR_DEVICE_LOST,
                fault: None,
            });
            drop(block);
            within("the release", || ran.load(Ordering::SeqCst));
            assert_eq!(settles(&device), 0, "{name}");
            free(mapping);
            println!("settle: {name}: released at once on a lost device");
        });
    }

    /// Gives back two unused imports: the first's release keeps the block-maker thread until the
    /// device tells it to stop, so the second is still waiting as the thread ends. Returns the
    /// second's flag and both memories.
    fn left_waiting(
        name: &str,
        device: &Device,
        shape: (u64, u64),
    ) -> (Arc<AtomicBool>, [Mapping; 2]) {
        let core: Weak<Core> = Arc::downgrade(device.core());
        let entered = Arc::new(AtomicBool::new(false));
        let enter = Arc::clone(&entered);
        let holding: Release = Box::new(move || {
            enter.store(true, Ordering::SeqCst);
            within("the device's stop", || {
                core.upgrade().is_none_or(|core| core.pool.stopped())
            });
        });
        let (first, first_mapping) = import(name, device, shape, Some(holding));
        drop(first);
        within("the first release", || entered.load(Ordering::SeqCst));
        let (release, ran) = releasing();
        let (second, second_mapping) = import(name, device, shape, release);
        drop(second);
        (ran, [first_mapping, second_mapping])
    }

    /// `Device::quiesce` runs the release of an unused import the block-maker thread left, on the
    /// calling thread, while the device's handle is still out.
    #[test]
    fn every_device_quiesces_with_every_unused_import_released() {
        each_device(Label::SettleQuiesce, |name, _, device| {
            let Some(shape) = length("settle quiesce", name, &device) else {
                return;
            };
            let (ran, mappings) = left_waiting(name, &device, shape);
            assert!(device.quiesce(Duration::from_secs(30)), "{name}: a quiesce");
            assert!(
                ran.load(Ordering::SeqCst),
                "{name}: the release had not run as the quiesce returned"
            );
            let gauges = device.counters().gauges();
            assert_eq!(
                (
                    gauges.imports,
                    gauges.releases_waiting,
                    gauges.unfreed_bytes
                ),
                (0, 0, 0),
                "{name}"
            );
            mappings.into_iter().for_each(free);
            println!("settle: {name}: every release ran before the quiesce returned");
        });
    }

    /// The drop of the device's last handle returns with every unused import's release run.
    #[test]
    fn every_device_drops_with_every_unused_import_released() {
        each_device(Label::SettleDrop, |name, _, device| {
            let Some(shape) = length("settle drop", name, &device) else {
                return;
            };
            let (ran, mappings) = left_waiting(name, &device, shape);
            drop(device);
            assert!(
                ran.load(Ordering::SeqCst),
                "{name}: the release had not run as the drop returned"
            );
            mappings.into_iter().for_each(free);
            println!("settle: {name}: every release ran before the drop returned");
        });
    }

    /// Pages of the test's own that its release gives back to the system.
    struct Pages {
        at: NonNull<u8>,
        /// The length `munmap` takes.
        #[cfg(unix)]
        len: usize,
    }

    // SAFETY: the pages are plain memory, which one thread at a time holds.
    unsafe impl Send for Pages {}

    #[cfg(windows)]
    impl Pages {
        fn new(len: usize) -> Pages {
            #[link(name = "kernel32")]
            extern "system" {
                fn VirtualAlloc(
                    at: *mut std::ffi::c_void,
                    len: usize,
                    kind: u32,
                    protect: u32,
                ) -> *mut std::ffi::c_void;
            }
            const COMMIT_RESERVE: u32 = 0x3000;
            const READWRITE: u32 = 4;
            // SAFETY: a new allocation, at an address the system takes.
            let pages =
                unsafe { VirtualAlloc(std::ptr::null_mut(), len, COMMIT_RESERVE, READWRITE) };
            let at = NonNull::new(pages.cast()).expect("pages");
            Pages { at }
        }

        fn unmap(self) {
            #[link(name = "kernel32")]
            extern "system" {
                fn VirtualFree(at: *mut std::ffi::c_void, len: usize, kind: u32) -> i32;
            }
            const RELEASE: u32 = 0x8000;
            // SAFETY: the allocation `new` made, which nothing uses any more.
            let freed = unsafe { VirtualFree(self.at.as_ptr().cast(), 0, RELEASE) };
            assert_ne!(freed, 0, "the pages' free");
        }
    }

    #[cfg(unix)]
    impl Pages {
        fn new(len: usize) -> Pages {
            let (access, kind) = (
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            );
            // SAFETY: a new mapping, at an address the system takes.
            let pages = unsafe { libc::mmap(std::ptr::null_mut(), len, access, kind, -1, 0) };
            assert_ne!(pages, libc::MAP_FAILED, "pages");
            let at = NonNull::new(pages.cast()).expect("pages");
            Pages { at, len }
        }

        fn unmap(self) {
            // SAFETY: the mapping `new` made, which nothing uses any more.
            let unmapped = unsafe { libc::munmap(self.at.as_ptr().cast(), self.len) };
            assert_eq!(unmapped, 0, "the pages' unmap");
        }
    }

    /// `count` unused imports of `len` bytes whose release gives their pages back to the system, each
    /// followed by a submission of work, and one more submission behind the last: the device is not
    /// lost. Where `load` is given, a command buffer that fills it is in flight as each import is
    /// made and given back.
    fn unmapped(name: &str, device: &Device, count: u32, len: usize, load: Option<&Buffer>) {
        let other = (device.take_block(MemoryClass::Shared, 4096)).expect("a Shared block");
        let target = (device.new_buffer(other.id, 0, 4096, None)).expect("a buffer");
        let queue = device.new_command_queue(4).expect("a queue");
        let work = |after: &str| {
            let work = filled(&queue, &target);
            finished(name, &work);
            assert_eq!(work.error(), None, "{name}: the work {after}");
        };
        work("before the first import");
        for index in 0..count {
            let loaded = load.map(|load| {
                let before = device.counters().metrics().submissions;
                let loaded = queue.command_buffer().expect("a command buffer");
                let mut encoder = loaded.blit_command_encoder().expect("an encoder");
                for value in 0..4 {
                    (encoder.fill_buffer(load, 0..load.length(), value)).expect("a fill");
                }
                encoder.end_encoding();
                loaded.commit().expect("a commit");
                within("the load's submission", || {
                    device.counters().metrics().submissions > before
                });
                loaded
            });
            let pages = Pages::new(len);
            let pointer = pages.at;
            let ran = Arc::new(AtomicBool::new(false));
            let set = Arc::clone(&ran);
            let release: Release = Box::new(move || {
                pages.unmap();
                set.store(true, Ordering::SeqCst);
            });
            // SAFETY: the pages are the test's, mapped until the release unmaps them.
            let made = unsafe { device.import_host_memory(pointer, len as u64, Some(release)) };
            let (block, _) = made.unwrap_or_else(|error| panic!("{name}: import {index}: {error}"));
            drop(block);
            within("the release", || ran.load(Ordering::SeqCst));
            work(&format!("after unused import {index} of {len} bytes"));
            if let Some(loaded) = loaded {
                finished(name, &loaded);
                assert_eq!(loaded.error(), None, "{name}: the load at import {index}");
            }
        }
        // A driver may signal what it was given as complete once its device is lost, and answer the
        // loss at the submission behind it.
        work("behind the last import's");
    }

    /// Unused imports, their pages gone in the release, on a device with nothing in flight: 200 of
    /// 64 KiB and 40 of 48 MiB, no loss.
    #[test]
    fn every_device_survives_unused_imports_whose_pages_go_in_the_release() {
        each_device(Label::SettleUnmapped, |name, _, device| {
            if length("settle unmapped", name, &device).is_none() {
                return;
            }
            unmapped(name, &device, 200, 64 << 10, None);
            unmapped(name, &device, 40, 48 << 20, None);
            println!("settle: {name}: 240 unused imports, their pages unmapped, no loss");
        });
    }

    /// The same, 60 imports of 64 KiB, with work in flight as each is made and given back. Intel's
    /// driver for Windows (101.2140, a UHD Graphics 630) loses the device among them where the
    /// release runs as soon as `vkFreeMemory` returned.
    #[test]
    fn every_device_survives_unused_imports_whose_pages_go_behind_work_in_flight() {
        each_device(Label::SettleUnmappedBusy, |name, _, device| {
            const LOAD: u64 = 16 << 20;
            if length("settle unmapped behind work", name, &device).is_none() {
                return;
            }
            let block = (device.take_block(MemoryClass::Private, LOAD)).expect("a Private block");
            let load = (device.new_buffer(block.id, 0, LOAD, None)).expect("a buffer");
            unmapped(name, &device, 60, 64 << 10, Some(&load));
            drop((load, block));
            println!("settle: {name}: 60 unused imports behind work in flight, no loss");
        });
    }
}
