//! When the block-maker thread frees what was given back (`crate::memory::run`), under a device
//! cfg on every device of the cfg's kind that imports host memory: at a moment no submit is near
//! (`SubmitCalls::moment`), so while a command buffer records nothing goes, and at its submit's
//! end, or its drop uncommitted, it does; past the bound in time, in bytes or in count at any
//! moment; and at once in the consumer's call, for an allocation that met the device's count, and
//! as the device goes. What a call at the count never frees: idle memory of the pool's, where it is
//! an import, whose caller may hold the lock its `unmap` takes.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::memory::GateAt;
    use crate::tests::allocation_retries::{holds, idle};
    use crate::tests::command::on_device::{
        each_device, finished, stocked, within, Busy, PATIENCE,
    };
    use crate::tests::import::on_device::{free, host_memory, releasing};
    use crate::tests::skips::skipped;
    use crate::{
        Block, Buffer, CommandBuffer, CommandQueue, Device, Error, Gauges, Limit, MemoryClass,
    };
    use std::alloc::Layout;
    use std::ptr::NonNull;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{mpsc, Arc};

    /// The bound in time, in bytes and in count (`MOMENT_NANOS`, `MOMENT_BYTES` and
    /// `MOMENT_PIECES` of `crate::memory`).
    const SECOND: u64 = 1_000_000_000;
    const BYTES: u64 = 64 << 20;
    const PIECES: usize = 32;

    /// An import of the test's memory, and whether its release ran.
    struct Import {
        block: Option<Block>,
        ran: Arc<AtomicBool>,
        memory: (NonNull<u8>, Layout),
    }

    impl Import {
        fn new(device: &Device, len: u64) -> Import {
            Import::made(device, len).expect("an import")
        }

        fn made(device: &Device, len: u64) -> Result<Import, Error> {
            let (_, alignment) = *device.core().imports.host.as_ref().expect("host imports");
            let (pointer, memory) = host_memory(len, alignment);
            let (release, ran) = releasing();
            // SAFETY: the memory is the test's, allocated until its release ran, or the import was
            // refused.
            let made = unsafe { device.import_host_memory(pointer, len, release) };
            let block = match made {
                Ok((block, _)) => block,
                Err(error) => {
                    free(memory);
                    return Err(error);
                }
            };
            Ok(Import {
                block: Some(block),
                ran,
                memory,
            })
        }

        fn give_back(&mut self) {
            drop(self.block.take());
        }

        fn released(&self) -> bool {
            self.ran.load(Ordering::SeqCst)
        }
    }

    impl Drop for Import {
        fn drop(&mut self) {
            // Left allocated where a failed test leaves the import: the device may still use it.
            if self.released() {
                free(self.memory);
            }
        }
    }

    /// What a test submits: fills of a buffer of the pool's.
    struct Fills {
        queue: CommandQueue,
        target: Buffer,
        _block: Block,
    }

    impl Fills {
        fn new(device: &Device) -> Fills {
            let block = (device.take_block(MemoryClass::Shared, 4096)).expect("a Shared block");
            let target = (device.new_buffer(block.id, 0, 4096, None)).expect("a buffer");
            Fills {
                queue: device.new_command_queue(4).expect("a queue"),
                target,
                _block: block,
            }
        }

        /// A command buffer that recorded a fill, not committed.
        fn recorded(&self) -> CommandBuffer {
            let command_buffer = self.queue.command_buffer().expect("a command buffer");
            let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
            encoder
                .fill_buffer(&self.target, 0..4096, 0x5a)
                .expect("a fill");
            encoder.end_encoding();
            command_buffer
        }

        /// A submission that follows every import made so far, completed.
        fn settle(&self, name: &str) {
            let work = self.recorded();
            work.commit().expect("a commit");
            finished(name, &work);
        }
    }

    /// Whether `device` imports host memory, said where it does not, and the length of a small
    /// import on it.
    fn small(name: &str, device: &Device) -> Option<u64> {
        let Some(&(_, alignment)) = device.core().imports.host.as_ref() else {
            skipped(name, "imports no host memory");
            return None;
        };
        Some((64u64 << 10).next_multiple_of(alignment))
    }

    /// Two imports given back while a command buffer records stay, whatever passes the block-maker
    /// thread makes, and go once it is committed and submitted, without the bound's help; one given
    /// back beside another recording goes as that is dropped uncommitted. The commit's submission
    /// meets none of the frees.
    #[test]
    fn a_free_of_an_import_waits_for_the_submit_of_what_records() {
        each_device(|name, _, device| {
            let Some(len) = small(name, &device) else {
                return;
            };
            let (pool, counters) = (&device.core().pool, device.counters());
            let fills = Fills::new(&device);
            let mut imports: Vec<Import> = (0..3).map(|_| Import::new(&device, len)).collect();
            fills.settle(name);
            let clock = pool.hold_idle_clock();
            let before = counters.metrics();
            let work = fills.recorded();
            imports[0].give_back();
            imports[1].give_back();
            for _ in 0..3 {
                pool.await_pass();
            }
            assert!(
                !imports[0].released() && !imports[1].released(),
                "{name}: freed while a command buffer recorded"
            );
            assert_eq!(counters.gauges().unfreed_bytes, 2 * len, "{name}");
            work.commit().expect("a commit");
            within("both releases behind the submit", || {
                imports[0].released() && imports[1].released()
            });
            let dropped = fills.recorded();
            imports[2].give_back();
            pool.await_pass();
            assert!(!imports[2].released(), "{name}: freed beside a recording");
            drop(dropped);
            within("the release behind the drop", || imports[2].released());
            pool.await_pass();
            let after = counters.metrics();
            assert_eq!(
                (
                    after.submissions_during_frees - before.submissions_during_frees,
                    after.frees_past_moment - before.frees_past_moment,
                    counters.gauges().unfreed_bytes,
                ),
                (0, 0, 0),
                "{name}: submissions that met a free, frees at no moment, bytes left"
            );
            finished(name, &work);
            drop(clock);
            println!("moments: {name}: 3 frees, each behind a submit or a drop");
        });
    }

    /// A program that always has a command buffer recording: an import given back stays for a
    /// second and goes then; and of 68 MiB given back at once, what lies past 64 MiB goes at once.
    #[test]
    fn a_free_of_an_import_waits_no_longer_than_its_bounds() {
        each_device(|name, _, device| {
            let Some(len) = small(name, &device) else {
                return;
            };
            let (pool, counters) = (&device.core().pool, device.counters());
            let fills = Fills::new(&device);
            let mut one = Import::new(&device, len);
            const PART: u64 = 4 << 20;
            let mut parts: Vec<Import> = (0..BYTES / PART + 1)
                .map(|_| Import::new(&device, PART))
                .collect();
            fills.settle(name);
            let clock = pool.hold_idle_clock();
            let past = || counters.metrics().frees_past_moment;
            let before = past();
            let work = fills.recorded();
            one.give_back();
            clock.advance(SECOND - 1);
            assert!(!one.released(), "{name}: freed ahead of its bound");
            clock.advance(1);
            assert!(one.released(), "{name}: kept past a second");
            assert_eq!(past() - before, 1, "{name}: at no moment");
            for part in &mut parts {
                part.give_back();
            }
            pool.await_pass();
            let released = parts.iter().filter(|part| part.released()).count();
            assert_eq!(
                (released, counters.gauges().unfreed_bytes, past() - before),
                (1, BYTES, 2),
                "{name}: freed, bytes left, frees at no moment"
            );
            work.commit().expect("a commit");
            within("the rest behind the submit", || {
                parts.iter().all(Import::released)
            });
            finished(name, &work);
            drop(clock);
            println!("moments: {name}: a second, and 64 MiB");
        });
    }

    /// Of 40 small imports given back while a command buffer records, the 8 oldest go at once, and
    /// the other 32 wait for its submit.
    #[test]
    fn no_more_than_32_pieces_given_back_wait_for_a_moment() {
        each_device(|name, _, device| {
            let Some(len) = small(name, &device) else {
                return;
            };
            let (pool, counters) = (&device.core().pool, device.counters());
            let fills = Fills::new(&device);
            let mut imports: Vec<Import> =
                (0..PIECES + 8).map(|_| Import::new(&device, len)).collect();
            fills.settle(name);
            let clock = pool.hold_idle_clock();
            let past = || counters.metrics().frees_past_moment;
            let before = past();
            let work = fills.recorded();
            for import in &mut imports {
                import.give_back();
            }
            pool.await_pass();
            let released: Vec<bool> = imports.iter().map(Import::released).collect();
            assert!(
                released[..8].iter().all(|&ran| ran) && !released[8..].contains(&true),
                "{name}: the 8 oldest, and no other: {released:?}"
            );
            assert_eq!(
                (counters.gauges().unfreed_bytes, past() - before),
                (PIECES as u64 * len, 8),
                "{name}: bytes left, frees at no moment"
            );
            work.commit().expect("a commit");
            within("the rest behind the submit", || {
                imports.iter().all(Import::released)
            });
            assert_eq!(past() - before, 8, "{name}: the rest at a moment");
            finished(name, &work);
            drop(clock);
            println!("moments: {name}: 32 pieces wait, 8 went");
        });
    }

    /// A command buffer that begins to record and is then left open, with nothing submitted: what is
    /// given back beside it goes once a second is over, by the block-maker thread's own timer on the
    /// host's clock.
    #[test]
    fn a_recording_left_open_keeps_what_is_given_back_for_a_second() {
        each_device(|name, _, device| {
            let Some(len) = small(name, &device) else {
                return;
            };
            let counters = device.counters();
            let fills = Fills::new(&device);
            let mut import = Import::new(&device, len);
            fills.settle(name);
            let before = counters.metrics().frees_past_moment;
            let open = fills.recorded();
            // The thread's wait for the device to be quiet, a second without an event, would wake
            // it too: a quiet device leaves it the timer of what waits for a moment alone.
            within("the device quiet", || device.core().pool.is_quiet());
            let start = std::time::Instant::now();
            import.give_back();
            within("the release beside the open recording", || {
                import.released()
            });
            let waited = start.elapsed();
            let bounds = [SECOND, 5 * SECOND].map(std::time::Duration::from_nanos);
            assert!(
                (bounds[0]..bounds[1]).contains(&waited),
                "{name}: freed after {waited:?}, not once a second was over"
            );
            within("the count of the free", || {
                counters.metrics().frees_past_moment - before == 1
            });
            drop(open);
            println!("moments: {name}: beside an open recording after {waited:?}");
        });
    }

    /// `Device::free_given_back` frees at once, on its thread, what waits for a moment, and
    /// answers how many; what a command buffer not yet retired uses stays, and a second call finds
    /// nothing.
    #[test]
    fn a_call_frees_at_once_what_was_given_back() {
        each_device(|name, _, device| {
            let Some(len) = small(name, &device) else {
                return;
            };
            let pool = &device.core().pool;
            let fills = Fills::new(&device);
            let mut imports: Vec<Import> = (0..3).map(|_| Import::new(&device, len)).collect();
            fills.settle(name);
            let clock = pool.hold_idle_clock();
            let work = fills.recorded();
            let used = imports[2].block.as_ref().expect("a block").id;
            let used = (device.new_buffer(used, 0, 4096, None)).expect("a buffer");
            let mut encoder = work.blit_command_encoder().expect("an encoder");
            encoder.fill_buffer(&used, 0..4096, 0x5a).expect("a fill");
            encoder.end_encoding();
            drop(used);
            for import in &mut imports {
                import.give_back();
            }
            pool.await_pass();
            assert!(!imports.iter().any(Import::released), "{name}: too early");
            assert_eq!(device.free_given_back(), 2, "{name}: the two nothing uses");
            assert_eq!(
                imports.iter().map(Import::released).collect::<Vec<_>>(),
                [true, true, false],
                "{name}: their releases ran in the call"
            );
            assert_eq!(device.free_given_back(), 0, "{name}: nothing more");
            work.commit().expect("a commit");
            finished(name, &work);
            drop(work);
            within("the used one's release", || imports[2].released());
            drop(clock);
            println!("moments: {name}: two freed in the call, the used one after its work");
        });
    }

    /// At the device's count of allocations an import given back and not yet freed refuses nothing:
    /// a new import, and a long Shared block, each go once more after its free, made in the call.
    /// The release of each still runs on the block-maker thread.
    #[test]
    fn an_import_given_back_never_refuses_an_allocation_at_the_device_s_count() {
        each_device(|name, _, device| {
            let Some(len) = small(name, &device) else {
                return;
            };
            let core = device.core();
            let fills = Fills::new(&device);
            let mut imports: Vec<Import> = (0..2).map(|_| Import::new(&device, len)).collect();
            fills.settle(name);
            let clock = core.pool.hold_idle_clock();
            let ahead = core.pool.hold_ahead();
            // Nothing idle is left to free in place of the import.
            core.pool
                .free_idle_now(std::time::Instant::now() + std::time::Duration::from_secs(20));
            let work = fills.recorded();
            imports[0].give_back();
            core.pool.await_pass();
            assert!(!imports[0].released(), "{name}: waits for the recording");
            let cap = &core.stands.allocation_cap;
            cap.store(device.counters().gauges().blocks as u32, Ordering::Relaxed);
            let mut third = Import::new(&device, len);
            within("the first's release", || imports[0].released());
            imports[1].give_back();
            core.pool.await_pass();
            assert!(!imports[1].released(), "{name}: waits for the recording");
            let long = device.take_block(MemoryClass::Shared, 20 << 20);
            let long = long.unwrap_or_else(|error| panic!("{name}: a long block: {error}"));
            within("the second's release", || imports[1].released());
            cap.store(0, Ordering::Relaxed);
            work.commit().expect("a commit");
            finished(name, &work);
            third.give_back();
            within("the third's release", || third.released());
            drop((long, ahead, clock));
            println!("moments: {name}: an import and a long block at the count");
        });
    }

    /// At the device's count of allocations an import frees nothing idle of the pool's: the
    /// consumer's `unmap` never runs inside its import. It is refused, with the count, and the idle
    /// allocation is still the pool's; a take frees it.
    #[test]
    fn an_import_at_the_device_s_count_frees_nothing_idle_of_the_pool_s() {
        each_device(|name, _, device| {
            let Some(len) = small(name, &device) else {
                return;
            };
            let core = device.core();
            let _stocked = stocked(core);
            let unit = MemoryClass::Shared.block_len();
            let allocation = idle(name, &device, MemoryClass::Shared, 2 * unit);
            let live = device.counters().gauges().blocks as u32;
            let cap = &core.stands.allocation_cap;
            cap.store(live, Ordering::Relaxed);
            let made = Import::made(&device, len);
            let held = holds(&device, MemoryClass::Shared, allocation);
            let refused = matches!(
                &made,
                Err(Error::Limit(Limit::MemoryAllocations { max })) if *max == live
            );
            if let Ok(mut import) = made {
                import.give_back();
                device.free_given_back();
                within("its release", || import.released());
            }
            assert!(held, "{name}: the import freed an idle allocation");
            assert!(refused, "{name}: the import's answer at the count");
            let long = device.take_block(MemoryClass::Shared, 3 * unit);
            let long = long.unwrap_or_else(|error| panic!("{name}: a take: {error}"));
            assert!(!holds(&device, MemoryClass::Shared, allocation), "{name}");
            cap.store(0, Ordering::Relaxed);
            drop(long);
            println!("moments: {name}: an import at the count refused, a take frees the idle one");
        });
    }

    /// `Device::free_given_back` meets an import whose settling submission is still on the GPU, and
    /// has it out of the queue while the block-maker thread looks, finds nothing and sleeps, and
    /// that submission completes: the import goes back into the queue and is freed, with nothing
    /// else happening on the device.
    #[test]
    fn an_import_put_back_behind_the_thread_s_look_is_freed() {
        each_device(|name, _, device| {
            let Some(len) = small(name, &device) else {
                return;
            };
            let pool = &device.core().pool;
            let fills = Fills::new(&device);
            // The program's first submissions, whatever they have the threads do, are behind.
            fills.settle(name);
            let clock = pool.hold_idle_clock();
            let mut import = Import::new(&device, len);
            let mut busy = Busy::new(&device);
            let work = busy.commit(name, &fills.queue);
            // While this records, the block-maker thread leaves the import where it is.
            let open = fills.recorded();
            import.give_back();
            pool.await_pass();
            assert!(!import.released(), "{name}: freed beside a recording");
            let (arrived, at) = mpsc::channel();
            let (go, gone) = mpsc::channel();
            pool.gate(GateAt::PutBack, (arrived, gone));
            std::thread::scope(|scope| {
                let call = scope.spawn(|| device.free_given_back());
                (at.recv_timeout(PATIENCE)).expect("the import out of the queue, unsettled");
                drop(open);
                drop(busy);
                finished(name, &work);
                drop(work);
                // Quiet, and past the last look at the idle recorders, whose pools release their
                // memory a window later (`record::WATCH_NANOS`), nothing comes due: the thread
                // sleeps until it is woken.
                for _ in 0..4 {
                    clock.advance(3_600 * 1_000_000_000);
                }
                assert!(pool.is_quiet(), "{name}: not quiet");
                assert!(!import.released(), "{name}: the call has it");
                go.send(()).expect("the call waits");
                assert_eq!(call.join().expect("the call"), 0, "{name}: none freed");
            });
            within("the release of the import put back", || import.released());
            drop(clock);
            println!("moments: {name}: an import put back is freed");
        });
    }

    /// The device's drop frees what waits for a moment that never comes, and leaves every gauge at
    /// zero.
    #[test]
    fn a_device_s_drop_frees_what_waits_for_a_moment() {
        each_device(|name, _, device| {
            let Some(len) = small(name, &device) else {
                return;
            };
            let counters = device.counters();
            let fills = Fills::new(&device);
            let mut imports: Vec<Import> = (0..3).map(|_| Import::new(&device, len)).collect();
            fills.settle(name);
            let clock = device.core().pool.hold_idle_clock();
            // A recording that never ends while the device lives.
            let calls = Arc::clone(&device.core().submit_calls);
            calls.records();
            for import in &mut imports {
                import.give_back();
            }
            device.core().pool.await_pass();
            assert!(!imports.iter().any(Import::released), "{name}: too early");
            drop(clock);
            drop(fills);
            drop(device);
            assert!(
                imports.iter().all(Import::released),
                "{name}: kept past the device"
            );
            assert_eq!(counters.gauges(), Gauges::default(), "{name}: gauges left");
            calls.dropped();
            println!("moments: {name}: three freed as the device went");
        });
    }
}
