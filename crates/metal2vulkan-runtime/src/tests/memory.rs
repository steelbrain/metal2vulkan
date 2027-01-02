//! Memory blocks and buffers: the plan of a zero fill, a block's length and alignment, the idle
//! clock; and, under a device cfg, on every device of the cfg's kind, that the device makes an
//! allocation of each class as it is made and the next only while a class holds no wholly free
//! unit, that a class whose idle allocations were passed over keeps one wholly free unit and no
//! other,
//! that block and allocation numbers run past `u32::MAX`,
//! that blocks are handed out and buffers view them, zeroed from their `zero_from` (a Private
//! buffer's fill ahead of a copy into it in the next command buffer), that the consumer's hook
//! maps each allocation before any block of it goes out and a take whose allocation it does not
//! map is refused, that a block-maker thread ended by a panic of that hook or of the unmap hook
//! leaves nothing waiting for it, that a block given back is a free range at once, its bytes as written, the
//! first fit of a later take, that each idle allocation is freed once the idle age and the idle
//! events have passed, under steady commits too, that seeded takes and releases of mixed lengths all return, that a Private range
//! is zeroed when the consumer asks, that the runtime zeroes what it is asked over bytes written
//! outside its buffers, and that
//! teardown frees everything with the gauges at zero.

use crate::fill::{plan, Plan};
use crate::memory::{base_align, idle_due, round, Due, Stamp, IDLE_AGE_NANOS, IDLE_EVENTS};
use crate::{Error, Limit};

#[test]
fn a_zero_fill_fills_whole_words_and_copies_the_bytes_outside_them() {
    let fill = |fill: Option<(u64, u64)>, copies: &[(u64, u64)]| Plan {
        fill,
        copies: copies.to_vec(),
    };
    let cases = [
        // Whole words: one fill.
        ((0, 256), fill(Some((0, 256)), &[])),
        ((4096, 4100), fill(Some((4096, 4100)), &[])),
        // Words inside, with bytes before and after them.
        (
            (4097, 4110),
            fill(Some((4100, 4108)), &[(4097, 4100), (4108, 4110)]),
        ),
        ((1, 8), fill(Some((4, 8)), &[(1, 4)])),
        ((0, 7), fill(Some((0, 4)), &[(4, 7)])),
        // No whole word inside: one copy, at most 6 bytes.
        ((1, 7), fill(None, &[(1, 7)])),
        ((5, 7), fill(None, &[(5, 7)])),
        ((4099, 4100), fill(None, &[(4099, 4100)])),
        ((3, 3), fill(None, &[])),
    ];
    for ((offset, end), expected) in cases {
        let got = plan(offset, end);
        assert_eq!(got, expected, "{offset}..{end}");
        for &(start, end) in &got.copies {
            assert!(
                end - start <= 6,
                "a copy of {start}..{end} passes the zero source"
            );
        }
    }
}

/// A block's length is the length asked (at least 1) rounded up to the granule, within the
/// device's longest allocation and buffer.
#[test]
fn a_block_is_the_length_rounded_up_to_the_granule_within_the_device() {
    let max = 4 << 30;
    let granule = 64 << 10;
    assert_eq!(round(0, granule, max).unwrap(), granule);
    assert_eq!(round(1, granule, max).unwrap(), granule);
    assert_eq!(round(257 << 20, granule, max).unwrap(), 257 << 20);
    assert_eq!(
        round((256 << 20) + 1, granule, max).unwrap(),
        (256 << 20) + granule
    );
    assert_eq!(round(max, granule, max).unwrap(), max);
    assert_eq!(round(1, 128 << 10, max).unwrap(), 128 << 10);
    for (len, reported) in [(max + 1, max + granule), (u64::MAX, u64::MAX)] {
        match round(len, granule, max) {
            Err(Error::Limit(Limit::BlockLen { len, max: limit })) => {
                assert_eq!((len, limit), (reported, max))
            }
            other => panic!("{len} bytes: {other:?}"),
        }
    }
}

/// A block's first byte lies at a multiple of its length rounded up to a power of two, at most
/// 2 MiB, and at least its buffer's alignment and the granule.
#[test]
fn a_block_starts_at_its_length_rounded_to_a_power_of_two_up_to_2_mib() {
    const KIB: u64 = 1 << 10;
    const MIB: u64 = 1 << 20;
    let granule = 64 * KIB;
    for (len, alignment, expected) in [
        (64 * KIB, 256, 64 * KIB),
        (192 * KIB, 256, 256 * KIB),
        (MIB, 256, MIB),
        (3 * MIB, 256, 2 * MIB),
        (16 * MIB, 256, 2 * MIB),
        (16 * MIB, 4 * MIB, 4 * MIB),
        (64 * KIB, 128 * KIB, 128 * KIB),
    ] {
        assert_eq!(base_align(len, alignment, granule), expected, "{len}");
    }
}

/// The idle clock: what became idle is due once both the idle age and the idle events have
/// passed since; before the idle age it names the host time the age passes, however many events
/// came, and after it the count of events at which it is due.
#[test]
fn the_idle_clock_is_due_once_the_idle_age_and_the_idle_events_have_passed() {
    let stamp = |at, events| Stamp { at, events };
    let since = stamp(1_000, 5);
    let (at, events) = (since.at + IDLE_AGE_NANOS, since.events + IDLE_EVENTS);
    assert_eq!(idle_due(since, since), Due::At(at));
    assert_eq!(
        idle_due(since, stamp(at - 1, 4 * events)),
        Due::At(at),
        "more than the idle events within the idle age"
    );
    assert_eq!(idle_due(since, stamp(at, events - 1)), Due::After(events));
    assert_eq!(
        idle_due(since, stamp(u64::MAX, events - 1)),
        Due::After(events),
        "long past the idle age with fewer than the idle events"
    );
    assert_eq!(idle_due(since, stamp(at, events)), Due::Now);
    assert_eq!(idle_due(since, stamp(u64::MAX, u64::MAX)), Due::Now);
    let last = stamp(u64::MAX, u64::MAX);
    assert_eq!(
        idle_due(last, stamp(0, 0)),
        Due::At(u64::MAX),
        "no overflow"
    );
    assert_eq!(
        idle_due(stamp(0, u64::MAX), stamp(u64::MAX, 0)),
        Due::After(u64::MAX),
        "no overflow"
    );
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod on_device {
    use crate::device::lock;
    use crate::memory::Internal;
    use crate::memory::{IDLE_AGE_NANOS, IDLE_EVENTS};
    use crate::own_buffer::{OwnBuffer, OwnKind};
    use crate::ring::{Writes, CHUNK, SPARE};
    use crate::tests::command::on_device::{
        dispatched_on, idle_clock_held, pass_events, stocked, within, Stocked, PATIENCE,
    };
    use crate::tests::compute::on_device::{add, WORDS};
    use crate::tests::devices_of_the_cfgs_kind;
    use crate::tests::large::on_device::words;
    use crate::tests::skips::skipped;
    use crate::{
        AllocationId, AllocationInfo, Block, BlockId, BlockInfo, BlockMappings, Buffer,
        CommandBufferStatus, ComputePipelineState, Device, DeviceOptions, Error, ExportHandle,
        Gauges, Limit, MemoryClass, Metrics, PixelFormat, Refusal, TextureDescriptor, TextureType,
        MAX_BUFFER_LENGTH,
    };
    use ash::vk;
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    use std::sync::{mpsc, Arc, Mutex};
    use std::thread;
    use std::time::{Duration, Instant};

    /// The runtime's own allocations besides the pool's, which the block-maker thread makes as
    /// its first work: the zero source and the parameter ring's first block. The staging region
    /// is the first copy's.
    const INTERNALS: u64 = 2;

    /// What a device of `physical` holds once its block-maker thread made its internals: them, and
    /// one unit in each of its pool's stores.
    pub(crate) fn blocks_at_rest(name: &str, physical: &crate::PhysicalDevice) -> u32 {
        let device = Device::new(physical, idle_clock_held())
            .unwrap_or_else(|error| panic!("{name}: a device to count: {error}"));
        device.core().pool.await_internals();
        let blocks = device.counters().gauges().blocks;
        assert_eq!(blocks, at_rest(&device), "{name}: at the making");
        u32::try_from(blocks).expect("a count")
    }

    /// The allocations of a device that holds [`INTERNALS`] and one unit in each of its pool's
    /// stores.
    fn at_rest(device: &Device) -> u64 {
        INTERNALS + device.core().pool.stores().count() as u64
    }

    /// Of [`INTERNALS`], those `Metrics::blocks_made` counts: both.
    const INTERNAL_BLOCKS: u64 = 2;

    /// The consumer's hooks as a test sees them: each allocation mapped, as the runtime described
    /// it and the thread the map ran on, and each unmap, the thread it ran on and the
    /// allocation's first byte read through the mapping the consumer was told of. While `refuse`
    /// is set, it maps nothing. Where `panic` is armed, the armed hook's next run on the
    /// block-maker thread panics there ([`Hook::panic_if_armed`]); where `park` is set, the next
    /// unmap there waits inside the hook for the test's word, then unmaps.
    #[derive(Default)]
    struct Hook {
        mapped: Mutex<Vec<Mapped>>,
        unmapped: Mutex<Vec<Unmapped>>,
        refuse: AtomicBool,
        panic: Mutex<Option<Armed>>,
        park: Mutex<Option<Park>>,
        /// The allocation the armed hook panicked over.
        panicked_over: Mutex<Option<AllocationId>>,
    }

    /// Which of the consumer's hooks panics on the block-maker thread.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Hooked {
        Map,
        Unmap,
    }

    /// A panic armed in one hook: it tells the test it is inside, then waits for the test's word.
    struct Armed {
        hooked: Hooked,
        inside: mpsc::Sender<()>,
        word: mpsc::Receiver<()>,
    }

    /// An unmap parked on the block-maker thread: it tells the test which allocation it is
    /// inside, then waits for the test's word, within the tests' patience.
    struct Park {
        inside: mpsc::Sender<AllocationId>,
        word: mpsc::Receiver<()>,
    }

    #[derive(Clone, Debug)]
    struct Mapped {
        allocation: AllocationId,
        class: MemoryClass,
        len: u64,
        gpu_address: u64,
        contents: Option<usize>,
        thread: Option<String>,
        /// Whether its make began no later than the map, and took time.
        timed: bool,
    }

    #[derive(Clone, Debug)]
    struct Unmapped {
        allocation: AllocationId,
        thread: Option<String>,
        first: Option<u8>,
    }

    impl BlockMappings for Hook {
        fn map(&self, allocation: &AllocationInfo) -> bool {
            self.panic_if_armed(Hooked::Map, allocation.id);
            if self.refuse.load(Relaxed) {
                return false;
            }
            lock(&self.mapped).push(Mapped {
                allocation: allocation.id,
                class: allocation.class,
                len: allocation.len,
                gpu_address: allocation.gpu_address,
                contents: allocation.contents.map(|c| c.as_ptr() as usize),
                thread: thread::current().name().map(str::to_string),
                timed: allocation.make_start <= crate::host_time() && allocation.make_nanos > 0,
            });
            true
        }

        fn unmap(&self, allocation: AllocationId) {
            self.panic_if_armed(Hooked::Unmap, allocation);
            if thread::current().name() == Some("m2v-blocks") {
                if let Some(park) = lock(&self.park).take() {
                    let _ = park.inside.send(allocation);
                    let _ = park.word.recv_timeout(PATIENCE);
                }
            }
            let contents = (lock(&self.mapped).iter())
                .find(|mapped| mapped.allocation == allocation)
                .and_then(|mapped| mapped.contents);
            let first = contents.map(|address| {
                // SAFETY: the runtime keeps the memory mapped until this returns.
                unsafe { (address as *const u8).read_volatile() }
            });
            lock(&self.unmapped).push(Unmapped {
                allocation,
                thread: thread::current().name().map(str::to_string),
                first,
            });
        }
    }

    impl Hook {
        /// On the block-maker thread, where the panic is armed for `hooked`: notes `allocation`
        /// as the one panicked over, tells the test it is inside, waits for the test's word
        /// within the tests' patience, and panics.
        fn panic_if_armed(&self, hooked: Hooked, allocation: AllocationId) {
            if thread::current().name() != Some("m2v-blocks") {
                return;
            }
            let armed = {
                let mut slot = lock(&self.panic);
                match slot.as_ref().is_some_and(|armed| armed.hooked == hooked) {
                    true => slot.take(),
                    false => None,
                }
            };
            if let Some(armed) = armed {
                *lock(&self.panicked_over) = Some(allocation);
                let _ = armed.inside.send(());
                let _ = armed.word.recv_timeout(PATIENCE);
                panic!("the consumer's {hooked:?} hook panics on the block-maker thread");
            }
        }

        fn mapped(&self) -> Vec<Mapped> {
            lock(&self.mapped).clone()
        }

        fn unmapped(&self) -> Vec<Unmapped> {
            lock(&self.unmapped).clone()
        }

        /// The block's allocation was mapped before the block went out, as the runtime described
        /// it: its class, the block inside it, at the allocation's address and mapping plus the
        /// block's offset.
        fn assert_mapped(&self, name: &str, block: &BlockInfo) {
            let mapped = self.mapped();
            let allocation = (mapped.iter())
                .find(|mapped| mapped.allocation == block.allocation)
                .unwrap_or_else(|| {
                    panic!("{name}: block {:?} of an allocation not mapped", block.id)
                });
            assert_eq!(allocation.class, block.class, "{name}");
            assert!(
                allocation.timed,
                "{name}: {allocation:?}'s make, before its map"
            );
            assert!(
                block.offset + block.len <= allocation.len,
                "{name}: block {:?} at {} of {} bytes in {} bytes",
                block.id,
                block.offset,
                block.len,
                allocation.len
            );
            assert_eq!(
                (
                    block.gpu_address,
                    block.contents.map(|c| c.as_ptr() as usize)
                ),
                (
                    Some(allocation.gpu_address + block.offset),
                    allocation.contents.map(|c| c + block.offset as usize)
                ),
                "{name}: block {:?}'s address and mapping",
                block.id
            );
        }
    }

    /// A Shared block's bytes.
    fn bytes(block: &BlockInfo) -> &'static mut [u8] {
        let contents = block.contents.expect("a Shared block's contents");
        // SAFETY: the mapping spans the block, which the test holds while it uses the slice.
        unsafe { std::slice::from_raw_parts_mut(contents.as_ptr(), block.len as usize) }
    }

    /// The `VkBuffer` commands reach a held block through, its allocation's, and the offset of the
    /// block's first byte in it.
    fn vk_buffer(device: &Device, block: BlockId) -> (vk::Buffer, u64) {
        device.block(block).expect("a held block").memory.range(0)
    }

    /// Transfers the test records on the runtime's queue, each waited for, with every earlier
    /// write visible to it and its writes visible to the host.
    struct Gpu {
        device: Device,
        pool: vk::CommandPool,
        command: vk::CommandBuffer,
        fence: vk::Fence,
    }

    impl Gpu {
        fn new(device: &Device) -> Gpu {
            let raw = device.raw();
            let pool =
                vk::CommandPoolCreateInfo::default().queue_family_index(raw.queue_family_index);
            // SAFETY: the device is live; the objects are destroyed in `drop`.
            unsafe {
                let pool = raw.device.create_command_pool(&pool, None).expect("a pool");
                let command = raw
                    .device
                    .allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default()
                            .command_pool(pool)
                            .level(vk::CommandBufferLevel::PRIMARY)
                            .command_buffer_count(1),
                    )
                    .expect("a command buffer")[0];
                let fence = raw
                    .device
                    .create_fence(&vk::FenceCreateInfo::default(), None)
                    .expect("a fence");
                Gpu {
                    device: device.clone(),
                    pool,
                    command,
                    fence,
                }
            }
        }

        fn run(&self, record: impl FnOnce(&ash::Device, vk::CommandBuffer)) {
            let raw = self.device.raw();
            let device = raw.device;
            let command = self.command;
            let barrier = |dst_stage, dst_access| {
                let barrier = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                    .dst_stage_mask(dst_stage)
                    .dst_access_mask(dst_access)];
                // SAFETY: the command buffer is recording.
                unsafe {
                    device.cmd_pipeline_barrier2(
                        command,
                        &vk::DependencyInfo::default().memory_barriers(&barrier),
                    )
                };
            };
            // SAFETY: the pool and fence are this test's; each run waits for its work.
            unsafe {
                device
                    .reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty())
                    .expect("a reset");
                device
                    .begin_command_buffer(
                        command,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .expect("a begin");
            }
            barrier(
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
            );
            record(device, command);
            barrier(vk::PipelineStageFlags2::HOST, vk::AccessFlags2::HOST_READ);
            let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(command)];
            let submit = vk::SubmitInfo2::default().command_buffer_infos(&commands);
            // SAFETY: as above; the queue is held while it is used.
            unsafe {
                device.end_command_buffer(command).expect("an end");
                self.device
                    .with_present_queue(|queue| device.queue_submit2(queue, &[submit], self.fence))
                    .expect("a submit");
                device
                    .wait_for_fences(&[self.fence], true, u64::MAX)
                    .expect("the transfer completes");
                device.reset_fences(&[self.fence]).expect("a fence reset");
            }
        }

        /// Fills `size` bytes from `offset` of the block that `(buffer, base)` reaches
        /// ([`vk_buffer`]).
        fn fill(&self, (buffer, base): (vk::Buffer, u64), offset: u64, size: u64, word: u32) {
            // SAFETY: recorded in `run`; the range is in the block and word-aligned.
            self.run(|device, command| unsafe {
                device.cmd_fill_buffer(command, buffer, base + offset, size, word)
            });
        }
    }

    impl Drop for Gpu {
        fn drop(&mut self) {
            let raw = self.device.raw();
            // SAFETY: no work of the test is pending.
            unsafe {
                raw.device.destroy_fence(self.fence, None);
                raw.device.destroy_command_pool(self.pool, None);
            }
        }
    }

    fn device_with(hook: &Arc<Hook>, physical: &crate::PhysicalDevice, name: &str) -> Device {
        let options = DeviceOptions {
            block_mappings: Some(Arc::clone(hook) as Arc<dyn BlockMappings>),
            ..idle_clock_held()
        };
        let device =
            Device::new(physical, options).unwrap_or_else(|error| panic!("{name}: {error}"));
        device.core().pool.await_internals();
        device
    }

    /// Every allocation the hook mapped was unmapped exactly once by the end, and no other.
    fn assert_each_unmapped_once(name: &str, hook: &Hook) {
        let mut unmapped: Vec<AllocationId> =
            hook.unmapped().iter().map(|u| u.allocation).collect();
        unmapped.sort_unstable();
        let mut mapped: Vec<AllocationId> = hook.mapped().iter().map(|m| m.allocation).collect();
        mapped.sort_unstable();
        assert_eq!(unmapped, mapped, "{name}: the allocations unmapped");
    }

    /// A buffer of exactly [`MAX_BUFFER_LENGTH`] (2 GiB) is made in a Private block of that
    /// length, and one a byte longer is refused with a typed refusal, before its range is looked
    /// at; with the block released and the device dropped, every gauge is zero. A device whose
    /// largest block or memory is smaller skips the 2 GiB buffer visibly.
    #[test]
    fn a_buffer_of_2_gib_is_made_and_a_longer_one_refused() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(
            !devices.is_empty(),
            "the loader lists no device of this cfg's kind"
        );
        for (name, physical) in &devices {
            let hook = Arc::new(Hook::default());
            let device = device_with(&hook, physical, name);
            let counters = device.counters();
            let block = match device.take_block(MemoryClass::Private, MAX_BUFFER_LENGTH) {
                Ok(block) => block,
                Err(
                    error @ (Error::Limit(Limit::BlockLen { .. })
                    | Error::Vulkan {
                        result:
                            vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
                            | vk::Result::ERROR_OUT_OF_HOST_MEMORY,
                        ..
                    }),
                ) => {
                    skipped(name, format_args!("no Private block of 2 GiB: {error}"));
                    continue;
                }
                Err(error) => panic!("{name}: {error}"),
            };
            assert_eq!(block.len, MAX_BUFFER_LENGTH, "{name}");
            let buffer = device
                .new_buffer(block.id, 0, MAX_BUFFER_LENGTH, None)
                .expect("a buffer of 2 GiB");
            assert_eq!(
                (Some(buffer.gpu_address()), buffer.length()),
                (block.gpu_address, MAX_BUFFER_LENGTH),
                "{name}"
            );
            match device.new_buffer(block.id, 0, MAX_BUFFER_LENGTH + 1, None) {
                Err(Error::Refused(Refusal::BufferTooLong { length, max })) => {
                    assert_eq!((length, max), (MAX_BUFFER_LENGTH + 1, MAX_BUFFER_LENGTH))
                }
                other => panic!("{name}: a buffer of 2 GiB and a byte: {:?}", other.err()),
            }
            assert_eq!(
                counters.gauges().buffers,
                1,
                "{name}: only the 2 GiB buffer"
            );
            drop(buffer);
            device.release_block(block).expect("a release");
            drop(device);
            let gauges = counters.gauges();
            assert_eq!(gauges, Gauges::default(), "{name}: gauges after teardown");
            println!("memory: {name}: a buffer of 2 GiB made, 2 GiB and a byte refused");
        }
    }

    /// Blocks of both classes are handed out, buffers view them, a zeroed buffer zeroes exactly
    /// its bytes from its `zero_from`, counted as the buffer's bytes and not the block's, the
    /// refusals are Metal's, each block's allocation was mapped through the hook before the block
    /// went out, a block longer than an allocation has an allocation of its own, a released block
    /// lives until its last buffer is gone and its allocation is then idle, not unmapped while the
    /// test holds the idle clock, its bytes as written, and freed at its idle age after the hook's
    /// unmap on the block-maker thread, still mapped;
    /// and teardown unmaps and frees the rest on the dropping thread, with every gauge at zero.
    #[test]
    fn every_device_hands_out_blocks_and_buffers_and_frees_them_through_the_hook() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(
            !devices.is_empty(),
            "the loader lists no device of this cfg's kind"
        );
        let this_thread = thread::current().name().map(str::to_string);
        for (name, physical) in &devices {
            let hook = Arc::new(Hook::default());
            let device = device_with(&hook, physical, name);
            let core = device.core();
            let counters = device.counters();
            let gpu = Gpu::new(&device);

            // A new Shared block, mapped.
            let shared = device
                .take_block(MemoryClass::Shared, MemoryClass::Shared.block_len())
                .expect("a Shared block");
            assert_eq!(
                (shared.class, shared.len),
                (MemoryClass::Shared, MemoryClass::Shared.block_len())
            );
            assert!(
                shared.gpu_address.is_some_and(|address| address != 0),
                "{name}: a Shared block's address"
            );
            let host = bytes(&shared);

            // A new Private block, unmapped.
            let private = device
                .take_block(MemoryClass::Private, MemoryClass::Private.block_len())
                .expect("a Private block");
            assert_eq!(
                (private.class, private.len, private.contents),
                (MemoryClass::Private, MemoryClass::Private.block_len(), None)
            );
            assert!(
                private.gpu_address.is_some_and(|address| address != 0),
                "{name}: a Private block's address"
            );
            assert_ne!(private.id, shared.id);
            hook.assert_mapped(name, &shared);
            hook.assert_mapped(name, &private);

            // Buffers are views: the block's address and mapping plus the offset.
            let view = device
                .new_buffer(shared.id, 4096, 256, None)
                .expect("a Shared buffer");
            let base = shared.contents.unwrap().as_ptr() as usize;
            assert_eq!(
                view.gpu_address(),
                shared.gpu_address.expect("a taken block's address") + 4096
            );
            assert_eq!(
                view.contents().map(|c| c.as_ptr() as usize),
                Some(base + 4096)
            );
            assert_eq!(
                (view.block(), view.offset(), view.length()),
                (shared.id, 4096, 256)
            );
            let whole = device
                .new_buffer(private.id, 0, MemoryClass::Private.block_len(), None)
                .expect("a Private buffer");
            assert_eq!(
                (Some(whole.gpu_address()), whole.contents()),
                (private.gpu_address, None)
            );
            let clone = view.clone();
            let live = counters.gauges();
            assert_eq!(live.buffers, 2, "{name}: a clone is the same buffer");
            assert!(live.blocks >= at_rest(&device), "{name}: {live:?}");
            assert!(counters.metrics().blocks_made >= INTERNAL_BLOCKS + 2);
            drop(clone);
            assert_eq!(counters.gauges().buffers, 2);

            // A zeroed buffer zeroes exactly its bytes from its `zero_from`, counted as the
            // buffer's bytes: in a Shared block through the mapping, in a Private one by a fill of
            // its whole words and copies of the bytes beside them.
            for zero_from in [Some(0), Some(3), Some(7), Some(9), None] {
                host[..8192].fill(0xFF);
                let before = counters.metrics().bytes_zeroed;
                let zeroed = device
                    .new_buffer(shared.id, 4097, 7, zero_from)
                    .expect("a zeroed Shared buffer");
                let from = 4097 + zero_from.unwrap_or(7).min(7) as usize;
                for (index, &byte) in host[..8192].iter().enumerate() {
                    let inside = (from..4104).contains(&index);
                    assert_eq!(
                        byte,
                        if inside { 0 } else { 0xFF },
                        "{name}: {zero_from:?}, Shared byte {index}"
                    );
                }
                assert_eq!(
                    counters.metrics().bytes_zeroed - before,
                    (4104 - from) as u64,
                    "{name}: {zero_from:?}, the Shared bytes zeroed"
                );
                drop(zeroed);
            }
            // A zeroed Private range is filled ahead of the next command buffer committed, whose
            // commands see the fill.
            let queue = device.new_command_queue(1).expect("a queue");
            for (offset, length, zero_from) in [
                (4097, 13, 0),
                (8001, 2, 0),
                (4096, 64, 0),
                (4099, 1, 0),
                (1, 8000, 0),
                (4096, 64, 5),
                (4097, 13, 12),
                (1, 8000, 4000),
            ] {
                gpu.fill(vk_buffer(&device, private.id), 0, 8192, u32::MAX);
                let before = counters.metrics().bytes_zeroed;
                let zeroed = device
                    .new_buffer(private.id, offset, length, Some(zero_from))
                    .expect("a zeroed Private buffer");
                assert_eq!(
                    counters.metrics().bytes_zeroed - before,
                    length - zero_from,
                    "{name}: {offset}+{length} from {zero_from}, the Private bytes zeroed"
                );
                let ((from, src_offset), (to, dst_offset)) = (
                    vk_buffer(&device, private.id),
                    vk_buffer(&device, shared.id),
                );
                let copy = queue.command_buffer().expect("a command buffer");
                copy.record_for_test(&[], |device, command| {
                    let region = [vk::BufferCopy {
                        src_offset,
                        dst_offset,
                        size: 8192,
                    }];
                    // SAFETY: the command buffer is recording; both blocks are held and span the
                    // region.
                    unsafe { device.cmd_copy_buffer(command, from, to, &region) };
                })
                .expect("a copy");
                copy.commit().expect("a commit");
                copy.wait_until_completed()
                    .expect("a wait outside a scheduled handler");
                assert_eq!(copy.status(), CommandBufferStatus::Completed, "{name}");
                let range = (offset + zero_from) as usize..(offset + length) as usize;
                for (index, &byte) in host[..8192].iter().enumerate() {
                    let expected = if range.contains(&index) { 0 } else { 0xFF };
                    assert_eq!(
                        byte, expected,
                        "{name}: {offset}+{length} from {zero_from}, Private byte {index}"
                    );
                }
                drop(zeroed);
            }

            // Metal's refusals, and the device's limit.
            assert!(matches!(
                device.new_buffer(shared.id, 0, 0, None),
                Err(Error::Refused(Refusal::EmptyBuffer))
            ));
            // Past 2 GiB, whatever the block: the length is refused before the range.
            for length in [MAX_BUFFER_LENGTH + 1, u64::MAX] {
                match device.new_buffer(shared.id, 0, length, None) {
                    Err(Error::Refused(Refusal::BufferTooLong { length: l, max })) => {
                        assert_eq!((l, max), (length, MAX_BUFFER_LENGTH), "{name}")
                    }
                    other => panic!("{name}: a buffer of {length}: {:?}", other.err()),
                }
            }
            let shared_len = MemoryClass::Shared.block_len();
            for (offset, length) in [(shared_len - 4, 8), (u64::MAX, 2), (shared_len, 1)] {
                match device.new_buffer(shared.id, offset, length, None) {
                    Err(Error::Refused(Refusal::BufferPastBlock {
                        offset: o,
                        length: l,
                        block_len,
                    })) => assert_eq!((o, l, block_len), (offset, length, shared_len)),
                    other => panic!("{name}: {offset}+{length}: {:?}", other.err()),
                }
            }
            assert!(matches!(
                device.take_block(MemoryClass::Shared, u64::MAX),
                Err(Error::Limit(Limit::BlockLen { len: u64::MAX, .. }))
            ));

            // A block longer than an allocation: an allocation of its own length, rounded up to
            // the granule.
            let asked = 2 * MemoryClass::Shared.block_len() + 1;
            let long = device
                .take_block(MemoryClass::Shared, asked)
                .expect("a long block");
            assert!(
                long.len >= asked && long.len.is_multiple_of(64 << 10),
                "{name}: a long block of {} bytes",
                long.len
            );
            hook.assert_mapped(name, &long);
            assert_eq!(long.offset, 0, "{name}: the first block of its allocation");
            let long_allocation = long.allocation;
            let long_host = bytes(&long);
            long_host[0] = 0x5A;
            let last_view: Buffer = device
                .new_buffer(long.id, 0, 16, None)
                .expect("a buffer of the long block");

            // Released, it lives while its buffer does, then its allocation is idle.
            let long_id = long.id;
            device.release_block(long).expect("a release");
            assert!(matches!(
                device.new_buffer(long_id, 0, 16, None),
                Err(Error::NoSuchBlock(id)) if id == long_id
            ));
            assert!(
                hook.unmapped().is_empty(),
                "{name}: unmapped with a buffer alive"
            );
            // SAFETY: the buffer keeps the block mapped.
            let first = unsafe { last_view.contents().unwrap().as_ptr().read_volatile() };
            assert_eq!(first, 0x5A);
            // The idle clock held until the allocation is seen idle and not unmapped, however late
            // this thread runs; then it goes on past the idle age, with the idle events.
            let clock = core.pool.hold_idle_clock();
            drop(last_view);
            within("the long block given back", || core.pool.holds(long_id));
            assert!(
                hook.unmapped().is_empty(),
                "{name}: unmapped as it went idle"
            );
            clock.advance(IDLE_AGE_NANOS);
            pass_events(&device, IDLE_EVENTS);

            // Passed over, the block-maker thread frees its allocation through the hook, still
            // mapped, its bytes as written.
            within("the long block's unmap", || !hook.unmapped().is_empty());
            let unmapped = hook.unmapped();
            assert_eq!(unmapped.len(), 1, "{name}: {unmapped:?}");
            assert_eq!(unmapped[0].allocation, long_allocation);
            assert_eq!(unmapped[0].thread.as_deref(), Some("m2v-blocks"));
            assert_eq!(
                unmapped[0].first,
                Some(0x5A),
                "{name}: unmapped while still mapped, its bytes as written"
            );
            drop(clock);

            // Teardown unmaps the rest on this thread, and frees every block.
            drop((view, whole, gpu, queue));
            drop(device);
            let gauges = counters.gauges();
            assert_eq!(gauges, Gauges::default(), "{name}: gauges after teardown");
            assert_each_unmapped_once(name, &hook);
            for unmapped in &hook.unmapped()[1..] {
                assert_eq!(unmapped.thread, this_thread, "{name}: {unmapped:?}");
            }
            println!(
                "memory: {name}: blocks and buffers; metrics {:?}",
                counters.metrics()
            );
        }
    }

    /// The device's making makes one allocation of each class before it returns, before the
    /// block-maker thread started, each wholly free, so the thread makes none. In each class, a
    /// take of a byte, a range of the first, leaves the class no wholly free unit: the block-maker
    /// thread makes the next, off the taker's thread. Once it has, a take of a whole unit, 16 MiB,
    /// lands in it and allocates nothing on this thread, counted at its class's take site as one
    /// take landed ahead of its 16 MiB and no allocation, and the block-maker thread makes the
    /// next in turn. The small take, in the class's first allocation, is not counted landed ahead.
    /// Under a rule that made an allocation only once the class's free bytes ran low, the small
    /// take would set nothing off and the 16 MiB take would allocate on its own thread.
    #[test]
    fn every_device_makes_a_class_s_next_allocation_once_it_holds_no_wholly_free_unit() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device = Device::new(physical, idle_clock_held())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let core = device.core();
            core.pool.await_internals();
            let counters = device.counters();
            let before = counters.metrics();
            let made = before.blocks_made;
            let len = MemoryClass::Shared.block_len();
            assert!(
                core.pool.stocked(MemoryClass::Private) && core.pool.stocked(MemoryClass::Shared),
                "{name}: the first allocations as the device returns"
            );
            let private_units = core.pool.of(MemoryClass::Private).count() as u64;
            let gauges = counters.gauges();
            assert_eq!(
                (
                    gauges.blocks,
                    gauges.shared_idle_bytes,
                    gauges.private_idle_bytes
                ),
                (at_rest(&device), len, len * private_units),
                "{name}: the internals and the first allocations"
            );
            // Each class's take site, whose allocations and takes landed ahead count apart.
            let site = |metrics: &Metrics, class: MemoryClass| match class {
                MemoryClass::Shared => metrics.shared_take_allocations,
                MemoryClass::Private => metrics.private_take_allocations,
            };
            let mut held = Vec::new();
            for (at, class) in [MemoryClass::Shared, MemoryClass::Private]
                .into_iter()
                .enumerate()
            {
                let start = counters.metrics();
                let small = (device.take_block(class, 1))
                    .unwrap_or_else(|error| panic!("{name}: a small {class:?} block: {error}"));
                // The class's first allocation, made in the device's making, is not one the
                // block-maker thread made ahead while the class held no wholly free unit.
                assert_eq!(
                    site(&counters.metrics(), class),
                    site(&start, class),
                    "{name}: the small {class:?} take landed in the class's first allocation"
                );
                // The block-maker thread makes the next unit. The wait is bounded and asserts
                // nothing, so a rule that makes none fails at the whole take below, which then
                // allocates on this thread.
                let deadline = Instant::now() + Duration::from_secs(10);
                while !core.pool.stocked(class) && Instant::now() < deadline {
                    thread::sleep(Duration::from_millis(1));
                }
                let ahead = counters.metrics();
                let whole = (device.take_block(class, len))
                    .unwrap_or_else(|error| panic!("{name}: a {class:?} block of 16 MiB: {error}"));
                let taken = counters.metrics();
                let (was, now) = (site(&ahead, class), site(&taken, class));
                assert_eq!(
                    (
                        taken.consumer_allocations - ahead.consumer_allocations,
                        now.count - was.count,
                        now.takes_ahead - was.takes_ahead,
                        now.takes_ahead_bytes - was.takes_ahead_bytes,
                    ),
                    (0, 0, 1, len),
                    "{name}: the 16 MiB {class:?} take did not land in the unit made ahead, \
                     {} allocations made ahead after the small take",
                    ahead.blocks_made - start.blocks_made
                );
                assert_eq!(whole.offset, 0, "{name}: a wholly free {class:?} unit");
                let next = made + 2 * (at as u64 + 1);
                within("the class's next allocation", || {
                    counters.metrics().blocks_made == next && core.pool.stocked(class)
                });
                held.push((small, whole));
            }
            let metrics = counters.metrics();
            assert_eq!(
                (
                    metrics.block_bytes_made - before.block_bytes_made,
                    metrics.consumer_allocations
                ),
                (4 * len, before.consumer_allocations),
                "{name}: two allocations of 16 MiB a class, all off this thread"
            );
            assert!(
                metrics.maker_allocation_nanos > before.maker_allocation_nanos,
                "{name}: the block-maker thread's allocation time"
            );
            drop(held);
            drop(device);
            assert_eq!(
                counters.gauges(),
                Gauges::default(),
                "{name}: gauges after teardown"
            );
            println!(
                "memory: {name}: the next allocation made once no unit is wholly free, a 16 MiB \
                 take on this thread allocated nothing; metrics {:?}",
                counters.metrics()
            );
        }
    }

    /// A block given back is a free range of its allocation at once, its bytes as written, and the
    /// first fit of a later take: a Shared block of 16 MiB, the device's first Shared allocation
    /// whole, is written and given back once the next allocation is made ahead of need; then of
    /// two takes of 16 MiB the first lands in the first block's bytes, a new number at its address
    /// and mapping, its bytes as written, and the second in that next allocation. Both are takes
    /// from free ranges: neither allocates nor calls the hook. A Private block the GPU wrote,
    /// given back, holds the GPU's bytes when a take of its length lands there again, the first
    /// fit; a buffer zeroed over a range of them reads zero there, ahead of the next command buffer
    /// committed, and nowhere else.
    #[test]
    fn every_device_takes_given_back_bytes_as_written_at_the_first_fit() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let hook = Arc::new(Hook::default());
            let device = device_with(&hook, physical, name);
            let core = device.core();
            let counters = device.counters();
            let len = MemoryClass::Shared.block_len();
            let first = (device.take_block(MemoryClass::Shared, len))
                .unwrap_or_else(|error| panic!("{name}: a Shared block: {error}"));
            assert_eq!(first.offset, 0, "{name}: the first Shared allocation whole");
            let info = *first;
            let host = bytes(&first);
            host[0] = 0x5A;
            host[host.len() - 1] = 0x5A;
            // The class's free bytes ran out: the block-maker thread makes the next allocation.
            within("the next Shared allocation", || {
                core.pool.allocations(MemoryClass::Shared).len() == 2
            });
            let next = core.pool.allocations(MemoryClass::Shared)[1].0;
            // The idle clock held until both given-back blocks are taken again: neither allocation
            // reaches the idle age before, however late this thread runs.
            let clock = core.pool.hold_idle_clock();
            device.release_block(first).expect("a release");
            within("the block given back", || core.pool.holds(info.id));
            let before = counters.metrics();
            let again = (device.take_block(MemoryClass::Shared, len))
                .unwrap_or_else(|error| panic!("{name}: a block: {error}"));
            assert_eq!(
                (
                    again.allocation,
                    again.offset,
                    again.gpu_address,
                    again.contents
                ),
                (info.allocation, 0, info.gpu_address, info.contents),
                "{name}: the given-back bytes, the first fit"
            );
            assert_ne!(again.id, info.id, "{name}: each take is a new number");
            let host = bytes(&again);
            assert_eq!(
                (host[0], host[host.len() - 1]),
                (0x5A, 0x5A),
                "{name}: the given-back bytes, as written"
            );
            let second = (device.take_block(MemoryClass::Shared, len))
                .unwrap_or_else(|error| panic!("{name}: a block: {error}"));
            assert_eq!(
                (second.allocation, second.offset),
                (next, 0),
                "{name}: the allocation made ahead of need, next"
            );
            let after = counters.metrics();
            assert_eq!(
                (
                    after.takes_from_free_ranges - before.takes_from_free_ranges,
                    after.consumer_allocations - before.consumer_allocations,
                    after.allocations_mapped_on_takes - before.allocations_mapped_on_takes,
                ),
                (2, 0, 0),
                "{name}: two takes from free ranges, with no allocation and no hook"
            );
            assert!(hook.unmapped().is_empty(), "{name}: {:?}", hook.unmapped());

            // A Private block written by the GPU and given back holds the GPU's bytes when a take
            // lands there again; a buffer zeroed over a range of them reads zero there, ahead of
            // the next command buffer committed, and nowhere else.
            let gpu = Gpu::new(&device);
            let private_len = MemoryClass::Private.block_len();
            let private = (device.take_block(MemoryClass::Private, private_len))
                .unwrap_or_else(|error| panic!("{name}: a Private block: {error}"));
            let private_info = *private;
            gpu.fill(vk_buffer(&device, private.id), 0, private_len, u32::MAX);
            device.release_block(private).expect("a release");
            within("the Private block given back", || {
                core.pool.holds(private_info.id)
            });
            let back = (device.take_block(MemoryClass::Private, private_len))
                .unwrap_or_else(|error| panic!("{name}: the Private bytes again: {error}"));
            assert_eq!(
                (back.allocation, back.gpu_address),
                (private_info.allocation, private_info.gpu_address),
                "{name}: the given-back Private bytes, the first fit"
            );
            drop(clock);
            let zeroed = (device.new_buffer(back.id, 4096, 4096, Some(0)))
                .unwrap_or_else(|error| panic!("{name}: a zeroed Private buffer: {error}"));
            host[..3 * 4096].fill(0x11);
            let queue = device.new_command_queue(1).expect("a queue");
            let ((from, src_offset), (to, dst_offset)) =
                (vk_buffer(&device, back.id), vk_buffer(&device, again.id));
            let copy = queue.command_buffer().expect("a command buffer");
            copy.record_for_test(&[], |device, command| {
                let region = [vk::BufferCopy {
                    src_offset,
                    dst_offset,
                    size: 3 * 4096,
                }];
                // SAFETY: the command buffer is recording; both blocks are held and span the
                // region.
                unsafe { device.cmd_copy_buffer(command, from, to, &region) };
            })
            .expect("a copy");
            copy.commit().expect("a commit");
            copy.wait_until_completed()
                .expect("a wait outside a scheduled handler");
            assert_eq!(copy.status(), CommandBufferStatus::Completed, "{name}");
            for (index, &byte) in host[..3 * 4096].iter().enumerate() {
                let expected = if (4096..8192).contains(&index) {
                    0
                } else {
                    0xFF
                };
                assert_eq!(
                    byte, expected,
                    "{name}: the Private bytes taken again, byte {index}"
                );
            }
            drop((zeroed, copy, queue));
            drop((second, again, back, gpu));
            drop(device);
            assert_eq!(
                counters.gauges(),
                Gauges::default(),
                "{name}: gauges after teardown"
            );
            assert_each_unmapped_once(name, &hook);
            println!(
                "memory: {name}: given-back bytes taken as written at the first fit; metrics {:?}",
                counters.metrics()
            );
        }
    }

    /// The consumer's hook maps each allocation of the pool before any block of it goes out, on the
    /// thread that made it, counted where it ran: the first of each of the pool's stores in the
    /// device's making, on the thread that made the device; one a take that no free range fits
    /// makes, inside the take, on the taker's thread; one made ahead of need, on the block-maker
    /// thread. While the hook maps nothing, a take that no free range fits is refused with
    /// `Limit::AllocationNotMapped`, its allocation freed and counted, the gauges as they were;
    /// once it maps again, the same take is a block. Teardown unmaps each allocation mapped once,
    /// and never the one refused.
    #[test]
    fn every_device_maps_each_allocation_before_its_blocks_go_out_and_refuses_one_not_mapped() {
        const MIB: u64 = 1 << 20;
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        let this_thread = thread::current().name().map(str::to_string);
        for (name, physical) in &devices {
            let hook = Arc::new(Hook::default());
            let device = device_with(&hook, physical, name);
            let core = device.core();
            let counters = device.counters();
            let made = hook.mapped();
            let first: Vec<_> = (core.pool.stores())
                .map(|store| {
                    let class = store.class();
                    let mapped = class == MemoryClass::Shared;
                    (class, class.block_len(), mapped, this_thread.clone())
                })
                .collect();
            assert_eq!(
                (made.iter())
                    .map(|m| (m.class, m.len, m.contents.is_some(), m.thread.clone()))
                    .collect::<Vec<_>>(),
                first,
                "{name}: each store's first allocation, mapped in the device's making"
            );
            let first = first.len();
            let metrics = counters.metrics();
            assert_eq!(
                (
                    metrics.allocations_mapped,
                    metrics.allocations_mapped_on_takes,
                    metrics.allocation_map_refusals
                ),
                (first as u64, 0, 0),
                "{name}"
            );

            // A take that no free range fits: its allocation mapped inside it, on its thread.
            let taker = device.clone();
            let long = (thread::Builder::new().name("m2v-test-taker".to_string()))
                .spawn(move || taker.take_block(MemoryClass::Shared, 24 * MIB))
                .expect("a thread")
                .join()
                .expect("the taker")
                .unwrap_or_else(|error| panic!("{name}: a block of 24 MiB: {error}"));
            hook.assert_mapped(name, &long);
            let mapped = hook.mapped();
            assert_eq!(
                (
                    mapped.len(),
                    mapped[first].allocation,
                    mapped[first].len,
                    mapped[first].thread.as_deref()
                ),
                (first + 1, long.allocation, 24 * MIB, Some("m2v-test-taker")),
                "{name}: the take's allocation, mapped on the taker's thread"
            );

            // A take that breaks the class's only wholly free unit: the block-maker thread makes
            // and maps the next allocation, ahead of need.
            let low = (device.take_block(MemoryClass::Shared, 12 * MIB))
                .unwrap_or_else(|error| panic!("{name}: a block of 12 MiB: {error}"));
            hook.assert_mapped(name, &low);
            within("the allocation made ahead", || {
                hook.mapped().len() == first + 2 && core.pool.stocked(MemoryClass::Shared)
            });
            let ahead = hook.mapped()[first + 1].clone();
            assert_eq!(
                (ahead.class, ahead.len, ahead.thread.as_deref()),
                (
                    MemoryClass::Shared,
                    MemoryClass::Shared.block_len(),
                    Some("m2v-blocks")
                ),
                "{name}: the allocation made ahead of need"
            );
            let metrics = counters.metrics();
            assert_eq!(
                (
                    metrics.allocations_mapped,
                    metrics.allocations_mapped_on_takes
                ),
                (first as u64 + 1, 1),
                "{name}"
            );

            // While the hook maps nothing, a take that no free range fits is refused, and its
            // allocation freed.
            hook.refuse.store(true, Relaxed);
            let gauges = counters.gauges();
            let before = counters.metrics();
            match device.take_block(MemoryClass::Shared, 40 * MIB) {
                Err(Error::Limit(Limit::AllocationNotMapped {
                    class: MemoryClass::Shared,
                    len,
                })) => assert_eq!(len, 40 * MIB, "{name}"),
                other => panic!(
                    "{name}: a take not mapped: {:?}",
                    other.map(|block| block.id)
                ),
            }
            let after = counters.metrics();
            assert_eq!(
                (
                    after.allocation_map_refusals - before.allocation_map_refusals,
                    after.consumer_allocations - before.consumer_allocations,
                    after.allocations_mapped_on_takes - before.allocations_mapped_on_takes
                ),
                (1, 1, 0),
                "{name}: the take's allocation made, not mapped, and freed"
            );
            let refused = counters.gauges();
            assert_eq!(
                (refused.blocks, refused.shared_idle_bytes),
                (gauges.blocks, gauges.shared_idle_bytes),
                "{name}: the gauges as they were"
            );
            hook.refuse.store(false, Relaxed);
            let mapped = (device.take_block(MemoryClass::Shared, 40 * MIB))
                .unwrap_or_else(|error| panic!("{name}: a block of 40 MiB: {error}"));
            hook.assert_mapped(name, &mapped);
            drop((long, low, mapped));
            drop(device);
            assert_eq!(
                counters.gauges(),
                Gauges::default(),
                "{name}: gauges after teardown"
            );
            assert_each_unmapped_once(name, &hook);
            println!(
                "memory: {name}: each allocation mapped before its blocks went out, one not mapped \
                 refused; metrics {:?}",
                counters.metrics()
            );
        }
    }

    /// The block-maker thread ended by a panic of the consumer's map hook, run for the allocation
    /// a take made ahead of need, leaves nothing waiting ([`ended_by_a_panic_of`]).
    #[test]
    fn every_device_whose_block_maker_thread_ends_by_a_map_hook_s_panic_leaves_nothing_waiting() {
        ended_by_a_panic_of(Hooked::Map);
    }

    /// The block-maker thread ended by a panic of the consumer's unmap hook, run before the free
    /// of an allocation idle past the idle age, leaves nothing waiting ([`ended_by_a_panic_of`]).
    #[test]
    fn every_device_whose_block_maker_thread_ends_by_an_unmap_hook_s_panic_leaves_nothing_waiting()
    {
        ended_by_a_panic_of(Hooked::Unmap);
    }

    /// The block-maker thread ended by a panic of the consumer's `hooked` hook answers what was
    /// asked of it as a stop does, and nothing waits for it. The hook holds the thread while a
    /// take of the parameter ring, on a thread of its own, asks it for the next block. Then the
    /// hook panics, and the pool stops as the thread ends, the ask outstanding. Only then, at the
    /// test's word, do the takes go past every chunk the ring holds free: a take that finds no
    /// chunk free claims an ask the thread has not taken up and makes the block itself
    /// (`Ring::take`), so takes run while the hook holds the thread could all end before the
    /// thread does. The takes go on within the tests' patience, each block past the free chunks
    /// made on their thread; the pool is stopped, so a take of a block is `Error::Quiesced` and an
    /// internal asked now is the asking call's to make; the allocation the hook panicked over is
    /// freed (at once where its map panicked, at teardown where its unmap did, with no second
    /// unmap), so teardown leaves every gauge at zero, and every other allocation mapped is
    /// unmapped once.
    fn ended_by_a_panic_of(hooked: Hooked) {
        const MIB: u64 = 1 << 20;
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let hook = Arc::new(Hook::default());
            let device = device_with(&hook, physical, name);
            let core = device.core();
            let counters = device.counters();
            let (inside_sender, inside) = mpsc::channel();
            let (word, heard) = mpsc::channel();
            *lock(&hook.panic) = Some(Armed {
                hooked,
                inside: inside_sender,
                word: heard,
            });
            let held = match hooked {
                // A take that breaks the class's only wholly free unit: the block-maker thread
                // makes the next allocation ahead of need, and its map holds the thread.
                Hooked::Map => Some(
                    (device.take_block(MemoryClass::Shared, 12 * MIB))
                        .unwrap_or_else(|error| panic!("{name}: a block of 12 MiB: {error}")),
                ),
                // A whole unit taken, then given back once the next is made ahead: the
                // block-maker thread frees it once the idle age and the idle events have passed,
                // and its unmap holds the thread.
                Hooked::Unmap => {
                    let unit = (device
                        .take_block(MemoryClass::Shared, MemoryClass::Shared.block_len()))
                    .unwrap_or_else(|error| panic!("{name}: a whole unit: {error}"));
                    within("the unit made ahead", || {
                        core.pool.stocked(MemoryClass::Shared)
                    });
                    // From here on the idle age is the host clock's.
                    drop(core.pool.hold_idle_clock());
                    device.release_block(unit).expect("a release");
                    pass_events(&device, IDLE_EVENTS);
                    None
                }
            };
            (inside.recv_timeout(PATIENCE)).unwrap_or_else(|_| {
                panic!("{name}: the {hooked:?} hook on the block-maker thread")
            });
            // Takes of the ring on a thread of their own, which the test does not join: one left
            // waiting fails the test, not hangs it. They take free chunks up to the take that asks
            // the block-maker thread for the next block, and, at the test's word, go past every
            // chunk the ring holds free.
            let (done, answer) = mpsc::channel();
            let (go, resume) = mpsc::channel::<()>();
            let (asks, asked) = mpsc::channel();
            let taker = Arc::clone(core);
            thread::spawn(move || {
                let bytes = vec![7u8; CHUNK as usize];
                let mut writes = Writes::default();
                let mut written = Ok(());
                while written.is_ok() && !taker.ring.asked() {
                    written = writes.write(&taker, &bytes).map(drop);
                }
                let _ = asks.send(());
                if written.is_ok() && resume.recv_timeout(PATIENCE).is_ok() {
                    written =
                        (0..4 * SPARE).try_for_each(|_| writes.write(&taker, &bytes).map(drop));
                }
                writes.give_back(&taker);
                // The core goes before the answer, so the device's teardown waits for no taker.
                drop(taker);
                let _ = done.send(written);
            });
            // The word waits for the taking thread's own sight of its ask, not the test's: a word
            // given between the take that asks and that thread's look at the ring would let the
            // block-maker thread end first and withdraw the ask, and the takes, which stop at an
            // ask, would go on without end.
            (asked.recv_timeout(PATIENCE)).unwrap_or_else(|_| {
                panic!("{name}: the ring's ask of the block-maker thread");
            });
            // The hook panics, the ring's ask outstanding, and the pool stops as the thread ends.
            word.send(()).expect("the hook waits for the word");
            within("the pool stopped as the thread ended", || {
                core.pool.stopped()
            });
            // Then the takes, past the free chunks, with the thread ended.
            go.send(()).expect("the takes wait for the word");
            let written = answer.recv_timeout(PATIENCE).unwrap_or_else(|_| {
                panic!(
                    "{name}: the ring's takes still wait {PATIENCE:?} after the block-maker \
                     thread ended in the {hooked:?} hook"
                )
            });
            written.unwrap_or_else(|error| panic!("{name}: a ring write: {error}"));
            match device.take_block(MemoryClass::Shared, 64 << 10) {
                Err(Error::Quiesced) => {}
                other => panic!(
                    "{name}: a take after the block-maker thread ended: {:?}",
                    other.map(|block| block.id)
                ),
            }
            assert!(
                !core.pool.ask(Internal::ZeroSource),
                "{name}: an internal asked of the ended thread"
            );
            drop(held);
            drop(device);
            assert_eq!(
                counters.gauges(),
                Gauges::default(),
                "{name}: gauges after teardown"
            );
            let over = (*lock(&hook.panicked_over)).expect("the allocation panicked over");
            let mut unmapped: Vec<AllocationId> =
                hook.unmapped().iter().map(|u| u.allocation).collect();
            unmapped.sort_unstable();
            let mut mapped: Vec<AllocationId> = (hook.mapped().iter())
                .map(|m| m.allocation)
                .filter(|&allocation| allocation != over)
                .collect();
            mapped.sort_unstable();
            assert_eq!(
                unmapped, mapped,
                "{name}: each allocation mapped unmapped once, none the {hooked:?} hook panicked over"
            );
            println!(
                "memory: {name}: the block-maker thread ended by the {hooked:?} hook's panic; the \
                 ring's takes went on, a take refused as quiesced; metrics {:?}",
                counters.metrics()
            );
        }
    }

    /// Block and allocation numbers run past `u32::MAX` and a take never runs out of them: with
    /// both counters set two short of `u32::MAX` (`Pool::number_from`), three takes of a Shared
    /// block of 17 MiB, each of which draws a block number and an allocation of its own, all
    /// return, each block and each allocation numbered above the one before, so the third's
    /// numbers are past `u32::MAX`.
    #[test]
    fn every_device_numbers_blocks_and_allocations_past_u32_max() {
        const LEN: u64 = 17 << 20;
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let hook = Arc::new(Hook::default());
            let device = device_with(&hook, physical, name);
            device.core().pool.number_from(u32::MAX - 1);
            let blocks: Vec<Block> = (0..3)
                .map(|take| {
                    (device.take_block(MemoryClass::Shared, LEN))
                        .unwrap_or_else(|error| panic!("{name}: take {take}: {error}"))
                })
                .collect();
            for (take, pair) in blocks.windows(2).enumerate() {
                let (before, after) = (&pair[0], &pair[1]);
                assert!(
                    before.id < after.id && before.allocation < after.allocation,
                    "{name}: take {}: block {:?} of allocation {:?} after block {:?} of allocation \
                     {:?}",
                    take + 1,
                    after.id,
                    after.allocation,
                    before.id,
                    before.allocation
                );
            }
            for block in blocks {
                device.release_block(block).expect("a release");
            }
            drop(device);
            assert_each_unmapped_once(name, &hook);
        }
    }

    /// A long block given back is a free range of its long allocation at once, which the next take
    /// of its length lands in: a Shared block of 64 MiB, which takes an allocation of its own, is
    /// taken, given a zeroed buffer, and given back 20 times in a row, each take straight after
    /// the give-back before, with the idle clock held, so the long allocation does not reach its
    /// idle age between them however late the test's thread runs. Only the first take allocates;
    /// the other 19 are long reuses, the
    /// allocation's bytes counted as long reused while a block of a later take is in it, and
    /// nothing is freed.
    #[test]
    fn every_device_takes_a_long_block_given_back_again_at_once() {
        const LEN: u64 = 64 << 20;
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let hook = Arc::new(Hook::default());
            let device = device_with(&hook, physical, name);
            let counters = device.counters();
            let before = counters.metrics();
            let mut made = Vec::new();
            let clock = device.core().pool.hold_idle_clock();
            for round in 0..20 {
                let allocations = counters.metrics().consumer_allocations;
                let block = (device.take_block(MemoryClass::Shared, LEN))
                    .unwrap_or_else(|error| panic!("{name}: round {round}: {error}"));
                let reused = counters.gauges().shared_long_reused_bytes;
                assert_eq!(
                    reused,
                    if round == 0 { 0 } else { LEN },
                    "{name}: round {round}: the long allocation's bytes, reused"
                );
                let buffer = (device.new_buffer(block.id, 0, LEN, Some(0)))
                    .unwrap_or_else(|error| panic!("{name}: round {round}: {error}"));
                drop(buffer);
                device.release_block(block).expect("a release");
                made.push(counters.metrics().consumer_allocations - allocations);
            }
            drop(clock);
            let after = counters.metrics();
            assert_eq!(
                (made[0], made.iter().skip(1).sum::<u64>()),
                (1, 0),
                "{name}: allocations each take made: {made:?}"
            );
            assert_eq!(
                (
                    after.shared_long_reuses - before.shared_long_reuses,
                    after.allocations_freed - before.allocations_freed
                ),
                (19, 0),
                "{name}: takes of the long allocation after its first, and allocations freed"
            );
            assert_eq!(
                counters.gauges().shared_long_reused_bytes,
                0,
                "{name}: no block in it"
            );
            drop(device);
            assert_each_unmapped_once(name, &hook);
        }
    }

    /// The pool's allocations that hold a block in use, as `Gauges::allocations_in_use` counts
    /// them, are those the pool keeps so (`Pool::in_use`): a Shared unit block, a Private unit
    /// block and a long Private block, each taken in an allocation no other block is in, add one
    /// each, and each given back takes its one away, with the idle clock held so no allocation is
    /// freed between.
    #[test]
    fn every_device_counts_its_allocations_in_use_as_the_pool_keeps_them() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let hook = Arc::new(Hook::default());
            let device = device_with(&hook, physical, name);
            let (core, counters) = (device.core(), device.counters());
            let clock = core.pool.hold_idle_clock();
            let counted = || {
                (
                    counters.gauges().allocations_in_use,
                    core.pool.in_use() as u64,
                )
            };
            let (base, kept) = counted();
            assert_eq!(base, kept, "{name}: at the start");
            let (shared, private) = (MemoryClass::Shared, MemoryClass::Private);
            let takes = [
                (shared, shared.block_len()),
                (private, private.block_len()),
                (private, private.block_len() + 1),
            ];
            let mut blocks = Vec::new();
            for (class, len) in takes {
                let block = (device.take_block(class, len))
                    .unwrap_or_else(|error| panic!("{name}: a {class:?} block of {len}: {error}"));
                blocks.push(block);
                let at = base + blocks.len() as u64;
                assert_eq!(counted(), (at, at), "{name}: after {} takes", blocks.len());
            }
            while !blocks.is_empty() {
                let block = blocks.remove(0);
                let id = block.id;
                device.release_block(block).expect("a release");
                within("the block given back", || core.pool.holds(id));
                let at = base + blocks.len() as u64;
                assert_eq!(
                    counted(),
                    (at, at),
                    "{name}: {} blocks still taken",
                    blocks.len()
                );
            }
            drop(clock);
            drop(device);
            assert_each_unmapped_once(name, &hook);
        }
    }

    /// A free of the pool's in flight counts in `Gauges::frees_in_flight` from where its memory
    /// left the pool to its `vkFreeMemory`'s return. A long Private allocation, idle past the idle
    /// age and the idle events, is freed on the block-maker thread, whose unmap of it parks in the
    /// consumer's hook: there the allocation has left the Private idle bytes while `blocks` still
    /// counts it, and the gauge reads 1, so a read that waits for no idle bytes and no free in
    /// flight never takes it for memory still held. Once the free ends the gauge reads 0 and
    /// `blocks` one fewer.
    #[test]
    fn every_device_counts_a_free_in_flight_until_its_memory_is_freed() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let hook = Arc::new(Hook::default());
            let device = device_with(&hook, physical, name);
            let (core, counters) = (device.core(), device.counters());
            let clock = core.pool.hold_idle_clock();
            let len = MemoryClass::Private.block_len() + 1;
            let block = (device.take_block(MemoryClass::Private, len))
                .unwrap_or_else(|error| panic!("{name}: a long Private block: {error}"));
            let (id, long) = (block.id, block.allocation);
            device.release_block(block).expect("a release");
            within("the block given back", || core.pool.holds(id));
            core.pool.await_pass();
            let before = counters.gauges();
            assert_eq!(before.frees_in_flight, 0, "{name}: before the free");
            let (inside, at) = mpsc::channel();
            let (word, waits) = mpsc::channel();
            *lock(&hook.park) = Some(Park {
                inside,
                word: waits,
            });
            clock.advance(IDLE_AGE_NANOS);
            pass_events(&device, IDLE_EVENTS);
            let parked = at.recv_timeout(PATIENCE);
            let parked = parked.unwrap_or_else(|_| panic!("{name}: no free began"));
            assert_eq!(parked, long, "{name}: the long allocation's free");
            let during = counters.gauges();
            assert!(
                during.private_idle_bytes < before.private_idle_bytes,
                "{name}: the Private idle bytes in the free, {} of {}",
                during.private_idle_bytes,
                before.private_idle_bytes
            );
            assert_eq!(
                (during.frees_in_flight, during.blocks),
                (1, before.blocks),
                "{name}: in the free, its unmap parked"
            );
            word.send(()).expect("the parked unmap waits");
            within("the free's end", || counters.gauges().frees_in_flight == 0);
            core.pool.await_pass();
            let after = counters.gauges();
            assert_eq!(
                (after.frees_in_flight, after.blocks),
                (0, before.blocks - 1),
                "{name}: once the free ended"
            );
            drop(clock);
            drop(device);
            assert_each_unmapped_once(name, &hook);
        }
    }

    /// A hold of the idle clock returns once the pass begun before it has ended. With the clock let
    /// go on, the device goes quiet after a second and its block-maker thread frees the units it
    /// made ahead, holding no block; the first one's unmap parks in the consumer's hook. A hold
    /// taken there, on another thread, reads the idle frees as it returns, and they are the same
    /// once the parked free and a further pass have ended. A hold that does not wait reads them
    /// with the free still to be counted, so a test that counts frees under its hold finds one it
    /// did not cause.
    #[test]
    fn every_device_holds_the_idle_clock_once_the_pass_begun_before_has_ended() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let hook = Arc::new(Hook::default());
            let device = device_with(&hook, physical, name);
            let (core, counters) = (device.core(), &device.counters());
            let Stocked { clock, ahead } = stocked(core);
            let (inside, at) = mpsc::channel();
            let (word, waits) = mpsc::channel();
            *lock(&hook.park) = Some(Park {
                inside,
                word: waits,
            });
            drop((ahead, clock));
            let parked = at.recv_timeout(PATIENCE);
            parked.unwrap_or_else(|_| panic!("{name}: no unit freed on the quiet device"));
            thread::scope(|scope| {
                let (returned, held) = mpsc::channel();
                scope.spawn(move || {
                    let clock = core.pool.hold_idle_clock();
                    returned.send((clock, counters.metrics())).ok();
                });
                // Time enough for a hold that does not wait to return with the unmap parked.
                let early = held.recv_timeout(Duration::from_millis(200)).ok();
                word.send(()).expect("the parked unmap waits");
                let (clock, before) = early.unwrap_or_else(|| {
                    (held.recv_timeout(PATIENCE))
                        .unwrap_or_else(|_| panic!("{name}: the hold never returned"))
                });
                core.pool.await_pass();
                let after = counters.metrics();
                assert_eq!(
                    after.allocations_freed, before.allocations_freed,
                    "{name}: idle frees under the hold; by cause {:?} as it returned, {:?} after",
                    before.idle_frees_by_cause, after.idle_frees_by_cause
                );
                drop(clock);
            });
            drop(device);
            assert_each_unmapped_once(name, &hook);
        }
    }

    /// A buffer of 4 KiB in an allocation of its own, given back to the block-maker thread to free
    /// as a parameter ring block is (`Pool::give_back_loose`): one release waiting.
    fn give_back_loose(core: &crate::device::Core) {
        let own = OwnBuffer::make(core, OwnKind::Staging, 4096).expect("a buffer");
        let loose = crate::memory::Loose::Buffer(own, None);
        // SAFETY: nothing uses the buffer or its memory.
        unsafe { core.pool.give_back_loose(loose) };
    }

    /// The idle rule takes its turn while memory given back keeps the block-maker thread's queue
    /// busy. A long Shared allocation is left idle and moved past its idle age on the held idle
    /// clock, which awaits a pass of the thread; the thread is then held inside its free of one
    /// buffer given back (`SubmitCalls::hold_frees`) while `QUEUED` more are given back behind
    /// it, and the idle events pass, which await nothing. Let go, the thread frees the idle
    /// allocation within `TURNS`
    /// of its frees of what was given back: its unmap, parked in the consumer's hook, finds at
    /// least `QUEUED + 1 - TURNS` of them still waiting. A thread that frees everything given
    /// back before it weighs the idle rule keeps idle memory for as long as releases keep coming,
    /// an active program's whole life.
    #[test]
    fn every_device_frees_an_idle_allocation_past_due_while_releases_keep_coming() {
        const QUEUED: u64 = 16;
        const TURNS: u64 = 2;
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let hook = Arc::new(Hook::default());
            let device = device_with(&hook, physical, name);
            let (core, counters) = (device.core(), device.counters());
            let Stocked { clock, ahead } = stocked(core);
            let len = MemoryClass::Shared.block_len() + 1;
            let block = (device.take_block(MemoryClass::Shared, len))
                .unwrap_or_else(|error| panic!("{name}: a long Shared block: {error}"));
            let (id, long) = (block.id, block.allocation);
            device.release_block(block).expect("a release");
            within("the block given back", || core.pool.holds(id));
            core.pool.await_pass();
            // Before the hold: a move of the held clock awaits a pass, which a thread held inside a
            // free cannot run.
            clock.advance(IDLE_AGE_NANOS);
            let waiting = counters.gauges().releases_waiting;
            // The frees go on again however the test ends, so the device's teardown never waits on
            // a held one.
            struct Held<'a>(&'a crate::submit_calls::SubmitCalls);
            impl Drop for Held<'_> {
                fn drop(&mut self) {
                    self.0.hold_frees(false);
                }
            }
            core.submit_calls.hold_frees(true);
            let held = Held(&core.submit_calls);
            give_back_loose(core);
            within("the block-maker thread inside the first free", || {
                core.submit_calls.freeing()
            });
            for _ in 0..QUEUED {
                give_back_loose(core);
            }
            let (inside, at) = mpsc::channel();
            let (word, waits) = mpsc::channel();
            *lock(&hook.park) = Some(Park {
                inside,
                word: waits,
            });
            pass_events(&device, IDLE_EVENTS);
            drop(held);
            let parked = at.recv_timeout(PATIENCE);
            let left = counters.gauges().releases_waiting - waiting;
            word.send(()).ok();
            let parked = parked.unwrap_or_else(|_| panic!("{name}: no idle free began"));
            assert_eq!(parked, long, "{name}: the idle allocation's free");
            assert!(
                left > QUEUED - TURNS,
                "{name}: the idle allocation past due freed with {left} of the {} given back still \
                 waiting, at least {} expected",
                QUEUED + 1,
                QUEUED + 1 - TURNS
            );
            within("everything given back freed", || {
                counters.gauges().releases_waiting == waiting
            });
            drop((ahead, clock));
            drop(device);
            assert_each_unmapped_once(name, &hook);
        }
    }

    /// Checks each free of `frees` (when its allocation became idle, when its free began and
    /// ended, on the idle clock) began at its idle age or after, and after the free before it
    /// ended: one at a time. The idle events are counted by the tests that pass them. How long past
    /// its idle age a free begins is a time, which this suite does not judge: the harness's own
    /// rows `idle_frees` and `idle_frees_under_commits` judge it, each alone.
    fn assert_freed_at_the_idle_age(name: &str, frees: &[(u64, u64, u64)]) {
        let mut ended = 0;
        for (index, &(since, began, end)) in frees.iter().enumerate() {
            let due = since + IDLE_AGE_NANOS;
            assert!(
                began >= due,
                "{name}: free {index} began {} us idle",
                (began - since) / 1000
            );
            assert!(
                began >= ended && end >= began,
                "{name}: free {index} began {} us before the free before it ended",
                ended.saturating_sub(began) / 1000
            );
            ended = end;
        }
    }

    /// Each idle allocation but the reserve is freed once passed over, oldest first: four Shared
    /// blocks of 16 MiB, taken beside a small block once the block-maker thread made each one's
    /// allocation ahead, and given back, leave their allocations idle beside the one made ahead
    /// after them, which no block was ever taken from. The class's reserve is the fourth's
    /// allocation, the last of those that held a block; the one made ahead is weighed as the rest,
    /// idle since it was made. The oldest idle age gauge is no older than the held clock. A take of
    /// their length, the idle clock held from before the give-back, lands in the oldest, the first
    /// fit, counted in the bucket of its idle time, and holds it. The clock moved past the idle
    /// age frees none of the other three while fewer than the idle events came; once they came,
    /// the second's, the third's and the one made ahead are freed, one at a time, after the hook's
    /// unmap of each, on the block-maker thread: all three idle since the held clock's one time,
    /// they go in the order they were made. Given back again, the first is freed once both have
    /// passed from then, and so is the small block's allocation once its block is given back. The
    /// reserve stays past both, unweighed: the oldest idle age gauge reads 0. Every free is counted
    /// passed over. Nothing commits, and the held clock keeps the device from being quiet.
    #[test]
    fn every_device_frees_each_idle_allocation_once_passed_over() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let hook = Arc::new(Hook::default());
            let device = device_with(&hook, physical, name);
            let core = device.core();
            let counters = device.counters();
            let len = MemoryClass::Shared.block_len();
            let small = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|error| panic!("{name}: a small block: {error}"));
            let taken: Vec<Block> = (0..4)
                .map(|_| {
                    within("a Shared unit made ahead", || {
                        core.pool.stocked(MemoryClass::Shared)
                    });
                    (device.take_block(MemoryClass::Shared, len))
                        .unwrap_or_else(|error| panic!("{name}: a block: {error}"))
                })
                .collect();
            within("the reserve made ahead", || {
                core.pool.stocked(MemoryClass::Shared)
            });
            let four: Vec<AllocationId> = taken.iter().map(|block| block.allocation).collect();
            // The one no block was taken from.
            let unused = (core.pool.allocations(MemoryClass::Shared).iter())
                .find(|&&(_, _, live, _)| live == 0)
                .map(|&(allocation, ..)| allocation)
                .unwrap_or_else(|| panic!("{name}: the unit made ahead"));
            let ids: Vec<BlockId> = taken.iter().map(|block| block.id).collect();
            let small_id = small.id;
            let before = counters.metrics();
            // The idle clock held until the take below: none of the four reaches the idle age
            // before it, however late this thread runs.
            let clock = core.pool.hold_idle_clock();
            let releasing = crate::host_time();
            for block in taken {
                device.release_block(block).expect("a release");
            }
            within("the four given back", || {
                ids.iter().all(|&id| core.pool.holds(id))
            });
            // The idle rule's gauges are the block-maker thread's, set in its pass.
            core.pool.await_pass();
            let gauges = counters.gauges();
            let read = crate::host_time();
            assert_eq!(
                (gauges.shared_idle_bytes, gauges.shared_reserve_bytes),
                (5 * len, len),
                "{name}: four idle and the reserve"
            );
            assert!(
                gauges.shared_idle_age_nanos > 0
                    && gauges.shared_idle_age_nanos <= read - clock.at(),
                "{name}: the oldest idle age, {} us, {} us after the clock was held",
                gauges.shared_idle_age_nanos / 1000,
                (read - clock.at()) / 1000
            );

            // The oldest taken again: its idle time ends, counted by how long it was idle.
            let again = (device.take_block(MemoryClass::Shared, len))
                .unwrap_or_else(|error| panic!("{name}: a block: {error}"));
            let again_id = again.id;
            let taken = crate::host_time();
            assert_eq!(
                (again.allocation, again.offset),
                (four[0], 0),
                "{name}: the first fit, the oldest"
            );
            let reuses = counters.metrics().idle_reuses_by_age;
            let new = |at: usize| reuses[at] - before.idle_reuses_by_age[at];
            let ages = 0..=reuse_bucket(taken - releasing);
            assert_eq!(
                (
                    ages.clone().map(new).sum::<u64>(),
                    (0..7).map(new).sum::<u64>()
                ),
                (1, 1),
                "{name}: taken again at most {} us idle, buckets {ages:?}: {reuses:?}",
                (taken - releasing) / 1000
            );

            // Past the idle age with fewer than the idle events: none of the other three goes.
            clock.advance(IDLE_AGE_NANOS);
            assert_eq!(
                core.pool.frees().len(),
                0,
                "{name}: freed past the idle age before the idle events came"
            );
            // The idle events come: the second's, the third's and the one never used are freed, in
            // the order they were made; the fourth's is the reserve.
            pass_events(&device, IDLE_EVENTS);
            within("three idle Shared allocations freed", || {
                core.pool.frees().len() == 3 && !core.submit_calls.freeing()
            });
            assert_freed_at_the_idle_age(name, &core.pool.frees());
            let unmapped = hook.unmapped();
            assert_eq!(unmapped.len(), 3, "{name}: {unmapped:?}");
            for (unmapped, allocation) in unmapped.iter().zip([four[1], four[2], unused]) {
                assert_eq!(unmapped.allocation, allocation, "{name}: {unmapped:?}");
                assert_eq!(unmapped.thread.as_deref(), Some("m2v-blocks"), "{name}");
            }
            clock.advance(IDLE_AGE_NANOS);
            pass_events(&device, IDLE_EVENTS);
            core.pool.await_pass();
            assert_eq!(
                core.pool.frees().len(),
                3,
                "{name}: the block taken again is not freed while held"
            );

            // Given back again: freed once both have passed from now.
            let released = clock.at();
            device.release_block(again).expect("a release");
            within("the block taken again given back", || {
                core.pool.holds(again_id)
            });
            clock.advance(IDLE_AGE_NANOS);
            pass_events(&device, IDLE_EVENTS);
            within("the fourth freed", || {
                core.pool.frees().len() == 4 && !core.submit_calls.freeing()
            });
            let frees = core.pool.frees();
            assert!(
                frees[3].0 >= released,
                "{name}: the fourth's idle time starts at its second give-back"
            );
            assert_freed_at_the_idle_age(name, &frees[3..]);
            assert_eq!(hook.unmapped()[3].allocation, four[0], "{name}: the first");
            let whole: Vec<AllocationId> = (core.pool.allocations(MemoryClass::Shared).iter())
                .filter(|&&(_, _, live, _)| live == 0)
                .map(|&(allocation, ..)| allocation)
                .collect();
            assert_eq!(whole, [four[3]], "{name}: the reserve, the fourth's");

            // The small block's allocation freed once passed over too; the reserve kept past it,
            // unweighed.
            device.release_block(small).expect("a release");
            within("the small block given back", || core.pool.holds(small_id));
            clock.advance(IDLE_AGE_NANOS);
            pass_events(&device, IDLE_EVENTS);
            within("the small block's allocation freed", || {
                core.pool.frees().len() == 5 && !core.submit_calls.freeing()
            });
            clock.advance(IDLE_AGE_NANOS);
            pass_events(&device, IDLE_EVENTS);
            core.pool.await_pass();
            assert_eq!(
                core.pool.frees().len(),
                5,
                "{name}: no free past the small block's: the reserve stays"
            );
            let gauges = counters.gauges();
            assert_eq!(
                (
                    gauges.blocks,
                    gauges.shared_idle_bytes,
                    gauges.shared_idle_age_nanos
                ),
                (at_rest(&device), len, 0),
                "{name}: the reserve of each class, kept and unweighed"
            );
            let metrics = counters.metrics();
            let freed = |at: usize| metrics.idle_frees_by_age[at] - before.idle_frees_by_age[at];
            let passed_over =
                metrics.idle_frees_by_cause.passed_over - before.idle_frees_by_cause.passed_over;
            assert_eq!(
                (
                    metrics.allocations_freed - before.allocations_freed,
                    freed(0),
                    passed_over
                ),
                (5, 0, 5),
                "{name}: five frees, none before the idle age, each passed over: {:?}, {:?}",
                metrics.idle_frees_by_age,
                metrics.idle_frees_by_cause
            );
            drop(clock);
            drop(device);
            assert_eq!(
                counters.gauges(),
                Gauges::default(),
                "{name}: gauges after teardown"
            );
            assert_each_unmapped_once(name, &hook);
            println!(
                "memory: {name}: idle allocations freed at their idle age, frees {:?}; metrics {:?}",
                free_times(&frees),
                counters.metrics()
            );
        }
    }

    /// A class whose idle allocations were passed over holds one wholly free unit and no other: in
    /// each class, three blocks of 16 MiB, each taken once the block-maker thread made its unit
    /// ahead, leave the class four units, three in use and the reserve made after them. Given
    /// back, the third's is the class's reserve, the last of those that held a block; the first's,
    /// the second's and the one made ahead, which no block was ever taken from, are freed once the
    /// idle age and the idle events have passed; the reserve stays, unweighed, and nothing more is
    /// made or freed past them again.
    /// Nothing commits, and the held clock keeps the device from being quiet. Each store the pool
    /// keeps of a class has a reserve of its own.
    #[test]
    fn every_device_keeps_one_wholly_free_unit_per_class_once_passed_over() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        const CLASSES: [MemoryClass; 2] = [MemoryClass::Private, MemoryClass::Shared];
        for (name, physical) in &devices {
            let hook = Arc::new(Hook::default());
            let device = device_with(&hook, physical, name);
            let core = device.core();
            let counters = device.counters();
            let unit = MemoryClass::Shared.block_len();
            let mut blocks = Vec::new();
            for class in CLASSES {
                for _ in 0..3 {
                    within("a unit made ahead", || core.pool.stocked(class));
                    blocks.push(
                        (device.take_block(class, unit))
                            .unwrap_or_else(|error| panic!("{name}: a {class:?} block: {error}")),
                    );
                }
                within("the reserve made ahead", || core.pool.stocked(class));
            }
            let whole = |class: MemoryClass| {
                (core.pool.allocations(class).into_iter())
                    .filter(|&(_, len, live, free)| len == unit && live == 0 && free == len)
                    .count()
            };
            let reserves = |class: MemoryClass| core.pool.of(class).count();
            for class in CLASSES {
                assert_eq!(
                    (core.pool.allocations(class).len(), whole(class)),
                    (3 + reserves(class), reserves(class)),
                    "{name}: {class:?}: three units in use and the reserve"
                );
            }
            let made = counters.metrics().blocks_made;
            let thirds = [blocks[2].allocation, blocks[5].allocation];
            let ids: Vec<BlockId> = blocks.iter().map(|block| block.id).collect();
            // The idle clock held until the units are counted: none reaches the idle age before,
            // however late this thread runs.
            let clock = core.pool.hold_idle_clock();
            for block in blocks {
                device.release_block(block).expect("a release");
            }
            within("the six given back", || {
                ids.iter().all(|&id| core.pool.holds(id))
            });
            for class in CLASSES {
                assert_eq!(
                    whole(class),
                    3 + reserves(class),
                    "{name}: {class:?}: the wholly free units"
                );
            }
            clock.advance(IDLE_AGE_NANOS);
            pass_events(&device, IDLE_EVENTS);
            within("six idle allocations freed", || {
                core.pool.frees().len() == 6 && !core.submit_calls.freeing()
            });
            assert_freed_at_the_idle_age(name, &core.pool.frees());
            clock.advance(IDLE_AGE_NANOS);
            pass_events(&device, IDLE_EVENTS);
            core.pool.await_pass();
            let gauges = counters.gauges();
            for (class, third) in CLASSES.into_iter().zip(thirds) {
                let allocations = core.pool.allocations(class);
                assert_eq!(
                    (allocations.len(), whole(class)),
                    (reserves(class), reserves(class)),
                    "{name}: {class:?}: one wholly free unit and no other: {allocations:?}"
                );
                assert!(
                    allocations.iter().any(|&(kept, ..)| kept == third),
                    "{name}: {class:?}: the third's unit, {third:?}: {allocations:?}"
                );
            }
            assert_eq!(
                (
                    core.pool.frees().len() as u64,
                    counters.metrics().blocks_made - made
                ),
                (6, 0),
                "{name}: nothing more freed or made past the idle age"
            );
            assert_eq!(
                (
                    gauges.shared_reserve_bytes,
                    gauges.private_reserve_bytes,
                    gauges.shared_idle_age_nanos,
                    gauges.private_idle_age_nanos
                ),
                (unit, unit * reserves(MemoryClass::Private) as u64, 0, 0),
                "{name}: each class's reserve, unweighed"
            );
            let frees = core.pool.frees();
            drop(clock);
            drop(device);
            assert_eq!(
                counters.gauges(),
                Gauges::default(),
                "{name}: gauges after teardown"
            );
            assert_each_unmapped_once(name, &hook);
            println!(
                "memory: {name}: one wholly free unit per class once idle, frees {:?}; metrics {:?}",
                free_times(&frees),
                counters.metrics()
            );
        }
    }

    /// An allocation a take longer than the unit made for itself is never the reserve: a Shared
    /// block of 64 MiB, given back, leaves its allocation idle with free bytes, newer than the
    /// class's first one, and nothing else of the class live. The long allocation is freed by the
    /// block-maker thread on its own once the idle age and the idle events have passed, and not
    /// before (waited for, with no bound on how late), and the class keeps its unit allocation as
    /// its reserve, unweighed. Nothing commits, and the held clock keeps the device from being
    /// quiet.
    #[test]
    fn every_device_frees_a_long_allocation_whose_block_s_bytes_are_free_once_passed_over() {
        const MIB: u64 = 1 << 20;
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let hook = Arc::new(Hook::default());
            let device = device_with(&hook, physical, name);
            let core = device.core();
            let counters = device.counters();
            let unit = MemoryClass::Shared.block_len();
            let long = (device.take_block(MemoryClass::Shared, 64 * MIB))
                .unwrap_or_else(|error| panic!("{name}: a block of 64 MiB: {error}"));
            let allocation = long.allocation;
            let clock = core.pool.hold_idle_clock();
            device.release_block(long).expect("a release");
            clock.advance(IDLE_AGE_NANOS);
            pass_events(&device, IDLE_EVENTS);
            within("the long allocation freed", || {
                core.pool.frees().len() == 1 && !core.submit_calls.freeing()
            });
            assert_freed_at_the_idle_age(name, &core.pool.frees());
            let unmapped = hook.unmapped();
            assert_eq!(
                unmapped.iter().map(|u| u.allocation).collect::<Vec<_>>(),
                [allocation],
                "{name}: the long allocation unmapped, and no other"
            );
            clock.advance(IDLE_AGE_NANOS);
            pass_events(&device, IDLE_EVENTS);
            core.pool.await_pass();
            let gauges = counters.gauges();
            assert_eq!(
                (
                    gauges.blocks,
                    gauges.shared_idle_bytes,
                    gauges.shared_reserve_bytes,
                    gauges.shared_idle_age_nanos
                ),
                (at_rest(&device), unit, unit, 0),
                "{name}: one unit allocation of each class, the Shared one the reserve"
            );
            assert_eq!(
                core.pool.frees().len(),
                1,
                "{name}: no second free: the reserve stays"
            );
            drop(clock);
            drop(device);
            assert_eq!(
                counters.gauges(),
                Gauges::default(),
                "{name}: gauges after teardown"
            );
            assert_each_unmapped_once(name, &hook);
            println!(
                "memory: {name}: a long allocation with free bytes freed once passed over; \
                 metrics {:?}",
                counters.metrics()
            );
        }
    }

    /// A lost device's report places an address in the pool's allocation the idle rule freed: a
    /// Shared block of 64 MiB, an allocation of its own, given back with nothing in flight and
    /// freed once passed over, is the one range that holds an address in it, freed with nothing in
    /// flight and none waited for; a live block's allocation holds an address in it, live; and an
    /// exported block, where the device exports a handle, is the one live range that holds an
    /// address in it, by its number.
    #[test]
    fn every_device_places_an_address_in_an_allocation_freed_once_passed_over() {
        const MIB: u64 = 1 << 20;
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        let at = |address| crate::FaultAddress {
            kind: vk::DeviceFaultAddressTypeEXT::READ_INVALID,
            address,
            precision: 0x1000,
        };
        for (name, physical) in &devices {
            let hook = Arc::new(Hook::default());
            let device = device_with(&hook, physical, name);
            let core = device.core();
            let live = (device.take_block(MemoryClass::Shared, MIB))
                .unwrap_or_else(|error| panic!("{name}: a block of 1 MiB: {error}"));
            let long = (device.take_block(MemoryClass::Shared, 64 * MIB))
                .unwrap_or_else(|error| panic!("{name}: a block of 64 MiB: {error}"));
            let (allocation, address) = (
                long.allocation,
                long.gpu_address.expect("a taken block's address"),
            );
            let clock = core.pool.hold_idle_clock();
            device.release_block(long).expect("a release");
            clock.advance(IDLE_AGE_NANOS);
            pass_events(&device, IDLE_EVENTS);
            within("the long allocation freed", || {
                core.pool.frees().len() == 1 && !core.submit_calls.freeing()
            });
            drop(clock);
            let freed = core
                .spans
                .place(&at(address + 32 * MIB), crate::host_time());
            let holders: Vec<_> = (freed.holders.iter())
                .map(|range| {
                    let free = range.freed.map(|free| (free.in_flight, free.waited_for));
                    (range.kind, range.address, range.len, free)
                })
                .collect();
            let kind = crate::RangeKind::Allocation(allocation, MemoryClass::Shared);
            assert_eq!(
                holders,
                [(kind, address, 64 * MIB, Some((0, None)))],
                "{name}: the freed allocation alone, nothing in flight at its free: {freed}"
            );
            let held = core.spans.place(
                &at(live.gpu_address.expect("a taken block's address")),
                crate::host_time(),
            );
            let kind = crate::RangeKind::Allocation(live.allocation, MemoryClass::Shared);
            assert!(
                matches!(held.holders.as_slice(),
                    [range] if range.kind == kind && range.freed.is_none()),
                "{name}: the live block's allocation, live: {held}"
            );
            device.release_block(live).expect("a release");
            let exported = (ExportHandle::ALL.into_iter())
                .find_map(|handle| device.new_exported_block(handle, MIB).ok());
            if let Some((exported, _export)) = exported {
                let buffer = (device.new_buffer(exported.id, 0, MIB, None)).expect("a buffer");
                let place =
                    (core.spans).place(&at(buffer.gpu_address() + 0x2000), crate::host_time());
                let kind = crate::RangeKind::Export(exported.id);
                // The live range comes first; a freed one at the same addresses, as the long
                // allocation's where the driver gives its addresses again, follows it.
                assert!(
                    matches!(place.holders.as_slice(), [range, rest @ ..]
                        if range.kind == kind && range.freed.is_none()
                            && rest.iter().all(|range| range.freed.is_some())),
                    "{name}: the exported block, by its number, the one live range: {place}"
                );
                println!("memory: {name}: {place}");
            }
            drop(device);
            assert_each_unmapped_once(name, &hook);
            println!("memory: {name}: {freed}; {held}");
        }
    }

    /// The bucket of [`Metrics::idle_reuses_by_age`](crate::Metrics::idle_reuses_by_age) an idle
    /// time of `nanos` counts in: the runtime's upper bounds, 50, 100, 250, 500, 1000 and
    /// 2000 ms.
    fn reuse_bucket(nanos: u64) -> usize {
        ([50, 100, 250, 500, 1000, 2000].iter())
            .position(|&ms: &u64| nanos < ms * 1_000_000)
            .unwrap_or(6)
    }

    /// Each free's idle time when it began and its length, in microseconds.
    fn free_times(frees: &[(u64, u64, u64)]) -> Vec<(u64, u64)> {
        (frees.iter())
            .map(|&(since, began, end)| ((began - since) / 1000, (end - began) / 1000))
            .collect()
    }

    /// Steady commits hold no idle allocation past the idle events, and a submission during a free
    /// is counted. A command buffer is committed every 2 ms, each one of the device's events;
    /// 0.5 seconds in, a Shared block of 16 MiB that fills an allocation is given back, which
    /// leaves the class two wholly free units, one too many: the one given back stays, the class's
    /// reserve, and the one made ahead, which no block was ever taken from, goes once passed over
    /// since it was made. A second is given back once that free ended and the Shared idle bytes
    /// were seen back at the made-ahead amount: the later made of the two given back stays, and the
    /// first's goes once passed over since its own give-back; the commits stop once that free
    /// ended. Each free begins after the give-back that set it off, at the freed unit's own idle
    /// age or after and once the idle events were committed since that unit became idle, one at a
    /// time, while the commits go on, and once they stop the Shared idle bytes are the made-ahead
    /// amount they were before. Then the free a third give-back sets off is held open: a command
    /// buffer committed with a fill during it is counted as a submission during a free, and one
    /// committed once the free ended is not.
    #[test]
    fn every_device_frees_idle_allocations_once_passed_over_under_steady_commits() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device = Device::new(physical, idle_clock_held())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let core = device.core();
            let counters = device.counters();
            let queue = device.new_command_queue(1).expect("a queue");
            let len = MemoryClass::Shared.block_len();
            let target = (device.take_block(MemoryClass::Private, 4096))
                .unwrap_or_else(|error| panic!("{name}: a block: {error}"));
            let buffer = (device.new_buffer(target.id, 0, 256, None)).expect("a buffer");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            command_buffer.commit().expect("a commit");
            command_buffer
                .wait_until_completed()
                .expect("a wait outside a scheduled handler");
            let mut blocks: Vec<Block> = (0..3)
                .map(|_| {
                    (device.take_block(MemoryClass::Shared, len))
                        .unwrap_or_else(|error| panic!("{name}: a block: {error}"))
                })
                .collect();
            within("the Shared reserve", || {
                core.pool.stocked(MemoryClass::Shared)
            });
            let made_ahead = counters.gauges().shared_idle_bytes;
            assert_eq!(made_ahead, len, "{name}: one Shared allocation made ahead");
            // By number: the pool promises no order, as it lists a unit once it is made, which a
            // busy machine may have done for the one made ahead before a take's.
            let sorted = |units: &[AllocationId]| {
                let mut units = units.to_vec();
                units.sort_unstable();
                units
            };
            let three: Vec<AllocationId> = blocks.iter().map(|block| block.allocation).collect();
            let units = || {
                let listed: Vec<_> = (core.pool.allocations(MemoryClass::Shared).iter())
                    .map(|&(allocation, ..)| allocation)
                    .collect();
                sorted(&listed)
            };
            let all = units();
            assert!(
                all.len() == 4 && three.iter().all(|unit| all.contains(unit)),
                "{name}: the three blocks' units and the one made ahead: {all:?}, {three:?}"
            );
            let before = counters.metrics();
            // From here on the frees are the host clock's, while the commits go on.
            drop(core.pool.hold_idle_clock());

            // Commits every 2 ms: a block given back 0.5 seconds in, the second once the first's
            // free ended, until the second's free ended.
            let started = Instant::now();
            let mut given = Vec::new();
            let mut between = None;
            let mut commits = 0;
            // When each commit returned, on the host's clock.
            let mut committed = Vec::new();
            let ended =
                |count: usize| core.pool.frees().len() == count && !core.submit_calls.freeing();
            while !(given.len() == 2 && ended(2)) {
                assert!(
                    started.elapsed() < Duration::from_secs(120),
                    "{name}: the frees"
                );
                if given.is_empty() && started.elapsed() >= Duration::from_millis(500) {
                    given.push(crate::host_time());
                    device.release_block(blocks.remove(0)).expect("a release");
                } else if given.len() == 1 && ended(1) {
                    between = Some((counters.gauges().shared_idle_bytes, units()));
                    given.push(crate::host_time());
                    device.release_block(blocks.remove(0)).expect("a release");
                }
                let command_buffer = queue.command_buffer().expect("a command buffer");
                command_buffer.commit().expect("a commit");
                committed.push(crate::host_time());
                commits += 1;
                thread::sleep(Duration::from_millis(2));
            }
            let stopped = crate::host_time();
            let frees = core.pool.frees();
            assert_eq!(frees.len(), 2, "{name}: both freed during the commits");
            assert_freed_at_the_idle_age(name, &frees);
            for ((since, began, end), given) in frees.iter().zip(&given) {
                assert!(
                    began >= given && *end < stopped,
                    "{name}: freed after the give-back that set it off, while the commits went on"
                );
                // Each commit returned between the freed unit becoming idle, its make or its
                // give-back, and the free's beginning was counted before the free began; the one
                // returning as it began may have been too.
                let between = (committed.iter())
                    .filter(|&at| at > since && at < began)
                    .count() as u64;
                assert!(
                    between + 1 >= IDLE_EVENTS,
                    "{name}: freed {between} commits after it became idle, fewer than the idle \
                     events"
                );
            }
            assert_eq!(
                (between, counters.gauges().shared_idle_bytes, units()),
                (
                    Some((made_ahead, sorted(&three))),
                    made_ahead,
                    sorted(&three[1..])
                ),
                "{name}: the idle bytes back to the made-ahead amount, the unit made ahead freed \
                 first and the first given back second"
            );
            let steady = counters.metrics();
            println!(
                "memory: {name}: {commits} commits, {} of them during the frees; frees {:?}",
                steady.submissions_during_frees - before.submissions_during_frees,
                free_times(&frees)
            );

            // A free held open: a submission during it is counted, one after it is not.
            let fill = |buffer: &crate::Buffer| {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let (to, at) = vk_buffer(&device, target.id);
                command_buffer
                    .record_for_test(&[buffer], |device, command| {
                        // SAFETY: the command buffer is recording; the block is held.
                        unsafe { device.cmd_fill_buffer(command, to, at, 256, 7) };
                    })
                    .expect("a fill");
                command_buffer.commit().expect("a commit");
                command_buffer
                    .wait_until_completed()
                    .expect("a wait outside a scheduled handler");
            };
            core.submit_calls.hold_frees(true);
            device.release_block(blocks.remove(0)).expect("a release");
            pass_events(&device, IDLE_EVENTS);
            within("a free held open", || core.submit_calls.freeing());
            fill(&buffer);
            assert_eq!(
                counters.metrics().submissions_during_frees,
                steady.submissions_during_frees + 1,
                "{name}: the submission during the free"
            );
            core.submit_calls.hold_frees(false);
            within("the third freed", || {
                core.pool.frees().len() == 3 && !core.submit_calls.freeing()
            });
            fill(&buffer);
            assert_eq!(
                counters.metrics().submissions_during_frees,
                steady.submissions_during_frees + 1,
                "{name}: the submission after the free"
            );
            drop((buffer, target, queue));
            drop(device);
            within("the teardown", || counters.gauges() == Gauges::default());
            println!(
                "memory: {name}: frees once passed over under steady commits; metrics {:?}",
                counters.metrics()
            );
        }
    }

    /// Seeded takes and releases of mixed lengths across both classes, with the block-maker
    /// thread running: every take and release returns within a minute, every block's allocation
    /// was mapped before the take returned it, every allocation mapped is unmapped once by the
    /// end, on the block-maker thread or the dropping one, and every gauge reads zero after
    /// teardown.
    #[test]
    fn every_device_returns_every_seeded_take_and_release_of_mixed_lengths() {
        use std::sync::mpsc::RecvTimeoutError;
        const OPS: usize = 300;
        /// The most live bytes of a class the run keeps: past it, it releases.
        const MOST: u64 = 192 << 20;
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        let this_thread = thread::current().name().map(str::to_string);
        for (name, physical) in &devices {
            let hook = Arc::new(Hook::default());
            let device = device_with(&hook, physical, name);
            // The idle rule frees on the host's clock throughout.
            drop(device.core().pool.hold_idle_clock());
            let counters = device.counters();
            let worker = device.clone();
            let mappings = Arc::clone(&hook);
            let (sender, receiver) = std::sync::mpsc::channel();
            let run = thread::spawn(move || -> Result<Vec<BlockId>, String> {
                const MIB: u64 = 1 << 20;
                let mut seed: u64 = 0x2545_F491_4F6C_DD1D;
                let mut next = move || {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    seed
                };
                let lens = [64 << 10, MIB, 3 * MIB, 16 * MIB, 20 * MIB, 40 * MIB];
                let index = |class: MemoryClass| usize::from(class == MemoryClass::Shared);
                let mut live: Vec<Block> = Vec::new();
                let mut bytes = [0u64; 2];
                let mut handed = Vec::new();
                for op in 0..OPS {
                    let full = bytes.iter().any(|&bytes| bytes > MOST);
                    if !live.is_empty() && (full || next() % 3 == 0) {
                        let block = live.swap_remove((next() % live.len() as u64) as usize);
                        bytes[index(block.class)] -= block.len;
                        (worker.release_block(block)).map_err(|error| format!("{op}: {error}"))?;
                    } else {
                        let class = match next() % 2 {
                            0 => MemoryClass::Shared,
                            _ => MemoryClass::Private,
                        };
                        let len = lens[(next() % lens.len() as u64) as usize];
                        let block = (worker.take_block(class, len))
                            .map_err(|error| format!("{op}: {class:?} {len}: {error}"))?;
                        if !(mappings.mapped().iter()).any(|m| m.allocation == block.allocation) {
                            return Err(format!(
                                "{op}: {class:?} {len}: its allocation not mapped"
                            ));
                        }
                        bytes[index(class)] += block.len;
                        handed.push(block.id);
                        live.push(block);
                    }
                    if sender.send(op).is_err() {
                        break;
                    }
                }
                drop(live);
                drop(worker);
                Ok(handed)
            });
            for op in 0..OPS {
                match receiver.recv_timeout(Duration::from_secs(60)) {
                    Ok(_) => {}
                    Err(RecvTimeoutError::Timeout) => {
                        panic!("{name}: operation {op} did not return within a minute")
                    }
                    Err(RecvTimeoutError::Disconnected) => break,
                }
            }
            let mut handed = (run.join())
                .expect("the run's thread")
                .unwrap_or_else(|error| panic!("{name}: operation {error}"));
            drop(device);
            assert_eq!(
                counters.gauges(),
                Gauges::default(),
                "{name}: gauges after teardown"
            );
            handed.sort_unstable();
            handed.dedup();
            assert_each_unmapped_once(name, &hook);
            for unmapped in hook.unmapped() {
                assert!(
                    unmapped.thread.as_deref() == Some("m2v-blocks")
                        || unmapped.thread == this_thread,
                    "{name}: unmapped on {:?}",
                    unmapped.thread
                );
            }
            println!(
                "memory: {name}: {OPS} seeded takes and releases, {} blocks; metrics {:?}",
                handed.len(),
                counters.metrics()
            );
        }
    }

    /// With the device's `maxMemoryAllocationCount` answered as the first allocations', the zero
    /// source's and the ring block's ([`blocks_at_rest`]), the count is reached once the
    /// block-maker thread made the last two: its staging region is refused, and so is its next
    /// Private allocation once a texture's block takes the first one whole. Past the count, a
    /// texture longer than an allocation, whose block takes an allocation of its own, and the
    /// staging region the first copy makes where the block-maker thread made none are
    /// `Limit::MemoryAllocations` with the device's count, refused before the driver is called,
    /// the gauges unchanged; textures placed in the texture block still come and go; and every
    /// gauge reads zero after teardown.
    #[test]
    fn every_device_refuses_an_allocation_past_its_count() {
        use crate::{IndexClass, PixelFormat, Region, TextureDescriptor, TextureType};
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let count = blocks_at_rest(name, physical);
            let device = Device::open(physical, idle_clock_held(), |limits| {
                limits.max_memory_allocation_count = count;
            })
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            let counters = device.counters();
            device.core().pool.await_internals();
            let gauges = counters.gauges();
            assert_eq!(
                (gauges.blocks, gauges.staging_bytes),
                (u64::from(count), 0),
                "{name}: the first allocations, the zero source and the ring's block, no region"
            );
            device
                .grant_indices(IndexClass::Texture, 4096, 16)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 4, 4);
            let first = (device.new_texture(&d, Some(4096)))
                .unwrap_or_else(|error| panic!("{name}: the first texture: {error}"));
            // Three layers of 4096 x 4096 RGBA16Float, 384 MiB: longer than an allocation.
            let mut large = TextureDescriptor::new(
                TextureType::Type2DArray,
                PixelFormat::RGBA16Float,
                4096,
                4096,
            );
            large.array_length = 3;
            match device.new_texture(&large, Some(4097)) {
                Err(Error::Limit(Limit::MemoryAllocations { max })) if max == count => {}
                Err(error) => panic!("{name}: a long texture past the count: {error}"),
                Ok(_) => panic!("{name}: a long texture past the count was made"),
            }
            let gauges = counters.gauges();
            assert_eq!(
                (gauges.blocks, gauges.textures, gauges.descriptor_slots),
                (u64::from(count), 1, 1),
                "{name}: after the refused texture"
            );
            let whole = Region {
                origin: [0; 3],
                size: [4, 4, 1],
            };
            match first.replace_region(whole, 0, 0, crate::HostBytes::from(&[0x5A; 64][..]), 16, 64)
            {
                Err(Error::Limit(Limit::MemoryAllocations { max })) if max == count => {}
                other => panic!("{name}: the staging region past the count: {other:?}"),
            }
            assert_eq!(
                counters.gauges().blocks,
                u64::from(count),
                "{name}: after the refused staging region"
            );
            // Placed in the texture block: no allocation.
            let placed: Vec<_> = (4097..4105)
                .map(|index| {
                    (device.new_texture(&d, Some(index)))
                        .unwrap_or_else(|error| panic!("{name}: texture {index}: {error}"))
                })
                .collect();
            assert_eq!(counters.gauges().blocks, u64::from(count), "{name}");
            drop(placed);
            drop(first);
            drop(device);
            within("the teardown", || counters.gauges() == Gauges::default());
            println!("memory: {name}: refused past {count} allocations");
        }
    }

    /// A zeroed Private buffer's fill goes ahead of the next command buffer committed, before a
    /// copy that command buffer makes into the buffer: each copied range holds the copy, the rest
    /// of the buffer from its `zero_from` reads zero, a copy into the bytes before `zero_from`
    /// holds as well, and the block's bytes outside the buffer are as they were. A `zero_from` at
    /// the length zeroes nothing. A texture placed in a block zeroes nothing.
    #[test]
    fn every_device_fills_a_zeroed_private_buffer_before_a_copy_into_it_in_the_next_command_buffer()
    {
        use crate::IndexClass;
        const LEN: u64 = 4096;
        const AT: u64 = 1024;
        const SPAN: u64 = 2 * AT + LEN;
        // The copies' source, at 64 KiB in the Shared block: a pattern with no zero byte.
        const SOURCE: u64 = 64 << 10;
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device = Device::new(physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let counters = device.counters();
            let gpu = Gpu::new(&device);
            let queue = device.new_command_queue(1).expect("a queue");
            let private = (device
                .take_block(MemoryClass::Private, MemoryClass::Private.block_len()))
            .unwrap_or_else(|error| panic!("{name}: a Private block: {error}"));
            let shared = (device.take_block(MemoryClass::Shared, MemoryClass::Shared.block_len()))
                .unwrap_or_else(|error| panic!("{name}: a Shared block: {error}"));
            let host = bytes(&shared);
            let source = SOURCE as usize..(SOURCE + LEN) as usize;
            for (index, byte) in host[source].iter_mut().enumerate() {
                *byte = (index % 251) as u8 + 1;
            }
            let (to_private, to_shared) = (
                vk_buffer(&device, private.id),
                vk_buffer(&device, shared.id),
            );
            let ((private_buffer, private_base), (shared_buffer, shared_base)) =
                (to_private, to_shared);
            // Each case: the buffer's `zero_from`, and the ranges of it copied into.
            for (zero_from, copies) in [
                (0, vec![(100, 300)]),
                (1000, vec![(0, 1000)]),
                (1000, vec![(0, 1000), (2000, 2100)]),
                (LEN, vec![(0, LEN)]),
            ] {
                gpu.fill(to_private, 0, SPAN, u32::MAX);
                let before = counters.metrics().bytes_zeroed;
                let buffer = (device.new_buffer(private.id, AT, LEN, Some(zero_from)))
                    .unwrap_or_else(|error| panic!("{name}: a zeroed Private buffer: {error}"));
                assert_eq!(
                    counters.metrics().bytes_zeroed - before,
                    LEN - zero_from,
                    "{name}: from {zero_from}, the bytes zeroed"
                );
                let regions: Vec<vk::BufferCopy> = (copies.iter())
                    .map(|&(start, end)| vk::BufferCopy {
                        src_offset: shared_base + SOURCE + start,
                        dst_offset: private_base + AT + start,
                        size: end - start,
                    })
                    .collect();
                let back = [vk::BufferCopy {
                    src_offset: private_base,
                    dst_offset: shared_base,
                    size: SPAN,
                }];
                let command_buffer = queue.command_buffer().expect("a command buffer");
                command_buffer
                    .record_for_test(&[&buffer], |device, command| {
                        let barrier = [vk::MemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                            .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
                        let dependency = vk::DependencyInfo::default().memory_barriers(&barrier);
                        // SAFETY: the command buffer is recording; both blocks are held and span
                        // the regions.
                        unsafe {
                            device.cmd_copy_buffer(
                                command,
                                shared_buffer,
                                private_buffer,
                                &regions,
                            );
                            device.cmd_pipeline_barrier2(command, &dependency);
                            device.cmd_copy_buffer(command, private_buffer, shared_buffer, &back);
                        }
                    })
                    .expect("the copies");
                command_buffer.commit().expect("a commit");
                command_buffer
                    .wait_until_completed()
                    .expect("a wait outside a scheduled handler");
                assert_eq!(
                    command_buffer.status(),
                    CommandBufferStatus::Completed,
                    "{name}"
                );
                for (index, &byte) in host[..SPAN as usize].iter().enumerate() {
                    let expected = match (index as u64).checked_sub(AT).filter(|&at| at < LEN) {
                        None => 0xFF,
                        Some(at)
                            if copies
                                .iter()
                                .any(|&(start, end)| (start..end).contains(&at)) =>
                        {
                            (at % 251) as u8 + 1
                        }
                        Some(at) if at >= zero_from => 0,
                        Some(_) => 0xFF,
                    };
                    assert_eq!(
                        byte, expected,
                        "{name}: from {zero_from}, copies {copies:?}, byte {index}"
                    );
                }
                drop(buffer);
            }

            // A texture placed in a block zeroes nothing.
            device
                .grant_indices(IndexClass::Texture, 4096, 1)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let before = counters.metrics().bytes_zeroed;
            let d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 64, 64);
            let texture = (device.new_texture(&d, Some(4096)))
                .unwrap_or_else(|error| panic!("{name}: a texture: {error}"));
            assert_eq!(
                counters.metrics().bytes_zeroed,
                before,
                "{name}: a texture placed in a block"
            );
            drop((texture, gpu, queue, private, shared));
            drop(device);
            within("the teardown", || counters.gauges() == Gauges::default());
            println!(
                "memory: {name}: zeroed Private buffers filled before copies into them; metrics {:?}",
                counters.metrics()
            );
        }
    }

    /// The add kernel over `a`, `b` and `out`, committed on `queue` and waited for.
    fn add_into(
        name: &str,
        queue: &crate::CommandQueue,
        state: &ComputePipelineState,
        [a, b, out]: [&Buffer; 3],
    ) {
        dispatched_on(name, queue, state, |encoder| {
            encoder.set_buffer(Some(a), 0, 0)?;
            encoder.set_buffer(Some(b), 0, 1)?;
            encoder.set_buffer(Some(out), 0, 2)?;
            encoder.dispatch_threads([WORDS as u32, 1, 1], [16, 1, 1])
        });
    }

    /// A zero fill the consumer asks of a Private block ([`Device::zero_block_range`]): a block a
    /// kernel wrote, given back, and its bytes taken again, holds the kernel's words; a fill of its
    /// first half reads zero to a kernel of the next command buffer, the rest as the first kernel
    /// wrote it, counted once with its bytes. A range past the block, a Shared block and a block
    /// the consumer does not hold are refused, and a fill of no bytes does nothing.
    #[test]
    fn every_device_zeroes_a_range_of_a_private_block_ahead_of_the_next_commit() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let hook = Arc::new(Hook::default());
            let device = device_with(&hook, physical, name);
            let core = device.core();
            let counters = device.counters();
            let len = (WORDS * 4) as u64;
            let shared = (device.take_block(MemoryClass::Shared, 3 * len))
                .unwrap_or_else(|error| panic!("{name}: a Shared block: {error}"));
            let buffer = |block: BlockId, at: u64| {
                (device.new_buffer(block, at, len, Some(0)))
                    .unwrap_or_else(|error| panic!("{name}: a buffer: {error}"))
            };
            let (ones, zero, out) = (
                buffer(shared.id, 0),
                buffer(shared.id, len),
                buffer(shared.id, 2 * len),
            );
            let contents = ones.contents().expect("a Shared buffer").cast::<u32>();
            for index in 0..WORDS {
                // SAFETY: the buffer is alive and holds `WORDS` words, and no GPU work uses it.
                unsafe { (contents.as_ptr().add(index)).write_volatile(index as u32 + 1) };
            }
            let state = add(&device);
            let queue = device.new_command_queue(2).expect("a queue");

            let private = (device.take_block(MemoryClass::Private, len))
                .unwrap_or_else(|error| panic!("{name}: a Private block: {error}"));
            let first = *private;
            let target = (device.new_buffer(first.id, 0, len, None))
                .unwrap_or_else(|error| panic!("{name}: a Private buffer: {error}"));
            add_into(name, &queue, &state, [&ones, &zero, &target]);
            drop(target);
            // The idle clock held until the block is taken again: its allocation does not reach
            // the idle age before, however late this thread runs.
            let clock = core.pool.hold_idle_clock();
            device.release_block(private).expect("a release");
            within("the Private block given back", || core.pool.holds(first.id));
            let again = (device.take_block(MemoryClass::Private, len))
                .unwrap_or_else(|error| panic!("{name}: the Private bytes again: {error}"));
            assert_eq!(
                again.gpu_address, first.gpu_address,
                "{name}: the given-back bytes, the first fit"
            );
            drop(clock);
            let id = again.id;

            let before = counters.metrics();
            device
                .zero_block_range(id, 0, len / 2)
                .unwrap_or_else(|error| panic!("{name}: a zero fill: {error}"));
            device
                .zero_block_range(id, len, 0)
                .unwrap_or_else(|error| panic!("{name}: a zero fill of no bytes: {error}"));
            let after = counters.metrics();
            assert_eq!(
                (
                    after.block_zero_fills - before.block_zero_fills,
                    after.block_zero_fill_bytes - before.block_zero_fill_bytes,
                ),
                (1, len / 2),
                "{name}: the fills counted"
            );
            let source = (device.new_buffer(id, 0, len, None))
                .unwrap_or_else(|error| panic!("{name}: a Private buffer: {error}"));
            add_into(name, &queue, &state, [&source, &zero, &out]);
            let expected: Vec<u32> = (0..WORDS as u32)
                .map(|index| {
                    if index < WORDS as u32 / 2 {
                        0
                    } else {
                        index + 1
                    }
                })
                .collect();
            assert_eq!(
                words(&out),
                expected,
                "{name}: zero in the range, as written past it"
            );

            let past = device.zero_block_range(id, again.len - 4, 8);
            assert!(
                matches!(
                    past,
                    Err(Error::Refused(Refusal::ZeroRangePastBlock { offset, length: 8, block_len }))
                        if offset == again.len - 4 && block_len == again.len
                ),
                "{name}: {past:?}"
            );
            let overflow = device.zero_block_range(id, u64::MAX, 2);
            assert!(
                matches!(
                    overflow,
                    Err(Error::Refused(Refusal::ZeroRangePastBlock { .. }))
                ),
                "{name}: {overflow:?}"
            );
            let host = device.zero_block_range(shared.id, 0, 4);
            assert!(
                matches!(
                    host,
                    Err(Error::Refused(Refusal::ZeroRangeShared { block })) if block == shared.id
                ),
                "{name}: {host:?}"
            );
            let gone = shared.id;
            drop((ones, zero, out, source));
            device.release_block(shared).expect("a release");
            let missing = device.zero_block_range(gone, 0, 4);
            assert!(
                matches!(missing, Err(Error::NoSuchBlock(block)) if block == gone),
                "{name}: {missing:?}"
            );
            println!(
                "memory: {name}: a zero fill of a Private block ahead of the next commit; metrics {:?}",
                counters.metrics()
            );
            drop((again, queue, state));
            drop(device);
            within("the teardown", || counters.gauges() == Gauges::default());
        }
    }

    /// Zero fills of one upload that meet the same bytes are ordered: a new Private buffer
    /// zeroed, released before any commit, and a second one zeroed over its first half (a place
    /// taken again before a commit, as a player's pool takes it) takes one barrier before its
    /// fill; a third zeroed over other bytes takes none, and a range
    /// [`Device::zero_block_range`] zeroes over the third's bytes takes one again. The upload then
    /// runs, under the validation layer, and the device tears down to zero gauges.
    #[test]
    fn every_device_orders_zero_fills_of_the_same_bytes_in_one_upload() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device = Device::new(physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let core = device.core();
            let counters = device.counters();
            let len = (WORDS * 4) as u64;
            let private = (device.take_block(MemoryClass::Private, 2 * len))
                .unwrap_or_else(|error| panic!("{name}: a Private block: {error}"));
            let zeroed = |at: u64, length: u64| {
                (device.new_buffer(private.id, at, length, Some(0)))
                    .unwrap_or_else(|error| panic!("{name}: a zeroed buffer: {error}"))
            };
            let barriers = || counters.metrics().barriers;
            let before = barriers();
            drop(zeroed(0, len));
            assert_eq!(
                barriers() - before,
                0,
                "{name}: a first fill takes no barrier"
            );
            let again = zeroed(0, len / 2);
            assert_eq!(
                barriers() - before,
                1,
                "{name}: a fill of bytes the upload filled takes a barrier first"
            );
            let other = zeroed(len, len);
            assert_eq!(
                barriers() - before,
                1,
                "{name}: a fill of other bytes takes none"
            );
            (device.zero_block_range(private.id, len, 4))
                .unwrap_or_else(|error| panic!("{name}: a zero fill: {error}"));
            assert_eq!(
                barriers() - before,
                2,
                "{name}: a range zeroed over the last fill's bytes takes a barrier first"
            );
            let value = core.work.flush();
            (core.done.wait(core, value)).unwrap_or_else(|error| panic!("{name}: {error}"));
            println!(
                "memory: {name}: zero fills of the same bytes in one upload ordered; metrics {:?}",
                counters.metrics()
            );
            drop((again, other));
            device.release_block(private).expect("a release");
            drop(device);
            within("the teardown", || counters.gauges() == Gauges::default());
        }
    }

    /// The runtime zeroes what the consumer asks over bytes it cannot see written: the consumer's
    /// writes through a new Shared block's mapping, outside every buffer, then a buffer zeroed
    /// over some of them, read zero there and as written elsewhere; a new Private block's bytes
    /// written by a copy outside every buffer, then zeroed by `zero_block_range`, read zero to a
    /// kernel. Each zeroing is counted whole, on every device.
    #[test]
    fn every_device_zeroes_what_it_is_asked_over_bytes_written_outside_its_buffers() {
        const BLOCK: u64 = 4 << 20;
        let len = (WORDS * 4) as u64;
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device = Device::new(physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let counters = device.counters();
            let gpu = Gpu::new(&device);
            let state = add(&device);
            let queue = device.new_command_queue(1).expect("a queue");
            let words_block = (device.take_block(MemoryClass::Shared, 2 * len))
                .unwrap_or_else(|error| panic!("{name}: a Shared block: {error}"));
            let ones = (device.new_buffer(words_block.id, 0, len, Some(0)))
                .unwrap_or_else(|error| panic!("{name}: a buffer: {error}"));
            let out = (device.new_buffer(words_block.id, len, len, None))
                .unwrap_or_else(|error| panic!("{name}: a buffer: {error}"));
            let contents = ones.contents().expect("a Shared buffer").cast::<u32>();
            for index in 0..WORDS {
                // SAFETY: the buffer is alive and holds `WORDS` words, and no GPU work uses it.
                unsafe { (contents.as_ptr().add(index)).write_volatile(index as u32 + 1) };
            }

            // Shared: written through the mapping, no buffer there yet.
            let shared = (device.take_block(MemoryClass::Shared, BLOCK))
                .unwrap_or_else(|error| panic!("{name}: a Shared block: {error}"));
            let host = bytes(&shared);
            host.fill(0x5A);
            let before = counters.metrics().bytes_zeroed;
            let zeroed = (device.new_buffer(shared.id, 4096, 8192, Some(0)))
                .unwrap_or_else(|error| panic!("{name}: a zeroed buffer: {error}"));
            for (index, &byte) in host.iter().enumerate() {
                let inside = (4096..4096 + 8192).contains(&index);
                assert_eq!(
                    byte,
                    if inside { 0 } else { 0x5A },
                    "{name}: Shared byte {index} after the consumer's write and a zeroed buffer"
                );
            }
            assert_eq!(
                counters.metrics().bytes_zeroed - before,
                8192,
                "{name}: the Shared bytes zeroed"
            );

            // Private: written by a copy, no buffer there.
            let private = (device.take_block(MemoryClass::Private, BLOCK))
                .unwrap_or_else(|error| panic!("{name}: a Private block: {error}"));
            gpu.fill(vk_buffer(&device, private.id), 0, private.len, 0xA5A5_A5A5);
            let before = counters.metrics().block_zero_fill_bytes;
            device
                .zero_block_range(private.id, 0, len)
                .unwrap_or_else(|error| panic!("{name}: a zero fill: {error}"));
            assert_eq!(
                counters.metrics().block_zero_fill_bytes - before,
                len,
                "{name}: the Private bytes filled"
            );
            let source = (device.new_buffer(private.id, 0, len, None))
                .unwrap_or_else(|error| panic!("{name}: a Private buffer: {error}"));
            add_into(name, &queue, &state, [&source, &ones, &out]);
            let expected: Vec<u32> = (1..=WORDS as u32).collect();
            assert_eq!(
                words(&out),
                expected,
                "{name}: a kernel reads the zero fill over the copy's bytes"
            );
            println!(
                "memory: {name}: zeroes what it is asked over bytes written outside its buffers; metrics {:?}",
                counters.metrics()
            );
            drop((zeroed, source, ones, out, gpu, queue, state));
            drop((shared, private, words_block));
            drop(device);
            within("the teardown", || counters.gauges() == Gauges::default());
        }
    }

    /// A take and its give-back cost user-space instructions flat in the allocations the class
    /// holds: a pool with no device (`Pool::new`), stocked with 16, 256 and 1,024 idle unit
    /// allocations of the Private class (`Pool::stock_for_test`), lands 1,000 takes of 64 KiB,
    /// each in its first allocation, and gives each back; a pair at 1,024 retires at most 1.5
    /// times what it retires at 16 on the test's thread. Printed per pair, and held, in an
    /// optimised build where the kernel offers the counter (Linux; `crate::tests::budget`).
    #[test]
    fn a_take_and_a_give_back_cost_flat_instructions_in_the_allocations() {
        use crate::counters::Counters;
        use crate::memory::Pool;
        const PAIRS: u64 = 1_000;
        let name = "a pool with no device";
        let Some(mut counter) = crate::tests::budget::counter(name) else {
            return;
        };
        let mut per_pair = Vec::new();
        for count in [16, 256, 1_024] {
            let pool = Pool::new(None, Counters::new(), 1, 16);
            pool.stock_for_test(MemoryClass::Private, count, false);
            let take = || {
                (pool.land_for_test(MemoryClass::Private, 64 << 10, None))
                    .expect("a take that lands")
            };
            // One pair first, so the counted ones find the pool's vectors grown.
            pool.give_back(take());
            let ((), counted) = (counter.measure(|| {
                for _ in 0..PAIRS {
                    pool.give_back(take());
                }
            }))
            .expect("a count");
            per_pair.push((count, counted / PAIRS));
        }
        println!("pool budget: {name}: instructions a take and its give-back, by allocations held: {per_pair:?}");
        crate::tests::budget::measured(name);
        let (at16, at1024) = (per_pair[0].1, per_pair[2].1);
        assert!(
            2 * at1024 <= 3 * at16,
            "{name}: a pair retires {at1024} instructions at 1,024 allocations, past 1.5 times \
             its {at16} at 16"
        );
    }
}
