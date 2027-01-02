//! Blocks taken for buffers alone
//! ([`Device::take_buffer_block`](crate::Device::take_buffer_block)), under a device cfg on every
//! device of the cfg's kind: a heap in one is refused on every device; under the driver-bug row
//! `AliasCompression` a Private one is of a memory type of its own, apart from every block an image
//! may lie in, where the device has such a type on the Private type's heap, and
//! [`Device::keeps_buffer_blocks_apart`](crate::Device::keeps_buffer_blocks_apart) says so there
//! alone; and a capture carries
//! the word to its replay, one kept without it a block for anything.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::device::lock;
    use crate::floor::DriverBug;
    use crate::memory::Store;
    use crate::tests::capture_replay::on_device::{capture_of, numbers_of};
    use crate::tests::command::on_device::{
        each_device, each_device_with, idle_clock_held, PATIENCE,
    };
    use crate::tests::devices_of_the_cfgs_kind;
    use crate::tests::skips::skipped;
    use crate::texture::TextureObject;
    use crate::{
        Block, Buffer, Device, DeviceOptions, Error, HeapRange, IndexClass, MemoryClass,
        PixelFormat, Refusal, StorageMode, TextureDescriptor, TextureType, TextureUsage,
    };
    use std::time::Instant;

    const LEN: u64 = 1 << 20;
    /// A texture's side.
    const SIDE: u32 = 64;

    /// A device of the row, on any driver.
    fn of_the_row() -> DeviceOptions {
        DeviceOptions {
            driver_bugs: &[DriverBug::AliasCompression],
            ..idle_clock_held()
        }
    }

    fn descriptor() -> TextureDescriptor {
        let mut d =
            TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, SIDE, SIDE);
        d.usage = TextureUsage::SHADER_READ;
        d.storage_mode = StorageMode::Private;
        d
    }

    fn heap(block: &Block) -> HeapRange {
        HeapRange {
            block: block.id,
            offset: 0,
            len: block.len,
        }
    }

    fn take(name: &str, device: &Device, buffers: bool, class: MemoryClass, len: u64) -> Block {
        match buffers {
            true => device.take_buffer_block(class, len),
            false => device.take_block(class, len),
        }
        .unwrap_or_else(|error| panic!("{name}: {class:?}, {len} bytes: {error}"))
    }

    /// Whether every heap call in `block` is refused for its word, and none is: the call that
    /// disagrees with the others fails the test.
    fn heaps_refused(name: &str, device: &Device, block: &Block) -> bool {
        let d = descriptor();
        let mut stencil = d;
        stencil.pixel_format = PixelFormat::Stencil8;
        let mut memoryless = d;
        memoryless.storage_mode = StorageMode::Memoryless;
        memoryless.usage = TextureUsage::RENDER_TARGET;
        let mut texels = d;
        texels.texture_type = TextureType::TextureBuffer;
        texels.height = 1;
        let views = |d| device.new_heap_texture_for_views(d, heap(block), 0).err();
        let answers = [
            (
                "a buffer",
                device.new_heap_buffer(heap(block), 0, 256).err(),
            ),
            ("a texture", views(&d)),
            ("a stencil", views(&stencil)),
            ("a memoryless texture", views(&memoryless)),
            ("a texture buffer", views(&texels)),
        ];
        let refused = answers.map(|(what, error)| {
            let of_the_word = matches!(
                error,
                Some(Error::Refused(Refusal::BuffersOnlyBlock { block: named })) if named == block.id
            );
            (what, of_the_word)
        });
        assert!(
            refused.iter().all(|&(_, each)| each == refused[0].1),
            "{name}: heap calls refused in one block: {refused:?}"
        );
        refused[0].1
    }

    /// Under which cause a texture over `buffer`, of the bytes of `block`, counts as one in memory
    /// the driver may keep compressed: 0 for none, 1 for no type, 2 for a heap, 3 for a block taken
    /// without the word; `None` where the device gives the texture an image of its own.
    fn cause_over(name: &str, device: &Device, buffer: &Buffer, index: u32) -> Option<usize> {
        let d = descriptor();
        let align =
            (device.minimum_linear_texture_alignment(d.pixel_format)).expect("an alignment");
        let pitch = (4 * u64::from(SIDE)).next_multiple_of(align);
        let counts = || {
            let of = device.counters().metrics();
            let causes = [
                of.textures_over_compressible_no_type,
                of.textures_over_compressible_heap,
                of.textures_over_compressible_block,
            ];
            assert_eq!(
                causes.iter().sum::<u64>(),
                of.textures_over_compressible_memory()
            );
            causes
        };
        let before = counts();
        let texture = (buffer.new_texture(&d, Some(index), 0, pitch))
            .unwrap_or_else(|error| panic!("{name}: a texture over the buffer: {error}"));
        let after = counts();
        let one = |cause: usize| {
            let mut one = before;
            one[cause] += 1;
            one
        };
        let counted = (0..3)
            .find(|&cause| after == one(cause))
            .map_or(0, |cause| cause + 1);
        assert!(
            counted > 0 || after == before,
            "{name}: {before:?}, {after:?}"
        );
        if texture.copied_over().is_some() {
            assert_eq!(counted, 0, "{name}: counted, though a copy");
            return None;
        }
        Some(counted)
    }

    /// A buffer of the whole of `block`.
    fn buffer_of(name: &str, device: &Device, block: &Block) -> Buffer {
        (device.new_buffer(block.id, 0, block.len, None))
            .unwrap_or_else(|error| panic!("{name}: a buffer: {error}"))
    }

    /// A block taken for buffers alone answers the word, takes buffers and textures over them, and
    /// refuses a heap in either class, whatever the device's driver; a block taken without the word
    /// refuses none for it.
    #[test]
    fn every_device_refuses_a_heap_in_a_block_for_buffers_alone() {
        each_device(|name, _, device| {
            for class in [MemoryClass::Private, MemoryClass::Shared] {
                for buffers in [true, false] {
                    let block = take(name, &device, buffers, class, LEN);
                    assert_eq!(block.buffers_only, buffers, "{name}: {class:?}");
                    let refused = heaps_refused(name, &device, &block);
                    assert_eq!(refused, buffers, "{name}: {class:?}: heaps refused");
                }
            }
            (device.grant_indices(IndexClass::Texture, 4096, 1)).expect("a grant");
            let block = take(name, &device, true, MemoryClass::Private, LEN);
            let buffer = buffer_of(name, &device, &block);
            assert!(
                cause_over(name, &device, &buffer, 4096).is_none_or(|cause| {
                    (cause == 1)
                        == (device.core().has_bug(DriverBug::AliasCompression)
                            && device.core().buffer_memory.is_none())
                })
            );
        });
    }

    /// Under the row, a Private block taken for buffers alone lies in another allocation than one
    /// for anything and than a texture's, of the device-local, host-visible type where that is on
    /// the Private type's heap, and the pool holds one unit more. A texture over a buffer in it is
    /// counted nowhere, and one in any other Private block is, under one cause: its heap's, else
    /// its block's, or, where the device has no such type, that. Where the row does not apply (on a
    /// driver without it) the two kinds share allocations, the pool holds no unit more and no
    /// texture is counted. The device's public answer is the one its blocks show.
    #[test]
    fn a_device_of_the_row_keeps_the_blocks_for_buffers_alone_apart() {
        let answers = |name: &str, device: &Device| {
            let core = device.core();
            let types = device.memory_types();
            let memory = &core.capabilities.memory;
            let on = |index: u32| memory.memory_types[index as usize].heap_index;
            let row = core.has_bug(DriverBug::AliasCompression);
            let apart = core
                .capabilities
                .driver_bugs
                .contains(&DriverBug::AliasCompression)
                && on(types.ring) == on(types.private);
            assert_eq!(core.buffer_memory, apart.then_some(types.ring), "{name}");
            let kept = device.keeps_buffer_blocks_apart();
            assert_eq!(kept, apart, "{name}: the public answer");
            let of = [Store::Private, Store::Buffers].map(|store| core.store_type(store));
            assert_eq!(of[0], types.private, "{name}: images' memory");
            let own = if kept { types.ring } else { types.private };
            assert_eq!(of[1], own, "{name}: buffers' memory");
            println!(
                "buffer blocks: {name}: row {row}, apart {apart}, memory types: anything {}, \
                 buffers alone {}",
                of[0], of[1]
            );
            // The units made as the device was: one of each class, and one more where the kinds lie
            // apart, on no other device.
            let unit = MemoryClass::Private.block_len();
            let made = device.counters().gauges();
            assert_eq!(
                (made.private_allocation_bytes, made.shared_allocation_bytes),
                (if apart { 2 * unit } else { unit }, unit),
                "{name}: the pool's units as the device is made"
            );
            (device.grant_indices(IndexClass::Texture, 4096, 4)).expect("a grant");
            let private = |buffers| take(name, device, buffers, MemoryClass::Private, LEN);
            let (any, buffers) = (private(false), private(true));
            assert_eq!(any.allocation != buffers.allocation, kept, "{name}");
            let placed = (device.new_heap_buffer(heap(&any), 0, any.len))
                .unwrap_or_else(|error| panic!("{name}: a heap's buffer: {error}"));
            let shared = take(name, device, true, MemoryClass::Shared, LEN);
            // The cause where the kinds lie apart, and where the row applies and they do not.
            for (index, (what, buffer, causes)) in (4096..).zip([
                (
                    "a block for anything",
                    buffer_of(name, device, &any),
                    [3, 1],
                ),
                ("a heap", placed, [2, 1]),
                (
                    "a block for buffers alone",
                    buffer_of(name, device, &buffers),
                    [0, 1],
                ),
                ("a Shared block", buffer_of(name, device, &shared), [0, 0]),
            ]) {
                let want = match (row, apart) {
                    (false, _) => 0,
                    (true, true) => causes[0],
                    (true, false) => causes[1],
                };
                let cause = cause_over(name, device, &buffer, index);
                println!("buffer blocks: {name}: a texture over a buffer in {what}: {cause:?}");
                assert!(
                    cause.is_none_or(|cause| cause == want),
                    "{name}: {what}: {cause:?}"
                );
            }
            let mut d = descriptor();
            d.usage = TextureUsage::RENDER_TARGET;
            let _texture = (device.new_texture_for_views(&d))
                .unwrap_or_else(|error| panic!("{name}: a texture: {error}"));
        };
        each_device(|name, _, device| answers(name, &device));
        each_device_with(of_the_row, |name, _, device| answers(name, &device));
        // The row on a live device whose pool keeps nothing apart, as on a card whose host-visible
        // device memory is a heap of its own.
        each_device(|name, _, device| {
            lock(&device.core().stands.driver_bugs).push(DriverBug::AliasCompression);
            answers(name, &device);
        });
    }

    /// Under the row the pool of the blocks for buffers alone gives memory back as the others do:
    /// a long block's allocation is freed once it is idle and weighed, a unit but the reserve too,
    /// the class's gauges hold both kinds' bytes, and nothing is left once the device is gone.
    #[test]
    fn a_device_of_the_row_gives_back_the_idle_memory_of_both_kinds() {
        each_device_with(of_the_row, |name, _, device| {
            let core = device.core();
            core.pool.await_internals();
            let long = 40 << 20;
            let unit = MemoryClass::Private.block_len();
            let gauge = || device.counters().gauges();
            let held = core.pool.hold_ahead();
            let start = gauge();
            for buffers in [true, false] {
                let blocks = [long, unit, unit, unit]
                    .map(|len| take(name, &device, buffers, MemoryClass::Private, len));
                let taken = gauge();
                let bytes: u64 = blocks.iter().map(|block| block.len).sum();
                assert_eq!(
                    taken.private_placed_bytes - start.private_placed_bytes,
                    bytes,
                    "{name}: buffers alone {buffers}"
                );
                drop(blocks);
                assert!(
                    (core.pool).free_idle_now(Instant::now() + PATIENCE),
                    "{name}: a pass of the block-maker thread"
                );
                let left = gauge();
                assert_eq!(left.private_placed_bytes, start.private_placed_bytes);
                assert!(
                    left.private_allocation_bytes <= start.private_allocation_bytes + 2 * unit,
                    "{name}: buffers alone {buffers}: {} bytes left of {} at the start",
                    left.private_allocation_bytes,
                    start.private_allocation_bytes
                );
            }
            drop(held);
            let counters = device.counters();
            drop(device);
            let gone = counters.gauges();
            assert_eq!(
                (
                    gone.private_allocation_bytes,
                    gone.private_idle_bytes,
                    gone.blocks
                ),
                (0, 0, 0),
                "{name}: after the teardown"
            );
        });
    }

    /// A burst leaves four extra units besides the reserve. The next burst reuses them.
    /// Continuous work cannot renew their idle times, and a shortage takes them at once.
    #[test]
    fn a_busy_buffer_store_reuses_and_releases_its_spare_units() {
        use crate::memory::{IDLE_AGE_NANOS, IDLE_EVENTS};
        use crate::tests::command::on_device::{pass_events, stocked, within};

        each_device_with(of_the_row, |name, _, device| {
            let core = device.core();
            if core.buffer_memory.is_none() {
                skipped(name, "no separate store for buffers");
                return;
            }
            let stock = stocked(core);
            let clock = &stock.clock;
            let unit = MemoryClass::Private.block_len();
            let counters = device.counters();
            let burst = |n| {
                (0..n)
                    .map(|_| take(name, &device, true, MemoryClass::Private, unit))
                    .collect::<Vec<_>>()
            };
            let give = |blocks: Vec<Block>| {
                let ids = blocks.iter().map(|b| b.id).collect::<Vec<_>>();
                drop(blocks);
                within("the buffer blocks given back", || {
                    ids.iter().all(|&id| core.pool.holds(id))
                });
            };
            let passed = || counters.metrics().idle_frees_by_cause.passed_over;
            let age = || {
                let before = passed();
                pass_events(&device, IDLE_EVENTS - 1);
                clock.advance(IDLE_AGE_NANOS);
                assert_eq!(passed(), before, "{name}: freed before the last event");
                pass_events(&device, 1);
                clock.advance(0);
            };
            let blocks = burst(6);
            if blocks.iter().any(|b| !b.device_local) {
                skipped(name, "buffer units spilled");
                return;
            }
            give(blocks);
            let before = passed();
            age();
            assert_eq!(passed(), before + 1, "{name}: only the excess unit goes");
            let made = counters.metrics().blocks_made;
            give(burst(5));
            assert_eq!(counters.metrics().blocks_made, made, "{name}: missed reuse");
            age();
            let step = 25_000_000;
            for _ in 0..(1_000_000_000 - IDLE_AGE_NANOS) / step {
                assert_eq!(passed(), before + 1, "{name}: freed during the burst");
                pass_events(&device, 1);
                clock.advance(step);
            }
            assert_eq!(passed(), before + 2, "{name}: first free due");
            clock.advance(IDLE_AGE_NANOS - 1);
            assert_eq!(passed(), before + 2, "{name}: two frees together");
            clock.advance(1);
            assert_eq!(passed(), before + 3, "{name}: second free due");
            let short = || counters.metrics().idle_frees_by_cause.short_of_memory;
            let was = short();
            assert!(core.pool.free_idle_now(Instant::now() + PATIENCE));
            assert_eq!(
                short(),
                was + 2,
                "{name}: shortage frees all but the reserve"
            );
            give(burst(1));
            assert_eq!(counters.metrics().blocks_made, made, "{name}: lost reserve");
            // No activity after the last event. The first pause ends the deferral.
            give(burst(2));
            age();
            clock.advance(50_000_000 - 1);
            assert_eq!(passed(), before + 3, "{name}: short pause");
            clock.advance(1);
            assert_eq!(passed(), before + 4, "{name}: missed pause");
        });
    }

    /// A capture carries the word: the block taken again from it refuses heaps as the first did.
    /// One kept as the numbers a build before the word kept, which hold none, reads as a block
    /// for anything: it is taken again at its address and takes a heap. Under the row and without
    /// it, on a device with capture and replay.
    #[test]
    fn a_capture_carries_the_word_and_an_older_one_is_a_block_for_anything() {
        let instance = crate::tests::validation::instance(&[]);
        for (name, physical) in &devices_of_the_cfgs_kind(&instance) {
            for options in [idle_clock_held, of_the_row] {
                let make = || {
                    let device = (Device::new(physical, options()))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    device.core().pool.await_internals();
                    device
                };
                let device = make();
                if !device.buffer_device_address_capture_replay() {
                    skipped(name, "no capture and replay");
                    continue;
                }
                let blocks = [true, false]
                    .map(|buffers| take(name, &device, buffers, MemoryClass::Private, LEN));
                let kept = (blocks.each_ref()).map(|block| {
                    numbers_of(
                        &block
                            .capture_info()
                            .unwrap_or_else(|e| panic!("{name}: {e}")),
                    )
                });
                let identity = device.replay_identity();
                drop(blocks);
                drop(device);
                let device = make();
                let again = |numbers: &[u64]| {
                    let mut numbers = numbers.iter().copied();
                    // An older record ends before the word.
                    let capture = capture_of(&mut || numbers.next().unwrap_or(0));
                    let block = (device.take_block_replayed(capture, &identity))
                        .unwrap_or_else(|error| panic!("{name}: {capture:?}: {error}"));
                    assert_eq!(block.gpu_address, Some(capture.gpu_address), "{name}");
                    (block.buffers_only, heaps_refused(name, &device, &block))
                };
                assert_eq!(again(&kept[0]), (true, true), "{name}: for buffers alone");
                assert_eq!(
                    again(&kept[1][..8]),
                    (false, false),
                    "{name}: an older record"
                );
                println!("buffer blocks: {name}: captures replayed with the word and without");
            }
        }
    }
}
