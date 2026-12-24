//! Texture blocks: a block's free ranges give the first aligned room and join again as places are
//! freed; and, under a device cfg, on every device of the cfg's kind, textures are placed in
//! blocks of the pool with no allocation of their own: a block's worth of 1 MiB textures takes
//! one block and then a second, releasing them gives one back to the pool and keeps the other,
//! textures made and released in that block allocate nothing, and every gauge reads zero after
//! teardown; the pool's allocations are 16 MiB of either class, a take is a range of one rounded
//! up to 64 KiB, a longer take an allocation of its own, and a texture of 32 MiB takes a texture
//! block of its own length; and the gauges count the texture blocks and the consumer's Private
//! allocations apart, each held whole, what is placed in them, and the sparse ones. A block taken
//! while another came to serve its place, by a place freed there or by another thread's take, goes
//! back to the pool, so no block is held once every place is freed. No image starts in the 256
//! bytes another ends in, in a block or by a heap's answers, and a small image's copy leaves what
//! is written behind it.

use crate::places::Ranges;

/// The free ranges are sorted, apart from one another and inside the block.
fn check(ranges: &Ranges, len: u64) {
    let free = ranges.free();
    for (index, &(start, end)) in free.iter().enumerate() {
        assert!(start < end && end <= len, "range {start}..{end}");
        if let Some(&(next, _)) = free.get(index + 1) {
            assert!(end < next, "{start}..{end} meets the range at {next}");
        }
    }
}

#[test]
fn ranges_take_the_first_aligned_room_and_join_as_places_are_freed() {
    let mut ranges = Ranges::new(1024);
    assert_eq!(ranges.take(100, 1), Some(0));
    assert_eq!(ranges.take(10, 64), Some(128), "after the first, aligned");
    assert_eq!(ranges.free(), &[(100, 128), (138, 1024)]);
    assert_eq!(ranges.take(28, 4), Some(100), "the room before the second");
    assert_eq!(ranges.free(), &[(138, 1024)]);
    assert_eq!(ranges.take(2000, 1), None, "longer than the block");
    ranges.give(100, 28);
    assert_eq!(ranges.free(), &[(100, 128), (138, 1024)]);
    ranges.give(128, 10);
    assert_eq!(ranges.free(), &[(100, 1024)], "joined on both sides");
    ranges.give(0, 100);
    assert_eq!(ranges.free(), &[(0, 1024)]);
    assert_eq!(ranges.take(1024, 1024), Some(0), "the whole block");
    assert_eq!(ranges.free(), &[]);
    assert_eq!(ranges.take(1, 1), None, "a full block");
    ranges.give(0, 1024);
    assert_eq!(ranges.free(), &[(0, 1024)]);
}

/// A long run of places of many lengths and alignments, freed out of order, against the
/// invariants after every step: no two places overlap, and once all are freed the block is one
/// free range again.
#[test]
fn ranges_under_load_never_overlap_and_end_whole() {
    let len = 1 << 20;
    let mut ranges = Ranges::new(len);
    let mut state = 0x2545_F491_4F6C_DD1D_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut taken: Vec<(u64, u64)> = Vec::new();
    let mut placed = 0;
    for _ in 0..20_000 {
        if next() % 3 != 0 || taken.is_empty() {
            let want = 1 + next() % (len / 16);
            let align = 1 << (next() % 13);
            if let Some(at) = ranges.take(want, align) {
                assert_eq!(at % align, 0, "{want} bytes at {at}, aligned to {align}");
                for &(other, other_len) in &taken {
                    assert!(
                        at + want <= other || other + other_len <= at,
                        "{at}+{want} overlaps {other}+{other_len}"
                    );
                }
                taken.push((at, want));
                placed += 1;
            }
        } else {
            let index = (next() % taken.len() as u64) as usize;
            let (at, want) = taken.swap_remove(index);
            ranges.give(at, want);
        }
        check(&ranges, len);
    }
    assert!(placed > 1_000, "the run placed {placed}");
    for (at, want) in taken {
        ranges.give(at, want);
    }
    assert_eq!(ranges.free(), &[(0, len)]);
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::counters::Site;
    use crate::memory::{GateAt, IDLE_AGE_NANOS, IDLE_EVENTS};
    use crate::places::IMAGE_UNIT;
    use crate::tests::blit::on_device::pattern;
    use crate::tests::command::on_device::{
        each_device, idle_clock_held, pass_events, ran, stocked, within, PATIENCE,
    };
    use crate::tests::devices_of_the_cfgs_kind;
    use crate::tests::skips::skipped;
    use crate::tests::surface::on_device::{bytes_of, fill, shared};
    use crate::texture::TextureObject;
    use crate::{
        BufferLayout, Device, DeviceOptions, Gauges, IndexClass, MemoryClass, PixelFormat,
        StorageMode, Texture, TextureDescriptor, TexturePlace, TextureType, TextureUsage,
    };
    use std::sync::mpsc;
    use std::thread;
    use std::time::{Duration, Instant};

    #[test]
    fn every_device_places_textures_in_blocks() {
        const MIB: u64 = 1 << 20;
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device = Device::new(physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let core = device.core();
            let counters = device.counters();
            // The idle clock held until the test moves it on: nothing idle is freed before.
            let clock = stocked(core).clock;
            let base = counters.gauges().blocks;
            let made = counters.metrics().blocks_made;
            let most = 2 * MemoryClass::Private.block_len() / MIB;
            let _grant = device
                .grant_indices(IndexClass::Texture, 4096, most as u32)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 512, 512);

            // Textures of 1 MiB until a second block is taken.
            let mut textures = Vec::new();
            while core.places.blocks() < 2 {
                assert!(
                    (textures.len() as u64) < most,
                    "{name}: {} textures took {} blocks",
                    textures.len(),
                    core.places.blocks()
                );
                let index = 4096 + textures.len() as u32;
                textures.push(
                    (device.new_texture(&d, Some(index)))
                        .unwrap_or_else(|error| panic!("{name}: texture {index}: {error}")),
                );
            }
            let in_first = textures.len() as u64 - 1;
            assert!(
                in_first > MemoryClass::Private.block_len() / MIB / 2,
                "{name}: the first block held {in_first} textures of 1 MiB"
            );
            // Each block an allocation whole, after which the block-maker thread made the next.
            within("the pool's next two allocations", || {
                counters.metrics().blocks_made == made + 2
            });
            assert_eq!(counters.gauges().blocks, base + 2, "{name}: two blocks");

            // Released: both blocks back to the pool, free ranges of their allocations at once,
            // kept idle while the idle clock is held.
            drop(textures);
            within("the textures freed", || {
                counters.gauges().textures == 0 && core.places.blocks() == 0
            });

            // Textures made and released take a block of the pool's idle allocations again each
            // time, and allocate nothing.
            let made = counters.metrics().blocks_made;
            let small =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 32, 32);
            for round in 0..1_000 {
                let texture = (device.new_texture(&small, Some(4096)))
                    .unwrap_or_else(|error| panic!("{name}: round {round}: {error}"));
                drop(texture);
            }
            within("the small textures freed", || {
                counters.gauges().textures == 0 && core.places.blocks() == 0
            });
            assert_eq!(
                (counters.metrics().blocks_made, counters.gauges().blocks),
                (made, base + 2),
                "{name}: made and released in the pool's idle allocations"
            );
            // Passed over, the idle allocations past the class's reserve go.
            clock.advance(IDLE_AGE_NANOS);
            pass_events(&device, IDLE_EVENTS);
            within("the released blocks' allocations freed", || {
                counters.gauges().blocks == base
            });
            drop(clock);

            drop(device);
            within("the teardown", || counters.gauges() == Gauges::default());
            println!(
                "places: {name}: {in_first} textures of 1 MiB in the first block; metrics {:?}",
                counters.metrics()
            );
        }
    }

    /// The pool's allocations are 16 MiB of either class, on every device: a take of a byte is a
    /// range of one rounded up to 64 KiB (to `bufferImageGranularity` where that is larger) and
    /// allocates nothing on the taker's thread, where the block-maker thread then makes the
    /// class's next unit, the first no longer wholly free; a take longer than an allocation makes
    /// one of its own length, rounded up the same way; and a texture of 32 MiB is placed in a
    /// texture block of its own length.
    #[test]
    fn every_device_takes_blocks_from_16_mib_allocations() {
        const MIB: u64 = 1 << 20;
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device = Device::new(physical, idle_clock_held())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let core = device.core();
            let counters = device.counters();
            core.pool.await_internals();
            for class in [MemoryClass::Shared, MemoryClass::Private] {
                assert_eq!(class.block_len(), 16 * MIB, "{name}: {class:?}");
                let made = counters.metrics().blocks_made;
                let small = (device.take_block(class, 1))
                    .unwrap_or_else(|error| panic!("{name}: a small {class:?} block: {error}"));
                assert!(
                    small.len.is_multiple_of(64 << 10) && small.len < MIB,
                    "{name}: a small {class:?} block of {} bytes",
                    small.len
                );
                within("the class's next unit", || {
                    counters.metrics().blocks_made == made + 1 && core.pool.stocked(class)
                });
                let long = (device.take_block(class, 16 * MIB + 1))
                    .unwrap_or_else(|error| panic!("{name}: a long {class:?} block: {error}"));
                assert!(
                    long.len > 16 * MIB && long.len.is_multiple_of(64 << 10),
                    "{name}: a long {class:?} block of {} bytes",
                    long.len
                );
                assert_eq!(
                    counters.metrics().blocks_made,
                    made + 2,
                    "{name}: the long {class:?} block's allocation alone"
                );
                for block in [small, long] {
                    (device.release_block(block))
                        .unwrap_or_else(|error| panic!("{name}: a release: {error}"));
                }
            }
            let _grant = device
                .grant_indices(IndexClass::Texture, 4096, 1)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 4096, 2048);
            let texture = (device.new_texture(&d, Some(4096)))
                .unwrap_or_else(|error| panic!("{name}: a texture of 32 MiB: {error}"));
            assert_eq!(
                core.places.blocks(),
                1,
                "{name}: a texture of 32 MiB in a texture block"
            );
            drop(texture);
            within("the texture freed", || counters.gauges().textures == 0);
        }
    }

    /// The consumer's Private allocations' gauges: each held whole, its blocks' bytes, and the
    /// sparse ones, holding less than a sixteenth of their length.
    fn takes(gauges: &Gauges) -> [u64; 4] {
        [
            gauges.private_take_held_bytes,
            gauges.private_take_bytes,
            gauges.private_take_sparse_bytes,
            gauges.private_take_sparse_allocations,
        ]
    }

    /// The texture blocks' gauges, as [`takes`] for the consumer's allocations.
    fn texture_blocks(gauges: &Gauges) -> [u64; 4] {
        [
            gauges.texture_block_held_bytes,
            gauges.texture_block_bytes,
            gauges.texture_block_sparse_bytes,
            gauges.texture_block_sparse_blocks,
        ]
    }

    /// The length of the place of `texture`'s image: its size rounded up to [`IMAGE_UNIT`].
    fn placed_len(texture: &Texture) -> u64 {
        texture.image_size().next_multiple_of(IMAGE_UNIT)
    }

    /// The Private units that hold a block, of either kind, and the bytes in use inside them.
    fn units(gauges: &Gauges) -> [u64; 2] {
        [gauges.private_units, gauges.private_unit_used_bytes]
    }

    /// The gauges count the texture blocks and the consumer's Private allocations apart, on every
    /// device: a small block alone in its unit makes the unit sparse until a sixteenth of it is
    /// placed; a small texture alone in its texture block likewise; neither kind is counted in
    /// the other's gauges; and once all is released no block of either kind is held. The units
    /// gauges count both kinds' units together, with the blocks' and
    /// the textures' bytes in them, and no long allocation.
    #[test]
    fn every_device_gauges_texture_blocks_and_private_takes_apart() {
        let unit = MemoryClass::Private.block_len();
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device = Device::new(physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let core = device.core();
            let counters = device.counters();
            core.pool.await_internals();
            let gauges = counters.gauges();
            assert_eq!(
                (takes(&gauges), texture_blocks(&gauges), units(&gauges)),
                ([0; 4], [0; 4], [0; 2]),
                "{name}: at the start"
            );

            // A small block alone in its unit, then a sixteenth of the unit beside it.
            let small = (device.take_block(MemoryClass::Private, 1))
                .unwrap_or_else(|error| panic!("{name}: a small block: {error}"));
            let gauges = counters.gauges();
            assert_eq!(
                (takes(&gauges), units(&gauges)),
                ([unit, small.len, unit, 1], [1, small.len]),
                "{name}: a small block alone"
            );
            let more = (device.take_block(MemoryClass::Private, unit / 16))
                .unwrap_or_else(|error| panic!("{name}: a sixteenth: {error}"));
            assert_eq!(more.allocation, small.allocation, "{name}: one unit");
            let blocks = small.len + more.len;
            let gauges = counters.gauges();
            assert_eq!(
                (takes(&gauges), units(&gauges)),
                ([unit, blocks, 0, 0], [1, blocks]),
                "{name}: a sixteenth placed"
            );

            // A small texture alone in its texture block, then a sixteenth of the block beside it.
            let _grant = device
                .grant_indices(IndexClass::Texture, 4096, 2)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let tiny = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 32, 32);
            let first = (device.new_texture(&tiny, Some(4096)))
                .unwrap_or_else(|error| panic!("{name}: a small texture: {error}"));
            let size = placed_len(&first);
            let gauges = counters.gauges();
            assert_eq!(
                (texture_blocks(&gauges), units(&gauges)),
                ([unit, size, unit, 1], [2, blocks + size]),
                "{name}: a small texture alone"
            );
            let d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 512, 512);
            let second = (device.new_texture(&d, Some(4097)))
                .unwrap_or_else(|error| panic!("{name}: a texture of 1 MiB: {error}"));
            let placed = size + placed_len(&second);
            let gauges = counters.gauges();
            assert_eq!(
                (texture_blocks(&gauges), takes(&gauges), units(&gauges)),
                (
                    [unit, placed, 0, 0],
                    [unit, blocks, 0, 0],
                    [2, blocks + placed]
                ),
                "{name}: a sixteenth placed in the texture block, the takes unchanged"
            );
            assert_eq!(
                gauges.private_placed_bytes,
                gauges.private_take_bytes + gauges.texture_block_held_bytes,
                "{name}: the Private blocks out are the takes and the texture blocks"
            );

            // A take longer than a unit: an allocation of its own length, no unit.
            let long = (device.take_block(MemoryClass::Private, unit + 1))
                .unwrap_or_else(|error| panic!("{name}: a long block: {error}"));
            assert_eq!(
                units(&counters.gauges()),
                [2, blocks + placed],
                "{name}: a long allocation is no unit"
            );
            (device.release_block(long))
                .unwrap_or_else(|error| panic!("{name}: a release: {error}"));

            drop((first, second));
            within("the textures freed", || counters.gauges().textures == 0);
            let gauges = counters.gauges();
            assert_eq!(
                (texture_blocks(&gauges), units(&gauges)),
                ([0; 4], [1, blocks]),
                "{name}: the texture block back to the pool"
            );
            for block in [small, more] {
                (device.release_block(block))
                    .unwrap_or_else(|error| panic!("{name}: a release: {error}"));
            }
            within("the takes given back", || {
                takes(&counters.gauges()) == [0; 4]
            });
            assert_eq!(
                units(&counters.gauges()),
                [0, 0],
                "{name}: no unit holds a block"
            );
            drop(device);
            within("the teardown", || counters.gauges() == Gauges::default());
        }
    }

    /// A texture longer than a block holds its texture block alone, on every device: a small
    /// texture made while the long block has free bytes past the long texture goes in a block of
    /// the block length, and the long block's allocation is freed once the idle age and the idle
    /// events have passed, never before, after the long texture's release, while the small
    /// texture lives. The idle clock is held and moved on, so the device is never quiet.
    #[test]
    fn every_device_frees_a_long_texture_block_with_its_texture() {
        let unit = MemoryClass::Private.block_len();
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device = Device::new(physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let core = device.core();
            let counters = device.counters();
            core.pool.await_internals();
            let _grant = device
                .grant_indices(IndexClass::Texture, 4096, 2)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let clock = core.pool.hold_idle_clock();
            // A texture longer than a block whose block, of its length rounded up to the pool's
            // granule, has room for a small texture past it: the first of a few shapes that
            // leaves 16 KiB. A device whose images leave none never meets the case.
            let mut found = None;
            for (width, height) in [(4000, 1100), (4000, 1101), (3000, 1500), (4100, 1025)] {
                let d = TextureDescriptor::new(
                    TextureType::Type2D,
                    PixelFormat::RGBA8Unorm,
                    width,
                    height,
                );
                let long = (device.new_texture(&d, Some(4096)))
                    .unwrap_or_else(|error| panic!("{name}: a long texture: {error}"));
                let held = counters.gauges().texture_block_held_bytes;
                assert!(held > unit, "{name}: a long texture block of {held} bytes");
                if held - long.image_size() >= 16 << 10 {
                    found = Some((long, held));
                    break;
                }
                drop(long);
                within("the shape's texture freed", || {
                    counters.gauges().textures == 0
                });
            }
            let Some((long, held)) = found else {
                skipped(name, "no long texture leaves room past it in its block");
                continue;
            };
            // The shapes' long blocks freed once passed over.
            clock.advance(IDLE_AGE_NANOS);
            pass_events(&device, IDLE_EVENTS);
            within("the shapes' blocks freed", || {
                let gauges = counters.gauges();
                gauges.private_idle_bytes == gauges.private_reserve_bytes
            });
            let free = held - long.image_size();
            let tiny = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 32, 32);
            let small = (device.new_texture(&tiny, Some(4097)))
                .unwrap_or_else(|error| panic!("{name}: a small texture: {error}"));
            let size = placed_len(&small);
            println!(
                "places: {name}: a long texture of {} bytes in a block of {held}, {free} free \
                 past it; a small texture of {size} bytes",
                long.image_size()
            );
            let (long_block, _) = long.place().expect("the long texture's place");
            let (small_block, _) = small.place().expect("the small texture's place");
            assert_ne!(
                small_block, long_block,
                "{name}: the small texture of {size} bytes in the long block's {free} free bytes"
            );
            assert_eq!(
                texture_blocks(&counters.gauges()),
                [held + unit, placed_len(&long) + size, unit, 1],
                "{name}: the long block, and the small texture's block of the block length"
            );
            // The small texture took the reserve: its next unit, so the allocations settle.
            within("the next unit", || core.pool.stocked(MemoryClass::Private));
            let allocated = counters.gauges().private_allocation_bytes;
            let frees = core.pool.frees().len();
            drop(long);
            // The reaper lowers the textures gauge last in a texture's free, after its place's
            // release has given the emptied block back to the pool (`crate::reaper::free`), so the
            // count is waited for: past it the block is back, its idle time started, and every
            // gauge read below has moved for the long texture.
            within("the long texture freed", || counters.gauges().textures == 1);
            assert_eq!(
                counters.gauges().texture_block_held_bytes,
                unit,
                "{name}: the long block given back with its texture"
            );
            clock.advance(IDLE_AGE_NANOS);
            pass_events(&device, IDLE_EVENTS);
            within("the long block's allocation freed", || {
                counters.gauges().private_allocation_bytes == allocated - held
            });
            // The free lowers the gauge before it pushes its record, so the record is waited for too.
            within("the long block's free recorded", || {
                core.pool.frees().len() > frees
            });
            let freed = core.pool.frees();
            assert_eq!(freed.len(), frees + 1, "{name}: one free");
            let (since, began, _) = freed[frees];
            let age = began - since;
            assert!(
                age >= IDLE_AGE_NANOS,
                "{name}: the long block freed {age} ns after it came back, before its idle age"
            );
            assert_eq!(
                (
                    counters.gauges().textures,
                    texture_blocks(&counters.gauges())
                ),
                (1, [unit, size, unit, 1]),
                "{name}: the small texture still live in its block"
            );
            drop(small);
            within("the small texture freed", || {
                counters.gauges().textures == 0
            });
            drop(clock);
            drop(device);
            within("the teardown", || counters.gauges() == Gauges::default());
        }
    }

    /// A small image and what lies behind it keep their own bytes: one command buffer copies a
    /// buffer into each slice of a small 2D texture, then into the slices of a 1D array texture
    /// placed next in the same block, whose alignment is a few bytes on a device that lays it out
    /// in rows, and the 1D array reads back whole. Every image starts at a multiple of 256 bytes
    /// and past the 256 the one before it ends in, and a heap's answer for each has such a size
    /// ([`IMAGE_UNIT`]).
    #[test]
    fn every_device_keeps_what_is_written_behind_a_small_image() {
        const WIDTH: u32 = 64;
        const SLICES: u32 = 3;
        each_device(|name, _, device| {
            let _stocked = stocked(device.core());
            let queue = device.new_command_queue(4).expect("a queue");
            let of = |ty, format, width, height, slices, usage| {
                let mut d = TextureDescriptor::new(ty, format, width, height);
                (d.array_length, d.usage, d.storage_mode) = (slices, usage, StorageMode::Private);
                d
            };
            let (read, target) = (TextureUsage::SHADER_READ, TextureUsage::RENDER_TARGET);
            let array = TextureType::Type2DArray;
            use PixelFormat as Format;
            let small = [
                (
                    of(TextureType::Type2D, Format::RGBA8Unorm, 4, 4, 1, read),
                    4,
                ),
                (
                    of(TextureType::Type2D, Format::RGBA8Unorm, 9, 5, 1, target),
                    4,
                ),
                (of(array, Format::RGBA8Unorm, 8, 4, 3, read), 4),
                (of(array, Format::RGBA16Float, 8, 4, 2, target), 8),
                (of(array, Format::R8Unorm, 9, 5, 5, target), 1),
                (of(array, Format::Depth32Float, 8, 4, 3, target), 4),
                (of(array, Format::Stencil8, 8, 4, 3, target), 1),
            ];
            let place_of = |slice, offset, bytes_per_row| {
                let layout = BufferLayout {
                    offset,
                    bytes_per_row,
                    bytes_per_image: 0,
                };
                let at = TexturePlace {
                    slice,
                    ..TexturePlace::default()
                };
                (layout, at)
            };
            let row = u64::from(WIDTH) * 4;
            let rows = of(
                TextureType::Type1DArray,
                Format::RGBA8Unorm,
                WIDTH,
                1,
                SLICES,
                read,
            );
            let want = pattern((row * u64::from(SLICES)) as usize, 0x80);
            for (d, texel) in small {
                let case = format!("{name}: behind {:?} {:?}", d.texture_type, d.pixel_format);
                let texture = |d: &TextureDescriptor| {
                    (device.new_texture_for_views(d))
                        .unwrap_or_else(|error| panic!("{case}: {error}"))
                };
                let (first, behind) = (texture(&d), texture(&rows));
                let place = |texture: &Texture| {
                    TextureObject::place(texture)
                        .unwrap_or_else(|| panic!("{case}: an image of no place"))
                };
                let ((block, at), (behind_block, behind_at)) = (place(&first), place(&behind));
                assert_eq!(block, behind_block, "{case}: one block");

                let size = first.image_size();
                let texels = u64::from(d.width * d.height) * texel;
                let len = row * u64::from(SLICES) + texels;
                let (_shared, source) = shared(&device, len);
                fill(&source, |bytes| {
                    bytes[..want.len()].copy_from_slice(&want);
                    bytes[want.len()..].copy_from_slice(&pattern(texels as usize, 3));
                });
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
                let mut copy = |texture, slice, offset, bytes_per_row, size| {
                    let (layout, at) = place_of(slice, offset, bytes_per_row);
                    (encoder.copy_from_buffer(&source, layout, size, texture, at))
                        .unwrap_or_else(|error| panic!("{case}: slice {slice}: {error}"));
                };
                for slice in 0..d.array_length {
                    let row = u64::from(d.width) * texel;
                    copy(&first, slice, len - texels, row, [d.width, d.height, 1]);
                }
                for slice in 0..SLICES {
                    copy(&behind, slice, u64::from(slice) * row, row, [WIDTH, 1, 1]);
                }
                encoder.end_encoding();
                ran(&case, &command_buffer);

                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
                for slice in 0..SLICES {
                    let (layout, at) = place_of(slice, u64::from(slice) * row, row);
                    let size = [WIDTH, 1, 1];
                    (encoder.copy_from_texture_to_buffer(&behind, at, size, &source, layout))
                        .unwrap_or_else(|error| panic!("{case}: out of slice {slice}: {error}"));
                }
                encoder.end_encoding();
                fill(&source, |bytes| bytes[..want.len()].fill(0));
                ran(&case, &command_buffer);
                let read = &bytes_of(&source)[..want.len()];
                let lost: Vec<usize> = (0..want.len()).filter(|&i| read[i] != want[i]).collect();
                println!(
                    "{case}: {size} bytes at {at}, the 1D array at {behind_at}, bytes lost {}",
                    lost.len()
                );
                assert_eq!(lost, [0; 0], "{case}: the bytes lost, of the 1D array's");

                let fits = [&d, &rows].map(|d| {
                    (device.heap_texture_size_and_align(d))
                        .unwrap_or_else(|error| panic!("{case}: {error}"))
                });
                assert!(
                    fits.iter().all(|fit| fit.size.is_multiple_of(IMAGE_UNIT)),
                    "{case}: a heap's answers {fits:?}"
                );
                assert_eq!(
                    behind_at,
                    (at + size).next_multiple_of(fits[1].align.max(IMAGE_UNIT)),
                    "{case}: the first room past {size} bytes at {at}"
                );
                drop((first, behind));
                within("the textures freed", || {
                    device.counters().gauges().textures == 0
                });
            }
        });
    }

    /// A place freed in an earlier texture block while a thread takes a new one serves that
    /// thread's place, and the block it took goes back to the pool: two places of half a block fill
    /// one, a third finds no room and its take is held before it makes its allocation, one of the
    /// two is freed, and the take goes on. Every place freed, no texture block is held.
    #[test]
    fn every_device_gives_back_a_texture_block_a_freed_place_made_needless() {
        let unit = MemoryClass::Private.block_len();
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device = Device::new(physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let core = device.core();
            let _stocked = stocked(core);
            let half = || {
                (core.places.place(core, unit / 2, 1 << 16))
                    .unwrap_or_else(|error| panic!("{name}: a place of half a block: {error}"))
                    .0
            };
            let (first, second) = (half(), half());
            assert_eq!(first.block(), second.block(), "{name}: one block");
            let (arrived, at_gate) = mpsc::channel();
            let (go, gate) = mpsc::channel();
            core.pool.gate(GateAt::Miss, (arrived, gate));
            let third = thread::scope(|scope| {
                let third = scope.spawn(half);
                (at_gate.recv_timeout(PATIENCE)).expect("the third place's take, with no unit");
                core.places.release(core, first);
                drop(go);
                third.join().expect("the third place")
            });
            assert_eq!(third.block(), second.block(), "{name}: the place freed");
            for place in [second, third] {
                core.places.release(core, place);
            }
            let held = (
                core.places.blocks(),
                device.counters().gauges().texture_block_held_bytes,
            );
            println!("places: {name}: every place freed, texture blocks and bytes held {held:?}");
            assert_eq!(held, (0, 0), "{name}: held with no place");
        }
    }

    /// Two threads that each find no room and each take a texture block place both in the block the
    /// first of them brings, and the second's goes back to the pool: both takes are held before they
    /// make their allocations, then go on one after the other. Both places freed, no texture block is
    /// held.
    #[test]
    fn every_device_gives_back_a_texture_block_another_thread_s_made_needless() {
        let unit = MemoryClass::Private.block_len();
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device = Device::new(physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let core = device.core();
            let _stocked = stocked(core);
            // The one wholly free unit, so that each thread's take makes an allocation.
            let taken = (core.take_memory(MemoryClass::Private, unit, Site::PrivateTake))
                .unwrap_or_else(|error| panic!("{name}: the free unit: {error}"));
            let place = || {
                (core.places.place(core, unit / 16, 1 << 16))
                    .unwrap_or_else(|error| panic!("{name}: a place: {error}"))
                    .0
            };
            let places = thread::scope(|scope| {
                let held = [(); 2].map(|()| {
                    let (arrived, at_gate) = mpsc::channel();
                    let (go, gate) = mpsc::channel();
                    core.pool.gate(GateAt::Miss, (arrived, gate));
                    let thread = scope.spawn(place);
                    (at_gate.recv_timeout(PATIENCE)).expect("a thread's take, with no unit");
                    (go, thread)
                });
                held.map(|(go, thread)| {
                    drop(go);
                    thread.join().expect("a thread's place")
                })
            });
            assert_eq!(places[0].block(), places[1].block(), "{name}: one block");
            for place in places {
                core.places.release(core, place);
            }
            core.pool.give_back(taken);
            let held = (
                core.places.blocks(),
                device.counters().gauges().texture_block_held_bytes,
            );
            println!("places: {name}: both places freed, texture blocks and bytes held {held:?}");
            assert_eq!(held, (0, 0), "{name}: held with no place");
        }
    }

    /// An idle device gives back all its Private memory after the release of all it held, with no
    /// call, on every device: textures of many lengths, some longer than a block, and Private
    /// blocks of many lengths, some longer than a unit, all released, leave no Private allocation
    /// and no texture block once the device is quiet (`crate::memory::QUIET_NANOS`), the class's
    /// reserve given back too. The wait for it is one-sided, within the tests' patience, so a late
    /// thread can only make it pass later; how soon after the release the device is back, which
    /// the test's name puts at about a second, is printed and not judged here: the harness row
    /// `returns_to_fixed` makes the same work through the API and records it.
    #[test]
    fn every_device_returns_to_no_private_memory_once_quiet() {
        let unit = MemoryClass::Private.block_len();
        let count = 160;
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device = Device::new(physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let core = device.core();
            let counters = device.counters();
            core.pool.await_internals();
            let _grant = device
                .grant_indices(IndexClass::Texture, 4096, count)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut state = 0x2545_F491_4F6C_DD1D_u64;
            let mut next = move || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            };
            let mut textures = Vec::new();
            for index in 0..count {
                // Sides of 64 to 2,048 texels, and every fortieth longer than a block.
                let (width, height) = match index % 40 {
                    0 => (4096, 1025 + (next() % 1024) as u32),
                    _ => (64 << (next() % 6), 64 << (next() % 6)),
                };
                let d = TextureDescriptor::new(
                    TextureType::Type2D,
                    PixelFormat::RGBA8Unorm,
                    width,
                    height,
                );
                textures.push(
                    (device.new_texture(&d, Some(4096 + index)))
                        .unwrap_or_else(|error| panic!("{name}: texture {index}: {error}")),
                );
            }
            let mut blocks = Vec::new();
            for take in 0..64 {
                let len = (64 << 10) << (next() % 7);
                blocks.push(
                    (device.take_block(MemoryClass::Private, len))
                        .unwrap_or_else(|error| panic!("{name}: block {take}: {error}")),
                );
            }
            blocks.push(
                (device.take_block(MemoryClass::Private, unit + 1))
                    .unwrap_or_else(|error| panic!("{name}: a long block: {error}")),
            );
            let most = counters.gauges().private_allocation_bytes;
            drop(textures);
            for block in blocks {
                (device.release_block(block))
                    .unwrap_or_else(|error| panic!("{name}: a release: {error}"));
            }
            let released = Instant::now();
            // The allocations, the idle ones, the reserve, the texture blocks, and the textures,
            // whose gauge the reaper lowers last in a texture's free, after its place's release
            // (`crate::reaper::free`): the quiet free can come before the last texture's count
            // falls.
            let fixed = [0; 5];
            let read = || {
                let gauges = counters.gauges();
                [
                    gauges.private_allocation_bytes,
                    gauges.private_idle_bytes,
                    gauges.private_reserve_bytes,
                    gauges.texture_block_held_bytes,
                    gauges.textures,
                ]
            };
            while read() != fixed && released.elapsed() < PATIENCE {
                thread::sleep(Duration::from_millis(1));
            }
            let took = released.elapsed();
            println!(
                "places: {name}: {most} bytes of Private allocations at the most, {:?} {took:?} \
                 after the release",
                read()
            );
            assert_eq!(
                read(),
                fixed,
                "{name}: {took:?} after the release of {most} bytes of Private allocations"
            );
            let gauges = counters.gauges();
            assert_eq!(
                (takes(&gauges), texture_blocks(&gauges)),
                ([0; 4], [0; 4]),
                "{name}: nothing placed"
            );
            drop(device);
            within("the teardown", || counters.gauges() == Gauges::default());
        }
    }
}
