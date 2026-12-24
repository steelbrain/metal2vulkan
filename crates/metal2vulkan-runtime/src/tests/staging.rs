//! The staging region's ring: spans are aligned, inside the ring and never overlap a live one;
//! a span is free only once its submission completed and no host reads it, oldest first; the ring
//! starts again at 0 when nothing is live and wraps to the start when the end has no room; and
//! what frees the oldest span is named for a caller with no room. A copy's bands are boxes of
//! whole rows of at most a band each that cover its rows once, in order. Under a device cfg, on
//! every device of the cfg's kind: two first copies that both find no region make one; a copy
//! past the four regions, written and read back, goes through them in bands with no allocation
//! but the regions'; a copy the regions hold waits for no upload, with the submit thread paused;
//! past the four regions a copy waits, and makes no fifth; a further region goes back after the
//! quiet time while the first is in use; and copies at a band's edges, of rows that do not divide
//! it, rows and images apart in the caller's bytes and 3D images, are read back as written, one
//! submission a band.

use crate::staging::{bands, At, Band, Oldest, Ring, BAND_LEN, SPAN_ALIGN};

/// Every live span lies in the ring at an aligned offset, and no two overlap.
fn check(ring: &Ring) {
    let live = ring.live();
    for (index, &(start, end, _)) in live.iter().enumerate() {
        assert_eq!(start % SPAN_ALIGN, 0, "span at {start}");
        assert!(start < end && end <= ring.len(), "span {start}..{end}");
        for &(other_start, other_end, _) in &live[index + 1..] {
            assert!(
                end <= other_start || other_end <= start,
                "{start}..{end} overlaps {other_start}..{other_end}"
            );
        }
    }
}

#[test]
fn a_ring_takes_after_the_last_span_wraps_and_starts_again() {
    let mut ring = Ring::new(4096);
    let (a, at_a) = ring.take(1000, false).expect("room");
    let (b, at_b) = ring.take(1000, false).expect("room");
    assert_eq!((at_a, at_b), (0, 1024), "after the last span, aligned");
    let (c, at_c) = ring.take(1500, false).expect("room");
    assert_eq!(at_c, 2048);
    // 3548..4096 is too short, and the start is live.
    assert_eq!(ring.take(1000, false), None);
    assert_eq!(ring.oldest(), Some(Oldest::Busy), "a span being written");
    ring.set(a, At::Recorded);
    assert_eq!(ring.oldest(), Some(Oldest::Pending));
    ring.set(a, At::Submitted(5));
    assert_eq!(ring.oldest(), Some(Oldest::Submitted(5)));
    ring.reclaim(4);
    assert_eq!(
        ring.take(1000, false),
        None,
        "the submission has not completed"
    );
    ring.reclaim(5);
    // The end has no room; the start, freed, has.
    let (d, at_d) = ring.take(1000, false).expect("room at the start");
    assert_eq!(at_d, 0);
    check(&ring);
    // The live spans wrap: the room is between the last taken and the oldest.
    assert_eq!(ring.take(100, false), None, "1000..1024 is too short");
    for span in [b, c, d] {
        ring.set(span, At::Submitted(6));
    }
    ring.reclaim(6);
    assert!(ring.live().is_empty());
    assert_eq!(
        ring.take(4096, false).map(|(_, at)| at),
        Some(0),
        "empty starts at 0"
    );
}

#[test]
fn a_read_span_and_a_span_behind_an_unfinished_one_stay_live() {
    let mut ring = Ring::new(4096);
    let (read, _) = ring.take(256, true).expect("room");
    let (later, _) = ring.take(256, false).expect("room");
    ring.set(read, At::Submitted(1));
    ring.set(later, At::Submitted(1));
    ring.reclaim(1);
    assert_eq!(ring.live().len(), 2, "the host still reads the first");
    assert_eq!(ring.oldest(), Some(Oldest::Busy));
    ring.unread(read);
    ring.reclaim(1);
    assert!(ring.live().is_empty());
    // A span given up frees at once; one behind a span still being written waits for it.
    let (first, _) = ring.take(256, false).expect("room");
    let (second, _) = ring.take(256, false).expect("room");
    ring.set(second, At::Done);
    ring.reclaim(u64::MAX);
    assert_eq!(ring.live().len(), 2);
    ring.set(first, At::Done);
    ring.reclaim(0);
    assert!(ring.live().is_empty());
}

/// A long run of takes of every length up to the ring's, submitted and completed out of step,
/// against the invariants after every step.
#[test]
fn a_ring_under_load_never_overlaps_a_live_span() {
    let len = 64 * SPAN_ALIGN;
    let mut ring = Ring::new(len);
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let (mut submitted, mut completed) = (0_u64, 0_u64);
    let mut recorded: Vec<u64> = Vec::new();
    let mut taken = 0;
    for _ in 0..20_000 {
        match next() % 4 {
            0 | 1 => {
                let want = 1 + next() % len;
                if let Some((number, _)) = ring.take(want, false) {
                    ring.set(number, At::Recorded);
                    recorded.push(number);
                    taken += 1;
                }
            }
            2 => {
                submitted += 1;
                for number in recorded.drain(..) {
                    ring.set(number, At::Submitted(submitted));
                }
            }
            _ => {
                completed = (completed + 1 + next() % 2).min(submitted);
                ring.reclaim(completed);
            }
        }
        check(&ring);
        // Nothing completed stays at the front.
        if let Some(Oldest::Submitted(value)) = ring.oldest() {
            assert!(
                value > completed,
                "the front's {value} completed at {completed}"
            );
        }
    }
    assert!(taken > 1_000, "the run took {taken} spans");
}

/// The bands of a copy of `images` images of `rows` rows of `row` bytes, checked: each a box of
/// whole rows of whole images or of one image, of at most [`BAND_LEN`] bytes, none empty, and
/// together every row of every image once, in order. Returns them.
fn checked_bands(row: u64, rows: u64, images: u64) -> Vec<Band> {
    let all: Vec<Band> = bands(row, rows, images).collect();
    let mut next = (0, 0);
    for band in &all {
        assert!(band.rows > 0 && band.images > 0, "{band:?} is empty");
        assert!(
            band.images == 1 || (band.row, band.rows) == (0, rows),
            "{band:?} is not a box"
        );
        assert!(
            row * band.rows * band.images <= BAND_LEN,
            "{band:?} of {row}-byte rows passes the band"
        );
        assert_eq!((band.image, band.row), next, "{band:?} out of order");
        next = match band.row + band.rows {
            end if end == rows => (band.image + band.images, 0),
            end => (band.image, end),
        };
    }
    assert_eq!(next, (images, 0), "the bands cover every image");
    all
}

/// The bands at a band's edges: exactly [`BAND_LEN`] bytes is one band; one byte past it, of
/// 1-byte rows, is two, the second of one row; 397-byte rows, which do not divide the band,
/// past it by one byte, are 10,564 rows and one; images that fit the band go whole, as many as
/// it holds; and images past it go row by row, image by image, the last band of each shorter.
#[test]
fn a_copy_s_bands_hold_whole_rows_of_at_most_a_band() {
    let band = |image, images, row, rows| Band {
        image,
        images,
        row,
        rows,
    };
    assert_eq!(checked_bands(4096, 1024, 1), [band(0, 1, 0, 1024)]);
    assert_eq!(
        checked_bands(1, BAND_LEN + 1, 1),
        [band(0, 1, 0, BAND_LEN), band(0, 1, BAND_LEN, 1)]
    );
    assert_eq!(397 * 10_565, BAND_LEN + 1);
    assert_eq!(
        checked_bands(397, 10_565, 1),
        [band(0, 1, 0, 10_564), band(0, 1, 10_564, 1)]
    );
    assert_eq!(
        checked_bands(1024, 256, 20),
        [band(0, 16, 0, 256), band(16, 4, 0, 256)]
    );
    assert_eq!(
        checked_bands(4096, 2048, 3),
        (0..3)
            .flat_map(|image| [band(image, 1, 0, 1024), band(image, 1, 1024, 1024)])
            .collect::<Vec<_>>()
    );
    assert_eq!(checked_bands(4000, 1100, 1).len(), 2);
    assert_eq!(checked_bands(16, 1, 1), [band(0, 1, 0, 1)]);
    // A seeded run of shapes, each checked.
    let mut state = 0x2545_F491_4F6C_DD1D_u64;
    for _ in 0..2_000 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let row = 1 + state % (256 << 10);
        let rows = 1 + (state >> 20) % 4_096;
        let images = 1 + (state >> 40) % 8;
        checked_bands(row, rows, images);
    }
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::device::lock;
    use crate::memory::{free_loose, QUIET_NANOS};
    use crate::own_buffer::OwnKind;
    use crate::staging::{REGIONS, REGION_LEN};
    use crate::tests::command::on_device::{each_device, within, Release, Resume};
    use crate::{
        Device, HostBytes, PixelFormat, Region, StorageMode, Texture, TextureDescriptor,
        TextureType, TextureUsage,
    };
    use std::sync::atomic::Ordering::Relaxed;
    use std::sync::{Arc, Barrier};
    use std::thread;
    use std::time::Duration;

    /// The side of the textures the copies write.
    const SIDE: u32 = 64;

    /// A Shared `RGBA8Unorm` texture of [`SIDE`] by [`SIDE`], whose host writes pass through the
    /// staging region.
    fn texture(name: &str, device: &Device) -> Texture {
        let mut d =
            TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, SIDE, SIDE);
        d.usage = TextureUsage::RENDER_TARGET;
        d.storage_mode = StorageMode::Shared;
        (device.new_texture_for_views(&d))
            .unwrap_or_else(|error| panic!("{name}: a texture: {error}"))
    }

    /// Writes the whole of `texture` from the host: a copy through the staging region.
    fn replace(name: &str, texture: &Texture) {
        let row = u64::from(SIDE) * 4;
        let bytes = vec![0x5au8; (row * u64::from(SIDE)) as usize];
        let whole = Region {
            origin: [0; 3],
            size: [SIDE, SIDE, 1],
        };
        (texture.replace_region(whole, 0, 0, HostBytes::from(&bytes[..]), row, 0))
            .unwrap_or_else(|error| panic!("{name}: a replace: {error}"));
    }

    /// Two copies that both find no staging region, the device's first, make one region: the
    /// first is held inside its make (`Stands::park_region`) while the second comes, which either
    /// waits for that make to end (`Work::region_waiters`) or, where it makes a region of its own,
    /// returns first; the first is then let go. One allocation at the staging region's site, as the device's only staging
    /// region; a second is a make the first call's already covered, on a consumer's thread.
    #[test]
    fn every_device_makes_one_staging_region_for_two_first_copies() {
        each_device(|name, _, device| {
            let core = Arc::clone(device.core());
            let (first, second) = (texture(name, &device), texture(name, &device));
            let park = Arc::new(Barrier::new(2));
            *lock(&core.stands.park_region) = Some(Arc::clone(&park));
            let before = device.counters().metrics().staging_region_allocations;
            thread::scope(|scope| {
                let one = scope.spawn(|| replace(name, &first));
                // The first copy is inside the region's make, held.
                park.wait();
                let mut release = Release::of(&park);
                let two = scope.spawn(|| replace(name, &second));
                within(
                    "the second copy waiting for the first's make, or returned",
                    || core.work.region_waiters() > 0 || two.is_finished(),
                );
                release.now();
                one.join().expect("the first copy");
                two.join().expect("the second copy");
            });
            let after = device.counters().metrics().staging_region_allocations;
            println!(
                "staging: {name}: two first copies made {} staging region(s)",
                after.count - before.count
            );
            assert_eq!(
                after.count - before.count,
                1,
                "{name}: the staging regions two first copies made"
            );
        });
    }

    use crate::staging::BAND_LEN as BAND;

    /// A Shared texture of `format`, `width` by `height` by `depth` (a 3D texture past a depth of
    /// 1), whose host copies pass through the staging region.
    fn shared(
        name: &str,
        device: &Device,
        format: PixelFormat,
        [width, height, depth]: [u32; 3],
    ) -> Texture {
        let kind = match depth {
            1 => TextureType::Type2D,
            _ => TextureType::Type3D,
        };
        let mut d = TextureDescriptor::new(kind, format, width, height);
        d.depth = depth;
        d.storage_mode = StorageMode::Shared;
        (device.new_texture_for_views(&d))
            .unwrap_or_else(|error| panic!("{name}: a texture: {error}"))
    }

    /// Everything recorded into uploads so far complete.
    fn settle(name: &str, device: &Device) {
        let core = device.core();
        let value = core.work.flush();
        (core.done.wait(core, value)).unwrap_or_else(|error| panic!("{name}: a wait: {error}"));
    }

    /// What a copy of the whole of `texture`, of `size` texels of `texel` bytes, rows
    /// `bytes_per_row` and images `bytes_per_image` apart in the caller's bytes, moves: the
    /// texture is written with a pattern by `replace_region` and read back by `get_bytes` into
    /// bytes of the same layout, first filled with a byte the pattern never takes. Returns the
    /// allocations made on the caller's thread by the write and by the read
    /// (`Metrics::consumer_allocations`) but the staging regions'
    /// (`Metrics::staging_region_allocations`), which a copy that finds no room makes, and the
    /// read's submissions, once the write has completed; panics where a byte read is not the byte
    /// written, or a byte between rows or images was written.
    fn round_trip(
        name: &str,
        device: &Device,
        texture: &Texture,
        [width, height, depth]: [u32; 3],
        texel: u64,
        [bytes_per_row, bytes_per_image]: [u64; 2],
    ) -> [u64; 3] {
        let counters = device.counters();
        let row = u64::from(width) * texel;
        let image = u64::from(height - 1) * bytes_per_row + row;
        let len = u64::from(depth - 1) * bytes_per_image + image;
        // A byte in a row: a pattern of the byte's place; 0xFF between rows and images.
        let in_row = |at: u64| {
            let in_image = match depth {
                1 => at,
                _ => at % bytes_per_image,
            };
            in_image % bytes_per_row < row && in_image < image
        };
        let bytes: Vec<u8> = (0..len)
            .map(|at| match in_row(at) {
                true => (at % 251) as u8,
                false => 0xFF,
            })
            .collect();
        let whole = Region {
            origin: [0; 3],
            size: [width, height, depth],
        };
        let before = counters.metrics();
        (texture.replace_region(
            whole,
            0,
            0,
            HostBytes::from(&bytes[..]),
            bytes_per_row,
            bytes_per_image,
        ))
        .unwrap_or_else(|error| panic!("{name}: a replace: {error}"));
        let written = counters.metrics();
        // The read's submissions are its own: every upload before it has completed.
        settle(name, device);
        let ready = counters.metrics();
        let mut read = vec![0xFF_u8; len as usize];
        (texture.get_bytes(&mut read, bytes_per_row, bytes_per_image, whole, 0, 0))
            .unwrap_or_else(|error| panic!("{name}: a read: {error}"));
        let after = counters.metrics();
        let wrong = (0..len as usize).find(|&at| read[at] != bytes[at]);
        assert_eq!(
            wrong.map(|at| (at, bytes[at], read[at])),
            None,
            "{name}: {width} x {height} x {depth}: the first byte read that is not the byte written"
        );
        // The allocations on the caller's thread but the staging regions'.
        let own = |from: &crate::Metrics, to: &crate::Metrics| {
            let regions =
                to.staging_region_allocations.count - from.staging_region_allocations.count;
            to.consumer_allocations - from.consumer_allocations - regions
        };
        [
            own(&before, &written),
            own(&ready, &after),
            after.submissions - ready.submissions,
        ]
    }

    /// Bytes of a pattern of each byte's place, `len` of them.
    fn pattern(len: u64) -> Vec<u8> {
        (0..len).map(|at| (at % 251) as u8).collect()
    }

    /// Writes the whole of `texture`, of `size` texels, rows `row` bytes apart, from `bytes` with
    /// the submit thread paused (`Work::pause`), and returns once the call has, within the
    /// tests' patience: no submission is sent and none can complete meanwhile, so the call waits
    /// for none.
    fn replace_paused(name: &str, device: &Device, texture: &Texture, size: [u32; 3], row: u64) {
        let bytes = pattern(row * u64::from(size[1]));
        let whole = Region {
            origin: [0; 3],
            size,
        };
        let core = device.core();
        core.work.pause();
        thread::scope(|scope| {
            let _resume = Resume(&core.work);
            let call = scope
                .spawn(|| texture.replace_region(whole, 0, 0, HostBytes::from(&bytes[..]), row, 0));
            within("the call's return, the submit thread paused", || {
                call.is_finished()
            });
            (call.join().expect("the call"))
                .unwrap_or_else(|error| panic!("{name}: a replace: {error}"));
        });
    }

    /// Everything recorded into uploads so far complete, and seen complete by the completion
    /// thread, whose mark the staging regions' spans free on (`Done::completed`).
    fn settle_seen(name: &str, device: &Device) {
        let core = device.core();
        let value = core.work.flush();
        (core.done.wait(core, value)).unwrap_or_else(|error| panic!("{name}: a wait: {error}"));
        within("the completion thread's mark at the wait", || {
            core.done.completed() >= value
        });
    }

    /// A copy past the four staging regions goes through them in bands of whole rows, each a span
    /// of at most [`BAND`] bytes: a `replace_region` and a `get_bytes` of the whole of a 4096 x
    /// 4224 `RGBA8Unorm` texture, 66 MiB, make no allocation on the caller's thread but the
    /// staging regions', at most four of them, the bytes read are the bytes written, and the read
    /// takes one submission a band, seventeen: sixteen of 256 rows and one of 128.
    #[test]
    fn every_device_stages_a_copy_past_the_regions_in_bands() {
        each_device(|name, _, device| {
            // The staging region made, and the texture moved home, before the calls counted.
            replace(name, &texture(name, &device));
            let size = [4096, 4224, 1];
            let large = shared(name, &device, PixelFormat::RGBA8Unorm, size);
            settle(name, &device);
            let row = 4096 * 4;
            assert_eq!(row * 4224, 66 << 20, "66 MiB");
            assert!(row * 4224 > REGIONS as u64 * REGION_LEN, "past the regions");
            let moved = round_trip(name, &device, &large, size, 4, [row, 0]);
            let staged = device.counters().gauges().staging_bytes;
            println!(
                "staging bands: {name}: 66 MiB: allocations, read submissions {moved:?}, staged \
                 {staged}"
            );
            assert_eq!(
                moved,
                [0, 0, 4224_u64.div_ceil(BAND / row)],
                "{name}: the write's and the read's allocations but the regions', and the read's \
                 submissions"
            );
            assert!(
                staged <= REGIONS as u64 * REGION_LEN,
                "{name}: {staged} bytes staged, past the four regions"
            );
        });
    }

    /// A further region goes back once no span of it has been live for the quiet time, while the
    /// first is in use: with the idle clock held, a write of the whole of a 3840 x 2160
    /// `BGRA8Unorm` texture, eight bands, with the submit thread paused, takes the first region
    /// with its first four and makes one further region for the rest, 32 MiB staged. Once it has
    /// completed, a pass of the block-maker thread finds the further region with no span live,
    /// and keeps it a millisecond short of the quiet time; a copy into the first region, an event,
    /// keeps the device in use, and at the quiet time the pass gives the further region back
    /// alone: 16 MiB staged, the device not quiet and the first region holding that copy's span.
    /// The next such write makes one further region again. The device's drop then reads every
    /// gauge zero (`each_device`), the staging bytes among them.
    #[test]
    fn every_device_gives_back_a_further_region_with_the_first_in_use() {
        each_device(|name, _, device| {
            let core = device.core();
            let counters = device.counters();
            let clock = core.pool.hold_idle_clock();
            let small = texture(name, &device);
            replace(name, &small);
            let size = [3840, 2160, 1];
            let row = 3840 * 4;
            let large = shared(name, &device, PixelFormat::BGRA8Unorm, size);
            settle_seen(name, &device);
            let staged = || counters.gauges().staging_bytes;
            let made = || counters.metrics().staging_region_allocations.count;
            let first = made();
            assert_eq!(staged(), REGION_LEN, "{name}: the first region");
            replace_paused(name, &device, &large, size, row);
            assert_eq!(
                (staged(), made() - first),
                (2 * REGION_LEN, 1),
                "{name}: the bytes staged and the regions made by the write"
            );
            // Its spans free: the pass finds the further region empty at the held time.
            settle_seen(name, &device);
            core.pool.await_pass();
            clock.advance(QUIET_NANOS - 1_000_000);
            assert_eq!(
                staged(),
                2 * REGION_LEN,
                "{name}: a millisecond short of the quiet time"
            );
            // The first region in use: a copy into it, its upload not sent.
            replace(name, &small);
            clock.advance(1_000_000);
            let live = core.work.staging_spans(core).len();
            println!(
                "staging further gone: {name}: staged {} at the quiet time, {live} span(s) live",
                staged()
            );
            assert_eq!(
                (staged(), core.pool.is_quiet(), live),
                (REGION_LEN, false, 1),
                "{name}: the bytes staged, the device quiet and the spans live at the quiet time"
            );
            settle_seen(name, &device);
            replace_paused(name, &device, &large, size, row);
            assert_eq!(
                (staged(), made() - first),
                (2 * REGION_LEN, 2),
                "{name}: the bytes staged and the regions made by the next write"
            );
            drop(clock);
        });
    }

    /// Past the four regions a copy waits, and makes no fifth: with the submit thread paused, a
    /// `replace_region` of the whole of a 4096 x 4352 `RGBA8Unorm` texture, 68 MiB, seventeen
    /// bands of 4 MiB, fills the four regions with its first sixteen, 64 MiB staged, and waits for
    /// an upload with its last (`Metrics::upload_waits`), which the paused thread never sends:
    /// the call does not return, and no fifth region is made. Once the thread goes again, the
    /// call returns with four regions made, and the bytes read back are the bytes written. The
    /// device's drop then reads every gauge zero (`each_device`), the staging bytes among them.
    #[test]
    fn every_device_waits_past_four_regions_and_makes_no_fifth() {
        each_device(|name, _, device| {
            // Held, so the device does not go quiet and give the first region back meanwhile.
            let clock = device.core().pool.hold_idle_clock();
            // The first region made, and the texture moved home, before the call counted.
            replace(name, &texture(name, &device));
            let size = [4096, 4352, 1];
            let large = shared(name, &device, PixelFormat::RGBA8Unorm, size);
            settle_seen(name, &device);
            let row: u64 = 4096 * 4;
            let bytes = pattern(row * 4352);
            assert_eq!(bytes.len() as u64, 17 * BAND, "seventeen bands");
            let whole = Region {
                origin: [0; 3],
                size,
            };
            let counters = device.counters();
            let core = device.core();
            let before = counters.metrics();
            let made = || {
                let after = counters.metrics();
                after.staging_region_allocations.count - before.staging_region_allocations.count
            };
            let full = REGIONS as u64 * REGION_LEN;
            core.work.pause();
            thread::scope(|scope| {
                let resume = Resume(&core.work);
                let call = scope.spawn(|| {
                    large.replace_region(whole, 0, 0, HostBytes::from(&bytes[..]), row, 0)
                });
                within("the call's wait for an upload", || {
                    counters.metrics().upload_waits > before.upload_waits
                });
                thread::sleep(Duration::from_millis(50));
                let staged = counters.gauges().staging_bytes;
                println!(
                    "staging fill: {name}: waiting, staged {staged}, regions made {}",
                    made()
                );
                assert!(
                    !call.is_finished(),
                    "{name}: the call returned with every region full and no upload sent"
                );
                assert_eq!(
                    (staged, made()),
                    (full, REGIONS as u64 - 1),
                    "{name}: the bytes staged and the further regions made, waiting"
                );
                drop(resume);
                (call.join().expect("the call"))
                    .unwrap_or_else(|error| panic!("{name}: a replace: {error}"));
            });
            assert_eq!(
                (counters.gauges().staging_bytes, made()),
                (full, REGIONS as u64 - 1),
                "{name}: the bytes staged and the further regions made, once returned"
            );
            settle(name, &device);
            let mut read = vec![0_u8; bytes.len()];
            (large.get_bytes(&mut read, row, 0, whole, 0, 0))
                .unwrap_or_else(|error| panic!("{name}: a read: {error}"));
            assert!(
                read == bytes,
                "{name}: the bytes read are the bytes written"
            );
            drop(clock);
        });
    }

    /// A write of the whole of a 3840 x 2160 `RGBA8Unorm` texture, eight bands, twice a region's
    /// bytes, on a device whose every make of a staging region past the first fails out of memory
    /// (`Stands::fail_own`): it waits for the first region's spans, makes no other, and its texels
    /// read back as written, by a read that meets the same. The submit thread is paused until the
    /// write asked for a further region: a write whose first bands complete before its next one is
    /// staged finds room and asks for none.
    #[test]
    fn every_device_copies_through_one_region_where_no_other_can_be_made() {
        each_device(|name, _, device| {
            // Held, so the device does not go quiet and give the first region back meanwhile.
            let clock = device.core().pool.hold_idle_clock();
            replace(name, &texture(name, &device));
            let size = [3840, 2160, 1];
            let large = shared(name, &device, PixelFormat::RGBA8Unorm, size);
            let row: u64 = 3840 * 4;
            let bytes = pattern(row * 2160);
            let whole = Region {
                origin: [0; 3],
                size,
            };
            let counters = device.counters();
            let made = counters.metrics().staging_region_allocations.count;
            let fails = &device.core().stands.fail_own[OwnKind::Staging.place()];
            fails.store(u32::MAX, Relaxed);
            let core = device.core();
            core.work.pause();
            let written = thread::scope(|scope| {
                let resume = Resume(&core.work);
                let call = scope.spawn(|| {
                    large.replace_region(whole, 0, 0, HostBytes::from(&bytes[..]), row, 0)
                });
                within("a further region asked, the submit thread paused", || {
                    fails.load(Relaxed) < u32::MAX || call.is_finished()
                });
                drop(resume);
                call.join().expect("the call")
            });
            let mut read = vec![0_u8; bytes.len()];
            let answered = large.get_bytes(&mut read, row, 0, whole, 0, 0);
            let refused = u32::MAX - fails.swap(0, Relaxed);
            written.unwrap_or_else(|error| panic!("{name}: a replace: {error}"));
            answered.unwrap_or_else(|error| panic!("{name}: a read: {error}"));
            assert!(refused > 0, "{name}: a further region was asked");
            assert_eq!(
                (
                    counters.gauges().staging_bytes,
                    counters.metrics().staging_region_allocations.count - made
                ),
                (REGION_LEN, 0),
                "{name}: the bytes staged and the further regions made"
            );
            assert!(
                read == bytes,
                "{name}: the bytes read are the bytes written"
            );
            println!("staging further refused: {name}: {refused} makes refused, one region");
            drop(clock);
        });
    }

    /// A copy longer than the region whose bands the staging regions hold waits for no upload: a
    /// `replace_region` of the whole of a 3840 x 2160 `BGRA8Unorm` texture, 33,177,600 bytes,
    /// eight bands, on idle regions, returns while the submit thread is paused (`Work::pause`),
    /// so no submission is sent and none can complete, with no upload wait
    /// (`Metrics::upload_waits`); the bytes read back once the thread goes again are the bytes
    /// written.
    #[test]
    fn every_device_stages_a_copy_the_regions_hold_without_a_wait() {
        each_device(|name, _, device| {
            // The staging region made, and the texture moved home, before the call counted.
            replace(name, &texture(name, &device));
            let size = [3840, 2160, 1];
            let large = shared(name, &device, PixelFormat::BGRA8Unorm, size);
            settle(name, &device);
            let row: u64 = 3840 * 4;
            let bytes: Vec<u8> = (0..row * 2160).map(|at| (at % 251) as u8).collect();
            assert_eq!(bytes.len(), 33_177_600);
            let whole = Region {
                origin: [0; 3],
                size,
            };
            let counters = device.counters();
            let core = device.core();
            let before = counters.metrics();
            core.work.pause();
            thread::scope(|scope| {
                let _resume = Resume(&core.work);
                let call = scope.spawn(|| {
                    large.replace_region(whole, 0, 0, HostBytes::from(&bytes[..]), row, 0)
                });
                within("the call's return, the submit thread paused", || {
                    call.is_finished()
                });
                (call.join().expect("the call"))
                    .unwrap_or_else(|error| panic!("{name}: a replace: {error}"));
            });
            let after = counters.metrics();
            println!(
                "staging no wait: {name}: upload waits {}, staging sleeps {}",
                after.upload_waits - before.upload_waits,
                after.staging_sleeps - before.staging_sleeps
            );
            assert_eq!(
                [after.upload_waits, after.staging_sleeps],
                [before.upload_waits, before.staging_sleeps],
                "{name}: the call's upload waits and staging sleeps"
            );
            settle(name, &device);
            let mut read = vec![0_u8; bytes.len()];
            (large.get_bytes(&mut read, row, 0, whole, 0, 0))
                .unwrap_or_else(|error| panic!("{name}: a read: {error}"));
            assert!(
                read == bytes,
                "{name}: the bytes read are the bytes written"
            );
        });
    }

    /// A copy at a band's edge: the texture's format, its texel's bytes and its size, the rows and
    /// images apart in the caller's bytes, and the read's submissions, one a band.
    struct Edge {
        format: PixelFormat,
        texel: u64,
        size: [u32; 3],
        apart: [u64; 2],
        bands: u64,
    }

    impl Edge {
        /// A copy of a 2D texture.
        fn flat(
            format: PixelFormat,
            texel: u64,
            [width, height]: [u32; 2],
            row: u64,
            bands: u64,
        ) -> Self {
            Self {
                format,
                texel,
                size: [width, height, 1],
                apart: [row, 0],
                bands,
            }
        }
    }

    /// Copies at a band's edges, each written and read back whole: exactly [`BAND`] bytes, one
    /// band; one byte past it, of rows of 397 bytes, which do not divide the band, two (10,564 rows
    /// and 1); rows of 4,000 bytes 4,096 apart in the caller's bytes, two (1,048 rows and 52);
    /// a 3D texture of 256 KiB images 1 KiB apart past their rows, two of whole images (16 and 4);
    /// and one of 8 MiB images, two bands of rows each, six. None allocates on the caller's
    /// thread but a staging region, and the read takes one submission a band.
    #[test]
    fn every_device_stages_copies_at_a_band_s_edges() {
        each_device(|name, _, device| {
            replace(name, &texture(name, &device));
            let cases = [
                Edge::flat(PixelFormat::RGBA8Unorm, 4, [1024, 1024], 4096, 1),
                Edge::flat(PixelFormat::R8Unorm, 1, [397, 10565], 397, 2),
                Edge::flat(PixelFormat::RGBA8Unorm, 4, [1000, 1100], 4096, 2),
                Edge {
                    format: PixelFormat::RGBA8Unorm,
                    texel: 4,
                    size: [256, 256, 20],
                    apart: [1024, 1024 * 256 + 1024],
                    bands: 2,
                },
                Edge {
                    format: PixelFormat::RGBA8Unorm,
                    texel: 4,
                    size: [1024, 2048, 3],
                    apart: [4096, 4096 * 2048],
                    bands: 6,
                },
            ];
            for Edge {
                format,
                texel,
                size,
                apart,
                bands,
            } in cases
            {
                let edge = shared(name, &device, format, size);
                settle(name, &device);
                let moved = round_trip(name, &device, &edge, size, texel, apart);
                println!("staging band edges: {name}: {format:?} {size:?} {apart:?}: {moved:?}");
                assert_eq!(
                    moved,
                    [0, 0, bands],
                    "{name}: {format:?} {size:?}: the write's and the read's allocations but the \
                     regions', and the read's submissions"
                );
            }
        });
    }

    /// A copy takes its spans under the staging lock alone and the work lock once a band, to
    /// record the band's copy (`Work::staging`): a `replace_region` of the whole of a 4096 x 768
    /// `RGBA8Unorm` texture already home, 12 MiB, three bands of 256 rows, with the first staging
    /// region made and room in it, takes the work lock three times on the calling thread
    /// (`waits::takes`).
    #[test]
    fn every_device_s_copy_takes_the_work_lock_once_a_band() {
        each_device(|name, _, device| {
            // Held, so the device does not go quiet and give the first region back meanwhile.
            let clock = device.core().pool.hold_idle_clock();
            // The staging region made, and the texture moved home, before the call counted.
            replace(name, &texture(name, &device));
            let size = [4096, 768, 1];
            let large = shared(name, &device, PixelFormat::RGBA8Unorm, size);
            settle_seen(name, &device);
            let row: u64 = 4096 * 4;
            let bytes = pattern(row * 768);
            let bands = (bytes.len() as u64).div_ceil(BAND);
            assert_eq!(bands, 3, "three bands");
            let whole = Region {
                origin: [0; 3],
                size,
            };
            let before = crate::submit::waits::takes();
            (large.replace_region(whole, 0, 0, HostBytes::from(&bytes[..]), row, 0))
                .unwrap_or_else(|error| panic!("{name}: a replace: {error}"));
            let takes = crate::submit::waits::takes() - before;
            println!("staging band takes: {name}: {bands} bands, {takes} work-lock takes");
            assert_eq!(
                takes, bands,
                "{name}: the work-lock takes of a copy of {bands} bands"
            );
            settle(name, &device);
            drop(clock);
        });
    }

    /// The staging lock and the work lock taken from two threads at once, each in the lock order
    /// (`Work::staging`): one thread writes and reads back the whole of a 4096 x 768 `RGBA8Unorm`
    /// texture, 12 MiB, three bands each way, sixteen times (the copy path: a span under the
    /// staging lock, its copy recorded under the work lock, its read given back under the
    /// staging lock), while the other takes each staging region with no span live out of the
    /// work's hands, as a quiet pass does (`Work::idle_region`), and frees it, so the copies make
    /// regions again. Both end, the bytes read are the bytes written, and the second thread took a
    /// region at least once.
    #[test]
    fn every_device_takes_the_staging_lock_from_copies_and_idle_passes_at_once() {
        use crate::memory::Pass;
        each_device(|name, _, device| {
            let core = device.core();
            let size = [4096, 768, 1];
            let row: u64 = 4096 * 4;
            let large = shared(name, &device, PixelFormat::RGBA8Unorm, size);
            let mut taken = 0_u32;
            thread::scope(|scope| {
                let copies = scope.spawn(|| {
                    for _ in 0..16 {
                        round_trip(name, &device, &large, size, 4, [row, 0]);
                    }
                });
                let mut held = false;
                while !copies.is_finished() {
                    if let Some(Ok(region)) =
                        core.work.idle_region(core, Pass::Quiet, true, &mut held)
                    {
                        // SAFETY: no span of it is live, so no copy uses it, and none can reach
                        // it: it is out of the work's hands.
                        unsafe { free_loose(core, region) };
                        taken += 1;
                    }
                    thread::yield_now();
                }
                copies.join().expect("the copies");
            });
            println!("staging lock order: {name}: {taken} region(s) taken by the idle passes");
            assert!(taken > 0, "{name}: the regions the idle passes took");
        });
    }
}
