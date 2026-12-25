//! The upload that goes ahead of later commits: under a device cfg, on every device of the cfg's
//! kind, with no command buffer committed and nothing waiting on the host but the calls
//! themselves, but in the last three:
//!
//! - textures made and released are freed at once: their moves to a home layout wait for a
//!   submission, and hold nothing until one;
//! - `replace_region` calls of twice a staging region's bytes into four textures stage every
//!   copy in the staging regions: no call takes from the pool, the upload goes each time its
//!   copies take half a region, the first two halves, written with the submit thread paused, in
//!   two regions and one submission, no copy stages past the four regions, the calls left unsent
//!   take less than half a region once every flushed upload is submitted, and each texture reads
//!   its last call's bytes; once the reads have waited for every copy, the next copy's span starts
//!   at the first region's start;
//! - textures released while the upload holds them for a copy, and a block released while it
//!   holds it for a zero fill, each send it: each is freed with no later call; so does the release
//!   of a block it holds for a Managed buffer's device copy, that buffer gone;
//! - zero fills past [`UPLOAD_ENTRIES`] submit it;
//! - a call finds an object the upload holds in one look, however many it holds;
//! - the staging gauge counts the first region once a copy made it, a further region for a copy
//!   larger than the first's room, written with the submit thread paused, and nothing more for
//!   that copy's read;
//! - a copy that finds all four regions full, each behind a `get_bytes`'s span, sleeps until a
//!   read ends: once, with no spin, waking at a read's end, and a quiesce ends the sleep;
//! - a quiesce past its deadline, a `get_bytes`'s copy in flight behind busy work, leaves the
//!   completion thread to end alone once the copy completes, and the device then frees itself;
//! - a `replace_region` and a new texture made after a commit the submit thread has not taken go in
//!   the submission of the next commit, so that one copies out the bytes from before the call;
//! - made after a commit held at a shared event the host then sets, they go in the held command
//!   buffer's submission, which copies out the call's bytes;
//! - the first `replace_region` of a texture made before a commit, called after that commit, leaves
//!   what the committed command buffer writes elsewhere in the texture: its slice, its level, and
//!   its region of the same slice;
//! - a `get_bytes` that has flushed its copy as a scheduled handler quiesces returns the texture's
//!   bytes;
//! - two copies into one texture in two uploads of one submission leave the later one's bytes;
//! - the runtime's own command buffers (an upload, a Managed copy-in, an upload gone alone) are
//!   counted as they go and timed as they retire;
//! - a texture's image the upload of its move home holds past the texture's release goes by the
//!   release's own mark, while a command buffer committed after the release is held;
//!
//! and every gauge reads zero after teardown.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::staging::{At, BAND_LEN, REGIONS, REGION_LEN};
    use crate::submit::{HOMES_PRUNE, UPLOAD_BYTES, UPLOAD_ENTRIES};
    use crate::tests::command::on_device::{
        behind_busy, each_device, each_device_in_both_forms, fill, finished, ran, stocked, within,
        Arena, Busy, Resume, PATIENCE,
    };
    use crate::tests::devices_of_the_cfgs_kind;
    use crate::tests::draw::on_device::bytes_of;
    use crate::tests::skips::other_form;
    use crate::{
        Buffer, BufferLayout, CommandBuffer, CommandBufferStatus, Device, DeviceOptions, Error,
        Gauges, IndexClass, MemoryClass, PixelFormat, Region, StorageMode, Texture,
        TextureDescriptor, TexturePlace, TextureType,
    };
    use std::sync::atomic::Ordering;
    use std::sync::{Arc, Barrier};
    use std::thread;
    use std::time::{Duration, Instant};

    /// A Shared RGBA8 texture of `side` texels square.
    fn square(side: u32) -> TextureDescriptor {
        let mut d =
            TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, side, side);
        d.storage_mode = StorageMode::Shared;
        d
    }

    fn whole(side: u32) -> Region {
        Region {
            origin: [0; 3],
            size: [side, side, 1],
        }
    }

    #[test]
    fn every_device_bounds_the_pending_upload() {
        const MIB: u64 = 1 << 20;
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device = Device::new(physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let core = device.core();
            let counters = device.counters();
            // The pool's first allocations, which the device's making makes.
            let clock = stocked(core).clock;
            device
                .grant_indices(IndexClass::Texture, 4096, 8)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let submissions = || counters.metrics().submissions;
            // The first texture's texture block takes the first Private allocation whole, and the
            // block-maker thread makes the next.
            drop(
                (device.new_texture(&square(256), Some(4096)))
                    .unwrap_or_else(|error| panic!("{name}: {error}")),
            );
            within("the next Private allocation", || {
                core.pool.stocked(MemoryClass::Private) && counters.gauges().textures == 0
            });
            drop(clock);
            // The allocations in use: the idle ones are the pool's, kept for its window. A texture
            // made while earlier ones are still being freed can take a second texture block, which
            // goes back to the pool once empty and stays there idle. Counted in the pool, not from
            // the gauges, which also count an allocation the block-maker thread is making or
            // freeing at the time.
            let in_use = || core.pool.in_use() as u64;
            let base = in_use();

            // Textures made and released: nothing holds them, and nothing is submitted.
            let before = submissions();
            for _ in 0..4 * HOMES_PRUNE {
                let texture = device
                    .new_texture(&square(256), Some(4096))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                drop(texture);
                let (_, _, homes) = core.work.pending();
                assert!(
                    homes <= HOMES_PRUNE,
                    "{name}: {homes} textures await a move"
                );
            }
            within("the released textures freed", || {
                counters.gauges().textures == 0
            });
            within("their allocations idle", || in_use() == base);
            println!(
                "upload: {name}: after the released textures, {:?}",
                counters.gauges()
            );
            assert_eq!(submissions(), before, "{name}: textures made and released");

            // Whole-texture copies of 4,000,000 bytes, twice the staging region's length, into four
            // textures in turn: the copies add no allocation of the pool (the staging region is an
            // allocation of its own, outside it), and the upload goes each time its copies take
            // half the region. The ceiling is counted once the four are placed: their texture
            // blocks are the textures', not the copies', and how many they take is the device's
            // (four fit one 16 MiB block on lavapipe; a card's padded images take a second).
            let side = 1000;
            let call = u64::from(side * side * 4);
            let calls = 2 * REGION_LEN / call + 3;
            let per_upload = (REGION_LEN / 2).div_ceil(call);
            let targets: Vec<_> = (0..4)
                .map(|index| {
                    device
                        .new_texture(&square(side), Some(4097 + index))
                        .unwrap_or_else(|error| panic!("{name}: {error}"))
                })
                .collect();
            let ceiling = in_use();
            let pattern = |seed: u64| -> Vec<u8> {
                (0..call)
                    .map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed as u8))
                    .collect()
            };
            let waits = counters.metrics().upload_waits;
            // The submit thread paused over the copies of the first two halves, as a thread that
            // lags: their flushes wake no pass, and a copy that finds no room in the regions made
            // makes a further one (`Work::stage`), with no wait, so the pass after the resume takes
            // both halves in one submission.
            let lagged = 2 * per_upload;
            core.work.pause();
            let mut paused = Some(Resume(&core.work));
            let before = submissions();
            for seed in 0..calls {
                let target = &targets[(seed % 4) as usize];
                target
                    .replace_region(
                        whole(side),
                        0,
                        0,
                        crate::HostBytes::from(&pattern(seed)[..]),
                        u64::from(side * 4),
                        call,
                    )
                    .unwrap_or_else(|error| panic!("{name}: copy {seed}: {error}"));
                let blocks = in_use();
                assert!(
                    blocks <= ceiling,
                    "{name}: copy {seed}: {blocks} allocations live, at most {ceiling} expected"
                );
                let (entries, bytes, _) = core.work.pending();
                assert_eq!(
                    bytes, 0,
                    "{name}: copy {seed}: memory the uploads alone keep"
                );
                // However far the submit thread lags, the copies stage in at most the four
                // regions: past them a copy waits for an upload (`Work::stage`, filled past in
                // `every_device_waits_past_four_regions_and_makes_no_fifth`).
                let staged = counters.gauges().staging_bytes;
                assert!(
                    staged <= REGIONS as u64 * REGION_LEN,
                    "{name}: copy {seed}: {staged} bytes staged, past the {REGIONS} regions"
                );
                if seed + 1 == lagged {
                    // The first region holds the first four copies, and a further one the next
                    // two, their spans all live while nothing is sent.
                    let regions = lagged.div_ceil(REGION_LEN / call);
                    assert_eq!(
                        (
                            entries as u64,
                            core.work.flushing(),
                            submissions() - before,
                            staged
                        ),
                        (lagged, true, 0, regions * REGION_LEN),
                        "{name}: the calls unsent, a flush, the submissions and the bytes staged, \
                         paused"
                    );
                    drop(paused.take());
                }
            }
            drop(paused);
            let waited = counters.metrics().upload_waits - waits;
            // The call whose copies reach half the region wakes the submit thread and does not
            // wait for its submission (`Work::upload`), and a thread that lags takes every upload
            // flushed since its last pass in one submission, however many copies it carries: a
            // copy that finds no room makes a further region rather than wait. So no count of
            // submissions is bound; once the thread has taken every flushed upload, the calls
            // left unsent are those since the last flush, which take less than half the region.
            within(
                &format!("{name}: the flushed uploads of {calls} copies of {call} bytes submitted"),
                || !core.work.flushing() && submissions() > before,
            );
            let (unsent, _, _) = core.work.pending();
            assert!(
                (unsent as u64) < per_upload,
                "{name}: {unsent} of {calls} copies unsent once the flushed ones went, fewer than \
                 {per_upload} expected"
            );
            for (index, target) in targets.iter().enumerate() {
                let last = calls - 1 - (calls - 1 - index as u64) % 4;
                let mut read = vec![0; call as usize];
                target
                    .get_bytes(&mut read, u64::from(side * 4), call, whole(side), 0, 0)
                    .unwrap_or_else(|error| panic!("{name}: get_bytes: {error}"));
                assert!(
                    read == pattern(last),
                    "{name}: texture {index}: copy {last}'s bytes"
                );
            }
            assert!(in_use() <= ceiling, "{name}: after the reads");
            // The reads waited for every copy on the progress semaphore itself, but the ring
            // frees a span on the completion thread's mark (`Done::completed`), which may trail
            // those waits. Once the mark reaches the reads' last submission, the ring is empty,
            // and starts again at 0.
            let (last_read, seen) = (core.work.progress(), core.done.completed());
            within(
                "the completion thread's mark at the reads' last submission",
                || core.done.completed() >= last_read,
            );
            println!(
                "upload: {name}: after the reads, the completion thread's mark trailed their last \
                 submission by {}",
                last_read.saturating_sub(seen)
            );
            targets[0]
                .replace_region(
                    whole(side),
                    0,
                    0,
                    crate::HostBytes::from(&pattern(0)[..]),
                    u64::from(side * 4),
                    call,
                )
                .unwrap_or_else(|error| panic!("{name}: the copy after the reads: {error}"));
            let spans = core.work.staging_spans(core);
            assert_eq!(
                spans
                    .iter()
                    .map(|&(start, end, _)| (start, end))
                    .collect::<Vec<_>>(),
                [(0, call)],
                "{name}: the copy after the reads"
            );
            // A read of one texel sends it and waits, so the upload starts the next part empty.
            let texel = Region {
                origin: [0; 3],
                size: [1, 1, 1],
            };
            targets[0]
                .get_bytes(&mut [0; 4], 4, 4, texel, 0, 0)
                .unwrap_or_else(|error| panic!("{name}: get_bytes: {error}"));

            // Textures of 4 MiB released after a copy of 64 bytes, and a Private block after a
            // zero fill, each while the upload holds it alone: the release sends the upload, so
            // each is freed once it completes, with no later call.
            let rounds = 4;
            let starts = counters.metrics().held_release_starts;
            for round in 0..rounds {
                let texture = device
                    .new_texture(&square(1024), Some(4101))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                texture
                    .replace_region(
                        whole(4),
                        0,
                        0,
                        crate::HostBytes::from(&[round as u8; 64][..]),
                        16,
                        64,
                    )
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                drop(texture);
                within("the released texture freed with no later call", || {
                    counters.gauges().textures == targets.len() as u64
                });
            }
            let released = device
                .take_block(MemoryClass::Private, MIB)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let buffer = device
                .new_buffer(released.id, 0, 256, Some(0))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            drop(buffer);
            let released_id = released.id;
            device
                .release_block(released)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            within(
                "the released block back in the pool with no later call",
                || core.pool.holds(released_id),
            );
            let starts = counters.metrics().held_release_starts - starts;
            assert!(
                starts <= rounds + 1,
                "{name}: {starts} sends started by {} releases",
                rounds + 1
            );
            let fills = device
                .take_block(MemoryClass::Private, UPLOAD_BYTES)
                .unwrap_or_else(|error| panic!("{name}: {error}"));

            // Zero fills past the upload's calls.
            let before = submissions();
            for fill in 0..UPLOAD_ENTRIES as u64 + 8 {
                let buffer = device
                    .new_buffer(fills.id, fill * 256, 4, Some(0))
                    .unwrap_or_else(|error| panic!("{name}: fill {fill}: {error}"));
                drop(buffer);
                let (entries, _, _) = core.work.pending();
                assert!(
                    entries <= UPLOAD_ENTRIES,
                    "{name}: fill {fill}: {entries} calls"
                );
            }
            assert!(submissions() > before, "{name}: the fills went");

            drop(targets);
            device
                .release_block(fills)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            drop(device);
            within("the teardown", || counters.gauges() == Gauges::default());
            println!(
                "upload: {name}: {calls} copies waited {waited} times, {rounds} released textures; \
                 metrics {:?}",
                counters.metrics()
            );
        }
    }

    /// Four `get_bytes` calls of one band each, 4 MiB, on threads of their own, each hold the first
    /// span of a staging region of its own, read, while their copies wait behind busy work the host
    /// holds ([`Busy`]): the first takes the first region, three `replace_region` calls of one band
    /// fill the rest of it, and each next read finds no room and makes a further region, which
    /// three more calls fill. A `replace_region` of one band on another thread then finds no room
    /// in any region, every region's oldest span a read's, and no region more to make: it sleeps
    /// once (`staging_sleeps` rises by one and no more, so the loop turned once to sleep and once
    /// on waking) and returns only after a read ends, which frees its region's first span.
    /// In the second round a quiesce on a third thread ends the sleep instead: the write is
    /// refused, and the quiesce goes idle once the busy work opens.
    #[test]
    fn every_device_sleeps_a_staging_call_behind_reads_until_one_ends() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        let side = 1024;
        let len = u64::from(side) * u64::from(side) * 4;
        assert_eq!(len, BAND_LEN, "each call is one band");
        let fills = (REGION_LEN / BAND_LEN - 1) as usize;
        for (name, physical) in &devices {
            for quiesce in [false, true] {
                let device = Device::new(physical, DeviceOptions::default())
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let counters = device.counters();
                device
                    .grant_indices(IndexClass::Texture, 4096, REGIONS as u32 + 2)
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let made = |index: usize| {
                    (device.new_texture(&square(side), Some(4096 + index as u32)))
                        .unwrap_or_else(|error| panic!("{name}: {error}"))
                };
                let reads: Vec<Texture> = (0..REGIONS).map(made).collect();
                let fill = made(REGIONS);
                let write = made(REGIONS + 1);
                // What the device and the textures' making left pending goes and completes, so
                // the regions start empty.
                let core = device.core();
                let value = core.work.flush();
                (core.done.wait(core, value)).unwrap_or_else(|error| panic!("{name}: {error}"));
                let busy = Busy::new(&device);
                let bytes = vec![7; len as usize];
                let replace = |texture: &Texture| {
                    let host = crate::HostBytes::from(&bytes[..]);
                    (texture.replace_region(whole(side), 0, 0, host, u64::from(side * 4), len))
                        .unwrap_or_else(|error| panic!("{name}: replace_region: {error}"))
                };
                let mut readers = Vec::new();
                for (index, read) in reads.into_iter().enumerate() {
                    readers.push(thread::spawn(move || {
                        let mut bytes = vec![0; len as usize];
                        read.get_bytes(&mut bytes, u64::from(side * 4), len, whole(side), 0, 0)
                    }));
                    // The read's span taken, the first of a region of its own, its copy behind
                    // the busy work; then the rest of the region filled.
                    let spans = index * (fills + 1);
                    within("the read's span", || {
                        core.work.staging_spans(core).len() > spans
                    });
                    for _ in 0..fills {
                        replace(&fill);
                    }
                }
                // Each region's first span a read's, sent: a call that finds no room finds every
                // region's oldest span held by its read, not an upload to send.
                let per = fills + 1;
                within("the reads' copies sent", || {
                    let spans = core.work.staging_spans(core);
                    spans.len() == REGIONS * per
                        && (spans.iter().step_by(per))
                            .all(|&(_, _, at)| matches!(at, At::Submitted(_)))
                });
                let staged = counters.gauges().staging_bytes;
                assert_eq!(
                    staged,
                    REGIONS as u64 * REGION_LEN,
                    "{name}: every region made, behind a read"
                );
                let sleeps = counters.metrics().staging_sleeps;
                let writer = thread::spawn(move || {
                    let bytes = vec![7; len as usize];
                    write.replace_region(
                        whole(side),
                        0,
                        0,
                        crate::HostBytes::from(&bytes[..]),
                        u64::from(side * 4),
                        len,
                    )
                });
                within("the write's sleep", || {
                    counters.metrics().staging_sleeps > sleeps
                });
                thread::sleep(Duration::from_millis(50));
                assert!(
                    !writer.is_finished(),
                    "{name}: the write returned while the reads held every region's first span"
                );
                assert_eq!(
                    counters.metrics().staging_sleeps - sleeps,
                    1,
                    "{name}: the write slept once, with no spin"
                );
                if quiesce {
                    // The quiesce closes the device at once, and then waits for the GPU, which
                    // the busy work holds until the write has answered.
                    let quiescing = {
                        let device = device.clone();
                        thread::spawn(move || device.quiesce(PATIENCE))
                    };
                    let written = writer.join().expect("the writer");
                    assert!(
                        matches!(written, Err(Error::Quiesced)),
                        "{name}: the quiesce ended the sleep with {written:?}"
                    );
                    busy.open();
                    assert!(
                        quiescing.join().expect("the quiesce"),
                        "{name}: the device went idle once the busy work opened"
                    );
                    for reader in readers {
                        let _ = reader.join().expect("a reader");
                    }
                    drop(busy);
                    drop((fill, device));
                    continue;
                }
                busy.open();
                for reader in readers {
                    (reader.join().expect("a reader"))
                        .unwrap_or_else(|error| panic!("{name}: get_bytes: {error}"));
                }
                (writer.join().expect("the writer"))
                    .unwrap_or_else(|error| panic!("{name}: replace_region: {error}"));
                assert_eq!(
                    counters.metrics().staging_sleeps - sleeps,
                    1,
                    "{name}: the write woke at a read's end and slept no more"
                );
                drop(busy);
                drop((fill, device));
                within("the teardown", || counters.gauges() == Gauges::default());
            }
        }
    }

    /// A quiesce that answers past its deadline while busy work the host holds ([`Busy`]) keeps
    /// the GPU, with a `get_bytes` copy submitted behind it, leaves the completion thread to end
    /// alone: once the busy work opens, it retires the copy, which held what it used (the core
    /// among it), and ends. The device's last handle then frees everything: every gauge reads
    /// zero, and the instance goes within the validation guard's patience.
    #[test]
    fn every_device_frees_itself_after_a_quiesce_past_its_deadline() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        let side = 256;
        let len = u64::from(side) * u64::from(side) * 4;
        for (name, physical) in &devices {
            let device = Device::new(physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let counters = device.counters();
            device
                .grant_indices(IndexClass::Texture, 4096, 1)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let read = (device.new_texture(&square(side), Some(4096)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            // What the device and the texture's making left pending goes and completes, so the
            // next submission is the read's.
            let core = device.core();
            let value = core.work.flush();
            (core.done.wait(core, value)).unwrap_or_else(|error| panic!("{name}: {error}"));
            let submitted = counters.metrics().submissions;
            let busy = Busy::new(&device);
            let reader = thread::spawn(move || {
                let mut bytes = vec![0; len as usize];
                read.get_bytes(&mut bytes, u64::from(side * 4), len, whole(side), 0, 0)
            });
            within("the read's submission", || {
                counters.metrics().submissions > submitted
            });
            assert!(
                !device.quiesce(Duration::from_millis(100)),
                "{name}: the quiesce answers past its deadline while the busy work holds the GPU"
            );
            busy.open();
            let _ = reader.join().expect("the reader");
            drop(busy);
            drop(device);
            within("the teardown", || counters.gauges() == Gauges::default());
        }
    }

    #[test]
    fn every_device_counts_its_staging_bytes() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device = Device::new(physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let counters = device.counters();
            device
                .grant_indices(IndexClass::Texture, 4096, 8)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let staged = || counters.gauges().staging_bytes;
            // Held, so the device does not go quiet and give the regions back meanwhile.
            let clock = device.core().pool.hold_idle_clock();
            // No region before the first copy, which makes it.
            device.core().pool.await_internals();
            assert_eq!(staged(), 0, "{name}: before any copy");
            // A copy of 256 KiB, through the region alone.
            let small = 256;
            let texture = (device.new_texture(&square(small), Some(4096)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let bytes = vec![7u8; (small * small * 4) as usize];
            texture
                .replace_region(
                    whole(small),
                    0,
                    0,
                    crate::HostBytes::from(&bytes[..]),
                    u64::from(small * 4),
                    bytes.len() as u64,
                )
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_eq!(staged(), REGION_LEN, "{name}: the first region");
            // A copy of 2304 texels square, 21,233,664 bytes, six bands, larger than the first
            // region's room, with the submit thread paused, so no span of the first region frees:
            // four bands in it and two in a further region, with no staging of its own.
            let large = 2304;
            let big = (device.new_texture(&square(large), Some(4097)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let core = device.core();
            let value = core.work.flush();
            (core.done.wait(core, value)).unwrap_or_else(|error| panic!("{name}: {error}"));
            within("the completion thread's mark at the wait", || {
                core.done.completed() >= value
            });
            let bytes: Vec<u8> = (0..large * large * 4).map(|i| (i % 251) as u8).collect();
            let len = bytes.len() as u64;
            core.work.pause();
            thread::scope(|scope| {
                let _resume = Resume(&core.work);
                let call = scope.spawn(|| {
                    big.replace_region(
                        whole(large),
                        0,
                        0,
                        crate::HostBytes::from(&bytes[..]),
                        u64::from(large * 4),
                        len,
                    )
                });
                within("the call's return, the submit thread paused", || {
                    call.is_finished()
                });
                (call.join().expect("the call")).unwrap_or_else(|error| panic!("{name}: {error}"));
            });
            assert_eq!(
                staged(),
                2 * REGION_LEN,
                "{name}: the first region and a further one, past a large write"
            );
            // The write's spans free on the completion thread's mark before the read looks for
            // room, so the read's bands find it in the two regions.
            let value = core.work.flush();
            (core.done.wait(core, value)).unwrap_or_else(|error| panic!("{name}: {error}"));
            within("the completion thread's mark at the write", || {
                core.done.completed() >= value
            });
            let mut read = vec![0; len as usize];
            big.get_bytes(&mut read, u64::from(large * 4), len, whole(large), 0, 0)
                .unwrap_or_else(|error| panic!("{name}: get_bytes: {error}"));
            assert!(read == bytes, "{name}: the large copy's bytes");
            assert_eq!(
                staged(),
                2 * REGION_LEN,
                "{name}: the two regions alone, past a large read"
            );
            drop(clock);
            drop((texture, big));
            drop(device);
            within("the teardown", || counters.gauges() == Gauges::default());
        }
    }

    /// The uploads are cut at commits: a `replace_region` and a new texture made after a commit go
    /// in the submission that carries the next commit, not in that of the one before, though the
    /// submit thread, parked in a scheduled handler, has not taken that one by the calls. The first
    /// command buffer copies out the texture's bytes from before the later call, the next its bytes
    /// after it, and the new texture's move home completes with the next one's submission.
    #[test]
    fn every_device_puts_a_call_after_a_commit_in_the_next_commit_s_submission() {
        each_device(|name, _, device| {
            let core = device.core();
            device
                .grant_indices(IndexClass::Texture, 4096, 2)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let side = 16;
            let len = u64::from(side * side * 4);
            let block = (device.take_block(MemoryClass::Shared, 4 * len))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let out = |offset| {
                (device.new_buffer(block.id, offset, len, Some(0)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let (first_out, next_out) = (out(0), out(2 * len));
            let texture = (device.new_texture(&square(side), Some(4096)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            // A command buffer of another queue, with nothing for the GPU, whose scheduled handler
            // parks the submit thread until the calls are made.
            let park = Arc::new(Barrier::new(2));
            let parked = device.new_command_queue(1).expect("a queue");
            let parked = parked.command_buffer().expect("a command buffer");
            let gate = Arc::clone(&park);
            (parked.add_scheduled_handler(move |_: &CommandBuffer| {
                gate.wait();
                gate.wait();
            }))
            .expect("a handler");

            replace(name, &texture, side, 0xA1);
            let before = core.work.ready_point();
            let first = queue.command_buffer().expect("a command buffer");
            copy_out(name, &first, &texture, side, &first_out);
            parked.commit().expect("a commit");
            park.wait();
            first.commit().expect("a commit");
            // After the commit, the first command buffer not yet taken.
            replace(name, &texture, side, 0xB2);
            let made = (device.new_texture(&square(side), Some(4097)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let after = core.work.ready_point();
            assert_eq!(
                first.status(),
                CommandBufferStatus::Committed,
                "{name}: the submit thread has not taken the first command buffer"
            );
            park.wait();
            finished(name, &first);
            let next = queue.command_buffer().expect("a command buffer");
            copy_out(name, &next, &texture, side, &next_out);
            next.commit().expect("a commit");
            finished(name, &next);
            assert_eq!(first.error(), None, "{name}");
            assert_eq!(next.error(), None, "{name}");

            let (carried_first, carried_next) = (
                before.load(Ordering::Relaxed),
                after.load(Ordering::Relaxed),
            );
            println!(
                "upload cut: {name}: the first commit's upload went in submission {carried_first}, \
                 the next commit's in {carried_next}, of {}",
                core.work.progress()
            );
            assert!(
                carried_first > 0 && carried_first < carried_next,
                "{name}: the calls after the first commit went in its submission \
                 ({carried_first}, {carried_next})"
            );
            assert_eq!(
                carried_next,
                core.work.progress(),
                "{name}: the calls after the first commit go with the next one"
            );
            assert!(
                bytes_of(&first_out) == vec![0xA1; len as usize],
                "{name}: the first command buffer reads the bytes from before the later call"
            );
            assert!(
                bytes_of(&next_out) == vec![0xB2; len as usize],
                "{name}: the next command buffer reads the bytes of the later call"
            );
            drop((
                first, next, parked, queue, made, texture, first_out, next_out,
            ));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// A `replace_region` and a new texture made after a commit, before the host sets the value of
    /// the shared event the committed command buffer waits for, go ahead of that command buffer,
    /// in its submission, with no commit after them: MTLCommandBuffer.h says the wait "pauses
    /// execution of this command buffer until the specified event reaches a given value", and the
    /// calls ended before it did. The command buffer copies out the call's bytes, and a write of
    /// its own behind the wait lands over the call's. Metal's record of it is the conformance case
    /// `event-host-writes-behind-a-wait`.
    #[test]
    fn every_device_puts_a_call_before_the_host_s_signal_ahead_of_what_waits_for_it() {
        each_device(|name, _, device| {
            let core = device.core();
            device
                .grant_indices(IndexClass::Texture, 4096, 3)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let side = 16;
            let len = u64::from(side * side * 4);
            let block = (device.take_block(MemoryClass::Shared, 4 * len))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let out = |offset| {
                (device.new_buffer(block.id, offset, len, Some(0)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let seen = out(0);
            let texture = (device.new_texture(&square(side), Some(4096)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let event = device.new_shared_event().expect("an event");

            replace(name, &texture, side, 0xA1);
            let written = (device.new_texture(&square(side), Some(4098)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            replace(name, &written, side, 0x3C);
            let held = queue.command_buffer().expect("a command buffer");
            (held.encode_wait_for_event(event.as_event(), 1)).expect("a wait");
            copy_out(name, &held, &texture, side, &seen);
            let mut encoder = held.blit_command_encoder().expect("an encoder");
            let at = TexturePlace::default();
            (encoder.copy_from_texture(&written, at, [side, side, 1], &texture, at))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            encoder.end_encoding();
            held.commit().expect("a commit");
            // After the commit, the command buffer held at its wait.
            replace(name, &texture, side, 0xB2);
            let made = (device.new_texture(&square(side), Some(4097)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let ready = core.work.ready_point();
            assert_eq!(
                held.status(),
                CommandBufferStatus::Committed,
                "{name}: held at its wait"
            );
            event.set_signaled_value(1);
            finished(name, &held);
            assert_eq!(held.error(), None, "{name}");
            let (carried, last) = (ready.load(Ordering::Relaxed), core.work.progress());
            println!(
                "upload raised: {name}: the calls' upload went in submission {carried} of {last}, \
                 the held command buffer's"
            );
            assert_eq!(
                carried, last,
                "{name}: the calls go with the held command buffer"
            );
            assert!(
                bytes_of(&seen) == vec![0xB2; len as usize],
                "{name}: the held command buffer reads the call's bytes"
            );
            let copied = queue.command_buffer().expect("a command buffer");
            copy_out(name, &copied, &texture, side, &seen);
            copied.commit().expect("a commit");
            finished(name, &copied);
            assert!(
                bytes_of(&seen) == vec![0x3C; len as usize],
                "{name}: its own write lands over the call's"
            );
            drop((held, copied, event, queue, made, written, texture, seen));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// A part of a texture: a level, a slice and a region of it.
    struct Part {
        level: u32,
        slice: u32,
        region: Region,
    }

    /// `replaceRegion:` writes its region alone (`MTLTexture.h`: "Copy a block of pixel data from
    /// the caller's pointer into a texture slice"), so one made after a commit leaves what the
    /// committed command buffer writes in the rest of the texture. Each texture is new, its zeroing
    /// and its move home still owed as a command buffer that copies 0xA1 into one part of it is
    /// committed, held at an event wait; then the texture's first `replace_region` writes 0xB2 into
    /// another part, and the event is set. Once the command buffer completed, with no read before,
    /// the one part holds its bytes and the other the call's: two slices, two levels, and two
    /// regions of one slice.
    #[test]
    fn every_device_keeps_a_committed_write_past_the_texture_s_first_replace_region() {
        const SIDE: u32 = 16;
        let part = |level: u32, slice: u32, y: u32, size: [u32; 2]| Part {
            level,
            slice,
            region: Region {
                origin: [0, y, 0],
                size: [size[0], size[1], 1],
            },
        };
        let (half, full) = ([SIDE, SIDE / 2], [SIDE; 2]);
        // Each case's name, levels and slices, the part the command buffer writes and the part the
        // call replaces.
        let cases = [
            ("two slices", 1, 2, part(0, 0, 0, full), part(0, 1, 0, full)),
            (
                "two levels",
                2,
                1,
                part(0, 0, 0, full),
                part(1, 0, 0, [SIDE / 2; 2]),
            ),
            (
                "two regions",
                1,
                1,
                part(0, 0, 0, half),
                part(0, 0, SIDE / 2, half),
            ),
        ];
        each_device(|name, _, device| {
            device
                .grant_indices(IndexClass::Texture, 4096, cases.len() as u32)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let whole = u64::from(SIDE * SIDE * 4);
            let block = (device.take_block(MemoryClass::Shared, whole))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let source = (device.new_buffer(block.id, 0, whole, None))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let contents = source.contents().expect("a Shared buffer");
            // SAFETY: the buffer is alive, `whole` bytes long, and no GPU work uses it yet.
            unsafe { contents.as_ptr().write_bytes(0xA1, whole as usize) };
            let queue = device.new_command_queue(4).expect("a queue");
            let mut wrong = Vec::new();
            for (index, (case, levels, slices, written, replaced)) in cases.iter().enumerate() {
                let mut d = square(SIDE);
                d.mipmap_level_count = *levels;
                d.array_length = *slices;
                if *slices > 1 {
                    d.texture_type = TextureType::Type2DArray;
                }
                let texture = (device.new_texture(&d, Some(4096 + index as u32)))
                    .unwrap_or_else(|error| panic!("{name}: {case}: {error}"));
                let event = device.new_shared_event().expect("an event");
                let command_buffer = queue.command_buffer().expect("a command buffer");
                (command_buffer.encode_wait_for_event(event.as_event(), 1)).expect("a wait");
                let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
                let layout = BufferLayout {
                    offset: 0,
                    bytes_per_row: u64::from(SIDE * 4),
                    bytes_per_image: whole,
                };
                let to = TexturePlace {
                    slice: written.slice,
                    level: written.level,
                    origin: written.region.origin,
                };
                (blit.copy_from_buffer(&source, layout, written.region.size, &texture, to))
                    .unwrap_or_else(|error| panic!("{name}: {case}: {error}"));
                blit.end_encoding();
                command_buffer.commit().expect("a commit");
                let row = |part: &Part| u64::from(part.region.size[0] * 4);
                let len = |part: &Part| row(part) * u64::from(part.region.size[1]);
                let bytes = vec![0xB2; len(replaced) as usize];
                (texture.replace_region(
                    replaced.region,
                    replaced.level,
                    replaced.slice,
                    crate::HostBytes::from(&bytes[..]),
                    row(replaced),
                    len(replaced),
                ))
                .unwrap_or_else(|error| panic!("{name}: {case}: {error}"));
                assert_eq!(
                    command_buffer.status(),
                    CommandBufferStatus::Committed,
                    "{name}: {case}: held at its wait past the call"
                );
                event.set_signaled_value(1);
                finished(name, &command_buffer);
                assert_eq!(command_buffer.error(), None, "{name}: {case}");
                for (what, part, byte) in [
                    ("the command buffer's", written, 0xA1),
                    ("the call's", replaced, 0xB2),
                ] {
                    let mut read = vec![0; len(part) as usize];
                    (texture.get_bytes(
                        &mut read,
                        row(part),
                        len(part),
                        part.region,
                        part.level,
                        part.slice,
                    ))
                    .unwrap_or_else(|error| panic!("{name}: {case}: {error}"));
                    let other = read.iter().find(|&&read| read != byte);
                    println!("late replace: {name}: {case}: {what} bytes: {other:02x?} of others");
                    if let Some(other) = other {
                        wrong.push(format!("{case}: {what} bytes read {other:#04x}"));
                    }
                }
                drop((command_buffer, event, texture));
            }
            assert!(wrong.is_empty(), "{name}: {wrong:?}");
            drop((queue, source));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// A `get_bytes` whose copy is flushed while the submit thread runs a scheduled handler, after
    /// its pass, and then a quiesce from that handler: the submit thread submits what is ready
    /// before it ends ([`Device::quiesce`]), the copy among it, so the call returns the texture's
    /// bytes. The command buffer whose handler it is waits for room in its queue, so its handler
    /// runs once the pass that staged it is done.
    #[test]
    fn every_device_ends_a_read_flushed_before_a_quiesce_in_a_scheduled_handler() {
        use std::sync::mpsc::channel;
        each_device(|name, _, device| {
            const SIDE: u32 = 16;
            device
                .grant_indices(IndexClass::Texture, 4096, 1)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let texture = (device.new_texture(&square(SIDE), Some(4096)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            replace(name, &texture, SIDE, 0x5A);
            let queue = device.new_command_queue(64).expect("a queue");
            behind_busy(name, &device, &queue, |busy, _, _| {
                let held = queue.command_buffer().expect("a command buffer");
                (held.record_for_test(&[], |_, _| {})).expect("a command buffer's commands");
                let (entered, inside) = channel::<()>();
                let (answered, answer) = channel();
                let quiescing = device.clone();
                (held.add_scheduled_handler(move |_| {
                    let _ = entered.send(());
                    let deadline = Instant::now() + PATIENCE;
                    while !quiescing.core().work.flushing() && Instant::now() < deadline {
                        thread::sleep(Duration::from_millis(1));
                    }
                    let flushed = quiescing.core().work.flushing();
                    let _ = answered.send((flushed, quiescing.quiesce(PATIENCE * 10)));
                }))
                .expect("a scheduled handler");
                let (read, reads) = channel();
                let reader = texture.clone();
                thread::spawn(move || {
                    let _ = inside.recv();
                    let len = u64::from(SIDE * SIDE * 4);
                    let mut bytes = vec![0; len as usize];
                    let row = u64::from(SIDE * 4);
                    let got = reader.get_bytes(&mut bytes, row, len, whole(SIDE), 0, 0);
                    drop(reader);
                    let _ = read.send(got.map(|()| bytes));
                });
                held.commit().expect("a commit");
                assert_eq!(
                    answer.recv_timeout(2 * PATIENCE),
                    Ok((true, false)),
                    "{name}: the read's flush, then false from a quiesce in a scheduled handler"
                );
                busy.open();
                let bytes = (reads.recv_timeout(PATIENCE))
                    .unwrap_or_else(|_| panic!("{name}: the read still waits past the quiesce"))
                    .unwrap_or_else(|error| panic!("{name}: the read: {error}"));
                assert!(
                    bytes.iter().all(|&byte| byte == 0x5A),
                    "{name}: the texture's bytes"
                );
                finished(name, &held);
            });
            drop((texture, queue, device));
        });
    }

    /// A texture's image that the upload of its move home holds past the texture's release goes by
    /// the release's own mark (`crate::reaching`), the commits made by then, not by the
    /// commits made by the time that upload retires. Each command buffer is of a queue of its own,
    /// and each fills four bytes of a Shared buffer, so each takes a submission. The first's completed
    /// handler holds the completion thread. A new Private texture's zeroing upload goes with the
    /// carrier, the next commit, whose scheduled handler marks the upload taken; the texture, at an
    /// index, is released then, under the carrier. A later command buffer is held between its close and its
    /// submission by its scheduled handler, so the last submission made is the later one's and
    /// cannot complete. Once the completion thread goes on, the carrier's submission retires with
    /// its upload, and the image goes while the later one is held: the release's mark answers the
    /// carrier's submission, which completed.
    #[test]
    fn every_device_frees_an_image_its_upload_held_past_its_release_by_the_release_s_mark() {
        use std::sync::mpsc::channel;
        each_device(|name, _, device| {
            let counters = device.counters();
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let block = (device.take_block(MemoryClass::Shared, 4096))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let bytes = (device.new_buffer(block.id, 0, 4096, None))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queues: Vec<_> = (0..3)
                .map(|_| device.new_command_queue(1).expect("a queue"))
                .collect();
            let filling = |queue: &crate::CommandQueue, at: u64| {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
                (encoder.fill_buffer(&bytes, 4 * at..4 * at + 4, 0x5a))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                encoder.end_encoding();
                command_buffer
            };
            // The completion thread holds in the first's completed handler until `resume` drops.
            let (entered, inside) = channel::<()>();
            let (resume, parked) = channel::<()>();
            let first = filling(&queues[0], 0);
            (first.add_completed_handler(move |_| {
                let _ = entered.send(());
                let _ = parked.recv();
            }))
            .expect("a completed handler");
            first.commit().expect("a commit");
            (inside.recv_timeout(PATIENCE)).expect("the first's completed handler");
            let live = counters.gauges().textures;
            let cleared = counters.metrics().texture_clear_bytes;
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 64, 64);
            d.storage_mode = StorageMode::Private;
            let texture =
                (device.new_texture(&d, Some(1))).unwrap_or_else(|error| panic!("{name}: {error}"));
            let carrier = filling(&queues[1], 1);
            let (taken, carried) = channel::<()>();
            (carrier.add_scheduled_handler(move |_| {
                let _ = taken.send(());
            }))
            .expect("a scheduled handler");
            carrier.commit().expect("a commit");
            (carried.recv_timeout(PATIENCE)).expect("the carrier's scheduled handler");
            drop(texture);
            // The later one's scheduled handler holds the submit thread past its close until `go`
            // drops.
            let later = filling(&queues[2], 2);
            let (entered, inside) = channel::<()>();
            let (go, held) = channel::<()>();
            (later.add_scheduled_handler(move |_| {
                let _ = entered.send(());
                let _ = held.recv();
            }))
            .expect("a scheduled handler");
            later.commit().expect("a commit");
            (inside.recv_timeout(PATIENCE)).expect("the later's scheduled handler");
            // The carrier's submission, which records its upload's moves home off the work lock,
            // went before the later one's close.
            let zeroed = counters.metrics().texture_clear_bytes - cleared;
            assert!(zeroed > 0, "{name}: the carrier's upload zeroes the image");
            drop(resume);
            finished(name, &first);
            finished(name, &carrier);
            within("the image under the later submission", || {
                let gauges = counters.gauges();
                gauges.releases_waiting == 0 && gauges.textures == live
            });
            assert_ne!(
                later.status(),
                CommandBufferStatus::Completed,
                "{name}: the later one is held"
            );
            drop(go);
            finished(name, &later);
            println!(
                "upload held image: {name}: an image of {zeroed} zeroed bytes its upload held past \
                 its release went under a later submission"
            );
            drop((first, carrier, later, queues, bytes));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// Two copies into one texture in two uploads of one submission: the first made before the
    /// commit of a command buffer its queue holds in a group behind busy work, the second after
    /// it, before the commit of the next, which joins that group and copies the texture out. The
    /// two calls record into two uploads, the submission of the group, sent once both command
    /// buffers are staged into it and before the busy work ends (`behind_busy`), carries both,
    /// and the later
    /// copy's bytes are the texture's: each copy orders itself after every earlier write of the
    /// image with a barrier of its own, as command buffer boundaries add no order.
    #[test]
    fn every_device_orders_a_copy_after_a_copy_in_two_uploads_of_one_submission() {
        each_device(|name, _, device| {
            let core = device.core();
            device
                .grant_indices(IndexClass::Texture, 4096, 1)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let side = 16;
            let len = u64::from(side * side * 4);
            let block = (device.take_block(MemoryClass::Shared, len))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let out = (device.new_buffer(block.id, 0, len, Some(0)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let texture = (device.new_texture(&square(side), Some(4096)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            // The busy work's command buffers and the test's two are made and not completed at
            // once: a queue of 4 would hold the second `command_buffer` until a busy one
            // completed, which only `busy.open` after it lets happen.
            let queue = device.new_command_queue(8).expect("a queue");
            let mut points = Vec::new();
            let mut held = Vec::new();
            let mut run = None;
            // Each step's submissions counted and progress seen, which a failed check names.
            let mut trace = Vec::new();
            let mut step = |label: &str| {
                trace.push(format!(
                    "{label}: {} sent, {} seen",
                    device.counters().metrics().submissions,
                    core.done.completed(),
                ))
            };
            behind_busy(name, &device, &queue, |busy, _, _| {
                step("behind the busy work");
                replace(name, &texture, side, 0xC3);
                points.push(core.work.ready_point());
                step("first replace");
                let first = queue.command_buffer().expect("a command buffer");
                (first.record_for_test(&[], |_, _| {})).expect("a command buffer's commands");
                first.commit().expect("a commit");
                step("first commit");
                replace(name, &texture, side, 0xD4);
                points.push(core.work.ready_point());
                step("second replace");
                let next = queue.command_buffer().expect("a command buffer");
                copy_out(name, &next, &texture, side, &out);
                next.commit().expect("a commit");
                step("next commit");
                // Both staged into the group the queue holds before it is sent: a send while the
                // submit thread, woken late on a loaded host, has staged neither sends the first
                // as it joins a group of its own, before the next joins it.
                for command_buffer in [&first, &next] {
                    within(name, || {
                        command_buffer.status() != CommandBufferStatus::Committed
                    });
                }
                step("both staged");
                // The group goes before the busy work ends, at the run `behind_busy` set: sent
                // once a busy one retires, it would go at the run their own runs leave, member by
                // member where a loaded host measured them long.
                run = next.queue().expected_run();
                let sent = device.counters().metrics().submissions;
                queue.send_now(&next);
                within(name, || device.counters().metrics().submissions > sent);
                step("sent");
                busy.open();
                held.extend([first, next]);
            });
            for command_buffer in &held {
                finished(name, command_buffer);
                assert_eq!(command_buffer.error(), None, "{name}");
            }
            assert!(
                !Arc::ptr_eq(&points[0], &points[1]),
                "{name}: the calls before and after the commit recorded into one upload"
            );
            let carried = points.iter().map(|point| point.load(Ordering::Relaxed));
            let carried: Vec<u64> = carried.collect();
            println!("upload copy after copy: {name}: the uploads went in submissions {carried:?}");
            assert_eq!(
                carried[0], carried[1],
                "{name}: the two uploads went in one submission: they went in submissions \
                 {carried:?}, the queue's expected run {run:?} ns as the group went; {trace:?}"
            );
            assert!(
                bytes_of(&out) == vec![0xD4; len as usize],
                "{name}: the later copy's bytes are the texture's"
            );
            drop((held, points, queue, texture, out));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// A Managed buffer's device copy made of zeros, dropped with no commit after its making: its
    /// block's release sends the upload that keeps it, one submission, and the pool has the block
    /// back with no later call. A block released while its buffer lives, which keeps it, sends
    /// nothing, and goes back with the submission of the next commit; what such releases leave to
    /// the uploads is bounded as every released block's is: past [`UPLOAD_BYTES`] of them with no
    /// commit, a call submits the uploads and waits.
    #[test]
    fn every_device_s_upload_gives_a_released_device_copy_back() {
        const COPY: u64 = 1 << 20;
        each_device_in_both_forms(|name, _, device| {
            if device.has_unified_memory() {
                other_form(name, "unified memory: no copy of a Managed buffer");
                return;
            }
            let core = device.core();
            let counters = device.counters();
            let sent = || {
                let metrics = counters.metrics();
                [metrics.submissions, metrics.held_release_starts]
            };
            let other = Arena::new(&device).buffer();
            let bytes = (device.take_block(MemoryClass::Shared, COPY)).expect("a block");
            let made = || {
                let block = (device.take_block(MemoryClass::Private, COPY)).expect("a block");
                let buffer =
                    (device.new_managed_buffer((bytes.id, 0), Some((block.id, 0)), COPY, 0))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                (block.id, block, buffer)
            };
            let commit = || {
                let queue = device.new_command_queue(1).expect("a queue");
                let command_buffer = queue.command_buffer().expect("a command buffer");
                fill(&command_buffer, &other, 1);
                ran(name, &command_buffer);
            };
            commit();

            let before = sent();
            let (id, block, buffer) = made();
            drop(buffer);
            assert_eq!(sent(), before, "{name}: a buffer dropped sends nothing");
            drop(block);
            within("the block back with no later call", || core.pool.holds(id));
            assert_eq!(
                sent(),
                before.map(|count| count + 1),
                "{name}: one submission, which the release started"
            );

            let before = sent();
            let (id, block, buffer) = made();
            drop(block);
            assert_eq!(
                (sent(), core.work.pending().1),
                (before, COPY),
                "{name}: a live buffer's block released"
            );
            drop(buffer);
            commit();
            within("the block back after a commit", || core.pool.holds(id));

            let waits = counters.metrics().upload_waits;
            for turn in 0..2 * UPLOAD_BYTES / COPY {
                let (_, block, buffer) = made();
                drop(block);
                drop(buffer);
                let (_, released, _) = core.work.pending();
                assert!(
                    released <= UPLOAD_BYTES + COPY,
                    "{name}: turn {turn}: {released} bytes left to the uploads"
                );
            }
            let waits = counters.metrics().upload_waits - waits;
            println!("device copies released: {name}: one send, then {waits} waits at the bound");
            assert!(waits >= 1, "{name}: no call waited at the bound");
            drop((bytes, other));
        });
    }

    /// An upload finds an object it holds in one look however many it holds: 1,024 textures are
    /// each written by a `replace_region` into the one upload not yet submitted (no commit, and
    /// their copies far short of half a staging region), and the last call looks for its texture
    /// among what the upload holds at most twice (`submit::HELD_LOOKS`), where a walk of the
    /// upload's list would look at each texture it holds.
    #[test]
    fn every_device_s_upload_finds_a_held_object_in_one_look() {
        const TEXTURES: usize = 1024;
        each_device(|name, _, device| {
            let core = device.core();
            let counters = device.counters();
            let count = TEXTURES as u32;
            (device.grant_indices(IndexClass::Texture, 1, count))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let textures: Vec<Texture> = (1..=count)
                .map(|index| {
                    (device.new_texture(&square(4), Some(index)))
                        .unwrap_or_else(|error| panic!("{name}: {error}"))
                })
                .collect();
            let submissions = counters.metrics().submissions;
            for (at, texture) in textures.iter().enumerate().take(TEXTURES - 1) {
                replace(name, texture, 4, at as u8);
            }
            let looks = || crate::submit::HELD_LOOKS.load(Ordering::Relaxed);
            let before = looks();
            replace(name, &textures[TEXTURES - 1], 4, 0xff);
            let last = looks() - before;
            let (entries, _, _) = core.work.pending();
            assert_eq!(
                counters.metrics().submissions,
                submissions,
                "{name}: the submissions meanwhile"
            );
            assert!(
                entries >= TEXTURES,
                "{name}: the calls of the upload not yet submitted: {entries}"
            );
            assert!(
                last <= 2,
                "{name}: the looks of the last call among the {TEXTURES} textures the upload \
                 holds: {last}"
            );
            drop((textures, device));
        });
    }

    /// The runtime's own command buffers, counted as they go (`Metrics::runtime_command_buffers`):
    /// the first commit carries one upload, of every call before it (a new texture's move home and
    /// its zeroing, and a Managed device copy's zeroing), and, where Managed buffers keep a device
    /// copy, the copy-in of the range `didModifyRange:` named: two, or one on a device of unified
    /// memory. Then a `get_bytes` of the texture, whose upload goes alone, counts one more. None of
    /// them takes a pair of timestamps: beside them the device carves the one pair of the command
    /// buffer they go with, which the later one takes again. Each of the two holds only a blit
    /// encoder's commands and reports its own GPU times: a start that is not zero, no earlier than
    /// its commit, and an end no earlier than its start.
    #[test]
    fn every_device_counts_its_own_command_buffers_and_times_none() {
        use crate::tests::managed::on_device::new_managed;
        each_device_in_both_forms(|name, _, device| {
            let counters = device.counters();
            let copies = !device.has_unified_memory();
            (device.grant_indices(IndexClass::Texture, 4096, 1)).expect("a grant");
            let cpu = (device.take_block(MemoryClass::Shared, 256))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let managed = (new_managed(&device, cpu.id, 0, 256, 0))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let out_block = (device.take_block(MemoryClass::Shared, 256))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let out = (device.new_buffer(out_block.id, 0, 256, None))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let own = || {
                (
                    counters.metrics().runtime_command_buffers,
                    device.core().stamps.carved(),
                )
            };
            // The GPU times of a command buffer of blits alone, which the consumer reads.
            let timed = |what: &str, command_buffer: &CommandBuffer| {
                let committed = command_buffer.kernel_start_time();
                let (start, end) = (
                    command_buffer.gpu_start_time(),
                    command_buffer.gpu_end_time(),
                );
                println!("own command buffers: {name}: {what}: GPU times {start} {end}");
                assert!(
                    0 < committed && committed <= start && start <= end,
                    "{name}: {what}: GPU times {start} {end}, committed at {committed}"
                );
            };
            let before = own();

            let side = 16;
            let texture = (device.new_texture(&square(side), Some(4096)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let contents = managed.contents().expect("the consumer's bytes");
            // SAFETY: the buffer is 256 bytes long, and nothing reads it meanwhile.
            unsafe { contents.as_ptr().write_bytes(0xA5, 256) };
            (managed.did_modify_range(0, 256)).unwrap_or_else(|error| panic!("{name}: {error}"));
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
            (blit.copy_from_buffer_to_buffer(&managed, 0, &out, 0, 256))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            blit.end_encoding();
            ran(name, &command_buffer);
            assert_eq!(bytes_of(&out), vec![0xA5; 256], "{name}: the bytes named");
            let committed = own();
            println!("own command buffers: {name}: copy-in {copies}; {before:?} -> {committed:?}");
            assert_eq!(
                committed.0 - before.0,
                1 + u64::from(copies),
                "{name}: the upload and the copy-in"
            );
            assert_eq!(
                committed.1 - before.1,
                1,
                "{name}: the pairs of timestamps carved, the command buffer's alone"
            );
            timed("the blits beside the upload", &command_buffer);

            let mut bytes = vec![0u8; (side * side * 4) as usize];
            (texture.get_bytes(&mut bytes, u64::from(side * 4), 0, whole(side), 0, 0))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            assert!(
                bytes.iter().all(|&byte| byte == 0),
                "{name}: a new texture's zeros"
            );
            // A command buffer submitted after the upload retires after it.
            let after = queue.command_buffer().expect("a command buffer");
            let mut blit = after.blit_command_encoder().expect("an encoder");
            (blit.fill_buffer(&out, 0..256, 0)).unwrap_or_else(|error| panic!("{name}: {error}"));
            blit.end_encoding();
            after.commit().expect("a commit");
            finished(name, &after);
            let flushed = own();
            println!("own command buffers: {name}: the flush {committed:?} -> {flushed:?}");
            assert_eq!(flushed.0 - committed.0, 1, "{name}: the upload alone");
            assert_eq!(flushed.1, committed.1, "{name}: no pair for it");
            timed("the blits after it", &after);
            drop((command_buffer, after, queue, texture, managed, out));
            (device.release_block(out_block)).unwrap_or_else(|error| panic!("{name}: {error}"));
            (device.release_block(cpu)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// Writes `byte` over the whole of `texture`, `side` texels square, through the upload.
    fn replace(name: &str, texture: &Texture, side: u32, byte: u8) {
        let len = u64::from(side * side * 4);
        let bytes = vec![byte; len as usize];
        texture
            .replace_region(
                whole(side),
                0,
                0,
                crate::HostBytes::from(&bytes[..]),
                u64::from(side * 4),
                len,
            )
            .unwrap_or_else(|error| panic!("{name}: {error}"));
    }

    /// Records into `command_buffer` a copy of the whole of `texture`, `side` texels square, into
    /// `to`.
    fn copy_out(
        name: &str,
        command_buffer: &CommandBuffer,
        texture: &Texture,
        side: u32,
        to: &Buffer,
    ) {
        let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
        let layout = BufferLayout {
            offset: 0,
            bytes_per_row: u64::from(side * 4),
            bytes_per_image: 0,
        };
        (encoder.copy_from_texture_to_buffer(
            texture,
            TexturePlace::default(),
            [side, side, 1],
            to,
            layout,
        ))
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        encoder.end_encoding();
    }
}
