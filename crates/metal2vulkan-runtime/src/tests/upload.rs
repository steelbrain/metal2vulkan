//! The upload that goes ahead of later commits: under a device cfg, on every device of the cfg's
//! kind, with no command buffer committed and nothing waiting on the host but the calls
//! themselves, but in the last three:
//!
//! - textures made and released are freed at once: their moves to a home layout wait for a
//!   submission, and hold nothing until one;
//! - `replace_region` calls of twice the staging region's bytes into four textures stage every
//!   copy in the region: no call allocates, the ring wraps, the upload goes each time its copies
//!   take half the region, and each texture reads its last call's bytes; once the reads have
//!   waited for every copy, the next copy's span starts at the region's start;
//! - textures released while the upload holds them for a copy, and a block released while it
//!   holds it for a zero fill, each send it: each is freed with no later call;
//! - zero fills past [`UPLOAD_ENTRIES`] submit it;
//! - the staging gauge counts the region once a copy made it, and a copy larger than the region's
//!   staging buffer of its own until the upload that copies through it is gone;
//! - that staging buffer, given back, counts in the given-back gauge until the block-maker thread
//!   frees it, which holding the thread's frees delays;
//! - a copy that finds the region full behind a `get_bytes`'s span sleeps until the read ends:
//!   once, with no spin, waking at the read's end, and a quiesce ends the sleep;
//! - a quiesce past its deadline, a `get_bytes`'s copy in flight behind busy work, leaves the
//!   completion thread to end alone once the copy completes, and the device then frees itself;
//! - a `replace_region` and a new texture made after a commit held at an event wait go in the
//!   submission of the next commit, so the held one copies out the bytes from before the call;
//! - two copies into one texture in two uploads of one submission leave the later one's bytes;
//! - the runtime's own command buffers (an upload, a Managed copy-in, an upload gone alone) are
//!   counted as they go and timed as they retire;
//! - a texture's image the upload of its move home holds past the texture's release goes by the
//!   release's own mark, while a command buffer committed after the release is held;
//!
//! and every gauge reads zero after teardown.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::staging::REGION_LEN;
    use crate::submit::{HOMES_PRUNE, UPLOAD_BYTES, UPLOAD_ENTRIES};
    use crate::tests::command::on_device::{
        behind_busy, each_device, each_device_in_both_forms, finished, within, Busy, PATIENCE,
    };
    use crate::tests::devices_of_the_cfgs_kind;
    use crate::tests::labels::Label;
    use crate::{
        Buffer, BufferLayout, CommandBuffer, CommandBufferStatus, Device, DeviceOptions, Error,
        Gauges, IndexClass, MemoryClass, PixelFormat, Region, StorageMode, Texture,
        TextureDescriptor, TexturePlace, TextureType,
    };
    use std::sync::atomic::Ordering;
    use std::sync::Arc;
    use std::thread;
    use std::time::{Duration, Instant};

    fn wait_until(what: &str, mut done: impl FnMut() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(120);
        while !done() {
            assert!(Instant::now() < deadline, "timed out waiting for {what}");
            thread::sleep(Duration::from_millis(1));
        }
    }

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
            wait_until("a wholly free unit in each class", || {
                core.pool.stocked(MemoryClass::Private) && core.pool.stocked(MemoryClass::Shared)
            });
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
            wait_until("the next Private allocation", || {
                core.pool.stocked(MemoryClass::Private) && counters.gauges().textures == 0
            });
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
            wait_until("the released textures freed", || {
                counters.gauges().textures == 0
            });
            wait_until("their allocations idle", || in_use() == base);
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
                let (_, bytes, _) = core.work.pending();
                assert_eq!(bytes, 0, "{name}: copy {seed}: staging of its own");
            }
            let waited = counters.metrics().upload_waits - waits;
            // The call whose copies reach half the region wakes the submit thread and does not
            // wait for its submission (`Work::upload`), so the last uploads flushed may not be
            // submitted yet, and a thread that lags takes every upload flushed since its last
            // pass in one submission. Each submission carries at most the four copies the region
            // holds at once, and the copies left unflushed take less than half of it: once the
            // flushed ones are submitted, the copies went in at least `calls / per_upload`.
            let least = calls / per_upload;
            wait_until(
                &format!("{name}: {calls} copies of {call} bytes in at least {least} submissions"),
                || submissions() - before >= least,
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
            wait_until(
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
            let spans = core.work.staging_spans();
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
                wait_until("the released texture freed with no later call", || {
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
            wait_until(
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
            wait_until("the teardown", || counters.gauges() == Gauges::default());
            println!(
                "upload: {name}: {calls} copies waited {waited} times, {rounds} released textures; \
                 metrics {:?}",
                counters.metrics()
            );
        }
    }

    /// A `get_bytes` of the region's whole 16 MiB holds the ring's one span, read, while its copy
    /// waits behind busy work the host holds ([`Busy`]); a `replace_region` on another thread then
    /// finds no room behind it. The write sleeps once (`staging_sleeps` rises by one and no more,
    /// so the loop turned once to sleep and once on waking) and returns only after the read ends.
    /// In the second round a quiesce on a third thread ends the sleep instead: the write is
    /// refused, and the quiesce goes idle once the busy work opens.
    #[test]
    fn every_device_sleeps_a_staging_call_behind_a_read_until_it_ends() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        let side = 2048;
        let len = u64::from(side) * u64::from(side) * 4;
        assert_eq!(len, REGION_LEN, "the read's span takes the region");
        for (name, physical) in &devices {
            for quiesce in [false, true] {
                let device = Device::new(physical, DeviceOptions::default())
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let counters = device.counters();
                device
                    .grant_indices(IndexClass::Texture, 4096, 2)
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let read = (device.new_texture(&square(side), Some(4096)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let write = (device.new_texture(&square(4), Some(4097)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                // What the device and the textures' making left pending goes and completes, so
                // the next submission is the read's.
                let core = device.core();
                let value = core.work.flush();
                (core.done.wait(core, value)).unwrap_or_else(|error| panic!("{name}: {error}"));
                let submitted = counters.metrics().submissions;
                let busy = Busy::new(&device);
                let reader = thread::spawn(move || {
                    let mut bytes = vec![0; len as usize];
                    read.get_bytes(&mut bytes, u64::from(side * 4), len, whole(side), 0, 0)
                });
                // Submitted behind the busy work: the read's span stays the ring's front, read,
                // until the read ends.
                wait_until("the read's submission", || {
                    counters.metrics().submissions > submitted
                });
                let sleeps = counters.metrics().staging_sleeps;
                let writer = thread::spawn(move || {
                    write.replace_region(
                        whole(4),
                        0,
                        0,
                        crate::HostBytes::from(&[7; 64][..]),
                        16,
                        64,
                    )
                });
                wait_until("the write's sleep", || {
                    counters.metrics().staging_sleeps > sleeps
                });
                thread::sleep(Duration::from_millis(50));
                assert!(
                    !writer.is_finished(),
                    "{name}: the write returned while the read held the region"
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
                    let _ = reader.join().expect("the reader");
                    drop(busy);
                    drop(device);
                    continue;
                }
                busy.open();
                (reader.join().expect("the reader"))
                    .unwrap_or_else(|error| panic!("{name}: get_bytes: {error}"));
                (writer.join().expect("the writer"))
                    .unwrap_or_else(|error| panic!("{name}: replace_region: {error}"));
                assert_eq!(
                    counters.metrics().staging_sleeps - sleeps,
                    1,
                    "{name}: the write woke at the read's end and slept no more"
                );
                drop(busy);
                drop(device);
                wait_until("the teardown", || counters.gauges() == Gauges::default());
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
            wait_until("the read's submission", || {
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
            wait_until("the teardown", || counters.gauges() == Gauges::default());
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
            assert_eq!(staged(), REGION_LEN, "{name}: the region");
            // A copy of 2304 texels square, 21,233,664 bytes, larger than the region: a staging
            // buffer of its own besides, until the upload that copies through it is gone.
            let large = 2304;
            let big = (device.new_texture(&square(large), Some(4097)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let bytes: Vec<u8> = (0..large * large * 4).map(|i| (i % 251) as u8).collect();
            let len = bytes.len() as u64;
            big.replace_region(
                whole(large),
                0,
                0,
                crate::HostBytes::from(&bytes[..]),
                u64::from(large * 4),
                len,
            )
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_eq!(
                staged(),
                REGION_LEN + len,
                "{name}: a staging buffer of its own"
            );
            let mut read = vec![0; len as usize];
            big.get_bytes(&mut read, u64::from(large * 4), len, whole(large), 0, 0)
                .unwrap_or_else(|error| panic!("{name}: get_bytes: {error}"));
            assert!(read == bytes, "{name}: the large copy's bytes");
            wait_until("the staging buffers gone", || staged() == REGION_LEN);
            drop((texture, big));
            drop(device);
            wait_until("the teardown", || counters.gauges() == Gauges::default());
        }
    }

    /// Memory given back to the block-maker thread counts in `Gauges::unfreed_bytes` until its
    /// free: with the thread's frees held, a copy larger than the staging region, then a read
    /// whose wait takes the upload that copies through it, gives its staging buffer back as that
    /// upload retires. `staging_bytes` falls at the give-back, and `unfreed_bytes` holds the
    /// buffer's allocation, at least the copy's bytes, until the frees go on; then it reads 0.
    #[test]
    fn every_device_counts_given_back_memory_until_its_free() {
        each_device(Label::UnfreedStaging, |name, _, device| {
            let counters = device.counters();
            let core = device.core();
            device
                .grant_indices(IndexClass::Texture, 4096, 1)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            core.pool.await_internals();
            let unfreed = || counters.gauges().unfreed_bytes;
            wait_until("nothing given back", || unfreed() == 0);
            let large = 2304;
            let big = (device.new_texture(&square(large), Some(4096)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let bytes: Vec<u8> = (0..large * large * 4).map(|i| (i % 251) as u8).collect();
            let len = bytes.len() as u64;
            // The frees go on again however the test ends, so the device's teardown never waits on
            // a held one.
            struct Held<'a>(&'a crate::submit_calls::SubmitCalls);
            impl Drop for Held<'_> {
                fn drop(&mut self) {
                    self.0.hold_frees(false);
                }
            }
            core.submit_calls.hold_frees(true);
            let held_frees = Held(&core.submit_calls);
            big.replace_region(
                whole(large),
                0,
                0,
                crate::HostBytes::from(&bytes[..]),
                u64::from(large * 4),
                len,
            )
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut texel = [0u8; 4];
            let one = Region {
                origin: [0; 3],
                size: [1, 1, 1],
            };
            big.get_bytes(&mut texel, 4, 4, one, 0, 0)
                .unwrap_or_else(|error| panic!("{name}: get_bytes: {error}"));
            assert_eq!(texel, bytes[..4], "{name}: the copy's first texel");
            wait_until("the staging buffer given back", || {
                counters.gauges().staging_bytes == REGION_LEN
            });
            let held = unfreed();
            println!(
                "unfreed staging: {name}: {held} bytes given back and held for a {len}-byte copy"
            );
            assert!(
                held >= len,
                "{name}: {held} bytes given back, under the {len} of the staging buffer"
            );
            drop(held_frees);
            wait_until("the given-back memory freed", || unfreed() == 0);
            drop(big);
        });
    }

    /// The uploads are cut at commits: a `replace_region` and a new texture made after a commit
    /// go in the submission that carries the next commit, not in that of the one before, though
    /// the submit thread holds that one at an event wait until after the calls. The first command
    /// buffer copies out the texture's bytes from before the later call, the next its bytes after
    /// it, and the new texture's move home completes with the next one's submission.
    #[test]
    fn every_device_puts_a_call_after_a_commit_in_the_next_commit_s_submission() {
        each_device(Label::UploadCut, |name, _, device| {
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
            let event = device.new_shared_event().expect("an event");

            replace(name, &texture, side, 0xA1);
            let before = core.work.ready_point();
            let first = queue.command_buffer().expect("a command buffer");
            (first.encode_wait_for_event(event.as_event(), 1)).expect("a wait");
            copy_out(name, &first, &texture, side, &first_out);
            first.commit().expect("a commit");
            // After the commit, the first command buffer held at its wait.
            replace(name, &texture, side, 0xB2);
            let made = (device.new_texture(&square(side), Some(4097)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let after = core.work.ready_point();
            let next = queue.command_buffer().expect("a command buffer");
            copy_out(name, &next, &texture, side, &next_out);
            next.commit().expect("a commit");
            assert_eq!(
                first.status(),
                CommandBufferStatus::Committed,
                "{name}: the first command buffer is held at its wait"
            );
            event.set_signaled_value(1);
            finished(name, &next);
            finished(name, &first);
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
                read(&first_out) == vec![0xA1; len as usize],
                "{name}: the first command buffer reads the bytes from before the later call"
            );
            assert!(
                read(&next_out) == vec![0xB2; len as usize],
                "{name}: the next command buffer reads the bytes of the later call"
            );
            drop((
                first, next, event, queue, made, texture, first_out, next_out,
            ));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// A texture's image that the upload of its move home holds past the texture's release goes by
    /// the release's own mark (`crate::memory::Wait`), the commits made by then, not by the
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
        each_device(Label::UploadHeldImage, |name, _, device| {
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
            let zeroed = counters.metrics().texture_clear_bytes - cleared;
            assert!(zeroed > 0, "{name}: the carrier's upload zeroes the image");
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
        each_device(Label::UploadCopyAfterCopy, |name, _, device| {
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
                read(&out) == vec![0xD4; len as usize],
                "{name}: the later copy's bytes are the texture's"
            );
            drop((held, points, queue, texture, out));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// The runtime's own command buffers, counted as they go and timed as they retire
    /// (`Metrics::runtime_command_buffers`, `Metrics::runtime_command_buffer_gpu_nanos`): the
    /// first commit carries one upload, of every call before it (a new texture's move home and
    /// its zeroing, and a Managed device copy's zeroing), and, where Managed buffers keep a device
    /// copy, the copy-in of the range `didModifyRange:` named: two, or one on a device of unified
    /// memory. Then a `get_bytes` of the texture, whose upload goes alone, counts one more. On
    /// lavapipe each pair is read, none untimed or read as not available, and each adds GPU time.
    #[test]
    fn every_device_counts_and_times_its_own_command_buffers() {
        use crate::tests::managed::on_device::new_managed;
        each_device_in_both_forms(Label::OwnCommandBuffers, |name, _, device| {
            let counters = device.counters();
            let copies = !device.has_unified_memory();
            let timed = cfg!(m2v_cpu_icd);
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
                let metrics = counters.metrics();
                (
                    metrics.runtime_command_buffers,
                    metrics.runtime_command_buffer_gpu_nanos,
                    metrics.untimed_command_buffers + metrics.stamps_not_available,
                )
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
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            assert_eq!(read(&out), vec![0xA5; 256], "{name}: the bytes named");
            let committed = own();
            println!("own command buffers: {name}: copy-in {copies}; {before:?} -> {committed:?}");
            assert_eq!(
                committed.0 - before.0,
                1 + u64::from(copies),
                "{name}: the upload and the copy-in"
            );
            assert!(!timed || committed.1 > before.1, "{name}: their GPU time");
            assert!(!timed || committed.2 == before.2, "{name}: every pair read");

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
            assert!(!timed || flushed.1 > committed.1, "{name}: its GPU time");
            assert!(!timed || flushed.2 == before.2, "{name}: every pair read");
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

    /// A Shared buffer's bytes, as the host reads them.
    fn read(buffer: &Buffer) -> Vec<u8> {
        let contents = buffer.contents().expect("a Shared buffer");
        // SAFETY: the buffer is alive, `length` bytes long, and no GPU work uses it.
        unsafe { std::slice::from_raw_parts(contents.as_ptr(), buffer.length() as usize) }.to_vec()
    }
}
