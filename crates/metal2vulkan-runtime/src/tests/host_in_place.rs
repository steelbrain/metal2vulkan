//! A texture over a buffer in host memory's import (`Device::import_host_memory`), under a device
//! cfg, on every device of the cfg's kind that imports host memory: an RGBA8Unorm texture of 16 by
//! 4 texels at the device's linear pitch, over a buffer that spans the import. Where the device is
//! integrated or CPU (`Device::has_unified_memory`, rule 2's query) and its external image query
//! offers its linear image for host memory's handle (on lavapipe, every image: Mesa's
//! `lvp_formats.c` answers that handle importable), the texture is in place: its image is bound in
//! the import's own memory, made undefined, as an image for imported memory is
//! (`VUID-VkImageCreateInfo-pNext-01443`), and moved to the general layout once, inside its
//! making, in a submission of the runtime's own that the make waits for, between a save of the
//! bytes under it and their write-back: one pair of counted copies by the make's return, the
//! restore pair (`Metrics::over_copies_host_memory_restore`), no other. Three command buffers, each
//! read exact:
//!
//! - the CPU wrote the pages before the texture's making and again after it, before the commit, and
//!   a fill of one row through the buffer, committed before the making and not waited for, wrote
//!   them too: a blit reads all three writes through the texture (the make's save runs on the GPU
//!   after every command submitted before it), and the read counts no copy;
//! - the CPU writes the pages again: a blit reads the new bytes, and no copy is counted;
//! - a blit writes the texture: once the command buffer completed, the pages hold its texels at the
//!   pitch, every other byte as the CPU wrote it, and no copy is counted.
//!
//! No command names the image in the preinitialized layout, and its move home comes before any
//! command that names it. The texture counts once in `Metrics::textures_in_place_over_imports`, at
//! its making. Elsewhere, the texture is the counted copy, printed, counted there not at all, and
//! the same reads hold. A second test runs each device in both forms and checks that the device
//! type alone chooses.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, each_device_in_both_forms};
    use crate::tests::draw::on_device::run;
    use crate::tests::import::on_device::{free, host_memory, releasing, wait_until};
    use crate::tests::layouts::{moves, no_external_preinitialized, Recording};
    use crate::texture::TextureObject;
    use crate::{
        Buffer, BufferLayout, CommandQueue, Error, IndexClass, MemoryClass, Metrics, OverCause,
        PixelFormat, Refusal, Texture, TextureDescriptor, TexturePlace, TextureType, TextureUsage,
    };
    use std::ptr::NonNull;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    const WIDTH: u32 = 16;
    const HEIGHT: u32 = 4;
    const ROW: u64 = WIDTH as u64 * 4;

    /// Writes `byte` over the texels of row `row` of the pages at `pointer`, rows `pitch` apart.
    fn write_row(pointer: NonNull<u8>, pitch: u64, row: u64, byte: u8) {
        for x in 0..ROW {
            // SAFETY: the row's texels lie inside the test's allocation.
            unsafe { pointer.add((row * pitch + x) as usize).write(byte) };
        }
    }

    /// The pages' texels at `pointer`, rows `pitch` apart, as a blit lays them at `ROW`.
    fn texels(pointer: NonNull<u8>, pitch: u64) -> Vec<u8> {
        (0..u64::from(HEIGHT))
            .flat_map(|y| (0..ROW).map(move |x| y * pitch + x))
            // SAFETY: every texel lies inside the test's allocation.
            .map(|at| unsafe { pointer.add(at as usize).read() })
            .collect()
    }

    /// Reads `texture` by a blit into `out` in a command buffer of its own, and returns the bytes.
    fn read(name: &str, queue: &CommandQueue, texture: &Texture, out: &Buffer) -> Vec<u8> {
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
        let layout = BufferLayout {
            offset: 0,
            bytes_per_row: ROW,
            bytes_per_image: 0,
        };
        (encoder.copy_from_texture_to_buffer(
            texture,
            TexturePlace::default(),
            [WIDTH, HEIGHT, 1],
            out,
            layout,
        ))
        .unwrap_or_else(|error| panic!("{name}: the read: {error}"));
        encoder.end_encoding();
        run(name, &command_buffer);
        let contents = out.contents().expect("Shared");
        // SAFETY: the buffer's bytes, which no command writes any more.
        unsafe { std::slice::from_raw_parts(contents.as_ptr(), (ROW * u64::from(HEIGHT)) as usize) }
            .to_vec()
    }

    /// The host-memory pair's move from `before` to `after`, a copied texture's copies at its
    /// uses: its copies and their bytes.
    fn host_pair(before: &Metrics, after: &Metrics) -> (u64, u64) {
        (
            after.over_copies_host_memory - before.over_copies_host_memory,
            after.over_copy_bytes_host_memory - before.over_copy_bytes_host_memory,
        )
    }

    /// The restore pair's move from `before` to `after`, an in-place texture's save and
    /// write-back inside its make: its copies and their bytes.
    fn restore_pair(before: &Metrics, after: &Metrics) -> (u64, u64) {
        (
            after.over_copies_host_memory_restore - before.over_copies_host_memory_restore,
            after.over_copy_bytes_host_memory_restore - before.over_copy_bytes_host_memory_restore,
        )
    }

    #[test]
    fn every_device_keeps_a_texture_over_host_memory_in_place_after_one_restore() {
        let _recording = Recording::start();
        each_device("host_in_place", |name, _, device| {
            let Some(&(_, alignment)) = device.core().imports.host.as_ref() else {
                println!("host_in_place: {name}: imports no host memory; skipped");
                return;
            };
            let handle = device.core().device.handle();
            let answer = (device.minimum_linear_texture_alignment(PixelFormat::RGBA8Unorm))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let pitch = ROW.next_multiple_of(answer);
            let len = (pitch * u64::from(HEIGHT)).next_multiple_of(alignment);
            // The CPU's first bytes, before the texture's making.
            let (pointer, mapping) = host_memory(len, alignment);
            let (release, released) = releasing();
            // SAFETY: the memory is the test's, allocated until it frees it after the import's
            // release.
            let (import, _) = unsafe { device.import_host_memory(pointer, len, release) }
                .unwrap_or_else(|error| panic!("{name}: an import: {error}"));
            let buffer = (device.new_buffer(import.id, 0, len, None)).expect("a buffer");
            let first = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, first, 1)).expect("a grant");
            let out_len = ROW * u64::from(HEIGHT);
            let out_block = (device.take_block(MemoryClass::Shared, 2 * out_len))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let out = (device.new_buffer(out_block.id, 0, out_len, None)).expect("a buffer");
            let source =
                (device.new_buffer(out_block.id, out_len, out_len, None)).expect("a buffer");
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            // A fill of row 3 through the buffer, submitted before the making and not waited for.
            let fill = queue.command_buffer().expect("a command buffer");
            let mut encoder = fill.blit_command_encoder().expect("an encoder");
            (encoder.fill_buffer(&buffer, 3 * pitch..3 * pitch + ROW, 0x77))
                .unwrap_or_else(|error| panic!("{name}: the fill: {error}"));
            encoder.end_encoding();
            fill.commit().expect("a commit");
            let start = counters.metrics();
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, WIDTH, HEIGHT);
            d.usage = TextureUsage::SHADER_READ;
            let texture = (buffer.new_texture(&d, Some(first), 0, pitch))
                .unwrap_or_else(|error| panic!("{name}: a texture over host memory: {error}"));
            let in_place = texture.copied_over().is_none();
            let taken = match in_place {
                true => "in place",
                false => "copied",
            };
            if cfg!(m2v_cpu_icd) {
                assert!(
                    in_place,
                    "{name}: lavapipe offers the linear image: in place"
                );
            }
            let made = counters.metrics();
            assert_eq!(
                made.textures_in_place_over_imports - start.textures_in_place_over_imports,
                u64::from(in_place),
                "{name}: {taken}: counted at its making"
            );
            if in_place {
                // One save and one write-back of the bytes under the image, which hold at least
                // its texels' rows and at most the import, counted as the restore pair by the
                // make's return, and no other copy.
                let spans = (u64::from(HEIGHT) - 1) * pitch + ROW;
                let (count, bytes) = restore_pair(&start, &made);
                assert_eq!(
                    (count, made.over_copies - start.over_copies),
                    (2, 2),
                    "{name}: the make's restore pair alone"
                );
                assert!(
                    bytes % 2 == 0 && bytes / 2 >= spans && bytes / 2 <= len,
                    "{name}: the pair's bytes {bytes}, of {spans} to {len} each"
                );
            }

            // The CPU's second bytes, after the making and before the commit.
            write_row(pointer, pitch, 1, 0xa5);
            let before = counters.metrics();
            let first_read = read(name, &queue, &texture, &out);
            assert!(
                first_read == texels(pointer, pitch),
                "{name}: {taken}: the first read holds the CPU's writes before the commit"
            );
            let filled = (3 * ROW) as usize..(4 * ROW) as usize;
            assert!(
                first_read[filled].iter().all(|&byte| byte == 0x77),
                "{name}: {taken}: the first read holds the fill submitted before the making"
            );
            let after = counters.metrics();
            if in_place {
                assert_eq!(
                    after.over_copies - before.over_copies,
                    0,
                    "{name}: the first use copies nothing"
                );
            }

            // The CPU writes again: read with no copy, in place.
            write_row(pointer, pitch, 2, 0x3c);
            let before = counters.metrics();
            let second_read = read(name, &queue, &texture, &out);
            assert!(
                second_read == texels(pointer, pitch),
                "{name}: {taken}: the second read holds the CPU's new bytes"
            );
            let after = counters.metrics();
            if in_place {
                assert_eq!(
                    after.over_copies - before.over_copies,
                    0,
                    "{name}: a later use copies nothing"
                );
            }

            // A blit writes the texture: the pages hold its texels once it completed.
            let contents = source.contents().expect("Shared");
            let written: Vec<u8> = (0..out_len).map(|at| (at * 3 + 1) as u8).collect();
            // SAFETY: the buffer's bytes, which no command uses yet.
            unsafe {
                std::ptr::copy_nonoverlapping(written.as_ptr(), contents.as_ptr(), written.len())
            };
            // SAFETY: the pages' bytes past the texels, which no command writes.
            let gaps: Vec<u8> = (0..len)
                .filter(|at| at % pitch >= ROW)
                .map(|at| unsafe { pointer.add(at as usize).read() })
                .collect();
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
            let layout = BufferLayout {
                offset: 0,
                bytes_per_row: ROW,
                bytes_per_image: 0,
            };
            (encoder.copy_from_buffer(
                &source,
                layout,
                [WIDTH, HEIGHT, 1],
                &texture,
                TexturePlace::default(),
            ))
            .unwrap_or_else(|error| panic!("{name}: the write: {error}"));
            encoder.end_encoding();
            run(name, &command_buffer);
            assert!(
                texels(pointer, pitch) == written,
                "{name}: {taken}: the pages hold the blit's texels"
            );
            // SAFETY: as above.
            let gaps_after: Vec<u8> = (0..len)
                .filter(|at| at % pitch >= ROW)
                .map(|at| unsafe { pointer.add(at as usize).read() })
                .collect();
            assert!(
                gaps_after == gaps,
                "{name}: {taken}: every byte past the texels as the CPU wrote it"
            );
            let after = counters.metrics();
            if in_place {
                assert_eq!(
                    after.over_copies - before.over_copies,
                    0,
                    "{name}: a write copies nothing back"
                );
            }
            let external = no_external_preinitialized(name, handle);
            assert_eq!(
                external,
                usize::from(in_place),
                "{name}: {taken}: images made with external memory info that commands named"
            );
            let moved = moves(handle);
            assert!(
                moved.broken.is_empty(),
                "{name}: {taken}: steps out of order: {:?}",
                moved.broken
            );
            let end = counters.metrics();
            println!(
                "host_in_place: {name}: a texture over host memory at pitch {pitch}: {taken}; \
                 host-memory copies {:?}, restore copies {:?}",
                host_pair(&start, &end),
                restore_pair(&start, &end)
            );
            drop((
                queue,
                fill,
                command_buffer,
                texture,
                out,
                source,
                out_block,
                buffer,
                import,
            ));
            wait_until(&device, "the release", || released.load(Ordering::SeqCst));
            free(mapping);
        });
    }

    /// Rule 2's unified-memory query chooses the form ([`crate::Device::has_unified_memory`],
    /// Vulkan's device type): on an integrated or CPU device the texture is in place (every device
    /// the tests run on offers the linear image of RGBA8Unorm read for host memory's handle), and
    /// on any other, as through the two-copy view of an integrated or CPU device, it is the counted
    /// copy at each use. In place, its make counts the restore pair, two copies under
    /// `OverCause::HostMemoryRestore`. Two reads by a blit, each in a command buffer of its own:
    /// in place, neither copies; copied, each copies the texels' bytes in once and nothing back,
    /// under `OverCause::HostMemory`. The texture counts in
    /// `Metrics::textures_in_place_over_imports` where it is in place alone.
    #[test]
    fn each_device_takes_a_texture_over_host_memory_in_place_by_its_device_type() {
        each_device_in_both_forms("host_by_type", |name, _, device| {
            let Some(&(_, alignment)) = device.core().imports.host.as_ref() else {
                println!("host_by_type: {name}: imports no host memory; skipped");
                return;
            };
            let unified = device.has_unified_memory();
            let answer = (device.minimum_linear_texture_alignment(PixelFormat::RGBA8Unorm))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let pitch = ROW.next_multiple_of(answer);
            let len = (pitch * u64::from(HEIGHT)).next_multiple_of(alignment);
            let (pointer, mapping) = host_memory(len, alignment);
            let (release, released) = releasing();
            // SAFETY: the memory is the test's, allocated until it frees it after the import's
            // release.
            let (import, _) = unsafe { device.import_host_memory(pointer, len, release) }
                .unwrap_or_else(|error| panic!("{name}: an import: {error}"));
            let buffer = (device.new_buffer(import.id, 0, len, None)).expect("a buffer");
            let first = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, first, 1)).expect("a grant");
            let out_len = ROW * u64::from(HEIGHT);
            let out_block = (device.take_block(MemoryClass::Shared, out_len))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let out = (device.new_buffer(out_block.id, 0, out_len, None)).expect("a buffer");
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            let start = counters.metrics();
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, WIDTH, HEIGHT);
            d.usage = TextureUsage::SHADER_READ;
            let texture = (buffer.new_texture(&d, Some(first), 0, pitch))
                .unwrap_or_else(|error| panic!("{name}: a texture over host memory: {error}"));
            let in_place = texture.copied_over().is_none();
            let made = counters.metrics();
            let counted =
                made.textures_in_place_over_imports - start.textures_in_place_over_imports;
            let restored = restore_pair(&start, &made).0;
            let mut reads = Vec::new();
            for round in 0..2u64 {
                write_row(pointer, pitch, round, 0x40 + round as u8);
                let before = counters.metrics();
                let bytes = read(name, &queue, &texture, &out);
                assert!(
                    bytes == texels(pointer, pitch),
                    "{name}: read {round} holds the CPU's writes"
                );
                let after = counters.metrics();
                reads.push((
                    host_pair(&before, &after),
                    restore_pair(&before, &after).0,
                    after.over_copies - before.over_copies,
                ));
            }
            println!(
                "host_by_type: {name}: unified memory {unified}: in place {in_place}; \
                 textures_in_place_over_imports +{counted}; restore copies at the make \
                 {restored}; per read, host-memory copies (count, bytes), restore copies and all \
                 copies: {reads:?}"
            );
            assert_eq!(
                (in_place, counted, restored),
                (unified, u64::from(unified), 2 * u64::from(unified)),
                "{name}: unified memory {unified}: in place, counted and restored so"
            );
            // Host memory's copies, the restore pair's and all.
            let want = match unified {
                // The restore pair at the make, nothing at a use.
                true => [(0, 0, 0), (0, 0, 0)],
                // The copy in at each use, its texels' bytes, and none back.
                false => [(1, 0, 1), (1, 0, 1)],
            };
            for (round, (((count, bytes), restores, all), want)) in
                reads.iter().zip(want).enumerate()
            {
                assert_eq!(
                    (*count, *restores, *all),
                    want,
                    "{name}: unified memory {unified}: read {round}'s copies"
                );
                if !unified {
                    assert_eq!(*bytes, out_len, "{name}: read {round} copies its texels");
                }
            }
            drop((queue, texture, out, out_block, buffer, import));
            wait_until(&device, "the release", || released.load(Ordering::SeqCst));
            free(mapping);
        });
    }

    /// A texture over host memory, made by either call, is restored inside its make: where it
    /// is in place (an integrated or CPU device), the make runs the save and write-back of the
    /// bytes under its image in a submission of the runtime's own and returns once it completed,
    /// so that the pair is counted by the make's return and no later submission, from any queue,
    /// touches the bytes. Then the bytes the CPU wrote before the make and those it writes after
    /// the make returns both hold, with another queue committing throughout: first with the
    /// writes done before a commit, then with the CPU writing for 20 ms while the other queue
    /// commits. On a discrete or virtual device the ordinary make is the counted copy, with no
    /// pair, and the same bytes hold; the make in place alone is refused there. Then sixteen
    /// makes of the ordinary call, each over the import alone, are timed, and sixteen of a
    /// 1920x1080 BGRA8 texture, a video frame's size, over an import of its own, since the pair
    /// copies the texture's bytes out and back; each set's median and largest are printed, with
    /// the frames' restore pairs and their bytes.
    #[test]
    fn each_device_restores_a_texture_over_host_memory_inside_its_make() {
        each_device_in_both_forms("host_make", |name, _, device| {
            let Some(&(_, alignment)) = device.core().imports.host.as_ref() else {
                println!("host_make: {name}: imports no host memory; skipped");
                return;
            };
            let unified = device.has_unified_memory();
            let answer = (device.minimum_linear_texture_alignment(PixelFormat::RGBA8Unorm))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let pitch = ROW.next_multiple_of(answer);
            let len = (pitch * u64::from(HEIGHT)).next_multiple_of(alignment);
            let (pointer, mapping) = host_memory(len, alignment);
            let (release, released) = releasing();
            // SAFETY: the memory is the test's, allocated until it frees it after the import's
            // release.
            let (import, _) = unsafe { device.import_host_memory(pointer, len, release) }
                .unwrap_or_else(|error| panic!("{name}: an import: {error}"));
            let buffer = (device.new_buffer(import.id, 0, len, None)).expect("a buffer");
            let first = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, first, 40)).expect("a grant");
            let mut index = first;
            let out_len = ROW * u64::from(HEIGHT);
            let out_block = (device.take_block(MemoryClass::Shared, out_len + 256))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let out = (device.new_buffer(out_block.id, 0, out_len, None)).expect("a buffer");
            let other = (device.new_buffer(out_block.id, out_len, 256, None)).expect("a buffer");
            let queue = device.new_command_queue(4).expect("a queue");
            let other_queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, WIDTH, HEIGHT);
            d.usage = TextureUsage::SHADER_READ;
            // A commit on the other queue of a fill of a buffer of its own.
            let commit_other = |value: u8| {
                let command_buffer = other_queue.command_buffer().expect("a command buffer");
                let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
                (encoder.fill_buffer(&other, 0..4, value))
                    .unwrap_or_else(|error| panic!("{name}: the other fill: {error}"));
                encoder.end_encoding();
                run(name, &command_buffer);
            };
            // The texels of every row: `before` in row 0, `after` in the rest.
            let expected = |before: u8, after: u8| -> Vec<u8> {
                (0..u64::from(HEIGHT))
                    .flat_map(|y| (0..ROW).map(move |_| if y == 0 { before } else { after }))
                    .collect()
            };
            for in_place_alone in [false, true] {
                let call = match in_place_alone {
                    false => "new_texture",
                    true => "new_texture_in_place",
                };
                let make = |index: u32| match in_place_alone {
                    false => buffer.new_texture(&d, Some(index), 0, pitch),
                    true => buffer.new_texture_in_place(&d, Some(index), 0, pitch),
                };
                if in_place_alone && !unified {
                    let refused = make(index).err();
                    assert!(
                        matches!(
                            refused,
                            Some(Error::Refused(Refusal::TextureNotInPlace {
                                cause: OverCause::HostMemory
                            }))
                        ),
                        "{name}: {call} off unified memory: {refused:?}"
                    );
                    index += 1;
                    continue;
                }
                // The writes done before a commit: row 0 before the make, the rest after it.
                write_row(pointer, pitch, 0, 0x11);
                let before = counters.metrics();
                let texture = make(index).unwrap_or_else(|error| panic!("{name}: {call}: {error}"));
                index += 1;
                let made = counters.metrics();
                let in_place = texture.copied_over().is_none();
                assert_eq!(
                    in_place, unified,
                    "{name}: {call}: in place on unified memory"
                );
                assert_eq!(
                    restore_pair(&before, &made).0,
                    2 * u64::from(in_place),
                    "{name}: {call}: the restore pair counted by the make's return"
                );
                for row in 1..u64::from(HEIGHT) {
                    write_row(pointer, pitch, row, 0x22);
                }
                commit_other(1);
                let read_back = read(name, &queue, &texture, &out);
                let after = counters.metrics();
                assert_eq!(
                    restore_pair(&made, &after).0,
                    0,
                    "{name}: {call}: no restore after the make"
                );
                assert!(
                    read_back == expected(0x11, 0x22) && texels(pointer, pitch) == read_back,
                    "{name}: {call}: the bytes written before the make and after it hold"
                );
                drop(texture);

                // The CPU writes for 20 ms after the make returns, the other queue committing
                // throughout.
                write_row(pointer, pitch, 0, 0x33);
                let stop = AtomicBool::new(false);
                let last = std::thread::scope(|scope| {
                    let committer = scope.spawn(|| {
                        let mut value = 0u8;
                        while !stop.load(Ordering::Relaxed) {
                            commit_other(value);
                            value = value.wrapping_add(1);
                        }
                    });
                    let texture =
                        make(index).unwrap_or_else(|error| panic!("{name}: {call}: {error}"));
                    let start = Instant::now();
                    let mut byte = 0x40u8;
                    while start.elapsed() < Duration::from_millis(20) {
                        byte = 0x40 + (byte.wrapping_add(1) & 0x3f);
                        for row in 1..u64::from(HEIGHT) {
                            write_row(pointer, pitch, row, byte);
                        }
                    }
                    stop.store(true, Ordering::Relaxed);
                    committer.join().expect("the committer");
                    (texture, byte)
                });
                index += 1;
                let (texture, byte) = last;
                let read_back = read(name, &queue, &texture, &out);
                assert!(
                    read_back == expected(0x33, byte) && texels(pointer, pitch) == read_back,
                    "{name}: {call}: the bytes written while the other queue committed hold"
                );
                drop(texture);
            }

            // Sixteen makes of the ordinary call, timed.
            let mut times = Vec::new();
            for at in index..index + 16 {
                let start = Instant::now();
                let texture = (buffer.new_texture(&d, Some(at), 0, pitch))
                    .unwrap_or_else(|error| panic!("{name}: a timed make: {error}"));
                times.push(start.elapsed().as_micros());
                drop(texture);
            }
            times.sort_unstable();
            println!(
                "host_make: {name}: unified memory {unified}: a make of {WIDTH}x{HEIGHT} over host \
                 memory, 16 times: median {} us, largest {} us",
                times[8],
                times[15]
            );

            // Sixteen makes of a video frame's size over an import of its own, timed.
            let (frame_width, frame_height) = (1920, 1080);
            let frame_answer = (device.minimum_linear_texture_alignment(PixelFormat::BGRA8Unorm))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let frame_pitch = (u64::from(frame_width) * 4).next_multiple_of(frame_answer);
            let frame_len = (frame_pitch * u64::from(frame_height)).next_multiple_of(alignment);
            let (frame_pointer, frame_mapping) = host_memory(frame_len, alignment);
            let (frame_release, frame_released) = releasing();
            // SAFETY: the memory is the test's, allocated until it frees it after the import's
            // release.
            let (frame_import, _) =
                unsafe { device.import_host_memory(frame_pointer, frame_len, frame_release) }
                    .unwrap_or_else(|error| panic!("{name}: the frame's import: {error}"));
            let frame_buffer =
                (device.new_buffer(frame_import.id, 0, frame_len, None)).expect("a buffer");
            let mut frame = TextureDescriptor::new(
                TextureType::Type2D,
                PixelFormat::BGRA8Unorm,
                frame_width,
                frame_height,
            );
            frame.usage = TextureUsage::SHADER_READ;
            let (mut frame_times, mut in_place) = (Vec::new(), true);
            let before = counters.metrics();
            for at in index + 16..index + 32 {
                let start = Instant::now();
                let texture = (frame_buffer.new_texture(&frame, Some(at), 0, frame_pitch))
                    .unwrap_or_else(|error| panic!("{name}: a timed frame's make: {error}"));
                frame_times.push(start.elapsed().as_micros());
                in_place &= texture.copied_over().is_none();
                drop(texture);
            }
            let (pairs, bytes) = restore_pair(&before, &counters.metrics());
            frame_times.sort_unstable();
            println!(
                "host_make: {name}: unified memory {unified}: a make of {frame_width}x{frame_height} \
                 BGRA8Unorm over host memory, in place {in_place}, 16 times: median {} us, \
                 largest {} us; restore copies {pairs}, {bytes} bytes",
                frame_times[8],
                frame_times[15]
            );
            assert_eq!(
                pairs,
                32 * u64::from(in_place),
                "{name}: a frame's make in place restores its bytes inside it"
            );
            drop((queue, other_queue, out, other, out_block, buffer, import));
            drop((frame_buffer, frame_import));
            wait_until(&device, "the releases", || {
                released.load(Ordering::SeqCst) && frame_released.load(Ordering::SeqCst)
            });
            free(mapping);
            free(frame_mapping);
        });
    }
}
