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
    use crate::tests::labels::Label;
    use crate::tests::layouts::{moves, no_external_preinitialized, Recording};
    use crate::texture::TextureObject;
    use crate::{
        Buffer, BufferLayout, CommandQueue, Error, IndexClass, MemoryClass, Metrics, OverCause,
        PixelFormat, Refusal, RestoreFence, Texture, TextureDescriptor, TexturePlace, TextureType,
        TextureUsage,
    };
    use std::ptr::NonNull;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Mutex, MutexGuard, PoisonError, TryLockError};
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
        each_device(Label::HostInPlace, |name, _, device| {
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
        each_device_in_both_forms(Label::HostByType, |name, _, device| {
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

    /// Off unified memory a texture over host memory's import is the counted copy whatever its
    /// size and usage, made with a fence or without one: measured on discrete cards, in place lost
    /// to the copy on repeated reads at every size on one card and on writes past a size on others
    /// (the crate's README, known gaps of memory blocks), so no size or usage is in place there.
    /// On every device in both forms, a texture of 16 by 4 and 64 by 64 RGBA8Unorm texels (256
    /// bytes and 16 KiB) and of 1024 by 1024 BGRA8Unorm texels (4 MiB), each over an import of
    /// its own, with usage read alone, read and shader write, and read and render target, made by
    /// `Buffer::new_texture` and by `Buffer::new_texture_fenced`: off unified memory each is the
    /// counted copy under `OverCause::HostMemory`, counts no restore pair and no texture in
    /// place, and its fence is not called. On unified memory each form is printed, as the device's
    /// linear image decides it.
    #[test]
    fn each_device_copies_a_texture_over_host_memory_off_unified_memory_whatever_its_size_and_usage(
    ) {
        each_device_in_both_forms(Label::HostCopyByUsage, |name, _, device| {
            let Some(&(_, alignment)) = device.core().imports.host.as_ref() else {
                println!("host_copy_by_usage: {name}: imports no host memory; skipped");
                return;
            };
            let unified = device.has_unified_memory();
            let first = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, first, 18)).expect("a grant");
            let mut index = first;
            let counters = device.counters();
            let gate = Mutex::new(());
            let sizes = [
                (PixelFormat::RGBA8Unorm, [16, 4]),
                (PixelFormat::RGBA8Unorm, [64, 64]),
                (PixelFormat::BGRA8Unorm, [1024, 1024]),
            ];
            let usages = [
                ("read", TextureUsage::SHADER_READ),
                (
                    "read and write",
                    TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE,
                ),
                (
                    "read and render",
                    TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET,
                ),
            ];
            for (format, [width, height]) in sizes {
                let answer = (device.minimum_linear_texture_alignment(format))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let pitch = (u64::from(width) * 4).next_multiple_of(answer);
                let len = (pitch * u64::from(height)).next_multiple_of(alignment);
                let (pointer, mapping) = host_memory(len, alignment);
                let (release, released) = releasing();
                // SAFETY: the memory is the test's, allocated until it frees it after the
                // import's release.
                let (import, _) = unsafe { device.import_host_memory(pointer, len, release) }
                    .unwrap_or_else(|error| panic!("{name}: an import: {error}"));
                let buffer = (device.new_buffer(import.id, 0, len, None)).expect("a buffer");
                for (what, usage) in usages {
                    let mut d = TextureDescriptor::new(TextureType::Type2D, format, width, height);
                    d.usage = usage;
                    let label = format!("{name}: {width}x{height} {format:?}, {what}");
                    let before = counters.metrics();
                    let plain = (buffer.new_texture(&d, Some(index), 0, pitch))
                        .unwrap_or_else(|error| panic!("{label}: a make: {error}"));
                    let mut fence = Gate::new(&gate, None);
                    let fenced =
                        (buffer.new_texture_fenced(&d, Some(index + 1), 0, pitch, &mut fence))
                            .unwrap_or_else(|error| panic!("{label}: a fenced make: {error}"));
                    let after = counters.metrics();
                    index += 2;
                    let forms = [&plain, &fenced]
                        .map(|texture| texture.copied_over().map(|(_, copy)| copy.kind.cause));
                    let counted = (
                        restore_pair(&before, &after).0,
                        after.textures_in_place_over_imports
                            - before.textures_in_place_over_imports,
                        fence.befores + fence.afters,
                    );
                    println!(
                        "host_copy_by_usage: {label}: unified memory {unified}: forms (plain, \
                         fenced) {forms:?}; restore copies, textures in place and fence calls \
                         {counted:?}"
                    );
                    if !unified {
                        assert_eq!(
                            (forms, counted),
                            ([Some(OverCause::HostMemory); 2], (0, 0, 0)),
                            "{label}: off unified memory, the counted copy for either make"
                        );
                    }
                    drop((plain, fenced));
                }
                drop((buffer, import));
                wait_until(&device, "the release", || released.load(Ordering::SeqCst));
                free(mapping);
            }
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
        each_device_in_both_forms(Label::HostMake, |name, _, device| {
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

    /// The bytes apart of the words a writer stamps in a frame, one each.
    const STRIDE: u64 = 64;

    /// The stamp of the frame's word `slot`.
    fn stamp_of(slot: u64) -> u32 {
        0x8000_0000 | slot as u32
    }

    /// The word `slot` of the frame at `base`.
    fn word(base: usize, slot: u64) -> *mut u32 {
        (base as *mut u8)
            .wrapping_add((slot * STRIDE) as usize)
            .cast::<u32>()
    }

    /// Writes byte `(at * 7 + round)` at each byte `at` of the `len` bytes at `base`.
    fn fill_pattern(base: usize, len: u64, round: u8) {
        for at in 0..len as usize {
            // SAFETY: `at` lies inside the test's allocation, which no command uses now.
            unsafe { (base as *mut u8).add(at).write((at * 7) as u8 ^ round) };
        }
    }

    /// What a host writer tells a fence that waits for it ([`Gate::meeting`]): that it found the
    /// gate held, before it waits there, and that it ended.
    #[derive(Default)]
    struct Handshake {
        met: AtomicBool,
        ended: AtomicBool,
    }

    /// A host writer of the frame at `base`, `len` bytes: it stamps its words in order, one a
    /// microsecond, each through `gate`, until `stop` is set or every word is stamped, and sets
    /// `started` first. It tells `told` when it first finds the gate held, before it waits there,
    /// and when it ends. Answers how many it stamped and how many of those found the gate held.
    fn stamp(
        base: usize,
        len: u64,
        gate: &Mutex<()>,
        (started, stop, told): (&AtomicBool, &AtomicBool, &Handshake),
    ) -> (u64, u64) {
        let begun = Instant::now();
        let (mut stamped, mut held) = (0, 0);
        started.store(true, Ordering::SeqCst);
        while stamped < len / STRIDE && !stop.load(Ordering::SeqCst) {
            if begun.elapsed() < Duration::from_micros(stamped) {
                std::hint::spin_loop();
                continue;
            }
            let _open = match gate.try_lock() {
                Ok(open) => open,
                Err(TryLockError::WouldBlock) => {
                    held += 1;
                    told.met.store(true, Ordering::SeqCst);
                    gate.lock().unwrap_or_else(PoisonError::into_inner)
                }
                Err(TryLockError::Poisoned(open)) => open.into_inner(),
            };
            // SAFETY: the word lies inside the test's allocation, which outlives the writer.
            unsafe { word(base, stamped).write_volatile(stamp_of(stamped)) };
            stamped += 1;
        }
        told.ended.store(true, Ordering::SeqCst);
        (stamped, held)
    }

    /// Of the frame's first `stamped` words, those that do not hold their stamp: the writer's
    /// writes lost.
    fn lost(base: usize, stamped: u64) -> u64 {
        // SAFETY: each word lies inside the test's allocation, which no command or writer uses
        // now.
        (0..stamped)
            .filter(|&slot| unsafe { word(base, slot).read_volatile() } != stamp_of(slot))
            .count() as u64
    }

    /// Whether every byte of the frame's words from `stamped` on, which no writer stamped, holds
    /// `fill_pattern`'s byte of `round`.
    fn unstamped_hold(base: usize, len: u64, stamped: u64, round: u8) -> bool {
        (stamped * STRIDE..len).all(|at| {
            // SAFETY: `at` lies inside the test's allocation, which nothing writes now.
            let byte = unsafe { (base as *const u8).add(at as usize).read() };
            byte == (at as usize * 7) as u8 ^ round
        })
    }

    /// A caller's fence over a host writer's `gate` ([`RestoreFence`]): `before` takes the gate,
    /// or refuses with `refuse` where set, and `after` gives it back, where the fence waits for a
    /// writer ([`meeting`](Self::meeting)) once that writer has found the gate held or ended. Each
    /// call counts, and each span between the two is timed.
    struct Gate<'g> {
        gate: &'g Mutex<()>,
        held: Option<MutexGuard<'g, ()>>,
        refuse: Option<&'static str>,
        writer: Option<&'g Handshake>,
        befores: u32,
        afters: u32,
        opened: Option<Instant>,
        spans: Vec<u128>,
    }

    impl<'g> Gate<'g> {
        fn new(gate: &'g Mutex<()>, refuse: Option<&'static str>) -> Gate<'g> {
            Gate {
                gate,
                held: None,
                refuse,
                writer: None,
                befores: 0,
                afters: 0,
                opened: None,
                spans: Vec::new(),
            }
        }

        /// The fence whose span ends only once the writer that tells `writer` has found the gate
        /// held, or ended: a writer that runs through the span meets the fence inside it.
        fn meeting(gate: &'g Mutex<()>, writer: &'g Handshake) -> Gate<'g> {
            Gate {
                writer: Some(writer),
                ..Gate::new(gate, None)
            }
        }
    }

    impl RestoreFence for Gate<'_> {
        fn before(&mut self) -> Result<(), &'static str> {
            self.befores += 1;
            if let Some(reason) = self.refuse {
                return Err(reason);
            }
            self.held = Some(self.gate.lock().unwrap_or_else(PoisonError::into_inner));
            self.opened = Some(Instant::now());
            Ok(())
        }

        fn after(&mut self) {
            self.afters += 1;
            // The handshake: the gate stays held until the writer found it so, or ended.
            if let (Some(writer), Some(_)) = (self.writer, &self.held) {
                while !writer.met.load(Ordering::SeqCst) && !writer.ended.load(Ordering::SeqCst) {
                    std::thread::yield_now();
                }
            }
            if let Some(opened) = self.opened {
                self.spans.push(opened.elapsed().as_micros());
            }
            self.opened = None;
            self.held = None;
        }
    }

    /// The caller's seam on the one make that restores ([`RestoreFence`]): a texture in place over
    /// host memory's import, of 1920 by 1080 BGRA8Unorm over an import of its own. A host writer
    /// stamps the frame's words, one each 64 bytes, one a microsecond, from before the make to
    /// after it returns. Made with no fence ([`Buffer::new_texture`]), the make loses writes: a
    /// word stamped between its save and its write-back holds its old bytes (up to four makes, so
    /// that the writer lands in the span: the loss needs a stamp between the GPU's save and its
    /// write-back, in one batch, which no host call bounds). Made with a fence whose `before`
    /// takes the writer's gate and whose `after` gives it back once the writer has found it held
    /// ([`Buffer::new_texture_fenced`]), the writer finds the gate held, by that handshake, and
    /// loses none, and the fence runs once each way. Both makes
    /// count the same restore pair ([`OverCause::HostMemoryRestore`]), and every word not stamped
    /// holds the bytes written before the make. A `before` that refuses makes no texture, counts
    /// no copy and no texture, and is not followed by `after`; the in-place-alone call
    /// ([`Buffer::new_texture_in_place_fenced`]) runs the fence the same way. Then sixteen
    /// fenced makes of the frame, and sixteen of 16 by 4 RGBA8Unorm texels, are timed: the span
    /// between `before` and `after`, and the make, each set's median and largest printed. On a
    /// discrete or virtual device, or through the two-copy view, the texture is the counted copy:
    /// neither of the fence's methods runs, and the in-place-alone call is refused as not in
    /// place, with no call either.
    #[test]
    fn each_device_fences_a_host_writer_around_the_restore_alone() {
        each_device_in_both_forms(Label::HostFence, |name, _, device| {
            let Some(&(_, alignment)) = device.core().imports.host.as_ref() else {
                println!("host_fence: {name}: imports no host memory; skipped");
                return;
            };
            let unified = device.has_unified_memory();
            let counters = device.counters();
            let first = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, first, 48)).expect("a grant");
            let mut index = first;
            let (width, height) = (1920, 1080);
            let answer = (device.minimum_linear_texture_alignment(PixelFormat::BGRA8Unorm))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let pitch = (u64::from(width) * 4).next_multiple_of(answer);
            let len = (pitch * u64::from(height)).next_multiple_of(alignment);
            let (pointer, mapping) = host_memory(len, alignment);
            let base = pointer.as_ptr() as usize;
            let (release, released) = releasing();
            // SAFETY: the memory is the test's, allocated until it frees it after the import's
            // release.
            let (import, _) = unsafe { device.import_host_memory(pointer, len, release) }
                .unwrap_or_else(|error| panic!("{name}: an import: {error}"));
            let buffer = (device.new_buffer(import.id, 0, len, None)).expect("a buffer");
            let mut frame =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::BGRA8Unorm, width, height);
            frame.usage = TextureUsage::SHADER_READ;
            let gate = Mutex::new(());
            let told = Handshake::default();

            // A make under the host writer, which the fence `fence` may hold: the make's answer,
            // the words stamped, those that found the gate held, those lost, and whether the
            // rest hold the bytes written before it.
            let mut round = 0u8;
            let mut under_writer = |index: u32, fence: Option<&mut Gate>| {
                round = round.wrapping_add(1);
                fill_pattern(base, len, round);
                let (started, stop) = (AtomicBool::new(false), AtomicBool::new(false));
                told.met.store(false, Ordering::SeqCst);
                told.ended.store(false, Ordering::SeqCst);
                let (made, (stamped, held)) = std::thread::scope(|scope| {
                    let writer = scope.spawn(|| stamp(base, len, &gate, (&started, &stop, &told)));
                    while !started.load(Ordering::SeqCst) {
                        std::hint::spin_loop();
                    }
                    std::thread::sleep(Duration::from_millis(2));
                    let made = match fence {
                        Some(fence) => {
                            buffer.new_texture_fenced(&frame, Some(index), 0, pitch, fence)
                        }
                        None => buffer.new_texture(&frame, Some(index), 0, pitch),
                    };
                    std::thread::sleep(Duration::from_millis(2));
                    stop.store(true, Ordering::SeqCst);
                    (made, writer.join().expect("the writer"))
                });
                let kept = unstamped_hold(base, len, stamped, round);
                (made, stamped, held, lost(base, stamped), kept)
            };

            if !unified {
                let mut fence = Gate::new(&gate, None);
                let (made, stamped, _, lost, kept) = under_writer(index, Some(&mut fence));
                index += 1;
                let texture = made.unwrap_or_else(|error| panic!("{name}: a fenced make: {error}"));
                assert!(
                    texture.copied_over().is_some(),
                    "{name}: off unified memory, the counted copy"
                );
                assert_eq!(
                    (fence.befores, fence.afters, lost),
                    (0, 0, 0),
                    "{name}: the counted copy calls no fence and loses no write"
                );
                assert!(
                    kept,
                    "{name}: the bytes past the {stamped} stamped words hold"
                );
                drop(texture);
                let mut fence = Gate::new(&gate, None);
                let refused = buffer
                    .new_texture_in_place_fenced(&frame, Some(index), 0, pitch, &mut fence)
                    .err();
                assert!(
                    matches!(
                        refused,
                        Some(Error::Refused(Refusal::TextureNotInPlace {
                            cause: OverCause::HostMemory
                        }))
                    ),
                    "{name}: in place alone off unified memory: {refused:?}"
                );
                assert_eq!(
                    (fence.befores, fence.afters),
                    (0, 0),
                    "{name}: a refusal as not in place calls no fence"
                );
                println!("host_fence: {name}: unified memory false: the counted copy, no fence");
                drop(buffer);
                drop(import);
                wait_until(&device, "the release", || released.load(Ordering::SeqCst));
                free(mapping);
                return;
            }

            // With no fence, the writer loses words stamped inside the span.
            let mut unfenced = None;
            for attempt in 0..4 {
                let before = counters.metrics();
                let (made, stamped, held, lost, kept) = under_writer(index + attempt, None);
                let texture = made.unwrap_or_else(|error| panic!("{name}: a make: {error}"));
                assert!(texture.copied_over().is_none(), "{name}: in place");
                let pair = restore_pair(&before, &counters.metrics());
                drop(texture);
                assert_eq!(held, 0, "{name}: no fence holds the gate");
                println!(
                    "host_fence: {name}: no fence, make {}: {lost} of {stamped} stamped \
                     words lost; restore copies {pair:?}",
                    attempt + 1
                );
                if lost > 0 {
                    unfenced = Some(pair);
                    break;
                }
                assert!(
                    kept,
                    "{name}: the bytes past the {stamped} stamped words hold"
                );
            }
            index += 4;
            let Some(unfenced) = unfenced else {
                panic!("{name}: four makes with no fence lost no write: the writer missed the span")
            };

            // With the fence, the writer waits at the gate and loses none: the fence's span ends
            // only once the writer, which stamps from before the make to after it, met the gate
            // held, so it meets it by structure.
            let mut fence = Gate::meeting(&gate, &told);
            let before = counters.metrics();
            let (made, stamped, held, lost, kept) = under_writer(index, Some(&mut fence));
            index += 1;
            let texture = made.unwrap_or_else(|error| panic!("{name}: a fenced make: {error}"));
            let made = counters.metrics();
            let fenced = restore_pair(&before, &made);
            println!(
                "host_fence: {name}: fenced: {lost} of {stamped} stamped words lost, {held} found \
                 the gate held; restore copies {fenced:?}; before {}, after {}",
                fence.befores, fence.afters
            );
            assert_eq!(lost, 0, "{name}: the fenced make loses no write");
            assert!(
                kept,
                "{name}: the bytes past the {stamped} stamped words hold"
            );
            assert!(held > 0, "{name}: the writer met the fence inside the span");
            assert_eq!(
                (fence.befores, fence.afters),
                (1, 1),
                "{name}: before and after once each"
            );
            assert!(fence.held.is_none(), "{name}: after gave the gate back");
            assert_eq!(
                fenced, unfenced,
                "{name}: the fence leaves the restore pair as it was"
            );
            assert_eq!(
                made.textures_in_place_over_imports - before.textures_in_place_over_imports,
                1,
                "{name}: the fenced texture counts in place"
            );
            drop(texture);

            // A `before` that refuses: no texture, no copy, no `after`.
            let mut refusing = Gate::new(&gate, Some("unsettled"));
            let before = counters.metrics();
            let refused =
                (buffer.new_texture_fenced(&frame, Some(index), 0, pitch, &mut refusing)).err();
            index += 1;
            let after = counters.metrics();
            assert!(
                matches!(
                    refused,
                    Some(Error::Refused(Refusal::RestoreFenceRefused {
                        reason: "unsettled"
                    }))
                ),
                "{name}: the fence's refusal: {refused:?}"
            );
            assert_eq!(
                (refusing.befores, refusing.afters),
                (1, 0),
                "{name}: a refusing before is not followed by after"
            );
            assert_eq!(
                (
                    restore_pair(&before, &after),
                    after.over_copies - before.over_copies,
                    after.textures_in_place_over_imports - before.textures_in_place_over_imports
                ),
                ((0, 0), 0, 0),
                "{name}: a refused make saves and writes back nothing"
            );

            // In place alone, the same calls.
            let mut alone = Gate::new(&gate, None);
            let before = counters.metrics();
            let texture =
                (buffer.new_texture_in_place_fenced(&frame, Some(index), 0, pitch, &mut alone))
                    .unwrap_or_else(|error| panic!("{name}: in place alone: {error}"));
            index += 1;
            assert_eq!(
                (
                    alone.befores,
                    alone.afters,
                    restore_pair(&before, &counters.metrics())
                ),
                (1, 1, unfenced),
                "{name}: in place alone, the fence once each way around the same pair"
            );
            drop(texture);

            // Sixteen fenced makes of the frame, and sixteen of 16 by 4 texels over an import of
            // their own, timed: the span between before and after, and the make.
            let small_answer = (device.minimum_linear_texture_alignment(PixelFormat::RGBA8Unorm))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let small_pitch = ROW.next_multiple_of(small_answer);
            let small_len = (small_pitch * u64::from(HEIGHT)).next_multiple_of(alignment);
            let (small_pointer, small_mapping) = host_memory(small_len, alignment);
            let (small_release, small_released) = releasing();
            // SAFETY: the memory is the test's, allocated until it frees it after the import's
            // release.
            let (small_import, _) =
                unsafe { device.import_host_memory(small_pointer, small_len, small_release) }
                    .unwrap_or_else(|error| panic!("{name}: the small import: {error}"));
            let small_buffer =
                (device.new_buffer(small_import.id, 0, small_len, None)).expect("a buffer");
            let mut small =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, WIDTH, HEIGHT);
            small.usage = TextureUsage::SHADER_READ;
            let sizes = [
                (
                    &buffer,
                    &frame,
                    pitch,
                    format!("{width}x{height} BGRA8Unorm"),
                ),
                (
                    &small_buffer,
                    &small,
                    small_pitch,
                    format!("{WIDTH}x{HEIGHT} RGBA8Unorm"),
                ),
            ];
            for (over, descriptor, rows, shape) in sizes {
                let mut timed = Gate::new(&gate, None);
                let mut makes = Vec::new();
                let before = counters.metrics();
                for at in index..index + 16 {
                    let start = Instant::now();
                    let texture =
                        (over.new_texture_fenced(descriptor, Some(at), 0, rows, &mut timed))
                            .unwrap_or_else(|error| panic!("{name}: a timed make: {error}"));
                    makes.push(start.elapsed().as_micros());
                    drop(texture);
                }
                index += 16;
                let (pairs, _) = restore_pair(&before, &counters.metrics());
                assert_eq!(
                    (timed.befores, timed.afters, pairs),
                    (16, 16, 32),
                    "{name}: {shape}: sixteen fenced makes, each one restore pair"
                );
                let mut spans = timed.spans;
                spans.sort_unstable();
                makes.sort_unstable();
                println!(
                    "host_fence: {name}: a fenced make of {shape} over host memory, 16 times: \
                     span median {} us, largest {} us; make median {} us, largest {} us",
                    spans[8], spans[15], makes[8], makes[15]
                );
            }
            drop((small_buffer, small_import, buffer, import));
            wait_until(&device, "the releases", || {
                released.load(Ordering::SeqCst) && small_released.load(Ordering::SeqCst)
            });
            free(mapping);
            free(small_mapping);
        });
    }
}
