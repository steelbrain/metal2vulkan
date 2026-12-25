//! Textures over a buffer in a dma-buf's import, on every Linux device of the cfg's kind: in place
//! where the device's external image query takes the linear image made for the dma-buf, its move
//! home the acquire of the image and the buffer's range under it from the foreign queue family
//! (one counted in `Metrics::external_acquires`, no copy counted); else the counted copy (copies
//! in `Metrics::over_copies`, all of them in `Metrics::over_copies_imported`). Either way:
//!
//! - a texture whose texels the CPU wrote into the memfd is read by a kernel exact, a kernel then
//!   reads the buffer under it by its address exact, and both read the CPU's next write exact;
//! - where the block moves into another dma-buf of its pages (`Device::move_blocks`), a kernel's
//!   write through the texture made before the move, and through one made after it, is read
//!   through the buffer, and a write through the buffer through both, exact;
//! - a render target over the buffer, cleared and drawn, holds the draw's texels in the memfd,
//!   every other byte as the CPU wrote it.
//!
//! The tests skip, visibly, devices that import no dma-buf and hosts without `/dev/udmabuf`.

#[cfg(all(target_os = "linux", any(m2v_gpu, m2v_cpu_icd)))]
mod on_device {
    use crate::tests::block_moves::on_device::moved;
    use crate::tests::command::on_device::each_device;
    use crate::tests::command::on_device::ran;
    use crate::tests::draw::on_device::{
        descriptor, examples, pass, state, texels, texels_of, vertices, Buffers, BLACK, GREEN, SIDE,
    };
    use crate::tests::import::on_device::{import_memfd, memfd, udmabuf, wait_until};
    use crate::tests::layouts::{moves, no_external_preinitialized, Recording};
    use crate::tests::skips::skipped;
    use crate::texture::TextureObject;
    use crate::{
        Buffer, BufferLayout, CommandQueue, ComputePipelineDescriptor, ComputePipelineState,
        Device, DispatchType, Error, FunctionDescriptor, IndexClass, Library, Limit, MemoryClass,
        Metrics, PixelFormat, PrimitiveType, Region, StageSource, StorageMode, Texture,
        TextureDescriptor, TexturePlace, TextureType, TextureUsage,
    };
    use std::fs::File;
    use std::os::unix::fs::FileExt;
    use std::sync::atomic::Ordering;

    const WIDTH: u32 = 64;
    const HEIGHT: u32 = 8;
    const ROW: u64 = WIDTH as u64 * 4;

    /// The memfd's `len` bytes.
    fn pages(file: &File, len: u64) -> Vec<u8> {
        let mut bytes = vec![0; len as usize];
        file.read_exact_at(&mut bytes, 0)
            .expect("the memfd's bytes");
        bytes
    }

    fn kernel(
        name: &str,
        device: &Device,
        library: &Library,
        function: &str,
    ) -> ComputePipelineState {
        let source = StageSource::Function(FunctionDescriptor::new(
            library.function(function).expect("the function"),
        ));
        (device.new_compute_pipeline_state(
            &ComputePipelineDescriptor::new(source),
            crate::tests::no_constexpr_samplers,
        ))
        .unwrap_or_else(|error| panic!("{name}: {function}: {error}"))
    }

    /// Checks the form `texture` took against the counters moved from `before` to `after`: in
    /// place, no copy and one acquire; copied, copies, every one over the import, and no acquire.
    /// Returns the form's name.
    fn form(name: &str, texture: &Texture, before: &Metrics, after: &Metrics) -> &'static str {
        let copies = after.over_copies - before.over_copies;
        let imported = after.over_copies_imported - before.over_copies_imported;
        let acquires = after.external_acquires - before.external_acquires;
        match texture.copied_over() {
            None => {
                assert_eq!(
                    (copies, acquires),
                    (0, 1),
                    "{name}: in place: copies, acquires"
                );
                "in place"
            }
            Some(_) => {
                assert!(copies > 0, "{name}: copied, the copies counted");
                assert_eq!(
                    (imported, acquires),
                    (copies, 0),
                    "{name}: copied: copies over the import, acquires"
                );
                "copied"
            }
        }
    }

    /// The float the memfd holds at float `index` in `round`.
    fn float(index: u64, round: u32) -> f32 {
        (index + u64::from(round) * 1000) as f32
    }

    /// The memfd's `len` bytes in `round`: float `i` at byte `4 * i`.
    fn round_bytes(len: u64, round: u32) -> Vec<u8> {
        (0..len / 4)
            .flat_map(|i| float(i, round).to_le_bytes())
            .collect()
    }

    /// One command buffer: `invert_texels` from `texture` into `inverted`, then
    /// `scale_and_offset` (scale 1) from the buffer's first `floats` floats, by its address, into
    /// `sums`.
    fn dispatches(
        name: &str,
        queue: &CommandQueue,
        (invert, sum): (&ComputePipelineState, &ComputePipelineState),
        (texture, inverted): (&Texture, &Texture),
        (buffer, sums): (&Buffer, &Buffer),
        floats: u32,
    ) {
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder =
            (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
        let done = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
        done(encoder.set_compute_pipeline_state(invert));
        done(encoder.set_texture(Some(texture), 0));
        done(encoder.set_texture(Some(inverted), 1));
        done(encoder.dispatch_threads([WIDTH, HEIGHT, 1], [8, 1, 1]));
        done(encoder.set_compute_pipeline_state(sum));
        done(encoder.set_buffer(Some(buffer), 0, 0));
        done(encoder.set_buffer(Some(sums), 0, 1));
        done(encoder.set_bytes(&1.0f32.to_le_bytes(), 2));
        done(encoder.dispatch_threads([floats, 1, 1], [64, 1, 1]));
        encoder.end_encoding();
        ran(name, &command_buffer);
    }

    /// A texture over a dma-buf's buffer whose texels the CPU wrote is read exact by a kernel,
    /// and the buffer under it by a second kernel through its address after the texture's
    /// acquire; after the CPU writes the memfd again, both read the new bytes exact. In place, no
    /// copy is counted and one acquire; copied, the copies are counted over the import. Where the
    /// dma-buf holds padding past the block to the device's granule, by which a device that replays
    /// an import's address keeps this one's, the texture takes the same form.
    #[test]
    fn every_device_reads_a_texture_over_a_dma_buf_and_the_buffer_under_it_exact() {
        let library = examples();
        each_device(|name, _, device| {
            let first = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, first, 4)).expect("a grant");
            let whole = texture_over(name, &device, &library, 1, first);
            let granule = device.dma_buf_granule().unwrap_or(1);
            let padded = texture_over(name, &device, &library, granule, first + 2);
            assert_eq!(whole, padded, "{name}: the form over a padded dma-buf");
        });
    }

    /// The test's checks over an import whose dma-buf holds padding to a multiple of `granule`,
    /// its two textures at `first` and the index after it; the form the texture took ([`form`]),
    /// `None` where no dma-buf is imported.
    fn texture_over(
        name: &str,
        device: &Device,
        library: &Library,
        granule: u64,
        first: u32,
    ) -> Option<&'static str> {
        let answer = (device.minimum_linear_texture_alignment(PixelFormat::RGBA8Unorm))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let pitch = ROW.next_multiple_of(answer);
        let len = (pitch * u64::from(HEIGHT)).next_multiple_of(4096);
        let bytes = round_bytes(len, 0);
        let chunk = len.next_multiple_of(granule);
        let (block, file, released) = import_memfd(name, device, &bytes, chunk)?;
        if let Some(replays) = device.dma_buf_replay_granule() {
            assert_eq!(
                block.capture_info().is_ok(),
                chunk.is_multiple_of(replays),
                "{name}: a dma-buf of {chunk} bytes taken again at its address"
            );
        }
        let invert = kernel(name, device, library, "invert_texels");
        let sum = kernel(name, device, library, "scale_and_offset");
        let buffer = (device.new_buffer(block.id, 0, len, None)).expect("a buffer");
        let counters = device.counters();
        let before = counters.metrics();
        let mut d =
            TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, WIDTH, HEIGHT);
        d.usage = TextureUsage::SHADER_READ;
        let texture = (buffer.new_texture(&d, Some(first), 0, pitch))
            .unwrap_or_else(|error| panic!("{name}: a texture over the dma-buf: {error}"));
        assert_eq!(
            texture.descriptor().storage_mode,
            StorageMode::Shared,
            "{name}"
        );
        let mut w = d;
        w.usage = TextureUsage::SHADER_WRITE;
        w.storage_mode = StorageMode::Shared;
        let inverted = (device.new_texture(&w, Some(first + 1)))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let floats = (pitch * u64::from(HEIGHT) / 4) as u32;
        let sums_block = (device.take_block(MemoryClass::Shared, u64::from(floats) * 4))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let sums = (device.new_buffer(sums_block.id, 0, u64::from(floats) * 4, Some(0)))
            .expect("a buffer");
        let queue = device.new_command_queue(4).expect("a queue");
        for round in 0..2 {
            if round > 0 {
                // The CPU's next write, after the acquire: the image reads it as the buffer.
                (file.write_all_at(&round_bytes(len, round), 0)).expect("the CPU's bytes");
            }
            dispatches(
                name,
                &queue,
                (&invert, &sum),
                (&texture, &inverted),
                (&buffer, &sums),
                floats,
            );
            let host = round_bytes(len, round);
            let want: Vec<u8> = (0..u64::from(HEIGHT))
                .flat_map(|y| (0..ROW).map(move |x| (y * pitch + x) as usize))
                .enumerate()
                .map(|(at, byte)| match at % 4 {
                    3 => host[byte],
                    _ => 255 - host[byte],
                })
                .collect();
            let got = texels_of(&inverted, 0, 0, want.len());
            assert!(
                got == want,
                "{name}: round {round}: the kernel read the CPU's texels"
            );
            let contents = sums.contents().expect("Shared");
            // SAFETY: the buffer's bytes, which no command writes any more.
            let read =
                unsafe { std::slice::from_raw_parts(contents.as_ptr(), floats as usize * 4) };
            let expected: Vec<u8> = (0..u64::from(floats))
                .flat_map(|i| (float(i, round) + i as f32).to_le_bytes())
                .collect();
            assert!(
                read == expected.as_slice(),
                "{name}: round {round}: the kernel read the buffer under the texture"
            );
        }
        let after = counters.metrics();
        let taken = form(name, &texture, &before, &after);
        drop((queue, texture, inverted, sums, sums_block, buffer, block));
        wait_until(device, "the release", || released.load(Ordering::SeqCst));
        println!(
            "import_overs: {name}: a texture over a block of {len} bytes in a dma-buf of {chunk} \
                 at pitch {pitch}: {taken}, {} \
                 copies, {} acquires; two rounds read exact through the texture and the buffer",
            after.over_copies - before.over_copies,
            after.external_acquires - before.external_acquires,
        );
        Some(taken)
    }

    /// A block moves into another dma-buf of its pages while a texture lies over its buffer: that
    /// texture stays on the import the block left, one made after the move takes the one it moved
    /// to, and the buffer, at its own address, is bound to the latter. Each command buffer writes
    /// through one of the three and reads through another behind it, every pair in both
    /// directions, exact: a barrier between them names no memory object, and the pages are the
    /// same. The import left goes once its texture does.
    #[test]
    fn every_device_keeps_textures_and_buffer_exact_as_their_block_moves() {
        let library = examples();
        each_device(|name, _, device| {
            let Some(granule) = device.dma_buf_granule() else {
                skipped(name, "binds no dma-buf into a sparse buffer");
                return;
            };
            // The block of one import moves where its address can be taken again; elsewhere the
            // test's is one over several, whose textures are images of their own.
            let one = device.dma_buf_replay_granule().is_some();
            let first = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, first, 4)).expect("a grant");
            let answer = (device.minimum_linear_texture_alignment(PixelFormat::RGBA8Unorm))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let pitch = ROW.next_multiple_of(answer);
            let len = (pitch * u64::from(HEIGHT)).next_multiple_of(granule.max(4096));
            // The block's pages behind a granule of others in the dma-buf it moves to.
            let memfd = memfd(2 * len);
            let dma_buf = |at, len| udmabuf(&memfd, at, len).map(|fd| (fd, len));
            let (Some(own), Some(whole)) = (dma_buf(len, len), dma_buf(0, 2 * len)) else {
                skipped(name, "no /dev/udmabuf here");
                return;
            };
            let import = |chunk: (_, u64), one: bool| {
                let len = chunk.1;
                let made = match one {
                    true => device.import_dma_buf(chunk, len, None),
                    false => device.import_dma_bufs(vec![chunk], len, None),
                };
                match made {
                    Ok((block, _)) => Some(block),
                    Err(Error::Limit(Limit::ImportType { .. } | Limit::ImportCoherence { .. })) => {
                        None
                    }
                    Err(error) => panic!("{name}: an import: {error}"),
                }
            };
            let counters = device.counters();
            let Some(block) = import(own, one) else {
                skipped(name, "no type taken for the dma-buf");
                return;
            };
            let buffer = (device.new_buffer(block.id, 0, len, None)).expect("a buffer");
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, WIDTH, HEIGHT);
            d.usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
            let mut own = d;
            own.storage_mode = StorageMode::Shared;
            let over = |index| {
                (buffer.new_texture(&d, Some(index), 0, pitch))
                    .unwrap_or_else(|error| panic!("{name}: a texture over the dma-buf: {error}"))
            };
            let before = over(first);
            let plain = |index| {
                (device.new_texture(&own, Some(index)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let (source, seen) = (plain(first + 1), plain(first + 2));
            let queue = device.new_command_queue(4).expect("a queue");
            let invert = kernel(name, &device, &library, "invert_texels");
            let shared = (device.take_block(MemoryClass::Shared, 2 * len)).expect("a block");
            let at = |at| (device.new_buffer(shared.id, at, len, None)).expect("a buffer");
            let (up, down) = (at(0), at(len));
            let bytes = |buffer: &Buffer| {
                let contents = buffer.contents().expect("Shared");
                // SAFETY: the buffer's bytes, which no pending command uses while the slice lives.
                unsafe { std::slice::from_raw_parts_mut(contents.as_ptr(), len as usize) }
            };
            let done = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            // The texels of a tightly packed `ROW` a row, 255 minus each byte but alpha.
            let inverted = |texels: &[u8]| -> Vec<u8> {
                (texels.iter().enumerate())
                    .map(|(at, &byte)| if at % 4 == 3 { byte } else { 255 - byte })
                    .collect()
            };
            let mut round = 0u8;
            let mut both = |what: &str, texture: &Texture| {
                let region = Region {
                    origin: [0; 3],
                    size: [WIDTH, HEIGHT, 1],
                };
                // Through the texture, then through the buffer.
                round += 1;
                let texels: Vec<u8> = (0..ROW * u64::from(HEIGHT))
                    .map(|at| (at * 5 % 253) as u8 ^ round)
                    .collect();
                (source.replace_region(region, 0, 0, texels.as_slice().into(), ROW, 0))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let commands = queue.command_buffer().expect("a command buffer");
                let run = |from: &Texture, to: &Texture| {
                    let mut encoder = (commands.compute_command_encoder(DispatchType::Serial))
                        .expect("an encoder");
                    done(encoder.set_compute_pipeline_state(&invert));
                    done(encoder.set_texture(Some(from), 0));
                    done(encoder.set_texture(Some(to), 1));
                    done(encoder.dispatch_threads([WIDTH, HEIGHT, 1], [8, 1, 1]));
                    encoder.end_encoding();
                };
                let copy = |from: &Buffer, to: &Buffer| {
                    let mut encoder = commands.blit_command_encoder().expect("an encoder");
                    done(encoder.copy_from_buffer_to_buffer(from, 0, to, 0, len));
                    encoder.end_encoding();
                };
                run(&source, texture);
                copy(&buffer, &down);
                // Through the buffer, then through the texture.
                for (at, byte) in bytes(&up).iter_mut().enumerate() {
                    *byte = (at * 11 % 249) as u8 ^ round;
                }
                copy(&up, &buffer);
                run(texture, &seen);
                ran(name, &commands);
                let row = |bytes: &[u8], y: u64| {
                    bytes[(y * pitch) as usize..(y * pitch + ROW) as usize].to_vec()
                };
                let rows = |bytes: &[u8]| -> Vec<u8> {
                    (0..u64::from(HEIGHT)).flat_map(|y| row(bytes, y)).collect()
                };
                assert!(
                    rows(bytes(&down)) == inverted(&texels),
                    "{name}: {what}: the buffer read the texture's write"
                );
                let texels = rows(bytes(&up));
                assert!(
                    texels_of(&seen, 0, 0, texels.len()) == inverted(&texels),
                    "{name}: {what}: the texture read the buffer's write"
                );
            };
            both("before the move", &before);
            let onto = import(whole, true).expect("a type for the same pages");
            let imports = counters.gauges().imports;
            moved(name, &device, &onto, &[(block.id, len)]);
            drop(onto);
            both("a texture made before the move", &before);
            let after = over(first + 3);
            both("a texture made after the move", &after);
            both("a texture made before the move, again", &before);
            let form = [&before, &after].map(|texture| texture.copied_over().is_none());
            assert_eq!(form[0], form[1], "{name}: the form after the move");
            drop(before);
            wait_until(&device, "the import left", || {
                counters.gauges().imports == imports - 1
            });
            both("alone", &after);
            println!(
                "import_overs: {name}: a block moved under a texture {}: written through the \
                 textures and read through the buffer, and the reverse, exact",
                if form[0] {
                    "in place"
                } else {
                    "in an image of its own"
                }
            );
        });
    }

    /// A texture over a dma-buf's buffer in place is named in no preinitialized layout
    /// (`crate::tests::layouts::no_external_preinitialized`): its image is made with the import's
    /// handle, undefined, and its move home, the acquire from the foreign queue family, names the
    /// general layout as its old one, in which the image and the buffer are host-accessible
    /// aliases of the bytes the CPU wrote (sections 12.10.1 and 12.11). A blit reads the CPU's
    /// texels exact through it, and every image's steps are in order
    /// (`crate::tests::layouts::moves`): the acquire moves the image home. Copied, no image is
    /// made with the import's handle.
    #[test]
    fn every_device_names_a_texture_over_a_dma_buf_in_no_preinitialized_layout() {
        let _recording = Recording::start();
        each_device(|name, _, device| {
            let handle = device.core().device.handle();
            let answer = (device.minimum_linear_texture_alignment(PixelFormat::RGBA8Unorm))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let pitch = ROW.next_multiple_of(answer);
            let len = (pitch * u64::from(HEIGHT)).next_multiple_of(4096);
            let host = round_bytes(len, 0);
            let Some((block, _file, released)) =
                import_memfd(name, &device, &host, host.len() as u64)
            else {
                return;
            };
            let buffer = (device.new_buffer(block.id, 0, len, None)).expect("a buffer");
            let first = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, first, 1)).expect("a grant");
            let counters = device.counters();
            let before = counters.metrics();
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, WIDTH, HEIGHT);
            d.usage = TextureUsage::SHADER_READ;
            let texture = (buffer.new_texture(&d, Some(first), 0, pitch))
                .unwrap_or_else(|error| panic!("{name}: a texture over the dma-buf: {error}"));
            let out_len = ROW * u64::from(HEIGHT);
            let out_block = (device.take_block(MemoryClass::Shared, out_len))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let out = (device.new_buffer(out_block.id, 0, out_len, None)).expect("a buffer");
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
            let layout = BufferLayout {
                offset: 0,
                bytes_per_row: ROW,
                bytes_per_image: 0,
            };
            (encoder.copy_from_texture_to_buffer(
                &texture,
                TexturePlace::default(),
                [WIDTH, HEIGHT, 1],
                &out,
                layout,
            ))
            .unwrap_or_else(|error| panic!("{name}: the read: {error}"));
            encoder.end_encoding();
            ran(name, &command_buffer);
            let want: Vec<u8> = (0..u64::from(HEIGHT))
                .flat_map(|y| (0..ROW).map(move |x| (y * pitch + x) as usize))
                .map(|byte| host[byte])
                .collect();
            let contents = out.contents().expect("Shared");
            // SAFETY: the buffer's bytes, which no command writes any more.
            let read = unsafe { std::slice::from_raw_parts(contents.as_ptr(), want.len()) };
            assert!(
                read == want.as_slice(),
                "{name}: the blit read the CPU's texels"
            );
            let after = counters.metrics();
            let taken = form(name, &texture, &before, &after);
            let external = no_external_preinitialized(name, handle);
            let expected = usize::from(taken == "in place");
            assert_eq!(
                external, expected,
                "{name}: {taken}: images made with external memory info that commands named"
            );
            // In place, the image's move home is its acquire from the general layout.
            let moved = moves(handle);
            assert!(
                moved.broken.is_empty(),
                "{name}: {taken}: steps out of order: {:?}",
                moved.broken
            );
            assert!(moved.homes > 0, "{name}: {taken}: no move home");
            drop((
                queue,
                command_buffer,
                texture,
                out,
                out_block,
                buffer,
                block,
            ));
            wait_until(&device, "the release", || released.load(Ordering::SeqCst));
            println!(
                "import_overs layouts: {name}: a texture over a dma-buf at pitch {pitch}: {taken}; \
                 {external} images made with external memory info named, none preinitialized"
            );
        });
    }

    /// A render target over a dma-buf's buffer, cleared and drawn (its top half green), holds the
    /// draw's texels in the memfd, every byte that is not a texel as the CPU wrote it. In place,
    /// no copy is counted and one acquire; copied, the copies are counted over the import.
    #[test]
    fn every_device_draws_into_a_render_target_over_a_dma_buf_exact() {
        const SENTINEL: u8 = 0xC3;
        let library = examples();
        let draw = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device(|name, _, device| {
            let answer = (device.minimum_linear_texture_alignment(PixelFormat::RGBA8Unorm))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let row = u64::from(SIDE) * 4;
            let pitch = row.next_multiple_of(answer);
            let len = (pitch * u64::from(SIDE)).next_multiple_of(4096);
            let Some((block, file, released)) =
                import_memfd(name, &device, &vec![SENTINEL; len as usize], len)
            else {
                return;
            };
            let state = state(name, &device, &draw);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let buffer = (device.new_buffer(block.id, 0, len, None)).expect("a buffer");
            let first = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, first, 1)).expect("a grant");
            let counters = device.counters();
            let before = counters.metrics();
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, SIDE, SIDE);
            d.usage = TextureUsage::RENDER_TARGET;
            let target = (buffer.new_texture(&d, Some(first), 0, pitch)).unwrap_or_else(|error| {
                panic!("{name}: a render target over the dma-buf: {error}")
            });
            // Whether it lies in place over the explicit `DRM_FORMAT_MOD_LINEAR` image, on its own
            // import of the dma-buf.
            let explicit = crate::texture::over_imported(&target);
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&target, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let done = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            done(encoder.set_render_pipeline_state(&state));
            done(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            done(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            // The top half, green, over the clear's black.
            done(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            encoder.end_encoding();
            ran(name, &command_buffer);
            let after = counters.metrics();
            let taken = form(name, &target, &before, &after);
            let drawn = texels(|_, y| match y < SIDE / 2 {
                true => GREEN,
                false => BLACK,
            });
            let mut want = vec![SENTINEL; len as usize];
            for y in 0..u64::from(SIDE) {
                let (at, from) = ((y * pitch) as usize, (y * row) as usize);
                want[at..at + row as usize].copy_from_slice(&drawn[from..from + row as usize]);
            }
            assert!(
                pages(&file, len) == want,
                "{name}: {taken}: the memfd holds the draw's texels, every other byte the CPU's"
            );
            drop((command_buffer, queue, target, buffer, block));
            wait_until(&device, "the release", || released.load(Ordering::SeqCst));
            println!(
                "import_overs draw: {name}: a render target over a dma-buf at pitch {pitch}: \
                 {taken}, on its own import of the dma-buf: {explicit}, {} copies, {} acquires; \
                 the memfd holds the draw exact",
                after.over_copies - before.over_copies,
                after.external_acquires - before.external_acquires,
            );
        });
    }
}
