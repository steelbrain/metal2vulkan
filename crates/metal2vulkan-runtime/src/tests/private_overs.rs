//! Textures over a Private buffer in an image of their own (`crate::over::PrivateOvers`), under a
//! device cfg, on every device of the cfg's kind: RGBA8Unorm render targets over a buffer in a
//! Private block of the pool whose rows lie one alignment past the device's own pitch, which no
//! linear image takes. No host write reaches such a block, so the texture is copied in once after
//! each event that changes its bytes, counted in `Metrics::over_copies`: after a fill of the
//! buffer, three command buffers that read the texture, each committed and waited for alone, copy
//! it in once; another fill makes one copy more, a zero fill of the block's range one more, and a
//! kernel that writes the buffer through its address, which no slot or declaration names, one
//! more; each read finds the bytes of the last event. Of two textures over the buffer's bytes, a
//! blit's write of the second goes back to the buffer at its command buffer's end; the first's
//! next read copies it in once and finds the second's texels, and the second's reads copy nothing.
//!
//! A pass that clears a texture whole reads nothing of its bytes, and its copy back settles what
//! an earlier event (the making, a fill) owed: a new texture and one whose buffer was filled, each
//! cleared by one command buffer and read by three more, are copied back once and never in. A zero
//! fill asked for after the clear's commit and before the clear goes still owes the copy.
//!
//! The Shared rules stay where the runtime cannot see every write: a texture over a Shared buffer
//! is copied in by every command buffer that reads it, and a texture over a Private buffer is too
//! once a heap texture's image, or (on a device that keeps one, the two-copy view's run on a
//! device that keeps none) a Managed buffer's device copy, is placed in its block, whose writes
//! the copies do not track by the bytes they land in.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, each_device_in_both_forms, finished};
    use crate::tests::exported_overs::on_device::STORE_THROUGH;
    use crate::tests::labels::Label;
    use crate::texture::TextureObject;
    use crate::{
        Buffer, BufferLayout, ClearColor, CommandQueue, ComputePipelineDescriptor, Device,
        DispatchType, FunctionDescriptor, HeapRange, IndexClass, Library, LoadAction, MemoryClass,
        PixelFormat, Region, RenderPassDescriptor, StageSource, StorageMode, StoreAction, Texture,
        TextureDescriptor, TexturePlace, TextureType, TextureUsage,
    };
    use metal2vulkan_devtools::{llvm_assemble_text, AssembleError};

    const WIDTH: u32 = 16;
    const HEIGHT: u32 = 4;
    const ROW: u64 = WIDTH as u64 * 4;
    /// The buffer's bytes: past the texture's last row at any pitch the device's answer gives.
    const LEN: u64 = 65_536;
    const TEXELS: usize = (ROW * HEIGHT as u64) as usize;
    /// The read's layout: the texture's rows packed.
    const LAYOUT: BufferLayout = BufferLayout {
        offset: 0,
        bytes_per_row: ROW,
        bytes_per_image: 0,
    };

    fn descriptor() -> TextureDescriptor {
        let mut d =
            TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, WIDTH, HEIGHT);
        d.usage = TextureUsage::RENDER_TARGET;
        d
    }

    /// One alignment past the device's own pitch for the texture's rows: no linear image takes it.
    fn pitch(device: &Device) -> u64 {
        let align = (device.minimum_linear_texture_alignment(PixelFormat::RGBA8Unorm))
            .expect("an alignment");
        ROW.next_multiple_of(align) + align
    }

    /// The texture's rows as they lie in `bytes`, `pitch` apart, packed.
    fn rows(bytes: &[u8], pitch: u64) -> Vec<u8> {
        (0..u64::from(HEIGHT))
            .flat_map(|row| {
                let at = (row * pitch) as usize;
                bytes[at..at + ROW as usize].iter().copied()
            })
            .collect()
    }

    /// Lays `texels` (packed) into `bytes` at the texture's rows.
    fn lay(bytes: &mut [u8], texels: &[u8], pitch: u64) {
        for row in 0..u64::from(HEIGHT) {
            let at = (row * pitch) as usize;
            let from = (row * ROW) as usize;
            bytes[at..at + ROW as usize].copy_from_slice(&texels[from..from + ROW as usize]);
        }
    }

    /// Texels of `seed`.
    fn texels(seed: u8) -> Vec<u8> {
        (0..TEXELS)
            .map(|i| (i as u8).wrapping_mul(7) ^ seed)
            .collect()
    }

    fn copies(device: &Device) -> u64 {
        device.counters().metrics().over_copies
    }

    /// A texture over `buffer` from its first byte at `pitch`, at index `index`, in an image of
    /// its own.
    fn over(name: &str, buffer: &Buffer, index: u32, pitch: u64) -> Texture {
        let texture = (buffer.new_texture(&descriptor(), Some(index), 0, pitch))
            .unwrap_or_else(|error| panic!("{name}: a texture over the buffer: {error}"));
        assert!(
            texture.copied_over().is_some(),
            "{name}: an image of its own"
        );
        texture
    }

    /// The device, its queue, and the Shared buffer the reads copy the texture into.
    struct At<'a> {
        device: &'a Device,
        queue: &'a CommandQueue,
        out: &'a Buffer,
    }

    impl At<'_> {
        /// Runs `encode` in a blit encoder of a command buffer of its own, and waits for it.
        fn run(&self, name: &str, encode: impl FnOnce(&mut crate::BlitCommandEncoder)) {
            let command_buffer = self.queue.command_buffer().expect("a command buffer");
            let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
            encode(&mut encoder);
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
        }

        /// A fill of `buffer` with `byte`, in a command buffer of its own.
        fn fill(&self, name: &str, buffer: &Buffer, byte: u8) {
            self.run(name, |encoder| {
                (encoder.fill_buffer(buffer, 0..buffer.length(), byte))
                    .unwrap_or_else(|error| panic!("{name}: the fill: {error}"));
            });
        }

        /// `count` command buffers that each copy `texture` into the out buffer, each committed
        /// and waited for alone, which then holds `expected`: the copies in each made.
        fn reads(&self, name: &str, texture: &Texture, count: usize, expected: &[u8]) -> Vec<u64> {
            let contents = self.out.contents().expect("Shared");
            (0..count)
                .map(|read| {
                    let before = copies(self.device);
                    // SAFETY: no pending command reaches the out buffer's bytes.
                    unsafe { contents.as_ptr().write_bytes(0xee, TEXELS) };
                    self.run(name, |encoder| {
                        (encoder.copy_from_texture_to_buffer(
                            texture,
                            TexturePlace::default(),
                            [WIDTH, HEIGHT, 1],
                            self.out,
                            LAYOUT,
                        ))
                        .unwrap_or_else(|error| panic!("{name}: the read: {error}"));
                    });
                    // SAFETY: the read has completed; nothing else reaches the bytes.
                    let bytes = unsafe { std::slice::from_raw_parts(contents.as_ptr(), TEXELS) };
                    let wrong = (0..TEXELS).find(|&at| bytes[at] != expected[at]);
                    assert_eq!(wrong, None, "{name}: read {read}: the texels");
                    copies(self.device) - before
                })
                .collect()
        }
    }

    /// The out buffer the reads copy into, in a Shared block of its own.
    fn out(name: &str, device: &Device) -> Buffer {
        let block = (device.take_block(MemoryClass::Shared, TEXELS as u64))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        (device.new_buffer(block.id, 0, TEXELS as u64, Some(0)))
            .unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    /// A plain Shared texture holding `texels`.
    fn plain(name: &str, device: &Device, texels: &[u8]) -> Texture {
        let mut d = descriptor();
        d.storage_mode = StorageMode::Shared;
        let texture =
            (device.new_texture_for_views(&d)).unwrap_or_else(|error| panic!("{name}: {error}"));
        let whole = Region {
            origin: [0; 3],
            size: [WIDTH, HEIGHT, 1],
        };
        (texture.replace_region(whole, 0, 0, texels.into(), ROW, 0))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        texture
    }

    /// Writes word `w` of `target` with `w` for each word, through `target`'s address, which an
    /// argument buffer holds and no slot or declaration names (`store_through`), in a command
    /// buffer of its own.
    fn store_through(name: &str, at: &At<'_>, library: &Library, target: &Buffer) {
        let device = at.device;
        let function = library.function("store_through").expect("the kernel");
        let kernel = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        let state = (device
            .new_compute_pipeline_state(&kernel, crate::tests::no_constexpr_samplers))
        .unwrap_or_else(|error| panic!("{name}: store_through: {error}"));
        assert!(
            state.inner.compiled.whole.interface.writes_unbound,
            "{name}: store_through writes through an address"
        );
        let block = (device.take_block(MemoryClass::Shared, 8))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let held = (device.new_buffer(block.id, 0, 8, Some(0))).expect("a buffer");
        let address = target.gpu_address().to_le_bytes();
        let contents = held.contents().expect("Shared");
        // SAFETY: the buffer holds 8 bytes, and no command reaches them.
        unsafe { std::ptr::copy_nonoverlapping(address.as_ptr(), contents.as_ptr(), 8) };
        let words = (target.length() / 4) as u32;
        let command_buffer = at.queue.command_buffer().expect("a command buffer");
        let mut compute =
            (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
        (compute.set_compute_pipeline_state(&state)).expect("a state");
        (compute.set_buffer(Some(&held), 0, 0)).expect("the argument buffer");
        (compute.dispatch_threadgroups([words / 64, 1, 1], [64, 1, 1]))
            .unwrap_or_else(|error| panic!("{name}: the write: {error}"));
        compute.end_encoding();
        command_buffer.commit().expect("a commit");
        finished(name, &command_buffer);
        assert_eq!(command_buffer.error(), None, "{name}");
    }

    #[test]
    fn a_private_buffers_texture_is_copied_in_once_a_change() {
        let library = match llvm_assemble_text(STORE_THROUGH) {
            Ok(bitcode) => Some(Library::from_air(&bitcode).expect("the library")),
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: the write through an address: {why}");
                None
            }
            Err(error) => panic!("store_through: {error:?}"),
        };
        each_device(Label::PrivateOvers, |name, _, device| {
            let pitch = pitch(&device);
            let block = (device.take_block(MemoryClass::Private, LEN))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let buffer = (device.new_buffer(block.id, 0, LEN, Some(0)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let first = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, first, 2)).expect("a grant");
            let texture = over(name, &buffer, first, pitch);
            let out = out(name, &device);
            let queue = device.new_command_queue(4).expect("a queue");
            let at = At {
                device: &device,
                queue: &queue,
                out: &out,
            };
            let mut now = vec![0x5a; LEN as usize];
            at.fill(name, &buffer, 0x5a);
            let filled = at.reads(name, &texture, 3, &rows(&now, pitch));
            now.fill(0xb7);
            at.fill(name, &buffer, 0xb7);
            let refilled = at.reads(name, &texture, 2, &rows(&now, pitch));
            now.fill(0);
            (device.zero_block_range(block.id, 0, LEN))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let zeroed = at.reads(name, &texture, 2, &rows(&now, pitch));
            let unchanged = at.reads(name, &texture, 2, &rows(&now, pitch));
            println!(
                "private overs: {name}: copies in after a fill, a fill, a zero fill and no \
                 event: {filled:?} {refilled:?} {zeroed:?} {unchanged:?}"
            );
            assert_eq!(filled, [1, 0, 0], "{name}: a fill, three reads");
            assert_eq!(refilled, [1, 0], "{name}: a fill, two reads");
            assert_eq!(zeroed, [1, 0], "{name}: a zero fill, two reads");
            assert_eq!(unchanged, [0, 0], "{name}: two reads, no event");

            if let Some(library) = &library {
                store_through(name, &at, library, &buffer);
                for (word, bytes) in now.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    *bytes = (word as u32).to_le_bytes();
                }
                let addressed = at.reads(name, &texture, 2, &rows(&now, pitch));
                println!(
                    "private overs: {name}: copies in after a write through the buffer's \
                     address: {addressed:?}"
                );
                assert_eq!(addressed, [1, 0], "{name}: a write through an address");
            }

            // A second texture over the same bytes, written whole by a blit, which takes no copy
            // in: its image goes back to the buffer at its command buffer's end, which owes the
            // first its copy in.
            let second = over(name, &buffer, first + 1, pitch);
            let source = plain(name, &device, &texels(0x3c));
            let before = copies(&device);
            at.run(name, |encoder| {
                let place = TexturePlace::default();
                (encoder.copy_from_texture(&source, place, [WIDTH, HEIGHT, 1], &second, place))
                    .unwrap_or_else(|error| panic!("{name}: the blit: {error}"));
            });
            let written = copies(&device) - before;
            lay(&mut now, &texels(0x3c), pitch);
            let first_reads = at.reads(name, &texture, 2, &rows(&now, pitch));
            let second_reads = at.reads(name, &second, 2, &rows(&now, pitch));
            println!(
                "private overs: {name}: a second texture written: {written} copies; the first's \
                 reads {first_reads:?}, the second's {second_reads:?}"
            );
            assert_eq!(written, 1, "{name}: the second's copy back alone");
            assert_eq!(
                first_reads,
                [1, 0],
                "{name}: the first after the second's write"
            );
            assert_eq!(
                second_reads,
                [0, 0],
                "{name}: the second after its own write"
            );
        });
    }

    /// A command buffer that clears `texture` whole to `color`, encoded and not committed.
    fn clear(name: &str, at: &At<'_>, texture: &Texture, color: [f64; 4]) -> crate::CommandBuffer {
        let command_buffer = at.queue.command_buffer().expect("a command buffer");
        let mut pass = RenderPassDescriptor::default();
        let target = &mut pass.color_attachments[0];
        target.texture = Some(texture.clone());
        (target.load_action, target.store_action) = (LoadAction::Clear, StoreAction::Store);
        let [red, green, blue, alpha] = color;
        target.clear_color = ClearColor::new(red, green, blue, alpha);
        (command_buffer.render_command_encoder(&pass))
            .unwrap_or_else(|error| panic!("{name}: the clear: {error}"))
            .end_encoding();
        command_buffer
    }

    #[test]
    fn a_whole_clears_copy_back_settles_the_copy_in_owed_before_it() {
        each_device(Label::PrivateOversSettled, |name, _, device| {
            let pitch = pitch(&device);
            let block = (device.take_block(MemoryClass::Private, LEN))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let buffer = (device.new_buffer(block.id, 0, LEN, Some(0)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let first = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, first, 1)).expect("a grant");
            let texture = over(name, &buffer, first, pitch);
            let out = out(name, &device);
            let queue = device.new_command_queue(4).expect("a queue");
            let at = At {
                device: &device,
                queue: &queue,
                out: &out,
            };
            let cleared = |color, bytes: [u8; 4]| {
                let before = copies(&device);
                let command_buffer = clear(name, &at, &texture, color);
                command_buffer.commit().expect("a commit");
                finished(name, &command_buffer);
                assert_eq!(command_buffer.error(), None, "{name}: the clear");
                let clear = copies(&device) - before;
                let texels = bytes.repeat(TEXELS / 4);
                (clear, at.reads(name, &texture, 3, &texels))
            };
            // Owed by its making, then by a fill of its bytes.
            let made = cleared([1.0, 0.0, 0.0, 1.0], [0xff, 0, 0, 0xff]);
            at.fill(name, &buffer, 0x5a);
            let filled = cleared([0.0, 1.0, 0.0, 1.0], [0, 0xff, 0, 0xff]);
            println!(
                "private overs: {name}: copies of a clear and of three reads after it, of a new \
                 texture {made:?}, after a fill {filled:?}"
            );
            assert_eq!(made, (1, vec![0; 3]), "{name}: a new texture");
            assert_eq!(filled, (1, vec![0; 3]), "{name}: after a fill");

            // The fill is asked for after the clear's commit and before the clear goes, in a
            // submission of its own: it goes ahead of the read's and behind the clear's.
            let work = &device.core().work;
            work.pause();
            let earlier = clear(name, &at, &texture, [0.0, 0.0, 1.0, 1.0]);
            earlier.commit().expect("a commit");
            (device.zero_block_range(block.id, 0, LEN))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            work.resume();
            finished(name, &earlier);
            assert_eq!(
                earlier.error(),
                None,
                "{name}: the clear before the zero fill"
            );
            let zeroed = at.reads(name, &texture, 1, &[0; TEXELS]);
            println!(
                "private overs: {name}: copies of a read after a clear and a zero fill: {zeroed:?}"
            );
            assert_eq!(zeroed, [1], "{name}: after a clear and a zero fill");
        });
    }

    #[test]
    fn a_texture_takes_the_shared_rules_where_every_write_is_not_seen() {
        each_device_in_both_forms(Label::PrivateOversSharedRules, |name, _, device| {
            let pitch = pitch(&device);
            let first = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, first, 4)).expect("a grant");
            let out = out(name, &device);
            let queue = device.new_command_queue(4).expect("a queue");
            let at = At {
                device: &device,
                queue: &queue,
                out: &out,
            };

            // Over a Shared buffer: every command buffer that reads the texture copies it in.
            let shared = (device.take_block(MemoryClass::Shared, LEN))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let buffer = (device.new_buffer(shared.id, 0, LEN, Some(0)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let texture = over(name, &buffer, first, pitch);
            let reads = at.reads(name, &texture, 3, &[0; TEXELS]);
            assert_eq!(reads, [1, 1, 1], "{name}: over a Shared buffer");
            drop((texture, buffer));

            // Over a Private buffer whose block then takes a heap texture's image.
            let block = (device.take_block(MemoryClass::Private, 2 * LEN))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let buffer = (device.new_buffer(block.id, 0, LEN, Some(0)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let texture = over(name, &buffer, first + 1, pitch);
            let before = at.reads(name, &texture, 2, &[0; TEXELS]);
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 16, 16);
            d.usage = TextureUsage::SHADER_READ;
            d.storage_mode = StorageMode::Private;
            let heap = HeapRange {
                block: block.id,
                offset: LEN,
                len: LEN,
            };
            let _placed = (device.new_heap_texture(&d, Some(first + 3), heap, 0))
                .unwrap_or_else(|error| panic!("{name}: a heap texture: {error}"));
            let after = at.reads(name, &texture, 2, &[0; TEXELS]);
            println!(
                "private overs: {name}: copies in before a heap texture in the block {before:?}, \
                 after {after:?}"
            );
            assert_eq!(before, [1, 0], "{name}: before the heap texture");
            assert_eq!(after, [1, 1], "{name}: after the heap texture");

            // Over a Private buffer whose block then takes a Managed buffer's device copy.
            if device.has_unified_memory() {
                return;
            }
            let block = (device.take_block(MemoryClass::Private, 2 * LEN))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let buffer = (device.new_buffer(block.id, 0, LEN, Some(0)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let texture = over(name, &buffer, first + 2, pitch);
            let before = at.reads(name, &texture, 2, &[0; TEXELS]);
            let bytes = (device.take_block(MemoryClass::Shared, 256))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let _managed =
                (device.new_managed_buffer((bytes.id, 0), Some((block.id, LEN)), 256, 0))
                    .unwrap_or_else(|error| panic!("{name}: a Managed buffer: {error}"));
            let after = at.reads(name, &texture, 2, &[0; TEXELS]);
            println!(
                "private overs: {name}: copies in before a device copy in the block {before:?}, \
                 after {after:?}"
            );
            assert_eq!(before, [1, 0], "{name}: before the device copy");
            assert_eq!(after, [1, 1], "{name}: after the device copy");
        });
    }
}
