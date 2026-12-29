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
//! A read enqueued ahead of a command buffer that was committed before the fill settles it: the
//! reads after copy nothing.
//!
//! The Shared rules stay where the runtime cannot see every write: a texture over a Shared buffer
//! is copied in by every command buffer that reads it, and a texture over a Private buffer is too
//! once a heap texture's image, or (on a device that keeps one, the two-copy view's run on a
//! device that keeps none) a Managed buffer's device copy, is placed over its bytes, whose writes
//! the copies do not track. One placed elsewhere in its block changes nothing.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod on_device {
    use crate::tests::command::on_device::{
        dispatched_on, each_device, each_device_in_both_forms, finished, ran,
    };
    use crate::tests::copy_over::on_device::descriptor;
    use crate::tests::copy_over::on_device::pitch;
    use crate::tests::copy_over::on_device::texels;
    use crate::tests::exported_overs::on_device::STORE_THROUGH;
    use crate::tests::skips::skipped;
    use crate::texture::TextureObject;
    use crate::{
        Buffer, BufferLayout, ClearColor, CommandQueue, ComputePipelineDescriptor, Device,
        FunctionDescriptor, HeapRange, IndexClass, Library, LoadAction, MemoryClass, PixelFormat,
        Region, RenderPassDescriptor, StageSource, StorageMode, StoreAction, Texture,
        TextureDescriptor, TexturePlace, TextureType, TextureUsage,
    };
    use metal2vulkan_devtools::llvm_assemble_text;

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

    /// The texture's rows as they lie in `bytes`, `pitch` apart, packed.
    pub(crate) fn rows(bytes: &[u8], pitch: u64) -> Vec<u8> {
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
            ran(name, &command_buffer);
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
        dispatched_on(name, at.queue, &state, |compute| {
            compute.set_buffer(Some(&held), 0, 0)?;
            compute.dispatch_threadgroups([words / 64, 1, 1], [64, 1, 1])
        });
    }

    #[test]
    fn a_private_buffers_texture_is_copied_in_once_a_change() {
        let library = Library::from_air(&llvm_assemble_text(STORE_THROUGH)).expect("the library");
        each_device(|name, _, device| {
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

            store_through(name, &at, &library, &buffer);
            for (word, bytes) in now.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                *bytes = (word as u32).to_le_bytes();
            }
            let addressed = at.reads(name, &texture, 2, &rows(&now, pitch));
            println!(
                "private overs: {name}: copies in after a write through the buffer's \
                 address: {addressed:?}"
            );
            assert_eq!(addressed, [1, 0], "{name}: a write through an address");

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
        each_device(|name, _, device| {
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
                ran(&format!("{name}: the clear"), &command_buffer);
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

    /// Two command buffers enqueued one behind the other, the later place committed first. A zero
    /// fill asked for between the two commits goes ahead of the one in the first place, whose read
    /// of the texture copies it in and settles what the fill owed, though the command buffer that
    /// goes last in their submission was committed before the fill.
    #[test]
    fn a_read_enqueued_first_and_committed_last_settles_what_a_zero_fill_before_it_owed() {
        each_device(|name, _, device| {
            let pitch = pitch(&device);
            let block = (device.take_block(MemoryClass::Private, LEN))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let buffer = (device.new_buffer(block.id, 0, LEN, Some(0)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let first = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, first, 1)).expect("a grant");
            let texture = over(name, &buffer, first, pitch);
            let (seen, aside) = (out(name, &device), out(name, &device));
            let queue = device.new_command_queue(4).expect("a queue");
            let at = At {
                device: &device,
                queue: &queue,
                out: &seen,
            };
            at.fill(name, &buffer, 0x5a);
            let filled = at.reads(name, &texture, 2, &[0x5a; TEXELS]);
            assert_eq!(filled, [1, 0], "{name}: a fill, two reads");

            let blit = |command_buffer: &crate::CommandBuffer,
                        encode: &dyn Fn(&mut crate::BlitCommandEncoder)| {
                let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
                encode(&mut encoder);
                encoder.end_encoding();
            };
            let before = copies(&device);
            let made = || {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                command_buffer.enqueue().expect("an enqueue");
                command_buffer
            };
            let (ahead, behind) = (made(), made());
            blit(&behind, &|encoder| {
                (encoder.fill_buffer(&aside, 0..aside.length(), 1))
                    .unwrap_or_else(|error| panic!("{name}: the fill aside: {error}"));
            });
            behind.commit().expect("a commit");
            (device.zero_block_range(block.id, 0, LEN))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            blit(&ahead, &|encoder| {
                let place = TexturePlace::default();
                let size = [WIDTH, HEIGHT, 1];
                (encoder.copy_from_texture_to_buffer(&texture, place, size, &seen, LAYOUT))
                    .unwrap_or_else(|error| panic!("{name}: the read: {error}"));
            });
            ahead.commit().expect("a commit");
            for command_buffer in [&ahead, &behind] {
                finished(name, command_buffer);
                assert_eq!(command_buffer.error(), None, "{name}: the two");
            }
            let between = copies(&device) - before;
            let contents = seen.contents().expect("Shared");
            // SAFETY: both command buffers have completed; nothing else reaches the bytes.
            let bytes = unsafe { std::slice::from_raw_parts(contents.as_ptr(), TEXELS) };
            assert!(
                bytes.iter().all(|&byte| byte == 0),
                "{name}: the zeros of before its commit: {:x?}",
                &bytes[..8]
            );
            let after = at.reads(name, &texture, 2, &[0; TEXELS]);
            println!(
                "private overs: {name}: copies in of a read ahead of one committed before a zero \
                 fill: {between}, of two reads after it: {after:?}"
            );
            assert_eq!((between, after), (1, vec![0; 2]), "{name}: copied in once");
        });
    }

    #[test]
    fn a_texture_takes_the_shared_rules_where_every_write_is_not_seen() {
        each_device_in_both_forms(|name, _, device| {
            let pitch = pitch(&device);
            let first = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, first, 6)).expect("a grant");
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

            // Over a Private buffer whose block then takes a heap texture's image, beside the
            // buffer and then over its bytes.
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
                offset: 0,
                len: 2 * LEN,
            };
            // A page of the device's `bufferImageGranularity` past the buffer's end, or more.
            let placed = |index, offset| {
                (device.new_heap_texture(&d, Some(index), heap, offset))
                    .unwrap_or_else(|error| panic!("{name}: a heap texture: {error}"))
            };
            let earlier = placed(first + 3, LEN);
            let beside = at.reads(name, &texture, 2, &[0; TEXELS]);
            // It goes, and one takes its place at another offset, over the buffer.
            drop(earlier);
            let later = placed(first + 4, 0);
            let after = at.reads(name, &texture, 2, &[0; TEXELS]);
            // What it wrote stays unseen once it is gone, by a texture made since too.
            drop((later, texture));
            let texture = over(name, &buffer, first + 5, pitch);
            let gone = at.reads(name, &texture, 2, &[0; TEXELS]);
            println!(
                "private overs: {name}: copies in before a heap texture in the block {before:?}, \
                 with one beside the buffer {beside:?}, with one over it {after:?}, of a texture                  made after it went {gone:?}"
            );
            assert_eq!(before, [1, 0], "{name}: before the heap texture");
            assert_eq!(beside, [0, 0], "{name}: with one beside the buffer");
            assert_eq!(after, [1, 1], "{name}: with one over the buffer");
            assert_eq!(gone, [1, 1], "{name}: after the one over the buffer went");

            // Over a Private buffer whose block then takes a Managed buffer's device copy.
            if device.has_unified_memory() {
                skipped(name, "unified memory: no device copy of a Managed buffer");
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
            let _managed = (device.new_managed_buffer((bytes.id, 0), Some((block.id, 0)), 256, 0))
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
