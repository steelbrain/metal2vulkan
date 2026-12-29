//! Textures over a buffer in an image of their own (`crate::over`): under a device cfg, on every
//! device of the cfg's kind, RGBA8Unorm render targets over a buffer whose rows lie one alignment
//! past the device's own pitch, which no linear image takes.
//!
//! - Such textures' images are counted as each is made and, as each goes, by the copies it took:
//!   three over one Shared buffer, copied 0, 5 and 11 times, fall one in each of the three counts.
//! - Over a Managed buffer's device copy, where the device keeps one (and, on a device that keeps
//!   none, through the two-copy view, `command::on_device::each_device_in_both_forms`), only at
//!   Metal's Managed events: 100 command buffers using the texture copy it in once; a didModifyRange over part of
//!   its range copies it again once, and one outside it not at all, each copy in the commit's
//!   copy-in (`Metrics::over_copies_captured`); a kernel that writes the buffer owes one copy in
//!   the next submission, not the copy-in's, one that only reads it none; a texture written
//!   and then read through its buffer by a blit shows the written texels; a synchronize of the
//!   texture or of its buffer after a blit or a kernel wrote the texture puts its texels in the
//!   consumer's bytes, in place and in an image of its own, the texture's leaving the host's
//!   unannounced bytes past the texture as it wrote them; of two textures over one range, the
//!   second read after the first is written sees the first's texels; a texture written and
//!   released copies nothing back once its buffer is released, its image freed then; one written
//!   and released goes back before a kernel that reads its buffer, which sees its texels. After a
//!   kernel wrote such a texture, a didModifyRange over its whole range, committed alone in its
//!   submission, copies it in alone (no copy back, whose bytes the capture overwrites); one over
//!   part of its range copies it back first, its texels standing around that part.
//!   Between a command buffer's write of such a texture and its own later reader of the buffer,
//!   events let another queue's command buffer read the buffer, which sees the write, or fill it,
//!   whose bytes stand. A command buffer that clears such a texture and then lets another queue's
//!   fill the buffer reads the filled bytes in it.
//!   Within a command buffer, and between two that go together, such a texture and its buffer are
//!   one memory in the order of the commands: 300 programs of two writes (all of the buffer by a
//!   fill or a kernel, half a texture by a blit or a pass that loads it) and three reads (another
//!   texture over the range, a draw that samples a third over a range that meets it, the buffer),
//!   split into command buffers after either write. A frame that writes the buffer and samples the
//!   texture copies once, and one that does not write it never.
//! - Such a texture and its Managed buffer reached through an argument buffer and declared with
//!   `use_resource`: a kernel's and a draw's write of the texture is in the buffer at its next
//!   synchronize, a kernel's write of the buffer in the texture at its next use, a kernel that
//!   reads the buffer sees the texels a command before it in the command buffer wrote, and of the
//!   two declared written, the one the kernel cannot write marks nothing.
//! - A kernel that declares a Managed buffer read-write and never touches it owes the texture over
//!   its device copy no copy: the compiled interface's uses decide, not the declaration.
//! - Over a Shared buffer, what a draw or a dispatch reaches decides, read at the command, the
//!   counted copies read at once:
//!   - a draw that binds the texture after a fill of its buffer in the command buffer copies it in
//!     first, at the draw, and reads the filled texel; a second draw of the binding copies
//!     nothing; a dispatch that only declares it (`use_resource`) after a fill copies it in
//!     first too, and one that does not reach it copies nothing;
//!   - a draw whose vertex function stores into the buffer makes the image stale: the next use
//!     copies it in again, at the use, and takes the stores, whether its first use in the command
//!     buffer came before the draw or after;
//!   - after a blit wrote the texture, a draw that reads no buffer under it copies nothing, a draw
//!     that reads the buffer as a vertex buffer takes the image back first, at the draw, and a
//!     draw that reads through an argument buffer (an address outside its resources) takes every
//!     such image back first, at the draw, as the whole segment's answer;
//!   - 512 such textures, bound once and unbound in the command buffer before its draws, cost the
//!     draws and dispatches that bind none of them nothing: user-space instructions a draw and a
//!     dispatch within a tenth of those of a command buffer that keeps none, the textures alive in
//!     both, measured in an optimised build where the kernel offers the counter (Linux).

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod on_device {
    use crate::tests::command::on_device::{
        each_device, each_device_in_both_forms, finished, on_each_device, ran, within, Arena,
    };
    use crate::tests::compute::on_device::{add, step, step_reading_unbound, words, WORDS};
    use crate::tests::draw::on_device as draw;
    use crate::tests::draw::on_device::{bytes_of, write};
    use crate::tests::opencl_mode;
    use crate::tests::skips::{other_form, skipped};
    use crate::tests::storage_element::on_device::{place_id, ARGUMENT_FRAGMENT, ARGUMENT_KERNELS};
    use crate::texture::TextureObject;
    use crate::{
        Block, Buffer, BufferLayout, ClearColor, ColorAttachmentDescriptor, CommandBuffer,
        CommandQueue, ComputePipelineDescriptor, ComputePipelineState, Device, DispatchType, Error,
        Event, FunctionDescriptor, HeapRange, IndexClass, Library, LoadAction, MemoryClass,
        PixelFormat, PrimitiveType, Refusal, Region, RenderPassDescriptor,
        RenderPipelineDescriptor, Resource, ResourceUsage, ScissorRect, StageSource, StorageMode,
        StoreAction, Texture, TextureDescriptor, TexturePlace, TextureType, TextureUsage,
    };
    use metal2vulkan_devtools::opencl_arguments::{arguments, module, THREADS};
    use metal2vulkan_devtools::{engine_dir, fixtures_dir, llvm_assemble_text};
    use std::cell::Cell;
    use std::sync::atomic::Ordering;
    use std::thread;
    use std::time::{Duration, Instant};

    pub(crate) const WIDTH: u32 = 16;
    pub(crate) const HEIGHT: u32 = 4;
    const ROW: u64 = WIDTH as u64 * 4;
    pub(crate) const LEN: u64 = 8192;
    pub(crate) const TEXELS: usize = (ROW * HEIGHT as u64) as usize;

    fn whole() -> Region {
        Region {
            origin: [0; 3],
            size: [WIDTH, HEIGHT, 1],
        }
    }

    pub(crate) fn descriptor() -> TextureDescriptor {
        let mut d =
            TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, WIDTH, HEIGHT);
        d.usage = TextureUsage::RENDER_TARGET;
        d
    }

    /// One alignment past the device's own pitch for the texture's rows: no linear image takes it.
    pub(crate) fn pitch(device: &Device) -> u64 {
        let align = (device.minimum_linear_texture_alignment(PixelFormat::RGBA8Unorm))
            .expect("an alignment");
        own_pitch(device) + align
    }

    /// The least bytes the device lets the texture's rows lie apart.
    pub(crate) fn own_pitch(device: &Device) -> u64 {
        let align = (device.minimum_linear_texture_alignment(PixelFormat::RGBA8Unorm))
            .expect("an alignment");
        ROW.next_multiple_of(align)
    }

    /// The texture's rows as they lie in `bytes`, `pitch` apart from `offset`, packed.
    pub(crate) fn rows(bytes: &[u8], offset: u64, pitch: u64) -> Vec<u8> {
        (0..u64::from(HEIGHT))
            .flat_map(|row| {
                let at = (offset + row * pitch) as usize;
                bytes[at..at + ROW as usize].iter().copied()
            })
            .collect()
    }

    /// Lays `texels` (packed) into `bytes` at the texture's rows.
    pub(crate) fn lay(bytes: &mut [u8], texels: &[u8], offset: u64, pitch: u64) {
        for row in 0..u64::from(HEIGHT) {
            let at = (offset + row * pitch) as usize;
            let from = (row * ROW) as usize;
            bytes[at..at + ROW as usize].copy_from_slice(&texels[from..from + ROW as usize]);
        }
    }

    /// A plain texture's image's bytes, read by the device.
    pub(crate) fn image(name: &str, texture: &Texture) -> Vec<u8> {
        let mut bytes = vec![0; TEXELS];
        (texture.image_bytes(&mut bytes, ROW, whole(), 0, 0))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        bytes
    }

    /// A plain Shared texture holding `texels`.
    pub(crate) fn plain(name: &str, device: &Device, texels: &[u8]) -> Texture {
        let mut d = descriptor();
        d.storage_mode = StorageMode::Shared;
        let texture = (device.new_texture_for_views(&d)).unwrap_or_else(|e| panic!("{name}: {e}"));
        (texture.replace_region(whole(), 0, 0, texels.into(), ROW, 0))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        texture
    }

    /// Texels of `seed`.
    pub(crate) fn texels(seed: u8) -> Vec<u8> {
        (0..TEXELS)
            .map(|i| (i as u8).wrapping_mul(7) ^ seed)
            .collect()
    }

    /// Runs one command buffer that `record` fills, alone in its submission, to completion.
    pub(crate) fn run(name: &str, queue: &CommandQueue, record: impl FnOnce(&CommandBuffer)) {
        let command_buffer = queue.command_buffer().expect("a command buffer");
        record(&command_buffer);
        ran(name, &command_buffer);
    }

    /// A blit of `from` into `to`, whole.
    pub(crate) fn blit(command_buffer: &CommandBuffer, from: &Texture, to: &Texture) {
        let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
        let at = TexturePlace::default();
        (encoder.copy_from_texture(from, at, [WIDTH, HEIGHT, 1], to, at)).expect("a copy");
        encoder.end_encoding();
    }

    fn copies(device: &Device) -> u64 {
        device.counters().metrics().over_copies
    }

    /// Of [`copies`], those the commits' copy-ins made (`Metrics::over_copies_captured`).
    fn captured(device: &Device) -> u64 {
        device.counters().metrics().over_copies_captured
    }

    #[test]
    fn every_device_copies_a_texture_over_a_shared_buffer_once_a_submission() {
        each_device(|name, _, device| {
            let pitch = pitch(&device);
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let buffer = (device.new_buffer(cpu.id, 0, LEN, Some(0)))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut now: Vec<u8> = (0..LEN).map(|i| (i % 251) as u8).collect();
            write(&buffer, &now);
            let copied_over = || device.counters().gauges().textures_copied_over;
            let before = copied_over();
            // A colour render target takes an index.
            (device.grant_indices(IndexClass::Texture, 4096, 1)).expect("a grant");
            let texture = (buffer.new_texture(&descriptor(), Some(4096), 0, pitch))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(
                texture.copied_over().is_some(),
                "{name}: an image of its own"
            );
            assert_eq!(copied_over(), before + 1, "{name}: the gauge counts it");
            let scratch = plain(name, &device, &texels(0));
            let queue = device.new_command_queue(4).expect("a queue");
            for round in 0..3 {
                let before = device.counters().metrics();
                run(name, &queue, |cb| blit(cb, &texture, &scratch));
                let after = device.counters().metrics();
                assert_eq!(
                    after.over_copies - before.over_copies,
                    1,
                    "{name}: round {round}"
                );
                assert_eq!(
                    after.over_copy_batches - before.over_copy_batches,
                    1,
                    "{name}: round {round}: one batch, between one pair of barriers"
                );
                // The copy's bytes, the texture's texels, count in both byte metrics.
                let bytes = TEXELS as u64;
                assert_eq!(
                    after.over_copy_bytes - before.over_copy_bytes,
                    bytes,
                    "{name}: round {round}: its bytes"
                );
                assert_eq!(
                    after.bytes_copied - before.bytes_copied,
                    bytes,
                    "{name}: round {round}: its bytes copied"
                );
                // The buffer is in a block of the runtime's own: no imported copy.
                assert_eq!(
                    (after.over_copies_imported, after.over_copy_bytes_imported),
                    (before.over_copies_imported, before.over_copy_bytes_imported),
                    "{name}: round {round}: not imported"
                );
                assert!(
                    image(name, &scratch) == rows(&now, 0, pitch),
                    "{name}: round {round}: the image takes the host's bytes"
                );
                now.iter_mut().for_each(|byte| *byte = byte.wrapping_add(3));
                write(&buffer, &now);
            }

            // A fill of the buffer before a use of the texture in one command buffer: the use
            // takes the filled bytes, copied in after the fill, with no leading copy.
            let before = copies(&device);
            run(name, &queue, |cb| {
                let mut encoder = cb.blit_command_encoder().expect("an encoder");
                (encoder.fill_buffer(&buffer, 0..LEN, 0xC3)).expect("a fill");
                let at = TexturePlace::default();
                (encoder.copy_from_texture(&texture, at, [WIDTH, HEIGHT, 1], &scratch, at))
                    .expect("a copy");
                encoder.end_encoding();
            });
            assert_eq!(copies(&device) - before, 1, "{name}: in after the fill");
            assert!(
                image(name, &scratch) == vec![0xC3; TEXELS],
                "{name}: the use after the fill takes the filled bytes"
            );

            // A fill in one command buffer and a use of the texture in the next, committed with no
            // wait between: the use's copy in follows the fill, in one submission or two.
            let before = copies(&device);
            let fill = queue.command_buffer().expect("a command buffer");
            let mut encoder = fill.blit_command_encoder().expect("an encoder");
            (encoder.fill_buffer(&buffer, 0..LEN, 0x3C)).expect("a fill");
            encoder.end_encoding();
            let use_ = queue.command_buffer().expect("a command buffer");
            blit(&use_, &texture, &scratch);
            fill.commit().expect("a commit");
            use_.commit().expect("a commit");
            finished(name, &use_);
            assert_eq!(
                copies(&device) - before,
                1,
                "{name}: in once, after the fill"
            );
            assert!(
                image(name, &scratch) == vec![0x3C; TEXELS],
                "{name}: the next command buffer's use takes the filled bytes"
            );
            now.fill(0x3C);

            // A blit's write goes back to the buffer at the segment's end, with no copy in, as it
            // writes the texture whole.
            let source = plain(name, &device, &texels(0x5A));
            let before = copies(&device);
            run(name, &queue, |cb| blit(cb, &source, &texture));
            assert_eq!(copies(&device) - before, 1, "{name}: back alone");
            lay(&mut now, &texels(0x5A), 0, pitch);
            assert!(
                bytes_of(&buffer) == now,
                "{name}: the texture's write in the buffer"
            );
            drop((texture, scratch, source, buffer, queue));
            (device.release_block(cpu)).unwrap_or_else(|e| panic!("{name}: {e}"));
        });
    }

    /// Blits whose source and destination are one storage, over a Shared buffer the host wrote. One
    /// of a texture's left half onto its right takes the copy in the source reads, and its copy
    /// back; one of the whole texture onto itself, every texel already its own, copies nothing.
    /// Then in one command buffer a plain texture into the first of two textures over the same
    /// bytes, whole, and the first into the second, whole: the first's copy back alone goes before
    /// the second blit, and the second's after it, and both show the plain texture's texels.
    #[test]
    fn every_device_blits_within_the_bytes_of_one_buffer_with_the_copies_it_needs() {
        each_device(|name, _, device| {
            let pitch = pitch(&device);
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let buffer = (device.new_buffer(cpu.id, 0, LEN, Some(0)))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut now: Vec<u8> = (0..LEN).map(|i| (i % 251) as u8).collect();
            write(&buffer, &now);
            let _grant = (device.grant_indices(IndexClass::Texture, 4096, 2)).expect("a grant");
            let [first, second] = [4096, 4097].map(|index| {
                let texture = (buffer.new_texture(&descriptor(), Some(index), 0, pitch))
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
                assert!(
                    texture.copied_over().is_some(),
                    "{name}: an image of its own"
                );
                texture
            });
            let queue = device.new_command_queue(4).expect("a queue");
            let counted = |record: &dyn Fn(&CommandBuffer)| {
                let before = copies(&device);
                run(name, &queue, record);
                copies(&device) - before
            };
            let halves = counted(&|cb| {
                let mut encoder = cb.blit_command_encoder().expect("an encoder");
                let from = TexturePlace::default();
                let mut to = from;
                to.origin[0] = WIDTH / 2;
                (encoder.copy_from_texture(&first, from, [WIDTH / 2, HEIGHT, 1], &first, to))
                    .expect("a copy");
                encoder.end_encoding();
            });
            for row in 0..u64::from(HEIGHT) {
                let at = (row * pitch) as usize;
                now.copy_within(at..at + ROW as usize / 2, at + ROW as usize / 2);
            }
            assert!(
                bytes_of(&buffer) == now,
                "{name}: the left half on the right"
            );
            let itself = counted(&|cb| blit(cb, &first, &first));
            assert!(bytes_of(&buffer) == now, "{name}: the texture onto itself");
            let source = plain(name, &device, &texels(0x2D));
            let scratch = plain(name, &device, &texels(0));
            let chained = counted(&|cb| {
                blit(cb, &source, &first);
                blit(cb, &first, &second);
                blit(cb, &second, &scratch);
            });
            println!(
                "over self: {name}: copies: a half onto the other {halves}, the whole onto itself \
                 {itself}, through two textures over the same bytes {chained}"
            );
            lay(&mut now, &texels(0x2D), 0, pitch);
            assert!(bytes_of(&buffer) == now, "{name}: the texels in the buffer");
            assert!(
                image(name, &scratch) == texels(0x2D),
                "{name}: the second's texels"
            );
            assert_eq!(
                [halves, itself, chained],
                [2, 0, 2],
                "{name}: the copies of each"
            );
            drop((first, second, source, scratch, buffer, queue));
            (device.release_block(cpu)).unwrap_or_else(|e| panic!("{name}: {e}"));
        });
    }

    /// A Managed buffer whose device copy the device keeps, a texture over it in an image of its
    /// own, and two queues with an event between them.
    struct Between {
        device: Device,
        buffer: Buffer,
        texture: Texture,
        pitch: u64,
        queues: [CommandQueue; 2],
        event: Event,
        value: Cell<u64>,
    }

    impl Between {
        /// `None`, said so, on a device that keeps one copy of a Managed buffer.
        fn new(name: &str, device: Device, block: &Block) -> Option<Between> {
            if device.core().unified_memory() {
                println!("over managed between queues: {name}: no device copy, the Shared rule");
                return None;
            }
            let pitch = pitch(&device);
            let buffer =
                (crate::tests::managed::on_device::new_managed(&device, block.id, 0, LEN, 0))
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
            // A colour render target takes an index.
            (device.grant_indices(IndexClass::Texture, 4096, 1)).expect("a grant");
            let texture = (buffer.new_texture(&descriptor(), Some(4096), 0, pitch))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(
                texture.managed_over().is_some(),
                "{name}: over the device copy"
            );
            Some(Between {
                buffer,
                texture,
                pitch,
                queues: [(); 2].map(|()| device.new_command_queue(4).expect("a queue")),
                event: device.new_event().expect("an event"),
                value: Cell::new(0),
                device,
            })
        }

        /// Runs `before`, signals, waits and runs `after` in a command buffer of the first queue,
        /// and `between` in one of the second, committed first, whose run the first's signal and
        /// wait hold between the two. The copies between buffer and texture the two took.
        fn run(&self, name: &str, [before, between, after]: [&dyn Fn(&CommandBuffer); 3]) -> u64 {
            let started = self.value.replace(self.value.get() + 2);
            let copied = copies(&self.device);
            let done = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let [a, b] = [0, 1].map(|at| self.queues[at].command_buffer().expect("a buffer"));
            done(b.encode_wait_for_event(&self.event, started + 1));
            between(&b);
            done(b.encode_signal_event(&self.event, started + 2));
            before(&a);
            done(a.encode_signal_event(&self.event, started + 1));
            done(a.encode_wait_for_event(&self.event, started + 2));
            after(&a);
            b.commit().expect("a commit");
            a.commit().expect("a commit");
            for cb in [&a, &b] {
                finished(name, cb);
                assert_eq!(cb.error(), None, "{name}");
            }
            copies(&self.device) - copied
        }

        /// Copies the texture's rows of the buffer into `to`.
        fn rows_into(&self, cb: &CommandBuffer, to: &Texture) {
            let mut encoder = cb.blit_command_encoder().expect("an encoder");
            let layout = BufferLayout {
                offset: 0,
                bytes_per_row: self.pitch,
                bytes_per_image: 0,
            };
            let at = TexturePlace::default();
            (encoder.copy_from_buffer(&self.buffer, layout, [WIDTH, HEIGHT, 1], to, at))
                .expect("a copy");
            encoder.end_encoding();
        }

        fn fill(&self, cb: &CommandBuffer, value: u8) {
            let mut encoder = cb.blit_command_encoder().expect("an encoder");
            (encoder.fill_buffer(&self.buffer, 0..LEN, value)).expect("a fill");
            encoder.end_encoding();
        }
    }

    /// A command buffer writes a texture over a Managed buffer, signals an event, waits for
    /// another queue's command buffer and then reads the buffer: the other queue's read between the
    /// two sees the written texels, and its fill stands, the copy back made ahead of it and not
    /// at the first command buffer's read, which sees the filled bytes. One copy back each, and
    /// with the fill the filled bytes' copy in, which the first command buffer's second half takes.
    #[test]
    fn every_device_copies_a_managed_texture_back_ahead_of_another_queue_s_command_buffer() {
        each_device_in_both_forms(|name, _, device| {
            let block = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let Some(at) = Between::new(name, device, &block) else {
                return;
            };
            let [seen, later, last] = [(); 3].map(|()| plain(name, &at.device, &texels(0)));
            // The first copy in, owed from the texture's making, taken.
            run(name, &at.queues[0], |cb| blit(cb, &at.texture, &seen));
            let written = plain(name, &at.device, &texels(0x21));
            let read = at.run(
                name,
                [
                    &|cb| blit(cb, &written, &at.texture),
                    &|cb| at.rows_into(cb, &seen),
                    &|cb| at.rows_into(cb, &later),
                ],
            );
            let sees = [&seen, &later].map(|t| image(name, t) == texels(0x21));
            println!("over managed between queues: {name}: a read: {sees:?}, {read:?}");
            let written = plain(name, &at.device, &texels(0x47));
            let filled = at.run(
                name,
                [
                    &|cb| blit(cb, &written, &at.texture),
                    &|cb| at.fill(cb, 0xA6),
                    &|cb| at.rows_into(cb, &later),
                ],
            );
            // And the buffer keeps them.
            run(name, &at.queues[0], |cb| at.rows_into(cb, &last));
            let stands = [&later, &last].map(|t| image(name, t) == vec![0xA6; TEXELS]);
            println!("over managed between queues: {name}: a fill: {stands:?}, {filled:?}");
            assert_eq!((sees, read), ([true; 2], 1), "{name}: a read between");
            assert_eq!((stands, filled), ([true; 2], 2), "{name}: a fill between");
            let device = at.device.clone();
            drop((at, seen, later, last, written));
            (device.release_block(block)).unwrap_or_else(|e| panic!("{name}: {e}"));
        });
    }

    /// A command buffer's first use of a texture over a Managed buffer is a pass that clears it;
    /// it signals an event and waits for another queue's command buffer, which fills the buffer:
    /// what it then reads of the texture is the filled bytes, as is what the next command buffer
    /// reads. Two copies: the clear back, ahead of the fill, and the fill in.
    #[test]
    fn every_device_copies_another_queue_s_write_into_a_managed_texture_cleared_before_it() {
        each_device_in_both_forms(|name, _, device| {
            let block = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let Some(at) = Between::new(name, device, &block) else {
                return;
            };
            // The first copy in, owed from the texture's making, taken.
            let scratch = plain(name, &at.device, &texels(0));
            run(name, &at.queues[0], |cb| blit(cb, &at.texture, &scratch));
            let [behind, next] = [(); 2].map(|()| plain(name, &at.device, &texels(0)));
            let mut pass = RenderPassDescriptor::default();
            pass.color_attachments[0].texture = Some(at.texture.clone());
            pass.color_attachments[0].load_action = LoadAction::Clear;
            pass.color_attachments[0].clear_color = ClearColor {
                red: 1.0,
                green: 0.0,
                blue: 0.0,
                alpha: 1.0,
            };
            let copied = at.run(
                name,
                [
                    &|cb| {
                        (cb.render_command_encoder(&pass))
                            .unwrap_or_else(|e| panic!("{name}: {e}"))
                            .end_encoding()
                    },
                    &|cb| at.fill(cb, 0x6B),
                    &|cb| blit(cb, &at.texture, &behind),
                ],
            );
            run(name, &at.queues[0], |cb| blit(cb, &at.texture, &next));
            let filled = [&behind, &next].map(|t| image(name, t) == vec![0x6B; TEXELS]);
            println!("over managed cleared: {name}: filled {filled:?}, {copied} copies");
            assert_eq!((filled, copied), ([true; 2], 2), "{name}");
            let device = at.device.clone();
            drop((at, pass, scratch, behind, next));
            (device.release_block(block)).unwrap_or_else(|e| panic!("{name}: {e}"));
        });
    }

    #[test]
    fn every_device_copies_a_texture_over_a_managed_buffer_at_its_events() {
        each_device_in_both_forms(|name, _, device| {
            if device.core().unified_memory() {
                other_form(name, "unified memory: no copy of a Managed buffer");
                return;
            }
            let pitch = pitch(&device);
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let managed = |offset: u64| {
                (crate::tests::managed::on_device::new_managed(&device, cpu.id, offset, LEN, 0))
                    .unwrap_or_else(|e| panic!("{name}: {e}"))
            };
            // A colour render target takes an index: each texture over a buffer its own.
            (device.grant_indices(IndexClass::Texture, 4096, 4)).expect("a grant");
            let next = std::cell::Cell::new(4096);
            let over = |buffer: &Buffer| {
                let index = next.replace(next.get() + 1);
                let texture = (buffer.new_texture(&descriptor(), Some(index), 0, pitch))
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
                assert!(
                    texture.managed_over().is_some(),
                    "{name}: over the device copy"
                );
                assert_eq!(texture.descriptor().storage_mode, StorageMode::Managed);
                texture
            };
            let queue = device.new_command_queue(4).expect("a queue");
            let scratch = plain(name, &device, &texels(0));
            let buffer = managed(0);
            let mut bytes: Vec<u8> = (0..LEN).map(|i| (i % 249) as u8).collect();
            write(&buffer, &bytes);
            (buffer.did_modify_range(0, LEN)).unwrap_or_else(|e| panic!("{name}: {e}"));
            // What the device copy holds.
            let mut side = bytes.clone();
            let texture = over(&buffer);
            // A use's copies, and of them the capture's.
            let used = |what: &str, expected: u64, by_capture: u64| {
                let (before, taken) = (copies(&device), captured(&device));
                run(name, &queue, |cb| blit(cb, &texture, &scratch));
                assert_eq!(copies(&device) - before, expected, "{name}: {what}");
                assert_eq!(
                    captured(&device) - taken,
                    by_capture,
                    "{name}: {what}: the capture's"
                );
            };

            // 100 command buffers with no event: one copy in, the first commit's capture's.
            let (before, taken) = (copies(&device), captured(&device));
            for _ in 0..100 {
                run(name, &queue, |cb| blit(cb, &texture, &scratch));
            }
            assert_eq!(copies(&device) - before, 1, "{name}: 100 uses");
            assert_eq!(
                captured(&device) - taken,
                1,
                "{name}: 100 uses: the capture's"
            );
            assert!(
                image(name, &scratch) == rows(&side, 0, pitch),
                "{name}: first copy"
            );

            // A didModifyRange over part of the range, then one outside it.
            bytes[pitch as usize..pitch as usize + 16].fill(0xEE);
            write(&buffer, &bytes);
            (buffer.did_modify_range(pitch, 16)).unwrap_or_else(|e| panic!("{name}: {e}"));
            side[pitch as usize..pitch as usize + 16].fill(0xEE);
            used("a modify over the range", 1, 1);
            assert!(
                image(name, &scratch) == rows(&side, 0, pitch),
                "{name}: modified"
            );
            bytes[LEN as usize - 64..].fill(0x11);
            write(&buffer, &bytes);
            (buffer.did_modify_range(LEN - 64, 64)).unwrap_or_else(|e| panic!("{name}: {e}"));
            side[LEN as usize - 64..].fill(0x11);
            used("a modify outside the range", 0, 0);

            // A kernel that writes the buffer owes a copy; one that only reads it, none.
            let state = step(&device);
            run(name, &queue, |cb| {
                let mut encoder =
                    (cb.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
                encoder.set_compute_pipeline_state(&state).expect("a state");
                encoder.set_buffer(Some(&buffer), 0, 0).expect("a buffer");
                (encoder.dispatch_threads([WORDS as u32, 1, 1], [16, 1, 1])).expect("a dispatch");
                encoder.end_encoding();
            });
            for word in side[..WORDS * 4].as_chunks_mut::<4>().0 {
                *word = u32::from_le_bytes(*word)
                    .wrapping_mul(2)
                    .wrapping_add(1)
                    .to_le_bytes();
            }
            used("a kernel's write", 1, 0);
            assert!(
                image(name, &scratch) == rows(&side, 0, pitch),
                "{name}: kernel's write"
            );
            let mut arena = Arena::new(&device);
            let (zero, out) = (arena.buffer(), arena.buffer());
            let sum = add(&device);
            let read = |name: &str, from: &Buffer| {
                run(name, &queue, |cb| {
                    let mut encoder =
                        (cb.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
                    encoder.set_compute_pipeline_state(&sum).expect("a state");
                    encoder.set_buffer(Some(from), 0, 0).expect("a buffer");
                    encoder.set_buffer(Some(&zero), 0, 1).expect("a buffer");
                    encoder.set_buffer(Some(&out), 0, 2).expect("a buffer");
                    let grid = [WORDS as u32, 1, 1];
                    (encoder.dispatch_threads(grid, [16, 1, 1])).expect("a dispatch");
                    encoder.end_encoding();
                });
            };
            read(name, &buffer);
            used("a kernel's read", 0, 0);

            // A texture written, then its buffer read by a blit: the written texels.
            let written = plain(name, &device, &texels(0x21));
            run(name, &queue, |cb| blit(cb, &written, &texture));
            let target = plain(name, &device, &texels(0));
            let before = copies(&device);
            run(name, &queue, |cb| {
                let mut encoder = cb.blit_command_encoder().expect("an encoder");
                let layout = BufferLayout {
                    offset: 0,
                    bytes_per_row: pitch,
                    bytes_per_image: 0,
                };
                let at = TexturePlace::default();
                (encoder.copy_from_buffer(&buffer, layout, [WIDTH, HEIGHT, 1], &target, at))
                    .expect("a copy");
                encoder.end_encoding();
            });
            assert_eq!(copies(&device) - before, 1, "{name}: one copy back");
            assert!(
                image(name, &target) == texels(0x21),
                "{name}: the buffer's texels"
            );
            lay(&mut side, &texels(0x21), 0, pitch);

            // A synchronize after a texture write: the texels in the consumer's bytes.
            let synced = plain(name, &device, &texels(0x33));
            run(name, &queue, |cb| blit(cb, &synced, &texture));
            let before = copies(&device);
            run(name, &queue, |cb| {
                let mut encoder = cb.blit_command_encoder().expect("an encoder");
                (encoder.synchronize_resource(Resource::Buffer(&buffer))).expect("a synchronize");
                encoder.end_encoding();
            });
            assert_eq!(
                copies(&device) - before,
                1,
                "{name}: back before the synchronize"
            );
            lay(&mut side, &texels(0x33), 0, pitch);
            assert!(bytes_of(&buffer) == side, "{name}: synchronized");

            // Two textures over one range: the second, read after the first is written, sees it.
            let second = over(&buffer);
            run(name, &queue, |cb| blit(cb, &second, &scratch));
            let first = plain(name, &device, &texels(0x44));
            run(name, &queue, |cb| blit(cb, &first, &texture));
            let before = copies(&device);
            run(name, &queue, |cb| blit(cb, &second, &scratch));
            assert_eq!(
                copies(&device) - before,
                2,
                "{name}: the first back, the second in"
            );
            assert!(
                image(name, &scratch) == texels(0x44),
                "{name}: the first's texels"
            );

            // Written, released, its buffer released: nothing goes back, the image is freed.
            let gone = managed(2 * LEN);
            let lost = over(&gone);
            run(name, &queue, |cb| blit(cb, &first, &lost));
            let (before, textures) = (copies(&device), device.counters().gauges().textures);
            drop(lost);
            assert_eq!(
                device.counters().gauges().textures,
                textures,
                "{name}: held"
            );
            drop(gone);
            within("the held image freed", || {
                device.counters().gauges().textures < textures
            });
            assert_eq!(copies(&device), before, "{name}: nothing copied back");

            // Written and released, then a kernel reads the buffer: it sees the texels.
            let kept = managed(4 * LEN);
            let released = over(&kept);
            run(name, &queue, |cb| blit(cb, &written, &released));
            drop(released);
            let before = copies(&device);
            read(name, &kept);
            assert_eq!(copies(&device) - before, 1, "{name}: back before the read");
            let words = bytes_of(&out);
            assert!(
                words[..ROW as usize] == texels(0x21)[..ROW as usize],
                "{name}: the kernel reads the texels"
            );

            drop((texture, second, scratch, written, target, synced, first));
            drop((buffer, kept, zero, out, arena, state, sum, queue));
            (device.release_block(cpu)).unwrap_or_else(|e| panic!("{name}: {e}"));
        });
    }

    /// A Managed buffer's device copy and a texture over it in an image of its own, up to date:
    /// a command writes the whole buffer (a blit's fill, a kernel), and a later blit writes the
    /// left half of the texture's texels, in the same command buffer or in the next one, both held
    /// by an event so that they go together. A synchronize behind them, in the last command buffer
    /// or in one after, finds the texture's texels in their half and the first command's bytes
    /// everywhere else.
    #[test]
    fn every_device_keeps_a_managed_buffer_s_bytes_beside_a_part_written_through_its_texture() {
        each_device_in_both_forms(|name, _, device| {
            if device.core().unified_memory() {
                other_form(name, "unified memory: no copy of a Managed buffer");
                return;
            }
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let pitch = pitch(&device);
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let buffer =
                (crate::tests::managed::on_device::new_managed(&device, cpu.id, 0, LEN, 0))
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
            (device.grant_indices(IndexClass::Texture, 4096, 1)).expect("a grant");
            let texture = (buffer.new_texture(&descriptor(), Some(4096), 0, pitch))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(
                texture.managed_over().is_some(),
                "{name}: over the device copy"
            );
            let (_, copy) = texture.copied_over().expect("its copy");
            println!("over managed part written: {name}: {:?}", copy.kind);
            let queue = device.new_command_queue(8).expect("a queue");
            let scratch = plain(name, &device, &texels(0));
            let source = plain(name, &device, &texels(0x35));
            let state = step(&device);
            let write_buffer = |cb: &CommandBuffer, writer: &str| match writer {
                "a fill" => fill_with(cb, &buffer, 0xC3),
                _ => {
                    let mut encoder =
                        (cb.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
                    ok(encoder.set_compute_pipeline_state(&state));
                    ok(encoder.set_buffer(Some(&buffer), 0, 0));
                    ok(encoder.dispatch_threads([WORDS as u32, 1, 1], [16, 1, 1]));
                    encoder.end_encoding();
                }
            };
            let write_half = |cb: &CommandBuffer| {
                let mut encoder = cb.blit_command_encoder().expect("an encoder");
                let at = TexturePlace::default();
                ok(encoder.copy_from_texture(&source, at, [WIDTH / 2, HEIGHT, 1], &texture, at));
                encoder.end_encoding();
            };
            let synchronize = |cb: &CommandBuffer| {
                let mut encoder = cb.blit_command_encoder().expect("an encoder");
                ok(encoder.synchronize_resource(Resource::Buffer(&buffer)));
                encoder.end_encoding();
            };
            let event = device.new_shared_event().expect("a shared event");
            let mut value = 0;
            let mut lost = Vec::new();
            for writer in ["a fill", "a kernel"] {
                for together in [true, false] {
                    for reads_last in [true, false] {
                        // The buffer's bytes and the texture's image alike.
                        let mut now: Vec<u8> = (0..LEN).map(|i| (i % 241) as u8).collect();
                        write(&buffer, &now);
                        ok(buffer.did_modify_range(0, LEN));
                        run(name, &queue, |cb| blit(cb, &texture, &scratch));
                        match writer {
                            "a fill" => now.fill(0xC3),
                            _ => {
                                for word in now[..WORDS * 4].as_chunks_mut::<4>().0 {
                                    let stepped =
                                        u32::from_le_bytes(*word).wrapping_mul(2).wrapping_add(1);
                                    *word = stepped.to_le_bytes();
                                }
                            }
                        }
                        let half = ROW as usize / 2;
                        for row in 0..HEIGHT as usize {
                            let (to, from) = (row * pitch as usize, row * ROW as usize);
                            now[to..to + half].copy_from_slice(&texels(0x35)[from..from + half]);
                        }
                        value += 1;
                        let before = copies(&device);
                        let first = queue.command_buffer().expect("a command buffer");
                        ok(first.encode_wait_for_event(event.as_event(), value));
                        write_buffer(&first, writer);
                        let second = (!together).then(|| {
                            let second = queue.command_buffer().expect("a command buffer");
                            ok(first.commit());
                            second
                        });
                        let last = second.as_ref().unwrap_or(&first);
                        write_half(last);
                        if reads_last {
                            synchronize(last);
                        }
                        ok(last.commit());
                        event.set_signaled_value(value);
                        finished(name, last);
                        assert_eq!(last.error(), None, "{name}");
                        if !reads_last {
                            run(name, &queue, synchronize);
                        }
                        let bytes = bytes_of(&buffer);
                        let wrong = bytes.iter().zip(&now).filter(|(a, b)| a != b).count();
                        let how = format!(
                            "{writer}, the half in {} command buffer, read in {}: {wrong} bytes \
                             wrong, {} copies",
                            if together { "the same" } else { "the next" },
                            if reads_last { "it" } else { "one after" },
                            copies(&device) - before,
                        );
                        println!("over managed part written: {name}: {how}");
                        lost.extend((wrong > 0).then_some(how));
                    }
                }
            }
            assert!(lost.is_empty(), "{name}: {lost:#?}");
            drop((texture, scratch, source, state, event, buffer, queue));
            (device.release_block(cpu)).unwrap_or_else(|e| panic!("{name}: {e}"));
        });
    }

    /// A Managed buffer a kernel reaches through a buffer slot past Metal's table (`crate::past`)
    /// and a texture over its device copy in an image of its own, in one command buffer: what the
    /// kernel writes of the buffer, the texture holds at its next use, and what a blit writes of the
    /// texture, the kernel reads through the slot and the texture keeps beside the kernel's words.
    #[test]
    fn every_device_keeps_a_managed_buffer_bound_past_the_table_and_its_texture_alike() {
        let all = arguments(33, 0);
        let library = (Library::from_air(&llvm_assemble_text(&module(&all)))).expect("the library");
        // Argument `k` binds 3 past its index: the last one past the table.
        let last = all.len() as u32 - 1;
        assert!(last + 3 >= crate::encoder::BUFFER_SLOTS);
        each_device_in_both_forms(|name, _, device| {
            if device.core().unified_memory() {
                other_form(name, "unified memory: no copy of a Managed buffer");
                return;
            }
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let pitch = pitch(&device);
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let buffer =
                (crate::tests::managed::on_device::new_managed(&device, cpu.id, 0, LEN, 0))
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
            (device.grant_indices(IndexClass::Texture, 4096, 1)).expect("a grant");
            let texture = (buffer.new_texture(&descriptor(), Some(4096), 0, pitch))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(texture.managed_over().is_some(), "{name}: its own image");
            let state = opencl_mode::state(&device, &library, "__entry_many");
            let [zeros, sums] = [(); 2].map(|()| opencl_mode::words_buffer(&device, &[0; 16]));
            let scratch = plain(name, &device, &texels(0));
            let source = plain(name, &device, &texels(0x35));
            let queue = device.new_command_queue(2).expect("a queue");
            let dispatch = |cb: &CommandBuffer| {
                let mut encoder =
                    (cb.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
                ok(encoder.set_compute_pipeline_state(&state));
                // The global offset in each dimension, and their count.
                ok(encoder.set_bytes(&[0, 0, 0, 1u32].map(u32::to_le_bytes).concat(), 0));
                for slot in 1..last + 3 {
                    ok(encoder.set_buffer(Some(if slot == 3 { &sums } else { &zeros }), 0, slot));
                }
                ok(encoder.set_buffer(Some(&buffer), 0, last + 3));
                ok(encoder.dispatch_threads([THREADS, 1, 1], [THREADS, 1, 1]));
                encoder.end_encoding();
            };
            // The kernel's words of the buffer whose bytes are `now`, and the sums it answers.
            let dispatched = |now: &mut [u8]| {
                let (words, _) = now.as_chunks_mut::<4>();
                std::array::from_fn::<u32, { THREADS as usize }, _>(|i| {
                    let x = u32::from_le_bytes(words[i]);
                    let stepped = x.wrapping_mul(2).wrapping_add(last);
                    words[THREADS as usize + i] = stepped.to_le_bytes();
                    x.wrapping_mul(last + 1)
                })
            };
            let mut now: Vec<u8> = (0..LEN).map(|i| (i % 241) as u8).collect();
            write(&buffer, &now);
            ok(buffer.did_modify_range(0, LEN));
            run(name, &queue, |cb| blit(cb, &texture, &scratch));
            for blitted in [false, true] {
                run(name, &queue, |cb| {
                    if blitted {
                        blit(cb, &source, &texture);
                    }
                    dispatch(cb);
                    blit(cb, &texture, &scratch);
                });
                if blitted {
                    lay(&mut now, &texels(0x35), 0, pitch);
                }
                let want = dispatched(&mut now);
                let read = &opencl_mode::words(&sums)[2 * THREADS as usize..][..want.len()];
                assert_eq!(read, want, "{name}: the kernel's reads, {blitted}");
                assert!(
                    image(name, &scratch) == rows(&now, 0, pitch),
                    "{name}: the texture, {blitted}"
                );
            }
            drop((texture, scratch, source, zeros, sums, state, buffer, queue));
            (device.release_block(cpu)).unwrap_or_else(|e| panic!("{name}: {e}"));
        });
    }

    /// A Managed buffer M and three textures over its device copy in images of their own: two over
    /// one range, and one a row past them. Two writes, each every one of M whole (a blit's fill, a
    /// kernel) and of a texture's left half (a blit, a pass that loads its attachment and draws),
    /// then three reads (a blit of a texture, a draw that samples one, a blit of M's rows), all
    /// held by an event so that they go together, in one command buffer and split after either
    /// write or both: every read, and M at a synchronize behind them, is what the writes before it
    /// left, in order. A texture is read again and the host writes M again only where one was wrong.
    #[test]
    fn every_device_keeps_a_managed_buffer_and_the_textures_over_it_alike_in_turn() {
        let examples = draw::examples();
        let [drawing, sampling] = ["colored_fragment", "first_texel_fragment"]
            .map(|fragment| draw::descriptor(&examples, fragment, PixelFormat::RGBA8Unorm));
        each_device_in_both_forms(|name, _, device| {
            if device.core().unified_memory() {
                other_form(name, "unified memory: no copy of a Managed buffer");
                return;
            }
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let pitch = pitch(&device);
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let buffer =
                (crate::tests::managed::on_device::new_managed(&device, cpu.id, 0, LEN, 0))
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
            (device.grant_indices(IndexClass::Texture, 4096, 3)).expect("a grant");
            let mut d = descriptor();
            d.usage |= TextureUsage::SHADER_READ;
            let over = [(4096, 0), (4097, 0), (4098, pitch)].map(|(index, offset)| {
                let texture = (buffer.new_texture(&d, Some(index), offset, pitch))
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
                assert!(texture.managed_over().is_some(), "{name}: its own image");
                (texture, offset)
            });
            let kernel = step(&device);
            let [drawing, sampling] =
                [&drawing, &sampling].map(|state| draw::state(name, &device, state));
            let mut buffers = draw::Buffers::new(&device);
            let (positions, colors) = draw::vertices(&device, &mut buffers);
            let sampled = draw::target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let source = plain(name, &device, &texels(0x35));
            let [seen, laid] = [(); 2].map(|()| plain(name, &device, &texels(0)));
            let queue = device.new_command_queue(8).expect("a queue");
            let half = ROW as usize / 2;
            // Each write, over the bytes `now`, the model's.
            let lay_half = |now: &mut [u8], offset: u64, texels: &[u8]| {
                for row in 0..HEIGHT as usize {
                    let to = offset as usize + row * pitch as usize;
                    let from = row * ROW as usize;
                    now[to..to + half].copy_from_slice(&texels[from..from + half]);
                }
            };
            let blue = [0, 0, 255, 255].repeat(TEXELS / 4);
            let write_with =
                |cb: &CommandBuffer, writer: &str, turn: u8, now: &mut [u8]| match writer {
                    "a fill" => {
                        fill_with(cb, &buffer, turn);
                        now.fill(turn);
                    }
                    "a kernel" => {
                        let mut encoder =
                            (cb.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
                        ok(encoder.set_compute_pipeline_state(&kernel));
                        ok(encoder.set_buffer(Some(&buffer), 0, 0));
                        ok(encoder.dispatch_threads([WORDS as u32, 1, 1], [16, 1, 1]));
                        encoder.end_encoding();
                        for word in now[..WORDS * 4].as_chunks_mut::<4>().0 {
                            let stepped = u32::from_le_bytes(*word).wrapping_mul(2).wrapping_add(1);
                            *word = stepped.to_le_bytes();
                        }
                    }
                    "a blit into A" | "a blit into the row past" => {
                        let (texture, offset) = &over[usize::from(writer != "a blit into A") * 2];
                        let mut encoder = cb.blit_command_encoder().expect("an encoder");
                        let at = TexturePlace::default();
                        ok(encoder.copy_from_texture(
                            &source,
                            at,
                            [WIDTH / 2, HEIGHT, 1],
                            texture,
                            at,
                        ));
                        encoder.end_encoding();
                        lay_half(now, *offset, &texels(0x35));
                    }
                    _ => {
                        let (texture, offset) = &over[1];
                        let pass = draw::pass_of(texture, LoadAction::Load);
                        let mut encoder = (cb.render_command_encoder(&pass))
                            .unwrap_or_else(|e| panic!("{name}: {e}"));
                        ok(encoder.set_render_pipeline_state(&drawing));
                        ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                        ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                        encoder.set_scissor_rect(ScissorRect {
                            x: 0,
                            y: 0,
                            width: u64::from(WIDTH / 2),
                            height: u64::from(HEIGHT),
                        });
                        ok(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
                        encoder.end_encoding();
                        lay_half(now, *offset, &blue);
                    }
                };
            let read_with = |cb: &CommandBuffer, reader: usize| match reader {
                0 => blit(cb, &over[1].0, &seen),
                1 => {
                    let mut encoder = (cb.render_command_encoder(&draw::pass(&sampled, None)))
                        .unwrap_or_else(|e| panic!("{name}: {e}"));
                    ok(encoder.set_render_pipeline_state(&sampling));
                    ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                    ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                    ok(encoder.set_fragment_texture(Some(&over[2].0), 0));
                    ok(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
                    encoder.end_encoding();
                }
                _ => {
                    let mut encoder = cb.blit_command_encoder().expect("an encoder");
                    let layout = BufferLayout {
                        offset: 0,
                        bytes_per_row: pitch,
                        bytes_per_image: 0,
                    };
                    let at = TexturePlace::default();
                    ok(encoder.copy_from_buffer(&buffer, layout, [WIDTH, HEIGHT, 1], &laid, at));
                    encoder.end_encoding();
                }
            };
            let event = device.new_shared_event().expect("a shared event");
            let writers = [
                "a fill",
                "a kernel",
                "a blit into A",
                "a blit into the row past",
                "a pass over B",
            ];
            let (mut value, mut lost) = (0, Vec::new());
            let mut now = vec![0; LEN as usize];
            let before = copies(&device);
            for first in writers {
                for second in writers {
                    for (split, turned) in (0..4).flat_map(|s| (0..3).map(move |t| (s, t))) {
                        if value == 0 || lost.last().is_some_and(|&(at, _)| at == value) {
                            now = (0..LEN).map(|i| (i % 241) as u8).collect();
                            write(&buffer, &now);
                            ok(buffer.did_modify_range(0, LEN));
                            run(name, &queue, |cb| {
                                over.iter().for_each(|(t, _)| blit(cb, t, &seen))
                            });
                        }
                        value += 1;
                        let mut cb = queue.command_buffer().expect("a command buffer");
                        ok(cb.encode_wait_for_event(event.as_event(), value));
                        for (at, writer) in [first, second].into_iter().enumerate() {
                            write_with(&cb, writer, (value as u8) ^ (at as u8) << 7, &mut now);
                            if split >> at & 1 == 1 {
                                let next = queue.command_buffer().expect("a command buffer");
                                ok(cb.commit());
                                cb = next;
                            }
                        }
                        (0..3).for_each(|reader| read_with(&cb, (reader + turned) % 3));
                        let mut encoder = cb.blit_command_encoder().expect("an encoder");
                        ok(encoder.synchronize_resource(Resource::Buffer(&buffer)));
                        encoder.end_encoding();
                        ok(cb.commit());
                        event.set_signaled_value(value);
                        finished(name, &cb);
                        assert_eq!(cb.error(), None, "{name}");
                        let texel = &now[pitch as usize..][..2];
                        let right = [
                            image(name, &seen) == rows(&now, 0, pitch),
                            (draw::read(&sampled, 4).chunks(4))
                                .all(|p| p == [texel[0], texel[1], 255, 255]),
                            image(name, &laid) == rows(&now, 0, pitch),
                            bytes_of(&buffer) == now,
                        ];
                        if right != [true; 4] {
                            lost.push((
                                value,
                                format!(
                                    "{first}, {second}, split {split:02b}, reads from {turned}: \
                                     texture, sample, rows, buffer: {right:?}"
                                ),
                            ));
                        }
                    }
                }
            }
            println!(
                "over managed in turn: {name}: {value} programs, {} wrong, {} copies",
                lost.len(),
                copies(&device) - before
            );
            assert!(
                lost.is_empty(),
                "{name}: {} of {value} wrong: {:#?}",
                lost.len(),
                lost.iter().take(40).collect::<Vec<_>>()
            );
            drop((over, buffer, source, seen, laid, sampled, positions, colors));
            drop((buffers, kernel, drawing, sampling, event, queue));
            (device.release_block(cpu)).unwrap_or_else(|e| panic!("{name}: {e}"));
        });
    }

    /// What the copies between a Managed buffer and a texture over its device copy in an image of
    /// its own cost, over 20 frames each held by an event: a frame that samples the texture copies
    /// nothing, as does one that writes another Managed buffer beside it; one that writes the
    /// buffer whole and then samples the texture takes one copy, in one command buffer or in two
    /// that go together, with no submission more for it. The two are untimed, on a queue of their own:
    /// a queue sends timed ones one by one where each runs long, which a device's load decides.
    #[test]
    fn every_device_takes_a_managed_buffer_s_write_into_the_texture_over_it_once_a_frame() {
        let sampling = draw::descriptor(
            &draw::examples(),
            "first_texel_fragment",
            PixelFormat::RGBA8Unorm,
        );
        each_device_in_both_forms(|name, _, device| {
            if device.core().unified_memory() {
                other_form(name, "unified memory: no copy of a Managed buffer");
                return;
            }
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let [buffer, other] = [0, LEN].map(|offset| {
                (crate::tests::managed::on_device::new_managed(&device, cpu.id, offset, LEN, 0))
                    .unwrap_or_else(|e| panic!("{name}: {e}"))
            });
            (device.grant_indices(IndexClass::Texture, 4096, 1)).expect("a grant");
            let mut d = descriptor();
            d.usage |= TextureUsage::SHADER_READ;
            let texture = (buffer.new_texture(&d, Some(4096), 0, pitch(&device)))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(texture.managed_over().is_some(), "{name}: its own image");
            let sampling = draw::state(name, &device, &sampling);
            let mut buffers = draw::Buffers::new(&device);
            let (positions, colors) = draw::vertices(&device, &mut buffers);
            let color = draw::target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(8).expect("a queue");
            let sample = |cb: &CommandBuffer| {
                let mut encoder = (cb.render_command_encoder(&draw::pass(&color, None)))
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
                ok(encoder.set_render_pipeline_state(&sampling));
                ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                ok(encoder.set_fragment_texture(Some(&texture), 0));
                for _ in 0..4 {
                    ok(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
                }
                encoder.end_encoding();
            };
            run(name, &queue, |cb| fill_with(cb, &buffer, 0x11));
            run(name, &queue, sample);
            let event = device.new_shared_event().expect("a shared event");
            let mut value = 0;
            const FRAMES: u64 = 20;
            let (mut alone, mut wrong) = (None, Vec::new());
            for (program, copied) in [
                ("samples alone", 0),
                ("writes another buffer and samples", 0),
                ("writes and samples", 1),
                ("writes, and samples in the next command buffer", 1),
            ] {
                let mut right = true;
                let start = device.counters().metrics();
                for _ in 0..FRAMES {
                    value += 1;
                    let byte = value as u8 | 0x80;
                    let split = program.ends_with("the next command buffer");
                    let pair = split.then(|| device.new_command_queue(2).expect("a queue"));
                    let command_buffer = || match &pair {
                        Some(pair) => pair.untimed_command_buffer(),
                        None => queue.command_buffer(),
                    };
                    let mut cb = command_buffer().expect("a command buffer");
                    ok(cb.encode_wait_for_event(event.as_event(), value));
                    match program {
                        "samples alone" => {}
                        "writes another buffer and samples" => fill_with(&cb, &other, byte),
                        _ => fill_with(&cb, &buffer, byte),
                    }
                    if split {
                        let next = command_buffer().expect("a command buffer");
                        ok(cb.commit());
                        cb = next;
                    }
                    sample(&cb);
                    ok(cb.commit());
                    event.set_signaled_value(value);
                    finished(name, &cb);
                    let byte = if copied == 0 { 0x11 } else { byte };
                    right &= (draw::read(&color, 4).chunks(4)).all(|p| p == [byte, byte, 255, 255]);
                }
                let end = device.counters().metrics();
                let submissions = end.submissions - start.submissions;
                let took = end.over_copies - start.over_copies;
                println!(
                    "over managed {FRAMES} frames: {name}: {program}: {took} copies, {submissions} \
                     submissions, {} barriers, {} passes, right {right}",
                    end.barriers - start.barriers,
                    end.passes - start.passes,
                );
                let alike = *alone.get_or_insert(submissions) == submissions;
                if (took, alike, right) != (copied * FRAMES, true, true) {
                    wrong.push((program, took, submissions, right));
                }
            }
            assert!(
                wrong.is_empty(),
                "{name}: (program, copies, submissions, texels right): {wrong:?}"
            );
            drop((texture, buffer, other, color, positions, colors, buffers));
            drop((sampling, event, queue));
            (device.release_block(cpu)).unwrap_or_else(|e| panic!("{name}: {e}"));
        });
    }

    /// Two textures over the same bytes of a Managed buffer's device copy: A in place, at the
    /// device's own pitch, and B in an image of its own, one alignment past it. After a command
    /// buffer that writes A (a blit, a kernel, a pass that clears it), a blit out of B takes one
    /// copy in and reads the written bytes; after a blit wrote B, a command buffer that reads A (a
    /// blit out of it, a draw that samples it, a pass that loads it) takes one copy back first and
    /// reads B's. Where no linear image holds A at its pitch, the device says so and is left out.
    #[test]
    fn every_device_copies_a_texture_over_a_managed_buffer_beside_one_in_place() {
        let bitcode = llvm_assemble_text(FILL);
        let examples = draw::examples();
        let sampling = draw::descriptor(&examples, "first_texel_fragment", PixelFormat::RGBA8Unorm);
        let library = Library::from_air(&bitcode).expect("the library");
        let function = library.function("fill").expect("the kernel");
        let kernel = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        each_device_in_both_forms(|name, _, device| {
            if device.core().unified_memory() {
                other_form(name, "unified memory: no copy of a Managed buffer");
                return;
            }
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let align = (device.minimum_linear_texture_alignment(PixelFormat::RGBA8Unorm))
                .expect("an alignment");
            let (own, past) = (ROW.next_multiple_of(align), pitch(&device));
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let buffer =
                (crate::tests::managed::on_device::new_managed(&device, cpu.id, 0, LEN, 0))
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
            // What the device copy holds.
            let mut side: Vec<u8> = (0..LEN).map(|i| (i % 241) as u8).collect();
            write(&buffer, &side);
            ok(buffer.did_modify_range(0, LEN));
            (device.grant_indices(IndexClass::Texture, 4096, 2)).expect("a grant");
            let mut d = descriptor();
            d.usage |= TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
            let [a, b] = [(4096, own), (4097, past)].map(|(index, pitch)| {
                (buffer.new_texture(&d, Some(index), 0, pitch))
                    .unwrap_or_else(|e| panic!("{name}: {e}"))
            });
            assert!(
                b.managed_over().is_some(),
                "{name}: B in an image of its own"
            );
            if a.managed_in_place().is_none() {
                skipped(name, "no linear image at the device's pitch");
                return;
            }
            let fill = (device
                .new_compute_pipeline_state(&kernel, crate::tests::no_constexpr_samplers))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
            let sampling = draw::state(name, &device, &sampling);
            let mut buffers = draw::Buffers::new(&device);
            let (positions, colors) = draw::vertices(&device, &mut buffers);
            let color = draw::target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let scratch = plain(name, &device, &texels(0));
            // The first copy in, owed from the making, taken.
            run(name, &queue, |cb| blit(cb, &b, &scratch));
            let source = plain(name, &device, &texels(0x35));
            let over_a = |cb: &CommandBuffer, load: LoadAction| {
                let mut pass = RenderPassDescriptor::default();
                let attachment = &mut pass.color_attachments[0];
                attachment.texture = Some(a.clone());
                attachment.load_action = load;
                attachment.store_action = StoreAction::Store;
                attachment.clear_color = ClearColor {
                    red: 1.0,
                    green: 0.0,
                    blue: 1.0,
                    alpha: 1.0,
                };
                (cb.render_command_encoder(&pass))
                    .unwrap_or_else(|e| panic!("{name}: {e}"))
                    .end_encoding();
            };
            // Each step: what it was, its copies, and whether the texels read are the last written.
            let mut steps = Vec::new();
            for writer in ["a blit into A", "a kernel's write of A", "a clear of A"] {
                run(name, &queue, |cb| match writer {
                    "a blit into A" => blit(cb, &source, &a),
                    "a clear of A" => over_a(cb, LoadAction::Clear),
                    _ => {
                        let mut encoder =
                            (cb.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
                        ok(encoder.set_compute_pipeline_state(&fill));
                        ok(encoder.set_texture(Some(&a), 0));
                        ok(encoder.dispatch_threads([WIDTH, HEIGHT, 1], [WIDTH, HEIGHT, 1]));
                        encoder.end_encoding();
                    }
                });
                let written = match writer {
                    "a blit into A" => texels(0x35),
                    "a clear of A" => [255, 0, 255, 255].repeat(TEXELS / 4),
                    _ => [51, 102, 153, 204].repeat(TEXELS / 4),
                };
                lay(&mut side, &written, 0, own);
                let before = copies(&device);
                run(name, &queue, |cb| blit(cb, &b, &scratch));
                let took = copies(&device) - before;
                steps.push((writer, took, image(name, &scratch) == rows(&side, 0, past)));
            }
            for (reader, value) in [("a blit", 0x5A_u8), ("a draw", 0x6B), ("a pass", 0x7C)] {
                let texels = vec![value; TEXELS];
                let source = plain(name, &device, &texels);
                run(name, &queue, |cb| blit(cb, &source, &b));
                lay(&mut side, &texels, 0, past);
                let before = copies(&device);
                run(name, &queue, |cb| match reader {
                    "a blit" => blit(cb, &a, &scratch),
                    "a pass" => over_a(cb, LoadAction::Load),
                    _ => {
                        let mut encoder = (cb.render_command_encoder(&draw::pass(&color, None)))
                            .unwrap_or_else(|e| panic!("{name}: {e}"));
                        ok(encoder.set_render_pipeline_state(&sampling));
                        ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                        ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                        ok(encoder.set_fragment_texture(Some(&a), 0));
                        ok(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
                        encoder.end_encoding();
                    }
                });
                let took = copies(&device) - before;
                let read = match reader {
                    // The first texel plus the draw's blue.
                    "a draw" => {
                        (draw::read(&color, 4).chunks(4)).all(|p| p == [value, value, 255, 255])
                    }
                    _ => {
                        if reader == "a pass" {
                            run(name, &queue, |cb| blit(cb, &a, &scratch));
                        }
                        image(name, &scratch) == rows(&side, 0, own)
                    }
                };
                steps.push((reader, took, read));
            }
            println!("over managed in place: {name}: {steps:?}");
            let wrong: Vec<_> = (steps.iter())
                .filter(|&&(_, copies, read)| (copies, read) != (1, true))
                .collect();
            assert!(
                wrong.is_empty(),
                "{name}: (step, copies, texels): {wrong:?}"
            );
            drop((
                a, b, scratch, source, buffer, color, positions, colors, buffers,
            ));
            drop((fill, sampling, queue));
            (device.release_block(cpu)).unwrap_or_else(|e| panic!("{name}: {e}"));
        });
    }

    /// Two kernels over the argument buffer at buffer 0, whose one member is a `device uint *`:
    /// `declared_store`'s thread `i` stores `i` times 16843009 (each byte `i`) at `p[i]`;
    /// `declared_load`'s stores `p[i]` at `out[i]` (buffer 1).
    pub(crate) const DECLARED: &str = r#"; Owned synthetic kernels.
source_filename = "declared.metal"

%struct.Held = type { ptr addrspace(1) }

define void @declared_store(ptr addrspace(2) %held, i32 %i) {
entry:
  %pp = getelementptr inbounds %struct.Held, ptr addrspace(2) %held, i64 0, i32 0
  %p = load ptr addrspace(1), ptr addrspace(2) %pp, align 8
  %w = zext i32 %i to i64
  %at = getelementptr inbounds i32, ptr addrspace(1) %p, i64 %w
  %v = mul i32 %i, 16843009
  store i32 %v, ptr addrspace(1) %at, align 4
  ret void
}

define void @declared_load(ptr addrspace(2) %held, ptr addrspace(1) %out, i32 %i) {
entry:
  %pp = getelementptr inbounds %struct.Held, ptr addrspace(2) %held, i64 0, i32 0
  %p = load ptr addrspace(1), ptr addrspace(2) %pp, align 8
  %w = zext i32 %i to i64
  %at = getelementptr inbounds i32, ptr addrspace(1) %p, i64 %w
  %v = load i32, ptr addrspace(1) %at, align 4
  %to = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %w
  store i32 %v, ptr addrspace(1) %to, align 4
  ret void
}

!air.kernel = !{!0, !1}
!0 = !{ptr @declared_store, !2, !3}
!1 = !{ptr @declared_load, !2, !4}
!2 = !{}
!3 = !{!5, !9}
!4 = !{!5, !8, !10}
!5 = !{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !6, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"Held", !"air.arg_name", !"held"}
!6 = !{i32 0, i32 8, i32 0, !"uint", !"p", !"air.indirect_argument", !7}
!7 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"p"}
!8 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!9 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"i"}
!10 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"i"}
"#;

    /// A texture T over a Managed buffer M's device copy in an image of its own, and M, each
    /// reached through an argument buffer and declared with `use_resource`. T written by a kernel
    /// (`argument_write`) and by a draw's fragment function (`argument_write_fragment`): M's next
    /// synchronize puts T's texels in the consumer's bytes. M written by a kernel: T's next use
    /// reads its words. T written by a blit and M read by a kernel after it in the command buffer:
    /// the kernel reads the blit's texels. T and M both declared read and written, and a kernel
    /// that stores through a pointer alone: M's words stand, and T takes them.
    #[test]
    fn every_device_keeps_a_managed_buffer_and_its_texture_alike_where_both_are_declared() {
        let library =
            |text: &str| Library::from_air(&llvm_assemble_text(text)).expect("the library");
        let (words, images, fragment, examples) = (
            library(DECLARED),
            library(ARGUMENT_KERNELS),
            library(ARGUMENT_FRAGMENT),
            draw::examples(),
        );
        let mut writing = RenderPipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(examples.function("colored_vertex").expect("the function")),
        ));
        writing.fragment = Some(StageSource::Function(FunctionDescriptor::new(
            (fragment.function("argument_write_fragment")).expect("the function"),
        )));
        writing.color_attachments[0] =
            Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        each_device_in_both_forms(|name, _, device| {
            if device.core().unified_memory() {
                other_form(name, "unified memory: no copy of a Managed buffer");
                return;
            }
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let kernel = |library: &Library, entry: &str| {
                let function = library.function(entry).expect("the kernel");
                let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                    FunctionDescriptor::new(function),
                ));
                (device
                    .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers))
                .unwrap_or_else(|e| panic!("{name}: {entry}: {e}"))
            };
            let (store, load) = (
                kernel(&words, "declared_store"),
                kernel(&words, "declared_load"),
            );
            let write_texels = kernel(&images, "argument_write");
            let writing = draw::state(name, &device, &writing);
            let pitch = pitch(&device);
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let m = (crate::tests::managed::on_device::new_managed(&device, cpu.id, 0, LEN, 0))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            write(&m, &[0x11; LEN as usize]);
            ok(m.did_modify_range(0, LEN));
            (device.grant_indices(IndexClass::Texture, 4096, 1)).expect("a grant");
            let mut d = descriptor();
            d.usage |= TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
            let t =
                (m.new_texture(&d, Some(4096), 0, pitch)).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(t.managed_over().is_some(), "{name}: over the device copy");
            let mut buffers = draw::Buffers::new(&device);
            let (positions, colors) = draw::vertices(&device, &mut buffers);
            let to_t = buffers.of(&device, &[0; 8]);
            place_id(&to_t, &t);
            let to_m = buffers.of(&device, &m.gpu_address().to_le_bytes());
            let out = buffers.of(&device, &[0; ROW as usize]);
            let color = draw::target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let scratch = plain(name, &device, &texels(0));
            let texels_of_t = || {
                run(name, &queue, |cb| blit(cb, &t, &scratch));
                image(name, &scratch)
            };
            let bytes_of_m = || {
                run(name, &queue, |cb| {
                    let mut encoder = cb.blit_command_encoder().expect("an encoder");
                    ok(encoder.synchronize_resource(Resource::Buffer(&m)));
                    encoder.end_encoding();
                });
                rows(&bytes_of(&m), 0, pitch)
            };
            // One dispatch of `state` over `grid` with `argument` at buffer 0, `out` at buffer 1 and
            // `declared` declared.
            let dispatch = |cb: &CommandBuffer,
                            (state, argument): (&ComputePipelineState, &Buffer),
                            grid: [u32; 3],
                            declared: &[(Resource<'_>, ResourceUsage)]| {
                let mut encoder =
                    (cb.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
                ok(encoder.set_compute_pipeline_state(state));
                ok(encoder.set_buffer(Some(argument), 0, 0));
                ok(encoder.set_buffer(Some(&out), 0, 1));
                for &(resource, usage) in declared {
                    ok(encoder.use_resource(resource, usage));
                }
                ok(encoder.dispatch_threads(grid, [grid[0], 1, 1]));
                encoder.end_encoding();
            };
            let (image_grid, row_grid) = ([WIDTH, HEIGHT, 1], [WIDTH, 1, 1]);
            let (read, write) = (ResourceUsage::READ, ResourceUsage::WRITE);
            // The first copy in, of the consumer's bytes.
            assert_eq!(texels_of_t(), [0x11; TEXELS], "{name}: T's first bytes");
            let mut wrong = Vec::new();
            let mut check = |what: &str, right: bool| {
                println!("over managed declared: {name}: {what}: {right}");
                if !right {
                    wrong.push(what.to_owned());
                }
            };

            run(name, &queue, |cb| {
                let declared = [(Resource::Texture(&t), write)];
                dispatch(cb, (&write_texels, &to_t), image_grid, &declared);
            });
            let bytes = bytes_of_m();
            check(
                "a kernel's write of T, in M",
                bytes == texels_of_t() && bytes != [0x11; TEXELS],
            );

            let source = plain(name, &device, &texels(0x5A));
            run(name, &queue, |cb| blit(cb, &source, &t));
            run(name, &queue, |cb| {
                let mut encoder = (cb.render_command_encoder(&draw::pass(&color, None)))
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
                ok(encoder.use_resource(Resource::Texture(&t), write));
                ok(encoder.set_render_pipeline_state(&writing));
                ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                ok(encoder.set_fragment_buffer(Some(&to_t), 0, 0));
                ok(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
                encoder.end_encoding();
            });
            let mut want = texels(0x5A);
            want[..4].copy_from_slice(&[255, 0, 255, 255]);
            check("a draw's write of T, in M", bytes_of_m() == want);

            run(name, &queue, |cb| {
                let declared = [(Resource::Buffer(&m), write)];
                dispatch(cb, (&store, &to_m), row_grid, &declared);
            });
            let stored: Vec<u8> = (0..WIDTH as u8).flat_map(|i| [i; 4]).collect();
            want[..ROW as usize].copy_from_slice(&stored);
            check("a kernel's write of M, in T", texels_of_t() == want);

            let source = plain(name, &device, &texels(0x6B));
            run(name, &queue, |cb| {
                blit(cb, &source, &t);
                let declared = [(Resource::Buffer(&m), read)];
                dispatch(cb, (&load, &to_m), row_grid, &declared);
            });
            check(
                "a blit's write of T, read in M by a kernel after it",
                bytes_of(&out) == texels(0x6B)[..ROW as usize],
            );

            run(name, &queue, |cb| {
                let both = read | write;
                let declared = [(Resource::Texture(&t), both), (Resource::Buffer(&m), both)];
                dispatch(cb, (&store, &to_m), row_grid, &declared);
            });
            let mut want = texels(0x6B);
            want[..ROW as usize].copy_from_slice(&stored);
            check(
                "a store into M with T declared written too",
                texels_of_t() == want && bytes_of_m() == want,
            );
            assert!(wrong.is_empty(), "{name}: {wrong:?}");
            drop((t, m, source, scratch, color, to_t, to_m, out));
            drop((
                positions,
                colors,
                buffers,
                store,
                load,
                write_texels,
                writing,
                queue,
            ));
            (device.release_block(cpu)).unwrap_or_else(|e| panic!("{name}: {e}"));
        });
    }

    /// A blit of heap texture B into a Managed buffer, B placed over the bytes of A, which an earlier
    /// command of the command buffer reads: B's check ends the segment, and the blit goes in the
    /// next. The first segment fills a Shared buffer the second samples a texture over, so it goes
    /// in a submission of its own (`Metrics::submissions` 2). The command buffer uses T, over the
    /// Managed buffer's device copy in an image of its own, after the blit, so the second submission
    /// takes the copy T owes. T owes its copy in for the blit itself, not for the segment before it:
    /// the next command buffer reads the buffer's bytes in it.
    #[test]
    fn every_device_owes_a_copy_in_for_a_blit_whose_heap_check_ends_the_segment_before_it() {
        each_device_in_both_forms(|name, _, device| {
            if device.core().unified_memory() {
                other_form(name, "unified memory: no copy of a Managed buffer");
                return;
            }
            let pitch = pitch(&device);
            let block = |class, len| {
                (device.take_block(class, len)).unwrap_or_else(|e| panic!("{name}: {e}"))
            };
            let (cpu, shared, out) = (
                block(MemoryClass::Shared, 1),
                block(MemoryClass::Shared, 1),
                block(MemoryClass::Shared, 1),
            );
            let private = block(MemoryClass::Private, MemoryClass::Private.block_len());
            let managed =
                (crate::tests::managed::on_device::new_managed(&device, cpu.id, 0, LEN, 0))
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
            let [filled, read] = [&shared, &out].map(|block| {
                (device.new_buffer(block.id, 0, LEN, Some(0)))
                    .unwrap_or_else(|e| panic!("{name}: {e}"))
            });
            write(&filled, &[0; LEN as usize]);
            write(&managed, &[0x11; LEN as usize]);
            (managed.did_modify_range(0, LEN)).unwrap_or_else(|e| panic!("{name}: {e}"));
            (device.grant_indices(IndexClass::Texture, 4096, 4)).expect("a grant");
            let [t, s] = [(&managed, 4096), (&filled, 4097)].map(|(buffer, index)| {
                (buffer.new_texture(&descriptor(), Some(index), 0, pitch))
                    .unwrap_or_else(|e| panic!("{name}: {e}"))
            });
            assert!(t.managed_over().is_some(), "{name}: T over the device copy");
            assert!(
                s.copied_over().is_some(),
                "{name}: S in an image of its own"
            );
            let heap = HeapRange {
                block: private.id,
                offset: 0,
                len: MemoryClass::Private.block_len(),
            };
            let mut d = descriptor();
            d.storage_mode = StorageMode::Private;
            let [a, b] = [4098, 4099].map(|index| {
                (device.new_heap_texture(&d, Some(index), heap, 0))
                    .unwrap_or_else(|e| panic!("{name}: {e}"))
            });
            let source = plain(name, &device, &texels(0x5A));
            let scratch = plain(name, &device, &texels(0));
            let queue = device.new_command_queue(4).expect("a queue");
            // A's texels, and the copies in T and S owe from their making.
            run(name, &queue, |cb| {
                blit(cb, &source, &a);
                blit(cb, &t, &scratch);
                blit(cb, &s, &scratch);
            });
            assert_eq!(image(name, &scratch), vec![0; TEXELS], "{name}: S's bytes");
            let submissions = || device.counters().metrics().submissions;
            let before = submissions();
            run(name, &queue, |cb| {
                let mut encoder = cb.blit_command_encoder().expect("an encoder");
                (encoder.fill_buffer(&filled, 0..LEN, 0x33)).expect("a fill");
                encoder.end_encoding();
                blit(cb, &a, &scratch);
                let mut encoder = cb.blit_command_encoder().expect("an encoder");
                let layout = BufferLayout {
                    offset: 0,
                    bytes_per_row: pitch,
                    bytes_per_image: 0,
                };
                (encoder.copy_from_texture_to_buffer(
                    &b,
                    TexturePlace::default(),
                    [WIDTH, HEIGHT, 1],
                    &managed,
                    layout,
                ))
                .expect("a copy");
                encoder.end_encoding();
                assert_eq!(cb.alias_checks_for_test(), [0, 1], "{name}: B's check");
                blit(cb, &s, &scratch);
                blit(cb, &t, &scratch);
            });
            let took = submissions() - before;
            run(name, &queue, |cb| {
                blit(cb, &t, &scratch);
                let mut encoder = cb.blit_command_encoder().expect("an encoder");
                (encoder.copy_from_buffer_to_buffer(&managed, 0, &read, 0, LEN)).expect("a copy");
                encoder.end_encoding();
            });
            let (now, buffer) = (image(name, &scratch), rows(&bytes_of(&read), 0, pitch));
            let changed = buffer != [0x11; TEXELS];
            println!(
                "over managed split: {name}: {took} submissions, the buffer's bytes changed \
                 {changed}, T holds them {}",
                now == buffer
            );
            assert_eq!(took, 2, "{name}: the segments' submissions");
            assert_eq!(now, buffer, "{name}: the blit's bytes in T");
            drop((t, s, a, b, source, scratch, managed, filled, read, queue));
            for block in [cpu, shared, out, private] {
                (device.release_block(block)).unwrap_or_else(|e| panic!("{name}: {e}"));
            }
        });
    }

    /// The images a Managed buffer keeps for its released textures over its device copy stay
    /// bounded under a steady churn with no reader of the device copy: 200 rounds, each making a
    /// texture over a range of the buffer no other round's meets, writing it by a blit in a
    /// command buffer that runs to completion, and releasing it; on every second round the
    /// texture is released while the blit's segment waits unsubmitted behind an event wait, set
    /// after the release. An entry is kept only after a
    /// submitted write, and every submission takes the released ones' copies back, so after each
    /// round's release the buffer keeps the one released since the last submission
    /// (`Gauges::managed_overs_released` at most 1), and the device's live textures are the same
    /// at rounds 100 and 200, once the frees in flight have run. One more submission, which reads
    /// nothing of the buffer, makes the last one's copy back, counted in `Metrics::over_copies`,
    /// and keeps none. A texture written and released, then its buffer released before any
    /// submission, goes uncopied with the buffer. Each of the 201 releases owes a copy back
    /// (`Metrics::managed_over_releases`), and 200 copies are made for them
    /// (`Metrics::managed_over_release_copies`), none for the last.
    #[test]
    fn every_device_bounds_the_released_textures_a_managed_buffer_keeps() {
        each_device_in_both_forms(|name, _, device| {
            if device.core().unified_memory() {
                other_form(name, "unified memory: no copy of a Managed buffer");
                return;
            }
            const ROUNDS: u32 = 200;
            let pitch = pitch(&device);
            let stride = (pitch * u64::from(HEIGHT)).next_multiple_of(256);
            let len = stride * u64::from(ROUNDS);
            let cpu = (device.take_block(MemoryClass::Shared, len))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let buffer =
                (crate::tests::managed::on_device::new_managed(&device, cpu.id, 0, len, 0))
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
            (device.grant_indices(IndexClass::Texture, 4096, ROUNDS)).expect("a grant");
            let queue = device.new_command_queue(4).expect("a queue");
            let written = plain(name, &device, &texels(0x5A));
            let scratch = plain(name, &device, &texels(0));
            let event = device.new_shared_event().expect("a shared event");
            let textures = || device.counters().gauges().textures;
            let kept = || device.counters().gauges().managed_overs_released;
            let released = || {
                let m = device.counters().metrics();
                (m.managed_over_releases, m.managed_over_release_copies)
            };
            let start = released();
            let base = textures();
            let mut at = Vec::new();
            for round in 1..=ROUNDS {
                let offset = u64::from(round - 1) * stride;
                let texture =
                    (buffer.new_texture(&descriptor(), Some(4095 + round), offset, pitch))
                        .unwrap_or_else(|e| panic!("{name}: {e}"));
                assert!(
                    texture.managed_over().is_some(),
                    "{name}: over the device copy"
                );
                match round % 2 {
                    0 => {
                        let value = u64::from(round / 2);
                        let held = queue.command_buffer().expect("a command buffer");
                        (held.encode_wait_for_event(event.as_event(), value)).expect("a wait");
                        blit(&held, &written, &texture);
                        held.commit().expect("a commit");
                        drop(texture);
                        event.set_signaled_value(value);
                        finished(name, &held);
                        assert_eq!(held.error(), None, "{name}: round {round}");
                    }
                    _ => {
                        run(name, &queue, |cb| blit(cb, &written, &texture));
                        drop(texture);
                    }
                }
                assert!(
                    kept() <= 1,
                    "{name}: round {round}: {} released textures kept, past the one released \
                     since the last submission",
                    kept()
                );
                if round == 100 || round == ROUNDS {
                    // The frees of the images let go of so far run off the test's thread.
                    let deadline = Instant::now() + Duration::from_secs(10);
                    while textures() > base + 1 && Instant::now() < deadline {
                        thread::sleep(Duration::from_millis(1));
                    }
                    at.push(textures());
                }
            }
            println!("over managed released: {name}: live textures at rounds 100 and 200 {at:?}");
            assert_eq!(
                at[0], at[1],
                "{name}: the live textures at rounds 100 and 200"
            );
            assert!(
                at[1] <= base + 1,
                "{name}: {} live textures past the {base} before the rounds",
                at[1]
            );
            // The last one's copy back goes with a submission that reads nothing of the buffer.
            within("the last texture kept for its copy back", || kept() == 1);
            let before = copies(&device);
            run(name, &queue, |cb| blit(cb, &written, &scratch));
            assert_eq!(copies(&device) - before, 1, "{name}: the last copy back");
            assert_eq!(kept(), 0, "{name}: none kept once it went");
            // Released, then its buffer released first: it goes uncopied with the buffer.
            let texture = (buffer.new_texture(&descriptor(), Some(4096), 0, pitch))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            run(name, &queue, |cb| blit(cb, &written, &texture));
            drop(texture);
            assert_eq!(kept(), 1, "{name}: kept for its copy back");
            let before = copies(&device);
            drop(buffer);
            assert_eq!(kept(), 0, "{name}: dropped with its buffer");
            run(name, &queue, |cb| blit(cb, &written, &scratch));
            assert_eq!(copies(&device), before, "{name}: nothing copied back");
            let end = released();
            let counted = (end.0 - start.0, end.1 - start.1);
            println!(
                "over managed released: {name}: releases owing a copy back, copies {counted:?}"
            );
            assert_eq!(
                counted,
                (u64::from(ROUNDS) + 1, u64::from(ROUNDS)),
                "{name}: the releases owing a copy back, and the copies made for them"
            );
            drop((written, scratch, event, queue));
            (device.release_block(cpu)).unwrap_or_else(|e| panic!("{name}: {e}"));
        });
    }

    /// A texture over a Managed buffer's device copy in an image of its own, written by a blit
    /// of a committed command buffer whose segment waits unsubmitted behind an event wait, and
    /// released then: the segment holds the texture, so nothing is released while it waits,
    /// and a submission of another queue meanwhile copies nothing back. Once the event is set and
    /// the command buffer completed, the texture is released owing its copy back
    /// (`Gauges::managed_overs_released` 1), and of two submissions after, neither reading the
    /// buffer, the first makes that copy, once, and keeps none, and the image goes.
    #[test]
    fn every_device_takes_back_a_texture_released_while_its_write_waits_unsubmitted() {
        each_device_in_both_forms(|name, _, device| {
            if device.core().unified_memory() {
                other_form(name, "unified memory: no copy of a Managed buffer");
                return;
            }
            let pitch = pitch(&device);
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let buffer =
                (crate::tests::managed::on_device::new_managed(&device, cpu.id, 0, LEN, 0))
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
            (device.grant_indices(IndexClass::Texture, 4096, 1)).expect("a grant");
            let queue = device.new_command_queue(4).expect("a queue");
            let other = device.new_command_queue(4).expect("a queue");
            let written = plain(name, &device, &texels(0x7C));
            let (from, to) = (
                plain(name, &device, &texels(0x11)),
                plain(name, &device, &texels(0)),
            );
            let gauges = || device.counters().gauges();
            let kept = || gauges().managed_overs_released;
            let base = gauges().textures;
            let texture = (buffer.new_texture(&descriptor(), Some(4096), 0, pitch))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(
                texture.managed_over().is_some(),
                "{name}: over the device copy"
            );
            // Its first use copies it in.
            run(name, &queue, |cb| blit(cb, &texture, &to));
            let before = copies(&device);
            let event = device.new_shared_event().expect("a shared event");
            let held = queue.command_buffer().expect("a command buffer");
            (held.encode_wait_for_event(event.as_event(), 1)).expect("a wait");
            blit(&held, &written, &texture);
            held.commit().expect("a commit");
            within("the blit's segment held unsubmitted", || {
                gauges().unsubmitted_command_buffers == 1
            });
            drop(texture);
            run(name, &other, |cb| blit(cb, &from, &to));
            assert_eq!(kept(), 0, "{name}: nothing released while its write waits");
            assert_eq!(
                copies(&device),
                before,
                "{name}: nothing copied back while held"
            );
            event.set_signaled_value(1);
            finished(name, &held);
            assert_eq!(held.error(), None, "{name}");
            drop(held);
            within("the texture released for its copy back", || kept() == 1);
            for _ in 0..2 {
                run(name, &other, |cb| blit(cb, &from, &to));
            }
            assert_eq!(kept(), 0, "{name}: none kept after two submissions");
            assert_eq!(copies(&device) - before, 1, "{name}: its copy back, once");
            let deadline = Instant::now() + Duration::from_secs(10);
            while gauges().textures > base && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(1));
            }
            let after = gauges().textures;
            println!("over managed held: {name}: live textures {base} before, {after} after");
            assert_eq!(after, base, "{name}: the released texture's image freed");
            drop((written, from, to, event, buffer, queue, other));
            (device.release_block(cpu)).unwrap_or_else(|e| panic!("{name}: {e}"));
        });
    }

    /// A texture over a Managed buffer's device copy in an image of its own, written by a blit of
    /// a command buffer dropped uncommitted, then released while the buffer lives: the write
    /// never runs, so nothing is owed, nothing is copied back and the image goes.
    #[test]
    fn every_device_frees_a_released_texture_whose_writer_was_never_committed() {
        each_device_in_both_forms(|name, _, device| {
            if device.core().unified_memory() {
                other_form(name, "unified memory: no copy of a Managed buffer");
                return;
            }
            let pitch = pitch(&device);
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let buffer =
                (crate::tests::managed::on_device::new_managed(&device, cpu.id, 0, LEN, 0))
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
            (device.grant_indices(IndexClass::Texture, 4096, 1)).expect("a grant");
            let queue = device.new_command_queue(4).expect("a queue");
            let written = plain(name, &device, &texels(0x6B));
            let scratch = plain(name, &device, &texels(0));
            let texture = (buffer.new_texture(&descriptor(), Some(4096), 0, pitch))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(
                texture.managed_over().is_some(),
                "{name}: over the device copy"
            );
            // Its first use copies it in; the frees of what that left run first.
            run(name, &queue, |cb| blit(cb, &texture, &written));
            let (before, live) = (copies(&device), device.counters().gauges().textures);
            let uncommitted = queue.command_buffer().expect("a command buffer");
            blit(&uncommitted, &written, &texture);
            drop(uncommitted);
            drop(texture);
            let deadline = Instant::now() + Duration::from_secs(10);
            while device.counters().gauges().textures >= live && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(1));
            }
            let after = device.counters().gauges().textures;
            println!(
                "over managed uncommitted: {name}: live textures {live} before, {after} after"
            );
            assert_eq!(
                device.counters().gauges().managed_overs_released,
                0,
                "{name}: none kept"
            );
            assert!(
                after < live,
                "{name}: the released texture's image freed while its buffer lives"
            );
            run(name, &queue, |cb| blit(cb, &written, &scratch));
            assert_eq!(copies(&device), before, "{name}: nothing copied back");
            drop((written, scratch, buffer, queue));
            (device.release_block(cpu)).unwrap_or_else(|e| panic!("{name}: {e}"));
        });
    }

    /// A kernel that declares buffer 0 `device uint*` (read-write) and never touches it, and
    /// writes each thread's position into word `gid` of buffer 1.
    const UNTOUCHED: &str = "; Owned synthetic kernel.
source_filename = \"untouched.metal\"

define void @untouched(ptr addrspace(1) %b0, ptr addrspace(1) %b1, i32 %gid) {
entry:
  %w = zext i32 %gid to i64
  %p = getelementptr inbounds i32, ptr addrspace(1) %b1, i64 %w
  store i32 %gid, ptr addrspace(1) %p, align 4
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @untouched, !1, !2}
!1 = !{}
!2 = !{!10, !11, !12}
!10 = !{i32 0, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"b0\"}
!11 = !{i32 1, !\"air.buffer\", !\"air.location_index\", i32 1, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"b1\"}
!12 = !{i32 2, !\"air.thread_position_in_grid\", !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"gid\"}
";

    /// [`every_device_synchronizes_a_texture_over_a_managed_buffer`]'s kernel: writes
    /// `(0.2, 0.4, 0.6, 0.8)` at each texel of texture 0.
    pub(crate) const FILL: &str = "; Owned synthetic kernel.
source_filename = \"synchronized.metal\"

define void @fill(ptr addrspace(1) %t, <2 x i32> noundef %g) {
entry:
  tail call void @air.write_texture_2d.v4f32(ptr addrspace(1) %t, <2 x i32> %g, <4 x float> <float 0x3FC99999A0000000, float 0x3FD99999A0000000, float 0x3FE3333340000000, float 0x3FE99999A0000000>, i32 0, i32 2)
  ret void
}

declare void @air.write_texture_2d.v4f32(ptr addrspace(1), <2 x i32>, <4 x float>, i32, i32)

!air.kernel = !{!0}
!0 = !{ptr @fill, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !\"air.texture\", !\"air.location_index\", i32 0, i32 1, !\"air.write\", !\"air.arg_type_name\", !\"texture2d<float, write>\", !\"air.arg_name\", !\"t\"}
!4 = !{i32 1, !\"air.thread_position_in_grid\", !\"air.arg_type_name\", !\"uint2\", !\"air.arg_name\", !\"g\"}
";

    /// A `didModifyRange:` over the whole range of a texture over a Managed buffer's device copy in
    /// an image of its own, after a kernel wrote the texture, committed in a command buffer alone
    /// in its submission that reads the texture: the capture's copies overwrite every byte the
    /// texture's copy back would write before anything reads them, so the commit copies the
    /// texture in alone, and the texture shows the consumer's bytes. One over part of its range
    /// keeps the copy back, whose texels stand outside that part.
    #[test]
    fn every_device_copies_back_no_texels_a_modify_of_their_whole_range_overwrites() {
        let bitcode = llvm_assemble_text(FILL);
        let library = Library::from_air(&bitcode).expect("the library");
        let function = library.function("fill").expect("the kernel");
        let kernel = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        each_device_in_both_forms(|name, _, device| {
            if device.core().unified_memory() {
                other_form(name, "unified memory: no copy of a Managed buffer");
                return;
            }
            let fill = (device
                .new_compute_pipeline_state(&kernel, crate::tests::no_constexpr_samplers))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
            let pitch = pitch(&device);
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            (device.grant_indices(IndexClass::Texture, 4096, 1)).expect("a grant");
            let queue = device.new_command_queue(4).expect("a queue");
            let buffer =
                (crate::tests::managed::on_device::new_managed(&device, cpu.id, 0, LEN, 0))
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut want: Vec<u8> = (0..LEN).map(|i| (i % 241) as u8).collect();
            write(&buffer, &want);
            (buffer.did_modify_range(0, LEN)).unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut d = descriptor();
            d.usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
            let texture = (buffer.new_texture(&d, Some(4096), 0, pitch))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(
                texture.managed_over().is_some(),
                "{name}: an image of its own over the device copy"
            );
            let scratch = plain(name, &device, &texels(0));
            let written = || {
                run(name, &queue, |cb| {
                    let mut encoder =
                        (cb.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
                    encoder.set_compute_pipeline_state(&fill).expect("a state");
                    encoder.set_texture(Some(&texture), 0).expect("a texture");
                    (encoder.dispatch_threads([WIDTH, HEIGHT, 1], [WIDTH, HEIGHT, 1]))
                        .expect("a dispatch");
                    encoder.end_encoding();
                });
            };
            let committed = || {
                let before = copies(&device);
                run(name, &queue, |cb| blit(cb, &texture, &scratch));
                copies(&device) - before
            };
            committed();

            // The whole range: the texture shows the consumer's bytes.
            written();
            want = (0..LEN).map(|i| (i % 239) as u8).collect();
            write(&buffer, &want);
            (buffer.did_modify_range(0, LEN)).unwrap_or_else(|e| panic!("{name}: {e}"));
            let whole = committed();
            assert!(
                image(name, &scratch) == rows(&want, 0, pitch),
                "{name}: the consumer's bytes after a modify of the whole range"
            );

            // Part of its range, the second row's first 16 bytes: the kernel's texels around them.
            written();
            want[pitch as usize..pitch as usize + 16].fill(0xEE);
            write(&buffer, &want);
            (buffer.did_modify_range(pitch, 16)).unwrap_or_else(|e| panic!("{name}: {e}"));
            let part = committed();
            let mut expected = [51, 102, 153, 204].repeat(TEXELS / 4);
            expected[ROW as usize..ROW as usize + 16].fill(0xEE);
            assert!(
                image(name, &scratch) == expected,
                "{name}: the kernel's texels around a modify of part of the range"
            );
            println!(
                "modify over managed: {name}: copies at the commit after a kernel's write and a \
                 modify of the whole range {whole}, of part of it {part}"
            );
            assert_eq!(whole, 1, "{name}: the whole range: its copy in alone");
            assert_eq!(
                part, 2,
                "{name}: part of it: its copy back, then its copy in"
            );
            drop((texture, buffer));
            (device.release_block(cpu)).unwrap_or_else(|e| panic!("{name}: {e}"));
        });
    }

    /// A synchronize after a command wrote a texture over a Managed buffer's device copy puts the
    /// texels in the consumer's bytes, as Metal's does, the texture sharing the buffer's storage:
    /// in place, where the device's linear image takes the rows at the device's own pitch, and in
    /// an image of its own, at a pitch one alignment past it, whose copy back goes ahead of the
    /// synchronize's copy. Each buffer starts with host bytes the consumer names with
    /// `didModifyRange:`, which the writer's commit copies in ahead of its commands. The writer is
    /// a blit with the synchronize in the same encoder, or a kernel in one command buffer with the
    /// synchronize in the next, as a program that writes and then reads back does; what is
    /// synchronized is the texture or its buffer, the texture by its one slice and level in the
    /// blit's encoder, where a slice or a level it lacks is refused. The texture's synchronize copies its own bytes
    /// alone: after the kernel, the consumer's bytes past its last texel, written by the host once
    /// the kernel completed and not announced, stay as the host wrote them. The buffer's copies
    /// the whole device copy: the bytes around the texels are those the copy-in took.
    #[test]
    fn every_device_synchronizes_a_texture_over_a_managed_buffer() {
        let bitcode = llvm_assemble_text(FILL);
        let library = Library::from_air(&bitcode).expect("the library");
        let function = library.function("fill").expect("the kernel");
        let kernel = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        each_device_in_both_forms(|name, _, device| {
            if device.core().unified_memory() {
                other_form(name, "unified memory: no copy of a Managed buffer");
                return;
            }
            let fill = (device
                .new_compute_pipeline_state(&kernel, crate::tests::no_constexpr_samplers))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
            let align = (device.minimum_linear_texture_alignment(PixelFormat::RGBA8Unorm))
                .expect("an alignment");
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            (device.grant_indices(IndexClass::Texture, 4096, 8)).expect("a grant");
            let queue = device.new_command_queue(4).expect("a queue");
            let mut d = descriptor();
            d.usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
            let source = plain(name, &device, &texels(0x6B));
            let mut index = 4096;
            for pitch in [ROW.next_multiple_of(align), pitch(&device)] {
                for (by_kernel, of_texture) in
                    [(false, true), (true, true), (false, false), (true, false)]
                {
                    let buffer =
                        (crate::tests::managed::on_device::new_managed(&device, cpu.id, 0, LEN, 0))
                            .unwrap_or_else(|e| panic!("{name}: {e}"));
                    let mut want: Vec<u8> = (0..LEN).map(|i| (i % 241) as u8).collect();
                    write(&buffer, &want);
                    (buffer.did_modify_range(0, LEN)).unwrap_or_else(|e| panic!("{name}: {e}"));
                    let texture = (buffer.new_texture(&d, Some(index), 0, pitch))
                        .unwrap_or_else(|e| panic!("{name}: {e}"));
                    index += 1;
                    let form = match texture.managed_over() {
                        Some(_) => "in an image of its own",
                        None => "in place",
                    };
                    let writer = if by_kernel { "a kernel" } else { "a blit" };
                    let synced = if of_texture {
                        "the texture"
                    } else {
                        "the buffer"
                    };
                    let what = format!(
                        "{name}: {form}, pitch {pitch}, written by {writer}, {synced} synchronized"
                    );
                    let resource = match of_texture {
                        true => Resource::Texture(&texture),
                        false => Resource::Buffer(&buffer),
                    };
                    let before = device.counters().metrics();
                    let expected = match by_kernel {
                        false => {
                            run(&what, &queue, |cb| {
                                let mut encoder = cb.blit_command_encoder().expect("an encoder");
                                let at = TexturePlace::default();
                                let size = [WIDTH, HEIGHT, 1];
                                (encoder.copy_from_texture(&source, at, size, &texture, at))
                                    .expect("a copy");
                                match of_texture {
                                    true => encoder.synchronize_texture(&texture, 0, 0),
                                    false => encoder.synchronize_resource(resource),
                                }
                                .expect("a synchronize");
                                for (slice, level) in [(1, 0), (0, 1)] {
                                    let refused =
                                        encoder.synchronize_texture(&texture, slice, level);
                                    assert!(
                                        matches!(
                                            refused,
                                            Err(Error::Refused(Refusal::TextureRegion { .. }))
                                        ),
                                        "{what}: slice {slice}, level {level}: {refused:?}"
                                    );
                                }
                                encoder.end_encoding();
                            });
                            texels(0x6B)
                        }
                        true => {
                            run(&what, &queue, |cb| {
                                let mut encoder = (cb
                                    .compute_command_encoder(DispatchType::Serial))
                                .expect("an encoder");
                                encoder.set_compute_pipeline_state(&fill).expect("a state");
                                encoder.set_texture(Some(&texture), 0).expect("a texture");
                                (encoder.dispatch_threads([WIDTH, HEIGHT, 1], [WIDTH, HEIGHT, 1]))
                                    .expect("a dispatch");
                                encoder.end_encoding();
                            });
                            if of_texture {
                                let end = (pitch * u64::from(HEIGHT - 1) + ROW) as usize;
                                want[end..].fill(0x5C);
                                write(&buffer, &want);
                            }
                            run(&what, &queue, |cb| {
                                let mut encoder = cb.blit_command_encoder().expect("an encoder");
                                (encoder.synchronize_resource(resource)).expect("a synchronize");
                                encoder.end_encoding();
                            });
                            [51, 102, 153, 204].repeat(TEXELS / 4)
                        }
                    };
                    let after = device.counters().metrics();
                    assert_eq!(
                        after.synchronizations - before.synchronizations,
                        1,
                        "{what}: one synchronize"
                    );
                    lay(&mut want, &expected, 0, pitch);
                    let held = bytes_of(&buffer);
                    assert!(
                        rows(&held, 0, pitch) == expected,
                        "{what}: the texels in the consumer's bytes"
                    );
                    assert!(held == want, "{what}: the bytes around the texels");
                    println!("synchronize over managed: {what}: as Metal's");
                }
            }
            (device.release_block(cpu)).unwrap_or_else(|e| panic!("{name}: {e}"));
        });
    }

    #[test]
    fn every_device_owes_no_copy_for_a_kernel_that_leaves_a_managed_buffer_untouched() {
        let bitcode = llvm_assemble_text(UNTOUCHED);
        let library = Library::from_air(&bitcode).expect("the library");
        let function = library.function("untouched").expect("the kernel");
        let kernel = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        each_device_in_both_forms(|name, _, device| {
            if device.core().unified_memory() {
                other_form(name, "unified memory: no copy of a Managed buffer");
                return;
            }
            let state = (device
                .new_compute_pipeline_state(&kernel, crate::tests::no_constexpr_samplers))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
            let pitch = pitch(&device);
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let buffer =
                (crate::tests::managed::on_device::new_managed(&device, cpu.id, 0, LEN, 0))
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
            // A colour render target takes an index.
            (device.grant_indices(IndexClass::Texture, 4096, 1)).expect("a grant");
            let texture = (buffer.new_texture(&descriptor(), Some(4096), 0, pitch))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(
                texture.managed_over().is_some(),
                "{name}: over the device copy"
            );
            let mut arena = Arena::new(&device);
            let out = arena.buffer();
            let scratch = plain(name, &device, &texels(0));
            let queue = device.new_command_queue(4).expect("a queue");
            let used = |what: &str, expected: u64| {
                let before = copies(&device);
                run(name, &queue, |cb| blit(cb, &texture, &scratch));
                assert_eq!(copies(&device) - before, expected, "{name}: {what}");
            };
            used("the first use", 1);
            run(name, &queue, |cb| {
                let mut encoder =
                    (cb.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
                encoder.set_compute_pipeline_state(&state).expect("a state");
                encoder.set_buffer(Some(&buffer), 0, 0).expect("a buffer");
                encoder.set_buffer(Some(&out), 0, 1).expect("a buffer");
                (encoder.dispatch_threads([WORDS as u32, 1, 1], [16, 1, 1])).expect("a dispatch");
                encoder.end_encoding();
            });
            let ran: Vec<u8> = (0..WORDS as u32).flat_map(u32::to_le_bytes).collect();
            assert!(bytes_of(&out)[..WORDS * 4] == ran, "{name}: the kernel ran");
            used("a use after the kernel that leaves the buffer", 0);
            drop((texture, scratch, buffer, out, arena, state, queue));
            (device.release_block(cpu)).unwrap_or_else(|e| panic!("{name}: {e}"));
        });
    }

    /// A Shared buffer of `LEN` bytes in a block of its own, and a texture of `usage` over it at
    /// index 4096, one alignment past the device's own pitch: an image of its own.
    pub(crate) fn copied(
        name: &str,
        device: &Device,
        usage: TextureUsage,
    ) -> (Block, Buffer, Texture) {
        (device.grant_indices(IndexClass::Texture, 4096, 1)).expect("a grant");
        copied_in_grant(name, device, usage)
    }

    /// [`copied`]'s three on a device that has granted index 4096 already: a grant lasts as long
    /// as the device, so a test that makes them more than once grants it once.
    fn copied_in_grant(
        name: &str,
        device: &Device,
        usage: TextureUsage,
    ) -> (Block, Buffer, Texture) {
        copied_at(name, device, (usage, false), 4096)
    }

    /// [`copied`]'s three, the texture at `index`, which the device has granted, over a Shared
    /// buffer or, `managed`, over a Managed buffer's device copy.
    pub(crate) fn copied_at(
        name: &str,
        device: &Device,
        (usage, managed): (TextureUsage, bool),
        index: u32,
    ) -> (Block, Buffer, Texture) {
        let (cpu, buffer, texture) = over_at(name, device, (usage, managed), index, pitch(device));
        let held = match managed {
            true => texture.managed_over().is_some(),
            false => texture.copied_over().is_some(),
        };
        assert!(held, "{name}: an image of its own");
        (cpu, buffer, texture)
    }

    /// A texture of `usage` at index `index` over the start of a buffer of [`LEN`] bytes, Managed
    /// where `managed`, its rows `pitch` bytes apart, lying as the device has it.
    pub(crate) fn over_at(
        name: &str,
        device: &Device,
        (usage, managed): (TextureUsage, bool),
        index: u32,
        pitch: u64,
    ) -> (Block, Buffer, Texture) {
        let cpu =
            (device.take_block(MemoryClass::Shared, 1)).unwrap_or_else(|e| panic!("{name}: {e}"));
        let buffer = match managed {
            true => crate::tests::managed::on_device::new_managed(device, cpu.id, 0, LEN, 0),
            false => device.new_buffer(cpu.id, 0, LEN, Some(0)),
        };
        let buffer = buffer.unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut d = descriptor();
        d.usage = usage;
        let texture = (buffer.new_texture(&d, Some(index), 0, pitch))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        (cpu, buffer, texture)
    }

    /// Records a fill of the whole of `buffer` with `byte`.
    pub(crate) fn fill_with(command_buffer: &CommandBuffer, buffer: &Buffer, byte: u8) {
        let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
        (encoder.fill_buffer(buffer, 0..buffer.length(), byte)).expect("a fill");
        encoder.end_encoding();
    }

    /// Disjoint fills of a Shared buffer share their barriers while a texture lives over another
    /// Shared buffer in an image of its own, and over the filled buffer itself, whose next use
    /// copies in once and reads every fill.
    #[test]
    fn every_device_shares_the_barriers_of_fills_beside_a_texture_over_a_buffer() {
        each_device(|name, _, device| {
            let (cpu, buffer, texture) = copied(name, &device, TextureUsage::RENDER_TARGET);
            let other = (device.new_buffer(cpu.id, LEN, LEN, Some(1)))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let scratch = plain(name, &device, &texels(0));
            let queue = device.new_command_queue(4).expect("a queue");
            let pitch = pitch(&device);
            // Three rows' starts, and the bytes between them left alone.
            let fills = [(0, 0x31), (pitch, 0x52), (2 * pitch, 0x73)];
            for (what, filled) in [("another buffer", &other), ("the texture's", &buffer)] {
                let mut want: Vec<u8> = (0..LEN).map(|i| (i % 249) as u8).collect();
                write(filled, &want);
                let metrics = device.counters().metrics();
                run(name, &queue, |cb| {
                    let mut encoder = cb.blit_command_encoder().expect("an encoder");
                    for (start, value) in fills {
                        (encoder.fill_buffer(filled, start..start + ROW, value)).expect("a fill");
                        want[start as usize..(start + ROW) as usize].fill(value);
                    }
                    encoder.end_encoding();
                });
                assert_eq!(
                    device.counters().metrics().blit_barriers - metrics.blit_barriers,
                    1,
                    "{name}: {what}: the barrier after the three fills"
                );
                assert!(bytes_of(filled) == want, "{name}: {what}: the bytes filled");
            }
            // The same three fills with other values, then a use of the texture, in one command
            // buffer.
            let mut want = bytes_of(&buffer);
            let before = copies(&device);
            run(name, &queue, |cb| {
                let mut encoder = cb.blit_command_encoder().expect("an encoder");
                for (start, value) in fills {
                    (encoder.fill_buffer(&buffer, start..start + ROW, !value)).expect("a fill");
                    want[start as usize..(start + ROW) as usize].fill(!value);
                }
                encoder.end_encoding();
                blit(cb, &texture, &scratch);
            });
            assert_eq!(copies(&device) - before, 1, "{name}: one copy in");
            assert!(
                image(name, &scratch) == rows(&want, 0, pitch),
                "{name}: the texture reads every fill"
            );
            drop((texture, scratch, buffer, other, queue));
            (device.release_block(cpu)).unwrap_or_else(|e| panic!("{name}: {e}"));
        });
    }

    /// A draw that binds a texture over a Shared buffer in an image of its own after a fill of
    /// the buffer copies it in at the draw and reads the filled texel; the next draw of the
    /// binding copies nothing. A dispatch that does not reach it after a fill copies nothing, and
    /// one that declares it (`use_resource`) copies it in at the dispatch.
    #[test]
    fn every_device_copies_in_a_texture_over_a_buffer_a_command_reaches_after_a_fill() {
        let library = draw::examples();
        let d = draw::descriptor(&library, "first_texel_fragment", PixelFormat::RGBA8Unorm);
        each_device(|name, _, device| {
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let state = draw::state(name, &device, &d);
            let (cpu, buffer, texture) = copied(name, &device, TextureUsage::SHADER_READ);
            let mut buffers = draw::Buffers::new(&device);
            let (positions, colors) = draw::vertices(&device, &mut buffers);
            let color = draw::target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            fill_with(&command_buffer, &buffer, 0xC3);
            let mut encoder = (command_buffer.render_command_encoder(&draw::pass(&color, None)))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            ok(encoder.set_render_pipeline_state(&state));
            ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            ok(encoder.set_fragment_texture(Some(&texture), 0));
            let before = copies(&device);
            ok(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            assert_eq!(
                copies(&device) - before,
                1,
                "{name}: in at the draw, after the fill"
            );
            ok(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            assert_eq!(
                copies(&device) - before,
                1,
                "{name}: nothing at the next draw"
            );
            encoder.end_encoding();
            ran(name, &command_buffer);
            // The first texel, 0xC3 a channel, plus the draws' blue.
            let pixels = draw::read(&color, 4);
            assert!(
                pixels
                    .chunks(4)
                    .all(|pixel| pixel == [0xC3, 0xC3, 0xFF, 0xFF]),
                "{name}: the filled texel read: {:?}",
                &pixels[..4]
            );

            let mut arena = Arena::new(&device);
            let words = arena.buffer();
            let kernel = step(&device);
            let command_buffer = queue.command_buffer().expect("a command buffer");
            fill_with(&command_buffer, &buffer, 0x3C);
            let mut encoder =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            ok(encoder.set_compute_pipeline_state(&kernel));
            ok(encoder.set_buffer(Some(&words), 0, 0));
            let before = copies(&device);
            ok(encoder.dispatch_threads([WORDS as u32, 1, 1], [16, 1, 1]));
            assert_eq!(
                copies(&device) - before,
                0,
                "{name}: nothing at a dispatch that does not reach it"
            );
            ok(encoder.use_resource(Resource::Texture(&texture), ResourceUsage::READ));
            ok(encoder.dispatch_threads([WORDS as u32, 1, 1], [16, 1, 1]));
            assert_eq!(
                copies(&device) - before,
                1,
                "{name}: in at the dispatch that declares it"
            );
            encoder.end_encoding();
            ran(name, &command_buffer);
            drop((
                texture, buffer, words, arena, kernel, positions, colors, buffers,
            ));
            drop((color, state, queue));
            (device.release_block(cpu)).unwrap_or_else(|e| panic!("{name}: {e}"));
        });
    }

    /// A draw that reaches a texture over a Shared buffer in an image of its own only through the
    /// render encoder's `use_resource` takes the texture's copies as a bound one does. Declared
    /// read after a fill of the buffer, it is copied in at the encoder's next draw, which does not
    /// bind it, and not again at the draw after; a draw before the declaration copies nothing.
    /// Declared written after a fill, it is copied in at the draw and back after it, counted, and
    /// the texel the draw's fragment function writes through its resource ID (an argument
    /// buffer's `texture2d<float, write>`) is in the buffer for the host once the command buffer
    /// completes, over the bytes the fill left.
    #[test]
    fn every_device_copies_a_texture_over_a_buffer_a_draw_declares() {
        let library = draw::examples();
        let fragment =
            Library::from_air(&llvm_assemble_text(ARGUMENT_FRAGMENT)).expect("the library");
        let plain = draw::descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let mut writing = RenderPipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(library.function("colored_vertex").expect("the function")),
        ));
        writing.fragment = Some(StageSource::Function(FunctionDescriptor::new(
            (fragment.function("argument_write_fragment")).expect("the function"),
        )));
        writing.color_attachments[0] =
            Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        each_device(|name, _, device| {
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let plain = draw::state(name, &device, &plain);
            let writing = draw::state(name, &device, &writing);
            let usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
            let (cpu, buffer, texture) = copied(name, &device, usage);
            let mut buffers = draw::Buffers::new(&device);
            let (positions, colors) = draw::vertices(&device, &mut buffers);
            let argument = buffers.of(&device, &[0; 8]);
            place_id(&argument, &texture);
            let color = draw::target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");

            let command_buffer = queue.command_buffer().expect("a command buffer");
            fill_with(&command_buffer, &buffer, 0xC3);
            let mut encoder = (command_buffer.render_command_encoder(&draw::pass(&color, None)))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            ok(encoder.set_render_pipeline_state(&plain));
            ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            let before = copies(&device);
            ok(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            assert_eq!(
                copies(&device) - before,
                0,
                "{name}: nothing at a draw before the declaration"
            );
            ok(encoder.use_resource(Resource::Texture(&texture), ResourceUsage::READ));
            ok(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            assert_eq!(
                copies(&device) - before,
                1,
                "{name}: in at the draw after the declaration"
            );
            ok(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            assert_eq!(
                copies(&device) - before,
                1,
                "{name}: nothing at the next draw"
            );
            encoder.end_encoding();
            ran(name, &command_buffer);

            let command_buffer = queue.command_buffer().expect("a command buffer");
            fill_with(&command_buffer, &buffer, 0x11);
            let mut encoder = (command_buffer.render_command_encoder(&draw::pass(&color, None)))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            ok(encoder.use_resource(Resource::Texture(&texture), ResourceUsage::WRITE));
            ok(encoder.set_render_pipeline_state(&writing));
            ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            ok(encoder.set_fragment_buffer(Some(&argument), 0, 0));
            let before = copies(&device);
            ok(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            assert_eq!(
                copies(&device) - before,
                1,
                "{name}: in at the draw that declares it written, after the fill"
            );
            encoder.end_encoding();
            ran(name, &command_buffer);
            let back = copies(&device) - before - 1;
            assert!(back >= 1, "{name}: no copy back after the declared write");
            let bytes = bytes_of(&buffer);
            let mut want = vec![0x11; ROW as usize];
            want[..4].copy_from_slice(&[255, 0, 255, 255]);
            assert_eq!(
                bytes[..ROW as usize],
                want[..],
                "{name}: the written texel over the filled row, in the buffer"
            );
            println!(
                "{name}: a declared texture copied in once at its draws, and in once and back \
                 {back} time(s) around its declared write"
            );
            drop((texture, buffer, argument, positions, colors, buffers));
            drop((color, plain, writing, queue));
            (device.release_block(cpu)).unwrap_or_else(|e| panic!("{name}: {e}"));
        });
    }

    /// A draw whose vertex function stores into a Shared buffer (the owned fixture
    /// `engine/rvc_draw_bases.ll`'s `draw_bases_in_a_vertex_function`, rasterization disabled)
    /// makes the image of a texture over it stale: the next use copies it in again, at the use,
    /// and takes the stores, whether the texture's first use in the command buffer came before
    /// the draw or after it.
    #[test]
    fn every_device_copies_in_again_a_texture_over_a_buffer_a_draw_stores_into() {
        let engine = draw::library(&engine_dir().join("rvc_draw_bases.ll"));
        let function = (engine.function("draw_bases_in_a_vertex_function")).expect("the function");
        let mut d =
            RenderPipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(function)));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        d.rasterization_enabled = false;
        each_device(|name, _, device| {
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let state = draw::state(name, &device, &d);
            let (cpu, buffer, texture) = copied(name, &device, TextureUsage::SHADER_READ);
            let pitch = pitch(&device);
            let scratch = plain(name, &device, &texels(0));
            let color = draw::target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            for (round, first) in [(0u8, true), (1, false)] {
                let mut now: Vec<u8> = (0..LEN).map(|i| (i % 251) as u8 ^ round).collect();
                write(&buffer, &now);
                let command_buffer = queue.command_buffer().expect("a command buffer");
                if first {
                    blit(&command_buffer, &texture, &scratch);
                }
                let mut encoder = (command_buffer
                    .render_command_encoder(&draw::pass(&color, None)))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
                ok(encoder.set_render_pipeline_state(&state));
                ok(encoder.set_vertex_buffer(Some(&buffer), 0, 0));
                // Three vertices of one instance from 0: slots 0 to 2, (vid, 0, 0, 0) each.
                ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                encoder.end_encoding();
                let before = copies(&device);
                blit(&command_buffer, &texture, &scratch);
                assert_eq!(
                    copies(&device) - before,
                    1,
                    "{name}: round {round}: in at the use after the draw"
                );
                ran(&format!("{name}: round {round}"), &command_buffer);
                for vid in 0..3u32 {
                    let slot = vid as usize * 16;
                    let stored: Vec<u8> = [vid, 0, 0, 0]
                        .iter()
                        .flat_map(|w| w.to_le_bytes())
                        .collect();
                    now[slot..slot + 16].copy_from_slice(&stored);
                }
                assert!(
                    bytes_of(&buffer) == now,
                    "{name}: round {round}: the draw's stores in the buffer"
                );
                assert!(
                    image(name, &scratch) == rows(&now, 0, pitch),
                    "{name}: round {round}: the use after the draw takes its stores"
                );
            }
            drop((texture, scratch, buffer, color, state, queue));
            (device.release_block(cpu)).unwrap_or_else(|e| panic!("{name}: {e}"));
        });
    }

    /// After a blit wrote a texture over a Shared buffer in an image of its own: a draw that reads
    /// no buffer under it copies nothing; one that reads the buffer as a vertex buffer takes the
    /// image back first, at the draw, once; and, after a second blit wrote it, a draw that reads
    /// through an argument buffer (the owned fixture `examples/heap_draws.ll`'s
    /// `read_argument_fragment`, an address outside its resources) takes it back first, at the
    /// draw, the whole segment's answer. The buffer holds the second blit's texels.
    #[test]
    fn every_device_takes_back_a_texture_over_a_buffer_before_a_draw_reads_its_buffer() {
        let library = draw::examples();
        let heap = draw::library(&fixtures_dir().join("examples/heap_draws.ll"));
        let colored = draw::descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                heap.function(name).expect("the function"),
            ))
        };
        let mut unbound = RenderPipelineDescriptor::new(function("cover_vertex"));
        unbound.fragment = Some(function("read_argument_fragment"));
        unbound.color_attachments[0] =
            Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        each_device(|name, _, device| {
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let colored = draw::state(name, &device, &colored);
            let unbound = draw::state(name, &device, &unbound);
            let (cpu, buffer, texture) = copied(name, &device, TextureUsage::SHADER_READ);
            let pitch = pitch(&device);
            let mut now: Vec<u8> = (0..LEN).map(|i| (i % 251) as u8).collect();
            write(&buffer, &now);
            let sources = [
                plain(name, &device, &texels(0x11)),
                plain(name, &device, &texels(0x22)),
            ];
            let mut buffers = draw::Buffers::new(&device);
            let (positions, colors) = draw::vertices(&device, &mut buffers);
            let color = draw::target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            blit(&command_buffer, &sources[0], &texture);
            let mut encoder = (command_buffer.render_command_encoder(&draw::pass(&color, None)))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            ok(encoder.set_render_pipeline_state(&colored));
            ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            let before = copies(&device);
            ok(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            assert_eq!(
                copies(&device) - before,
                0,
                "{name}: nothing at a draw that reads no buffer under it"
            );
            ok(encoder.set_vertex_buffer(Some(&buffer), 0, 1));
            ok(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            assert_eq!(
                copies(&device) - before,
                1,
                "{name}: back at the draw that reads its buffer"
            );
            ok(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            assert_eq!(copies(&device) - before, 1, "{name}: back once");
            encoder.end_encoding();
            blit(&command_buffer, &sources[1], &texture);
            let mut encoder = (command_buffer.render_command_encoder(&draw::pass(&color, None)))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            ok(encoder.set_render_pipeline_state(&unbound));
            // The argument buffer's texture: a nil resource ID, which reads zero.
            ok(encoder.set_fragment_bytes(&[0; 8], 0));
            let before = copies(&device);
            ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            assert_eq!(
                copies(&device) - before,
                1,
                "{name}: back at the draw that reads outside its resources"
            );
            encoder.end_encoding();
            ran(name, &command_buffer);
            lay(&mut now, &texels(0x22), 0, pitch);
            assert!(
                bytes_of(&buffer) == now,
                "{name}: the second blit's texels in the buffer"
            );
            drop((texture, buffer, sources, positions, colors, buffers, color));
            drop((colored, unbound, queue));
            (device.release_block(cpu)).unwrap_or_else(|e| panic!("{name}: {e}"));
        });
    }

    /// User-space instructions a draw and a dispatch that bind no texture over a buffer in an
    /// image of their own, in a command buffer that keeps none of them and in one that keeps 512,
    /// bound once and unbound before the draws, the textures alive in both: equal within a
    /// tenth, as the draws and dispatches look at none of them. Printed, and held, in an
    /// optimised build where the kernel offers the counter (Linux; `crate::tests::budget`).
    #[test]
    fn every_device_draws_and_dispatches_past_kept_textures_over_buffers_at_no_cost() {
        const KEPT: u32 = 512;
        const COUNTED: u32 = 512;
        let library = draw::examples();
        let d = draw::descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device(|name, _, device| {
            let Some(mut counter) = crate::tests::budget::counter(name) else {
                return;
            };
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let state = draw::state(name, &device, &d);
            let kernel = add(&device);
            let cpu = (device.take_block(MemoryClass::Shared, 1))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let buffer = (device.new_buffer(cpu.id, 0, LEN, Some(0)))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            (device.grant_indices(IndexClass::Texture, 4096, KEPT)).expect("a grant");
            let mut sd = descriptor();
            sd.usage = TextureUsage::SHADER_READ;
            let pitch = pitch(&device);
            let kept: Vec<Texture> = (0..KEPT)
                .map(|at| {
                    (buffer.new_texture(&sd, Some(4096 + at), 0, pitch))
                        .unwrap_or_else(|e| panic!("{name}: {e}"))
                })
                .collect();
            assert!(
                kept.iter().all(|texture| texture.copied_over().is_some()),
                "{name}: images of their own"
            );
            let mut buffers = draw::Buffers::new(&device);
            let (positions, colors) = draw::vertices(&device, &mut buffers);
            let mut arena = Arena::new(&device);
            let words = [arena.buffer(), arena.buffer(), arena.buffer()];
            let color = draw::target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let mut per: Vec<[u64; 2]> = Vec::new();
            for keeps in [false, true] {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer
                    .render_command_encoder(&draw::pass(&color, None)))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
                ok(encoder.set_render_pipeline_state(&state));
                ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                if keeps {
                    for (at, texture) in kept.iter().enumerate() {
                        ok(encoder.set_fragment_texture(Some(texture), at as u32 % 128));
                    }
                    for slot in 0..128 {
                        ok(encoder.set_fragment_texture(None, slot));
                    }
                }
                // One draw first, so the counted ones record what changed alone.
                ok(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
                let ((), drawn) = (counter.measure(|| {
                    for _ in 0..COUNTED {
                        ok(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
                    }
                }))
                .expect("a count");
                encoder.end_encoding();
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                ok(encoder.set_compute_pipeline_state(&kernel));
                for (slot, buffer) in words.iter().enumerate() {
                    ok(encoder.set_buffer(Some(buffer), 0, slot as u32));
                }
                ok(encoder.dispatch_threads([WORDS as u32, 1, 1], [16, 1, 1]));
                let ((), dispatched) = (counter.measure(|| {
                    for _ in 0..COUNTED {
                        ok(encoder.dispatch_threads([WORDS as u32, 1, 1], [16, 1, 1]));
                    }
                }))
                .expect("a count");
                encoder.end_encoding();
                ran(name, &command_buffer);
                per.push([drawn, dispatched].map(|count| count / u64::from(COUNTED)));
            }
            let (none, keeping) = (per[0], per[1]);
            println!(
                "{name}: user-space instructions a draw and a dispatch: {} and {} keeping no \
                 texture over a buffer, {} and {} keeping {KEPT} and binding none",
                none[0], none[1], keeping[0], keeping[1]
            );
            crate::tests::budget::measured(name);
            for (what, at) in [("draw", 0), ("dispatch", 1)] {
                assert!(
                    keeping[at] * 10 <= none[at] * 11,
                    "{name}: a {what} past {KEPT} kept textures over buffers: {} instructions \
                     against {}",
                    keeping[at],
                    none[at]
                );
            }
            drop((
                kept, buffer, words, arena, positions, colors, buffers, color,
            ));
            drop((state, kernel, queue));
            (device.release_block(cpu)).unwrap_or_else(|e| panic!("{name}: {e}"));
        });
    }
    /// While a texture over a buffer in an image of its own lives, a dispatch that writes a
    /// buffer costs no more after its segment wrote 4096 other buffers (a fill each) than after
    /// it wrote none: a write looks through no list of what its segment wrote. And one that writes a
    /// buffer the segment did not write yet, bound ahead of it, stays under [`ANOTHER`]. Printed,
    /// and held, the first within a tenth, in an optimised build where the kernel offers the counter
    /// (Linux; `crate::tests::budget`).
    #[test]
    fn every_device_writes_past_many_written_buffers_at_no_cost() {
        const WRITTEN: u64 = 4096;
        const COUNTED: u32 = 512;
        /// The most user-space instructions a dispatch that writes another buffer retires with its
        /// `setBuffer`, on lavapipe.
        const ANOTHER: u64 = 11_864;
        each_device(|name, _, device| {
            let Some(mut counter) = crate::tests::budget::counter(name) else {
                return;
            };
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let kernel = add(&device);
            let (cpu, buffer, texture) = copied(name, &device, TextureUsage::SHADER_READ);
            let small = (device.take_block(MemoryClass::Shared, WRITTEN * 16))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let written: Vec<Buffer> = (0..WRITTEN)
                .map(|at| {
                    (device.new_buffer(small.id, at * 16, 16, None))
                        .unwrap_or_else(|e| panic!("{name}: {e}"))
                })
                .collect();
            let mut arena = Arena::new(&device);
            let words = [arena.buffer(), arena.buffer(), arena.buffer()];
            let queue = device.new_command_queue(4).expect("a queue");
            let mut per: Vec<u64> = Vec::new();
            for many in [false, true] {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                if many {
                    let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
                    for buffer in &written {
                        ok(encoder.fill_buffer(buffer, 0..16, 0x5a));
                    }
                    encoder.end_encoding();
                }
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                ok(encoder.set_compute_pipeline_state(&kernel));
                for (slot, buffer) in words.iter().enumerate() {
                    ok(encoder.set_buffer(Some(buffer), 0, slot as u32));
                }
                // One dispatch first, so the counted ones record what changed alone.
                ok(encoder.dispatch_threads([WORDS as u32, 1, 1], [16, 1, 1]));
                let ((), dispatched) = (counter.measure(|| {
                    for _ in 0..COUNTED {
                        ok(encoder.dispatch_threads([WORDS as u32, 1, 1], [16, 1, 1]));
                    }
                }))
                .expect("a count");
                encoder.end_encoding();
                ran(name, &command_buffer);
                per.push(dispatched / u64::from(COUNTED));
            }
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            ok(encoder.set_compute_pipeline_state(&kernel));
            for (slot, buffer) in words.iter().enumerate() {
                ok(encoder.set_buffer(Some(buffer), 0, slot as u32));
            }
            ok(encoder.dispatch_threads([4, 1, 1], [4, 1, 1]));
            let ((), dispatched) = (counter.measure(|| {
                for output in &written[..COUNTED as usize] {
                    ok(encoder.set_buffer(Some(output), 0, 2));
                    ok(encoder.dispatch_threads([4, 1, 1], [4, 1, 1]));
                }
            }))
            .expect("a count");
            encoder.end_encoding();
            ran(name, &command_buffer);
            let (none, many, another) = (per[0], per[1], dispatched / u64::from(COUNTED));
            println!(
                "{name}: user-space instructions a dispatch while a texture over a buffer lives: \
                 {none} after no write in its segment, {many} after {WRITTEN} buffers written, \
                 {another} where each writes another (the bar {ANOTHER})"
            );
            crate::tests::budget::measured(name);
            assert!(
                many * 10 <= none * 11,
                "{name}: a dispatch past {WRITTEN} buffers written: {many} instructions against \
                 {none}"
            );
            assert!(
                another <= ANOTHER || cfg!(m2v_gpu),
                "{name}: a dispatch that writes another buffer: {another} instructions"
            );
            drop((texture, buffer, written, words, arena, kernel, queue));
            (device.release_block(small)).unwrap_or_else(|e| panic!("{name}: {e}"));
            (device.release_block(cpu)).unwrap_or_else(|e| panic!("{name}: {e}"));
        });
    }

    /// A kernel and a vertex function that each write two buffers, written for this test as AIR
    /// text (no MSL source): thread `gid` of `two_writes`, and vertex `vid` of `two_writes_vertex`,
    /// stores its index into that word of buffer 0 and the index's complement into that word of
    /// buffer 1. The vertex function returns nothing: its state draws with rasterization disabled.
    const TWO_WRITES: &str = "; Owned synthetic kernel and vertex function.
source_filename = \"two_writes.metal\"

define void @two_writes(ptr addrspace(1) %b0, ptr addrspace(1) %b1, i32 %gid) {
entry:
  %w = zext i32 %gid to i64
  %p0 = getelementptr inbounds i32, ptr addrspace(1) %b0, i64 %w
  store i32 %gid, ptr addrspace(1) %p0, align 4
  %n = xor i32 %gid, -1
  %p1 = getelementptr inbounds i32, ptr addrspace(1) %b1, i64 %w
  store i32 %n, ptr addrspace(1) %p1, align 4
  ret void
}

define void @two_writes_vertex(i32 %vid, ptr addrspace(1) %b0, ptr addrspace(1) %b1) {
entry:
  %w = zext i32 %vid to i64
  %p0 = getelementptr inbounds i32, ptr addrspace(1) %b0, i64 %w
  store i32 %vid, ptr addrspace(1) %p0, align 4
  %n = xor i32 %vid, -1
  %p1 = getelementptr inbounds i32, ptr addrspace(1) %b1, i64 %w
  store i32 %n, ptr addrspace(1) %p1, align 4
  ret void
}

!air.kernel = !{!0}
!air.vertex = !{!6}
!0 = !{ptr @two_writes, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"b0\"}
!4 = !{i32 1, !\"air.buffer\", !\"air.location_index\", i32 1, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"b1\"}
!5 = !{i32 2, !\"air.thread_position_in_grid\", !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"gid\"}
!6 = !{ptr @two_writes_vertex, !1, !7}
!7 = !{!8, !9, !10}
!8 = !{i32 0, !\"air.vertex_id\", !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"vid\"}
!9 = !{i32 1, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"b0\"}
!10 = !{i32 2, !\"air.buffer\", !\"air.location_index\", i32 1, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"b1\"}
";

    /// The most user-space instructions a draw or a dispatch that writes two buffers may retire
    /// while a texture over a buffer in an image of its own lives past what the same command
    /// retires while none lives: the most measured, 47 for the draw on an RTX 3090, an RTX 2080 and
    /// an RTX 5080 Laptop GPU, plus a tenth, rounded up. Lavapipe measured 44 in the lavapipe image
    /// (llvmpipe, LLVM 23.1.1, 128 bits, on an AMD Zen 4), and no device more than 7 for the
    /// dispatch. The work it holds is the runtime's own, a look at what the command's last run left
    /// in its segment (`Building::overs_after_again`), which walks none of its written slots: both
    /// arms make the same Vulkan calls. A driver's own instructions on the encoding thread for
    /// them may differ between two arms that are alike: NVIDIA's take one of two values about 80
    /// apart (the RTX 3090's dispatch 7,961 or 7,879), and which arm takes which changes. So each
    /// arm is the least of its rounds, and the test allows what the untracked arms still differ by.
    const TRACKED_TWO_WRITES_INSTRUCTIONS: u64 = 52;

    /// The user-space instructions a draw and a dispatch retire on the encoding thread, each
    /// writing two buffers ([`TWO_WRITES`]), binding no texture and meeting no texture over a
    /// buffer, 512 of each after one uncounted, all in one segment, on a device opened without the
    /// validation layer: while no texture over a buffer in an image of its own lives, their writes
    /// untracked (`over::Overs::untracked`), and while one lives over a block of its own that none
    /// of their buffers lies in, the first run's spans recorded (`over::Overs::after`) and found
    /// again by each run after it. The same state, kernel and buffers in each arm; the untracked
    /// arm runs before the tracked one and again after the texture is gone, eight rounds of the
    /// three, each arm checking the words it wrote and counted by the least of its rounds.
    /// Printed, and the tracked arm held to at most [`TRACKED_TWO_WRITES_INSTRUCTIONS`] past the
    /// lesser untracked count, and the untracked arms' spread (the greater less the lesser) beside
    /// it, a spread past the bar itself failing as a measure too noisy to read on the device, in an
    /// optimised build where the kernel offers the counter (Linux; `crate::tests::budget`).
    #[test]
    fn every_device_tracks_writes_while_a_texture_over_a_buffer_lives_at_little_cost() {
        const COUNTED: u32 = 512;
        const ROUNDS: usize = 8;
        let bitcode = llvm_assemble_text(TWO_WRITES);
        let library = Library::from_air(&bitcode).expect("the library");
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let dispatch = ComputePipelineDescriptor::new(function("two_writes"));
        let mut d = RenderPipelineDescriptor::new(function("two_writes_vertex"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        d.rasterization_enabled = false;
        let instance = crate::tests::validation::unlayered();
        on_each_device(&instance, |name, _, device| {
            let Some(mut counter) = crate::tests::budget::counter(name) else {
                return;
            };
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let kernel = (device
                .new_compute_pipeline_state(&dispatch, crate::tests::no_constexpr_samplers))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
            let state = draw::state(name, &device, &d);
            let mut arena = Arena::new(&device);
            let dispatched = [arena.buffer(), arena.buffer()];
            let drawn = [arena.buffer(), arena.buffer()];
            let color = draw::target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let want: [Vec<u32>; 2] = [
                (0..WORDS as u32).collect(),
                (0..WORDS as u32).map(|index| !index).collect(),
            ];
            (device.grant_indices(IndexClass::Texture, 4096, 1)).expect("a grant");
            let mut over = None;
            // [draw, dispatch] per arm, the least of its rounds: untracked, tracked, untracked
            // again.
            let mut per = [[u64::MAX; 2]; 3];
            let arms = [false, true, false].into_iter().enumerate();
            for (arm, tracked) in arms.cycle().take(3 * ROUNDS) {
                if tracked {
                    over = Some(copied_in_grant(name, &device, TextureUsage::SHADER_READ));
                } else if let Some((cpu, buffer, texture)) = over.take() {
                    drop((texture, buffer));
                    (device.release_block(cpu)).unwrap_or_else(|e| panic!("{name}: {e}"));
                }
                assert_eq!(
                    device.core().copied_overs.load(Ordering::Relaxed),
                    usize::from(tracked),
                    "{name}: textures over a buffer in an image of their own alive"
                );
                for buffer in dispatched.iter().chain(&drawn) {
                    write(buffer, &[0; 256]);
                }
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer
                    .render_command_encoder(&draw::pass(&color, None)))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
                ok(encoder.set_render_pipeline_state(&state));
                for (slot, buffer) in (0..).zip(&drawn) {
                    ok(encoder.set_vertex_buffer(Some(buffer), 0, slot));
                }
                // One draw first, so the counted ones record what a draw records alone.
                ok(encoder.draw_primitives(PrimitiveType::Point, 0, WORDS as u32, 1, 0));
                let ((), draws) = (counter.measure(|| {
                    for _ in 0..COUNTED {
                        ok(encoder.draw_primitives(PrimitiveType::Point, 0, WORDS as u32, 1, 0));
                    }
                }))
                .expect("a count");
                encoder.end_encoding();
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                ok(encoder.set_compute_pipeline_state(&kernel));
                for (slot, buffer) in (0..).zip(&dispatched) {
                    ok(encoder.set_buffer(Some(buffer), 0, slot));
                }
                ok(encoder.dispatch_threads([WORDS as u32, 1, 1], [16, 1, 1]));
                let ((), dispatches) = (counter.measure(|| {
                    for _ in 0..COUNTED {
                        ok(encoder.dispatch_threads([WORDS as u32, 1, 1], [16, 1, 1]));
                    }
                }))
                .expect("a count");
                encoder.end_encoding();
                ran(name, &command_buffer);
                for (what, buffers) in [("drawn", &drawn), ("dispatched", &dispatched)] {
                    for (buffer, want) in buffers.iter().zip(&want) {
                        assert!(
                            words(buffer) == *want,
                            "{name}: tracked {tracked}: the {what} words"
                        );
                    }
                }
                for (least, count) in per[arm].iter_mut().zip([draws, dispatches]) {
                    *least = (*least).min(count / u64::from(COUNTED));
                }
            }
            let [before, alive, after] = per;
            let untracked = [0, 1].map(|at| before[at].min(after[at]));
            let spread = [0, 1].map(|at| before[at].abs_diff(after[at]));
            let more = [0, 1].map(|at| alive[at].saturating_sub(untracked[at]));
            println!(
                "{name}: user-space instructions a draw and a dispatch, each writing two buffers, \
                 the least of {ROUNDS} rounds: {} and {} while no texture over a buffer in an \
                 image of its own lives, {} and {} while one lives over another block, {} and {} \
                 once it is gone; {} and {} more while it lives, the untracked arms {} and {} \
                 apart",
                before[0],
                before[1],
                alive[0],
                alive[1],
                after[0],
                after[1],
                more[0],
                more[1],
                spread[0],
                spread[1]
            );
            crate::tests::budget::measured(name);
            for (what, at) in [("draw", 0), ("dispatch", 1)] {
                assert!(
                    spread[at] <= TRACKED_TWO_WRITES_INSTRUCTIONS,
                    "{name}: a {what}'s untracked arms {} apart, past the bar \
                     {TRACKED_TWO_WRITES_INSTRUCTIONS} itself: the measure is too noisy to read \
                     on this device",
                    spread[at]
                );
                assert!(
                    more[at] <= TRACKED_TWO_WRITES_INSTRUCTIONS + spread[at],
                    "{name}: a {what} while a texture over a buffer lives: {} instructions \
                     against {} while none lives, {} more, over {TRACKED_TWO_WRITES_INSTRUCTIONS} \
                     and the untracked arms' spread, {}",
                    alive[at],
                    untracked[at],
                    more[at],
                    spread[at]
                );
            }
            drop((dispatched, drawn, arena, color, state, kernel, queue));
        });
    }

    /// The most user-space instructions 256 declared buffers may add to a dispatch that reads
    /// through an address outside its slots, past four declared ones, while a texture over a
    /// buffer in an image of its own lives that the dispatch does not reach: a tenth of one
    /// instruction a declaration, so a walk of them fails it, whatever the device.
    const DECLARED_INSTRUCTIONS: u64 = 26;

    /// The user-space instructions a dispatch retires on the encoding thread whose kernel reads
    /// through an address outside its slots, as one that follows an argument buffer does, 512 of
    /// them after one uncounted in an encoder that declares four buffers read
    /// (`useResource:usage:`), and in one that declares 256, while a texture over a buffer in an
    /// image of its own lives that neither encoder binds or declares and no image is ahead of its
    /// buffer: no declaration can owe a copy, so the second count is at most
    /// [`DECLARED_INSTRUCTIONS`] past the first. Printed, and held, in an optimised build where the
    /// kernel offers the counter (Linux; `crate::tests::budget`); each encoder's words are checked.
    #[test]
    fn every_device_dispatches_through_addresses_past_its_declarations_at_no_cost() {
        const COUNTED: u32 = 512;
        let instance = crate::tests::validation::unlayered();
        on_each_device(&instance, |name, _, device| {
            let Some(mut counter) = crate::tests::budget::counter(name) else {
                return;
            };
            let state = step_reading_unbound(&device);
            let mut arena = Arena::new(&device);
            let stepped = arena.buffer();
            let block = (device.take_block(MemoryClass::Shared, 256 * 256))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let declared: Vec<Buffer> = (0..256)
                .map(|k| (device.new_buffer(block.id, k * 256, 256, Some(0))).expect("a buffer"))
                .collect();
            let (cpu, buffer, texture) = copied(name, &device, TextureUsage::SHADER_READ);
            let queue = device.new_command_queue(4).expect("a queue");
            let per = [4, 256].map(|count| {
                write(&stepped, &[0; 256]);
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                for buffer in &declared[..count] {
                    (encoder.use_resource(Resource::Buffer(buffer), ResourceUsage::READ))
                        .expect("a declaration");
                }
                encoder.set_compute_pipeline_state(&state).expect("a state");
                (encoder.set_buffer(Some(&stepped), 0, 0)).expect("a buffer");
                let mut dispatch = || {
                    (encoder.dispatch_threads([WORDS as u32, 1, 1], [16, 1, 1]))
                        .unwrap_or_else(|e| panic!("{name}: {e}"))
                };
                // One first, which finds the encoder's facts.
                dispatch();
                let ((), counted) = (counter.measure(|| {
                    for _ in 0..COUNTED {
                        dispatch();
                    }
                }))
                .expect("a count");
                encoder.end_encoding();
                ran(name, &command_buffer);
                // `x * 2 + 1` 513 times from 0 sets every bit.
                assert_eq!(
                    words(&stepped),
                    [u32::MAX; WORDS],
                    "{name}: {count} declared"
                );
                counted / u64::from(COUNTED)
            });
            let more = per[1].saturating_sub(per[0]);
            println!(
                "{name}: user-space instructions a dispatch that reads through an address while a \
                 texture over a buffer lives: {} with 4 buffers declared, {} with 256, {more} more \
                 (the bar {DECLARED_INSTRUCTIONS})",
                per[0], per[1]
            );
            crate::tests::budget::measured(name);
            assert!(
                more <= DECLARED_INSTRUCTIONS,
                "{name}: 256 declared buffers add {more} instructions to a dispatch, over \
                 {DECLARED_INSTRUCTIONS}"
            );
            drop((texture, buffer, declared));
            for block in [cpu, block] {
                (device.release_block(block)).unwrap_or_else(|e| panic!("{name}: {e}"));
            }
        });
    }
}
