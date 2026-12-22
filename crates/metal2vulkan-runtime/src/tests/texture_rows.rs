//! Textures over a buffer as rows of their buffer: where the device's linear image does not lay a
//! texture's rows at its pitch (`OverCause::Pitch`, or `PlaneLayoutCause::Refused` or `Misread`
//! over a dma-buf), a kernel's read, write or size query of the texture at a slot that may take
//! rows (`TextureSlot::rows`) reaches the buffer's bytes through a texel-buffer view, with no copy,
//! where the memory type of the bytes the device reads is device-local or the device has unified
//! memory: a Private buffer, a Managed buffer's device copy, any buffer on an integrated or CPU
//! device. Over a Shared buffer in host memory on a device without unified memory, a use that
//! reads keeps the counted copy, and a use that writes alone takes the rows; over a Managed
//! buffer's device copy, a use that writes keeps it, as the image takes its copies in at Metal's
//! Managed events alone. A use that samples keeps the copy for its command, and so
//! does a texture a command reaches in two ways (bound at a slot and declared through
//! `use_resource`): one form a command a texture.
//!
//! Under a device cfg, on every device of the cfg's kind and through the two-copy view where the
//! device keeps one copy of a Managed buffer (`each_device_in_both_forms`), for textures over a
//! Shared, a Private and a Managed buffer, `RGBA8Unorm` and `RGBA8Uint` textures of 16 by 4 texels
//! at a pitch one linear rounding past the device's own: the owned fixture `rows/rows.ll`'s
//! kernels copy one texture to another (`rows_copy`), add 1 to each texel in place
//! (`rows_read_write`), store a texture's size (`rows_size`), sample and read one
//! (`rows_never_sample`), read at coordinates in and out of bounds (`rows_oob_read`) and write at
//! them (`rows_oob_write`); `rows_copy` runs once more with its source declared through
//! `use_resource`. Each answer is checked against the CPU's: the texels written land at the
//! texture's pitch and no byte between rows or past them changes, a read past the width or the
//! height is zero and a write there is dropped. Each command buffer's copies
//! (`Metrics::over_copies`) are counted with its read-back: none for a use that takes the rows
//! but over a Managed buffer's device copy, whose capture of a `did_modify_range` copies every
//! texture over the range in, one copy in for a copied use that reads, and a copy back too for one
//! that writes. The kernels run once more on each device as one that writes and reads no storage
//! texel buffer without a format answers, as the UHD Graphics 630's Windows driver does: a use
//! that writes takes the copies there.
//!
//! Under the same runs, draws of the owned fixture `examples/icb_direct_arguments.ll`'s functions,
//! each a triangle over its target of a texture over a buffer of each class, with the buffer's
//! bytes as the host wrote them (the submission's leading copy) and then after a fill of the
//! buffer in the same command buffer (a copy at the draw): the copies into the texture's image
//! that `Metrics::over_copies_draw_rows` counts, of `Metrics::over_copies`. A draw that reads
//! the texture at `texture_fragment`'s slot alone, which may take rows, counts its copy where
//! the texture is under the Shared rules and its rows would take the read; none where the draw
//! samples it (`sampler_fragment`), reaches it at a slot that may take rows and at one that
//! samples it (`texture_vertex` with `sampler_fragment`), renders it as its pass's attachment,
//! or declares it through `use_resource` too.
//!
//! `llvm-as` assembles the fixtures; without it the tests skip visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::buffer::BufferObject;
    use crate::counters::{OverCause, PlaneLayoutCause};
    use crate::tests::command::on_device::{each_device_in_both_forms_with, finished};
    use crate::tests::draw::on_device as draw;
    use crate::tests::labels::Label;
    use crate::tests::managed::on_device::new_managed;
    use crate::tests::texture_buffers::on_device::{described, no_formatless_texel_buffers};
    use crate::texture::TextureObject;
    use crate::{
        Block, Buffer, ColorAttachmentDescriptor, CommandQueue, ComputePipelineDescriptor,
        ComputePipelineState, Device, DeviceOptions, DispatchType, FunctionDescriptor, IndexClass,
        Library, LoadAction, MemoryClass, PixelFormat, PrimitiveType, RenderPassDescriptor,
        RenderPipelineDescriptor, RenderPipelineState, Resource, ResourceUsage, SamplerDescriptor,
        SamplerState, StageSource, Texture, TextureDescriptor, TextureType, TextureUsage,
    };
    use metal2vulkan::device::FormatUsage;
    use metal2vulkan::metal::format::{texel_buffer_form, TexelBufferForm};
    use metal2vulkan_devtools::{fixtures_dir, llvm_assemble, AssembleError};
    use std::cell::Cell;

    const WIDTH: u32 = 16;
    const HEIGHT: u32 = 4;
    /// A row's texels' bytes.
    const ROW: u64 = WIDTH as u64 * 4;
    /// Each buffer's bytes, and its place in its block: a multiple of every linear image's
    /// memory alignment and every texel-buffer offset alignment.
    const REGION: u64 = 65_536;
    /// The regions of each block.
    const REGIONS: u64 = 16;
    /// What every byte of a buffer outside its texture's texels holds, before and after.
    const SENTINEL: u8 = 0xC3;
    /// The coordinates `rows_oob_read` reads at and `rows_oob_write` writes at, in and out of
    /// bounds.
    const POINTS: [[u32; 2]; 8] = [
        [0, 0],
        [WIDTH, 0],
        [0, HEIGHT],
        [WIDTH + 5, HEIGHT + 5],
        [WIDTH - 1, HEIGHT - 1],
        [WIDTH, HEIGHT],
        [3, 1],
        [1000, 0],
    ];

    /// The memory a texture's buffer lies in.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Class {
        Shared,
        Private,
        Managed,
    }

    /// Texel `(x, y)`'s four bytes: below 254 each, so `rows_read_write`'s sum keeps a byte.
    fn texel(x: u32, y: u32) -> [u8; 4] {
        [
            (x * 13 + y * 7 + 1) as u8,
            (x + 32 * y + 2) as u8,
            (200 - x - y) as u8,
            (17 + x) as u8,
        ]
    }

    /// A buffer's bytes holding `texels(x, y)` at `pitch`, the sentinel elsewhere.
    fn laid(pitch: u64, texels: impl Fn(u32, u32) -> [u8; 4]) -> Vec<u8> {
        let mut bytes = vec![SENTINEL; REGION as usize];
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let at = (u64::from(y) * pitch + u64::from(x) * 4) as usize;
                bytes[at..at + 4].copy_from_slice(&texels(x, y));
            }
        }
        bytes
    }

    /// The kernels' states.
    struct States {
        copy: ComputePipelineState,
        read_write: ComputePipelineState,
        size: ComputePipelineState,
        sample: ComputePipelineState,
        oob_read: ComputePipelineState,
        oob_write: ComputePipelineState,
    }

    impl States {
        fn of(name: &str, device: &Device, library: &Library) -> States {
            let state = |entry: &str| {
                let function = library.function(entry).expect("the kernel");
                let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                    FunctionDescriptor::new(function),
                ));
                (device.new_compute_pipeline_state(&descriptor, |s| Ok(vec![0; s.len()])))
                    .unwrap_or_else(|error| panic!("{name}: {entry}: no state: {error}"))
            };
            States {
                copy: state("rows_copy"),
                read_write: state("rows_read_write"),
                size: state("rows_size"),
                sample: state("rows_never_sample"),
                oob_read: state("rows_oob_read"),
                oob_write: state("rows_oob_write"),
            }
        }
    }

    /// One class's run on one device.
    struct Run<'a> {
        name: String,
        device: &'a Device,
        queue: &'a CommandQueue,
        class: Class,
        /// The textures' pitch: one linear rounding past the device's own.
        pitch: u64,
        /// The Shared block: the results, the points and the read-backs in its first regions, and
        /// the buffers of a Shared or Managed class in the rest.
        shared: Block,
        /// The Private class's block.
        private: Option<Block>,
        /// The next region of a buffer.
        next: Cell<u64>,
        /// The next texture index.
        index: Cell<u32>,
    }

    impl Run<'_> {
        fn shared_at(&self, region: u64) -> Buffer {
            (self
                .device
                .new_buffer(self.shared.id, region * REGION, REGION, None))
            .unwrap_or_else(|error| panic!("{}: {error}", self.name))
        }

        /// The kernels' results: zeroed.
        fn results(&self) -> Buffer {
            let results = self.shared_at(0);
            write(&results, &[0; REGION as usize]);
            results
        }

        /// A new buffer of the run's class holding `bytes`.
        fn buffer(&self, bytes: &[u8]) -> Buffer {
            let region = self.next.get();
            self.next.set(region + 1);
            let name = &self.name;
            let buffer = match self.class {
                Class::Shared => self.shared_at(region),
                Class::Managed => {
                    let at = region * REGION;
                    (new_managed(self.device, self.shared.id, at, REGION, REGION))
                        .unwrap_or_else(|error| panic!("{name}: a Managed buffer: {error}"))
                }
                Class::Private => {
                    let block = self.private.as_ref().expect("the Private block");
                    (self
                        .device
                        .new_buffer(block.id, region * REGION, REGION, None))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
                }
            };
            match self.class {
                Class::Shared => write(&buffer, bytes),
                Class::Managed => {
                    write(&buffer, bytes);
                    (buffer.did_modify_range(0, REGION))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                }
                Class::Private => {
                    let staging = self.shared_at(2);
                    write(&staging, bytes);
                    self.blit(&staging, &buffer);
                }
            }
            buffer
        }

        /// Copies `source`'s bytes into `target` by a blit, in a command buffer of its own.
        fn blit(&self, source: &Buffer, target: &Buffer) {
            let command_buffer = self.queue.command_buffer().expect("a command buffer");
            let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
            (blit.copy_from_buffer_to_buffer(source, 0, target, 0, REGION))
                .unwrap_or_else(|error| panic!("{}: a blit: {error}", self.name));
            blit.end_encoding();
            command_buffer.commit().expect("a commit");
            finished(&self.name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{}: a blit", self.name);
        }

        /// The bytes shaders reach of `buffer`, read back through a blit.
        fn bytes(&self, buffer: &Buffer) -> Vec<u8> {
            let back = self.shared_at(1);
            self.blit(buffer, &back);
            read(&back, REGION as usize)
        }

        /// A texture of `format` and `usage` over `buffer` at the run's pitch, at an index of
        /// its own.
        fn over(&self, buffer: &Buffer, format: PixelFormat, usage: TextureUsage) -> Texture {
            let mut d = TextureDescriptor::new(TextureType::Type2D, format, WIDTH, HEIGHT);
            d.usage = usage;
            let index = self.index.get();
            self.index.set(index + 1);
            (buffer.new_texture(&d, Some(index), 0, self.pitch))
                .unwrap_or_else(|error| panic!("{}: a texture over a buffer: {error}", self.name))
        }

        /// Whether `texture` takes the rows for a use that reads, writes, or both: copied for its
        /// pitch, of a format the device holds as its own texel-buffer view for its usage and,
        /// for a use that writes, writes (and reads, where it reads too) as a storage texel buffer
        /// without a format, over bytes of a device-local memory type, or on a device with unified
        /// memory, or written alone; and not written over a Managed buffer's device copy, whose
        /// image takes its copies in at Metal's Managed events alone.
        fn rows(&self, texture: &Texture, (reads, writes): (bool, bool)) -> bool {
            let cause = texture.copied_over().map(|(_, copy)| copy.kind.cause);
            let pitch = matches!(
                cause,
                Some(
                    OverCause::Pitch
                        | OverCause::PlaneLayout(
                            PlaneLayoutCause::Refused | PlaneLayoutCause::Misread
                        )
                )
            );
            let d = texture.descriptor();
            let profile = self.device.core().translator.profile();
            let view = matches!(
                texel_buffer_form(d.pixel_format, d.usage, profile),
                Some(TexelBufferForm::View(_))
            );
            // A use that writes reaches the storage texel buffer, declared without a format.
            let formatless = {
                let format = metal2vulkan::vk::Format::from_raw(texture.format().as_raw());
                let has = |usage| profile.supports_format(format, usage);
                (!writes || has(FormatUsage::StorageTexelBufferWriteWithoutFormat))
                    && (!(reads && writes) || has(FormatUsage::StorageTexelBufferReadWithoutFormat))
            };
            // The memory shaders reach of its buffer: its block's, or a Managed buffer's device
            // copy's, whose memory type's flag says whether it is device-local.
            let buffer = texture.over_buffer().expect("a texture over a buffer");
            let (block, copy) = buffer.held();
            let memory = copy.map_or(&block.memory, |copy| copy.memory());
            let local = self.device.has_unified_memory() || memory.device_local();
            let device_copy = texture.managed_over().is_some();
            pitch && view && formatless && (local || !reads) && !(device_copy && writes)
        }

        /// The copies a command's use of `texture` makes: none in place; as rows (where `rows`
        /// may take them), none but over a Managed buffer's device copy, where the commit that
        /// captures the buffer's `did_modify_range` copies every texture over the range in, as
        /// each of these buffers was just written and told; else one in, and one back where it
        /// writes.
        fn copies(&self, texture: &Texture, (reads, writes): (bool, bool), rows: bool) -> u64 {
            if texture.copied_over().is_none() {
                return 0;
            }
            match rows && self.rows(texture, (reads, writes)) {
                true => u64::from(texture.managed_over().is_some()),
                false => 1 + u64::from(writes),
            }
        }

        /// Runs `dispatch`, then `then`, and checks that the copies counted from the dispatch to
        /// `then`'s end are the dispatch's.
        fn dispatch(&self, dispatch: Dispatch<'_>, then: impl FnOnce()) {
            let (name, what) = (&self.name, dispatch.what);
            let counters = self.device.counters();
            let before = counters.metrics().over_copies;
            let command_buffer = self.queue.command_buffer().expect("a command buffer");
            let mut compute =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            (compute.set_compute_pipeline_state(dispatch.state)).expect("a state");
            for (slot, texture) in (0..).zip(dispatch.textures) {
                (compute.set_texture(Some(texture), slot)).expect("a texture");
            }
            for (slot, buffer) in (0..).zip(dispatch.buffers) {
                (compute.set_buffer(Some(buffer), 0, slot)).expect("a buffer");
            }
            if let Some(sampler) = dispatch.sampler {
                (compute.set_sampler_state(Some(sampler), 0)).expect("a sampler");
            }
            if let Some(texture) = dispatch.declared {
                (compute.use_resource(Resource::Texture(texture), ResourceUsage::READ))
                    .expect("a declaration");
            }
            let (grid, group) = dispatch.grid;
            (compute.dispatch_threads(grid, group))
                .unwrap_or_else(|error| panic!("{name}: {what}: {error}"));
            compute.end_encoding();
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}: {what}");
            then();
            let after = counters.metrics().over_copies;
            assert_eq!(
                after - before,
                dispatch.copies,
                "{name}: {what}: the copies"
            );
        }
    }

    /// One dispatch of a kernel: its state, the textures, buffers and sampler bound at their
    /// slots from 0, a texture declared read through `use_resource` first, its grid and
    /// threadgroup in threads, and the copies it makes.
    struct Dispatch<'a> {
        what: &'a str,
        state: &'a ComputePipelineState,
        textures: &'a [&'a Texture],
        buffers: &'a [&'a Buffer],
        sampler: Option<&'a SamplerState>,
        declared: Option<&'a Texture>,
        grid: ([u32; 3], [u32; 3]),
        copies: u64,
    }

    /// Writes `bytes` from a Shared buffer's (or a Managed buffer's consumer bytes') first byte.
    fn write(buffer: &Buffer, bytes: &[u8]) {
        let contents = buffer.contents().expect("the host's bytes");
        // SAFETY: the bytes lie in the buffer, and no command reaches them meanwhile.
        unsafe {
            bytes
                .as_ptr()
                .copy_to_nonoverlapping(contents.as_ptr(), bytes.len())
        };
    }

    /// The first `len` bytes of a Shared buffer.
    fn read(buffer: &Buffer, len: usize) -> Vec<u8> {
        let contents = buffer.contents().expect("a Shared buffer");
        // SAFETY: the buffer holds `len` bytes, and no command writes them meanwhile.
        unsafe { std::slice::from_raw_parts(contents.as_ptr(), len) }.to_vec()
    }

    /// The `u32`s of `bytes`.
    fn words(bytes: &[u8]) -> Vec<u32> {
        let (words, _) = bytes.as_chunks::<4>();
        words.iter().map(|&w| u32::from_le_bytes(w)).collect()
    }

    /// The `f32`s of `bytes`.
    fn floats(bytes: &[u8]) -> Vec<f32> {
        words(bytes).into_iter().map(f32::from_bits).collect()
    }

    /// A unorm code's value.
    fn unorm(code: u8) -> f32 {
        f32::from(code) / 255.0
    }

    fn assert_close(name: &str, what: &str, got: &[f32], expected: &[f32]) {
        for (at, (&g, &e)) in got.iter().zip(expected).enumerate() {
            assert!(
                (g - e).abs() <= 1e-5,
                "{name}: {what}: float {at}: {g} where {e}"
            );
        }
    }

    /// Each kernel's uses of textures over a buffer of the run's class, their answers and their
    /// copies.
    fn uses(run: &Run<'_>, states: &States, sampler: &SamplerState) {
        let name = &run.name;
        let pitch = run.pitch;
        let results = run.results();
        let packed = laid(pitch, texel);
        let blank = vec![SENTINEL; REGION as usize];
        let (read_usage, write_usage) = (TextureUsage::SHADER_READ, TextureUsage::SHADER_WRITE);
        let unorm8 = PixelFormat::RGBA8Unorm;
        let groups = ([WIDTH, HEIGHT, 1], [4, 4, 1]);

        // A copy from a read texture to a written one, which also stores both sizes.
        for declared in [false, true] {
            let what = match declared {
                false => "rows_copy",
                true => "rows_copy, its source declared",
            };
            let (source, target) = (run.buffer(&packed), run.buffer(&blank));
            let a = run.over(&source, unorm8, read_usage);
            let b = run.over(&target, unorm8, write_usage);
            let copies =
                run.copies(&a, (true, false), !declared) + run.copies(&b, (false, true), true);
            let dispatch = Dispatch {
                what,
                state: &states.copy,
                textures: &[&a, &b],
                buffers: &[&results],
                sampler: None,
                declared: declared.then_some(&a),
                grid: groups,
                copies,
            };
            run.dispatch(dispatch, || {
                assert!(
                    run.bytes(&target) == packed,
                    "{name}: {what}: the target's bytes"
                );
                assert!(
                    run.bytes(&source) == packed,
                    "{name}: {what}: the source's bytes"
                );
            });
            let size = words(&read(&results, 16));
            assert_eq!(
                size,
                [WIDTH, HEIGHT, WIDTH, HEIGHT],
                "{name}: {what}: the sizes"
            );
        }

        // Each texel of a read-written texture added 1 in place.
        let what = "rows_read_write";
        let bytes = run.buffer(&packed);
        let d = run.over(&bytes, PixelFormat::RGBA8Uint, read_usage | write_usage);
        let dispatch = Dispatch {
            what,
            state: &states.read_write,
            textures: &[&d],
            buffers: &[],
            sampler: None,
            declared: None,
            grid: groups,
            copies: run.copies(&d, (true, true), true),
        };
        run.dispatch(dispatch, || {
            let expected = laid(pitch, |x, y| texel(x, y).map(|c| c + 1));
            assert!(run.bytes(&bytes) == expected, "{name}: {what}: the bytes");
        });

        // A texture's size alone.
        let what = "rows_size";
        write(&results, &[0; 64]);
        let e = run.over(&run.buffer(&packed), unorm8, read_usage);
        let dispatch = Dispatch {
            what,
            state: &states.size,
            textures: &[&e],
            buffers: &[&results],
            sampler: None,
            declared: None,
            grid: ([1, 1, 1], [1, 1, 1]),
            copies: run.copies(&e, (true, false), true),
        };
        run.dispatch(dispatch, || {});
        let size = words(&read(&results, 8));
        assert_eq!(size, [WIDTH, HEIGHT], "{name}: {what}");

        // A texture sampled and read: the sample keeps its copy.
        let what = "rows_never_sample";
        write(&results, &[0; 4096]);
        let c = run.over(&run.buffer(&packed), unorm8, read_usage);
        let dispatch = Dispatch {
            what,
            state: &states.sample,
            textures: &[&c],
            buffers: &[&results],
            sampler: Some(sampler),
            declared: None,
            grid: groups,
            copies: run.copies(&c, (true, false), false),
        };
        run.dispatch(dispatch, || {});
        let got = floats(&read(&results, 64 * 16 * HEIGHT as usize));
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let (s, r) = (texel(x / 4, 0), texel(x, y));
                let expected: Vec<f32> = (0..4).map(|c| unorm(s[c]) + unorm(r[c])).collect();
                let at = (y * 64 + x) as usize * 4;
                let texel = format!("{what} at ({x}, {y})");
                assert_close(name, &texel, &got[at..at + 4], &expected);
            }
        }

        // Reads in and out of bounds.
        let points = run.shared_at(3);
        let p: Vec<u8> = (POINTS.iter())
            .flat_map(|&[x, y]| [x, y, 0, 0])
            .flat_map(u32::to_le_bytes)
            .collect();
        write(&points, &p);
        let line = ([POINTS.len() as u32, 1, 1], [POINTS.len() as u32, 1, 1]);
        let what = "rows_oob_read";
        write(&results, &[0; 256]);
        let f = run.over(&run.buffer(&packed), unorm8, read_usage);
        let dispatch = Dispatch {
            what,
            state: &states.oob_read,
            textures: &[&f],
            buffers: &[&points, &results],
            sampler: None,
            declared: None,
            grid: line,
            copies: run.copies(&f, (true, false), true),
        };
        run.dispatch(dispatch, || {});
        let got = floats(&read(&results, POINTS.len() * 16));
        for (at, &[x, y]) in POINTS.iter().enumerate() {
            let expected: Vec<f32> = match x < WIDTH && y < HEIGHT {
                true => texel(x, y).map(unorm).to_vec(),
                false => vec![0.0; 4],
            };
            let read = format!("{what} at ({x}, {y})");
            assert_close(name, &read, &got[at * 4..at * 4 + 4], &expected);
        }

        // Writes in and out of bounds: those out of bounds are dropped.
        let what = "rows_oob_write";
        let bytes = run.buffer(&packed);
        let g = run.over(&bytes, unorm8, write_usage);
        let dispatch = Dispatch {
            what,
            state: &states.oob_write,
            textures: &[&g],
            buffers: &[&points],
            sampler: None,
            declared: None,
            grid: line,
            copies: run.copies(&g, (false, true), true),
        };
        run.dispatch(dispatch, || {
            let expected = laid(pitch, |x, y| match POINTS.contains(&[x, y]) {
                true => [255; 4],
                false => texel(x, y),
            });
            assert!(run.bytes(&bytes) == expected, "{name}: {what}: the bytes");
        });
    }

    /// Runs `uses` on every device of the cfg's kind and through the two-copy view, once for each
    /// class of buffer, its textures at indices of their own, with what `setup` made for the
    /// device first, each device opened with `options`.
    fn each_class<S>(
        label: Label,
        options: impl Fn() -> DeviceOptions,
        setup: impl Fn(&str, &Device) -> S,
        uses: impl Fn(&Run<'_>, &S),
    ) {
        each_device_in_both_forms_with(label, options, |name, _, device| {
            let made = setup(name, &device);
            let answer = (device.minimum_linear_texture_alignment(PixelFormat::RGBA8Unorm))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let pitch = ROW.next_multiple_of(answer) + answer;
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 64))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            for (first, class) in [
                (1, Class::Shared),
                (21, Class::Private),
                (41, Class::Managed),
            ] {
                let shared = (device.take_block(MemoryClass::Shared, REGIONS * REGION))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let private = (class == Class::Private).then(|| {
                    (device.take_block(MemoryClass::Private, REGIONS * REGION))
                        .unwrap_or_else(|error| panic!("{name}: {error}"))
                });
                let run = Run {
                    name: format!("{name}, {class:?}"),
                    device: &device,
                    queue: &queue,
                    class,
                    pitch,
                    shared,
                    private,
                    // The results, the read-backs, the staging and the points come first.
                    next: Cell::new(4),
                    index: Cell::new(first),
                };
                uses(&run, &made);
            }
        });
    }

    /// The device's sampler at index 1, with its grant.
    fn sampler(name: &str, device: &Device) -> (SamplerState, impl Sized) {
        let grant = (device.grant_indices(IndexClass::Sampler, 1, 1))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let sampler = (device.new_sampler_state(&SamplerDescriptor::new(), 1))
            .unwrap_or_else(|error| panic!("{name}: a sampler: {error}"));
        (sampler, grant)
    }

    #[test]
    fn every_device_reads_writes_and_sizes_a_texture_as_rows_of_its_buffer() {
        let path = fixtures_dir().join("rows").join("rows.ll");
        let library = match llvm_assemble(&path) {
            Ok(bitcode) => Library::from_air(&bitcode).expect("the library"),
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(error) => panic!("rows.ll: {error:?}"),
        };
        let setup = |name: &str, device: &Device| {
            (States::of(name, device, &library), sampler(name, device))
        };
        each_class(
            Label::TextureRows,
            DeviceOptions::default,
            setup,
            |run, (states, (sampler, _))| uses(run, states, sampler),
        );
        each_class(
            Label::TextureRowsWithoutFormatlessTexelBuffers,
            described(no_formatless_texel_buffers),
            setup,
            |run, (states, (sampler, _))| uses(run, states, sampler),
        );
    }

    /// How a draw reaches a texture at slot 0.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Reach {
        /// At `texture_fragment`'s slot alone, which may take rows.
        Rows,
        /// At `sampler_fragment`'s, which samples it.
        Sampled,
        /// At `texture_vertex`'s, which may take rows, and at `sampler_fragment`'s.
        ImageSlot,
        /// At `texture_fragment`'s, the texture the pass's colour attachment.
        PassTarget,
        /// At `texture_fragment`'s, declared through `use_resource` too.
        Declared,
    }

    /// The draws' states, each of one triangle over its target: `plain_vertex` with
    /// `texture_fragment` (`reads`) and with `sampler_fragment` (`samples`), and
    /// `texture_vertex` with `sampler_fragment` (`both`).
    struct DrawStates {
        reads: RenderPipelineState,
        samples: RenderPipelineState,
        both: RenderPipelineState,
    }

    impl DrawStates {
        fn of(name: &str, device: &Device, library: &Library) -> DrawStates {
            let function = |entry| {
                StageSource::Function(FunctionDescriptor::new(
                    library.function(entry).expect("the function"),
                ))
            };
            let state = |vertex, fragment| {
                let mut d = RenderPipelineDescriptor::new(function(vertex));
                d.fragment = Some(function(fragment));
                d.color_attachments[0] =
                    Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
                draw::state(&format!("{name}: {vertex}, {fragment}"), device, &d)
            };
            DrawStates {
                reads: state("plain_vertex", "texture_fragment"),
                samples: state("plain_vertex", "sampler_fragment"),
                both: state("texture_vertex", "sampler_fragment"),
            }
        }
    }

    /// Each reach's draw of a texture over a buffer of the run's class, in a command buffer of its
    /// own: of the bytes the host wrote, then after a fill of the buffer that leads the draw in the
    /// command buffer. Each takes one copy into the texture's image (at the submission's leading
    /// copy, at the draw after the fill, or at the capture over a Managed buffer's device copy),
    /// but a pass that renders the texture, which takes its copy back too; of them,
    /// `Metrics::over_copies_draw_rows` counts the reach at a slot that may take rows alone,
    /// where the texture is under the Shared rules and its rows would take the read.
    fn draw_copies(run: &Run<'_>, states: &DrawStates, sampler: &SamplerState) {
        let (name, device) = (&run.name, run.device);
        let counters = device.counters();
        let packed = laid(run.pitch, texel);
        for fill in [false, true] {
            for reach in [
                Reach::Rows,
                Reach::Sampled,
                Reach::ImageSlot,
                Reach::PassTarget,
                Reach::Declared,
            ] {
                let what = match fill {
                    false => format!("{reach:?}, the leading copy"),
                    true => format!("{reach:?}, after a fill"),
                };
                let buffer = run.buffer(&packed);
                let usage = match reach {
                    Reach::PassTarget => TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET,
                    _ => TextureUsage::SHADER_READ,
                };
                let texture = run.over(&buffer, PixelFormat::RGBA8Unorm, usage);
                let color = match reach {
                    Reach::PassTarget => texture.clone(),
                    _ => draw::target(device, PixelFormat::RGBA8Unorm, TextureUsage::RENDER_TARGET),
                };
                let before = counters.metrics();
                let command_buffer = run.queue.command_buffer().expect("a command buffer");
                if fill {
                    let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
                    (blit.fill_buffer(&buffer, 0..REGION, SENTINEL))
                        .unwrap_or_else(|error| panic!("{name}: {what}: a fill: {error}"));
                    blit.end_encoding();
                }
                let mut pass = RenderPassDescriptor::default();
                pass.color_attachments[0].texture = Some(color);
                pass.color_attachments[0].load_action = LoadAction::Load;
                let mut encoder = (command_buffer.render_command_encoder(&pass))
                    .unwrap_or_else(|error| panic!("{name}: {what}: {error}"));
                let ok = |result: Result<(), crate::Error>| {
                    result.unwrap_or_else(|error| panic!("{name}: {what}: {error}"))
                };
                let state = match reach {
                    Reach::Sampled => &states.samples,
                    Reach::ImageSlot => &states.both,
                    _ => &states.reads,
                };
                ok(encoder.set_render_pipeline_state(state));
                ok(encoder.set_fragment_texture(Some(&texture), 0));
                if matches!(reach, Reach::Sampled | Reach::ImageSlot) {
                    ok(encoder.set_fragment_sampler_state(Some(sampler), 0));
                }
                if reach == Reach::ImageSlot {
                    ok(encoder.set_vertex_texture(Some(&texture), 0));
                }
                if reach == Reach::Declared {
                    ok(encoder.use_resource(Resource::Texture(&texture), ResourceUsage::READ));
                }
                ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                encoder.end_encoding();
                draw::run(&format!("{name}: {what}"), &command_buffer);
                let after = counters.metrics();
                if reach != Reach::PassTarget {
                    assert_eq!(
                        after.over_copies - before.over_copies,
                        1,
                        "{name}: {what}: the copies"
                    );
                }
                let shared_rules = texture.managed_over().is_none();
                let counted =
                    reach == Reach::Rows && shared_rules && run.rows(&texture, (true, false));
                assert_eq!(
                    after.over_copies_draw_rows - before.over_copies_draw_rows,
                    u64::from(counted),
                    "{name}: {what}: the copies a draw at rows slots takes"
                );
            }
        }
    }

    #[test]
    fn every_device_counts_the_copies_draws_take_at_slots_rows_would_serve() {
        let path = fixtures_dir().join("examples/icb_direct_arguments.ll");
        let Some(library) = draw::library(&path) else {
            return;
        };
        let setup = |name: &str, device: &Device| {
            (
                DrawStates::of(name, device, &library),
                sampler(name, device),
            )
        };
        each_class(
            Label::TextureRowsDrawCopies,
            DeviceOptions::default,
            setup,
            |run, (states, (sampler, _))| {
                draw_copies(run, states, sampler);
            },
        );
    }
}
