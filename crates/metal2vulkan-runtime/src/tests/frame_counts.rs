//! The exact counts of a frame's work, on every device of the cfg's kind: a frame shaped as the
//! recorded streams' are, each step a command buffer of its own waited for, and after each step the
//! growth of every counter of [`NAMES`] held to a number, not to a bound. A change that adds a
//! submission, a barrier, a copy, a byte copied or a set written to work no other test counts
//! fails here on the card it adds it on.
//!
//! The steps:
//! - draws: two render encoders into one target, the first clearing it, whose vertex colours are a
//!   Managed buffer the host changes in two ranges before the first and in a third between them;
//! - kernels: two dispatches, each with a `set_bytes` scale, from a Shared buffer into a Managed one
//!   and from that into another Shared one, then a synchronize of the Managed buffer;
//! - resolve: a draw into a 4-sample target resolved into a texture, which the next encoder reads;
//! - blits: a buffer into a texture, that texture into another, that into a buffer, and a fill;
//! - own pixels: a draw over a cleared target, then an encoder of three draws that each read the
//!   target they render at the fragment's own pixel, a memory barrier between each two;
//! - over a buffer: a render target over a Shared buffer at a pitch every device holds in an image
//!   of its own, whose first draw reads that buffer and whose second covers it;
//! - a new texture: one of depth and stencil that is no render target, made for the step, whose
//!   stencil a blit takes out: its zeroing, and its first moves.
//!
//! What a step counts follows from the device's form alone ([`Form`]): whether it keeps a device
//! copy of a Managed buffer, how a pass reads its own attachment and what orders that read, whether an image lives in one
//! layout, and how a kernel reaches its buffers. The frame runs three times and the last two are counted, so nothing made at first use is
//! in them. A present's counts are `present`'s.
//!
//! `examples/runtime_examples`' functions; `llvm-as` assembles them, and without it the tests skip
//! visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::blit::on_device::settled;
    use crate::tests::command::on_device::{each_device_in_both_forms, each_device_with};
    use crate::tests::draw::on_device::{
        descriptor, examples, floats, read, readable, run, state, vertices, Buffers, SIDE,
    };
    use crate::tests::labels::Label;
    use crate::tests::managed::on_device::new_managed;
    use crate::tests::resolve::on_device::transient_options;
    use crate::texture::TextureObject;
    use crate::{
        BlitOption, Buffer, BufferLayout, CommandBuffer, ComputePipelineDescriptor, Device,
        DispatchType, Error, FunctionDescriptor, IndexClass, Library, LoadAction, MemoryClass,
        Metrics, PixelFormat, PrimitiveType, RenderPassDescriptor, RenderPipelineState, Resource,
        StageSource, StorageMode, StoreAction, Texture, TextureDescriptor, TexturePlace,
        TextureType, TextureUsage,
    };

    macro_rules! counted {
        ($($name:ident,)*) => {
            /// The counters each step's growth is held in.
            const NAMES: &[&str] = &[$(stringify!($name),)*];

            /// [`NAMES`]' growth from `before` to `after`.
            fn growth(before: &Metrics, after: &Metrics) -> Vec<u64> {
                vec![$(after.$name - before.$name,)*]
            }
        };
    }
    counted! {
        submissions, runtime_command_buffers, passes, barriers, upload_barriers, submit_barriers,
        rendering_interrupts, home_moves, bytes_copied, managed_bytes_captured, over_copies,
        over_copy_bytes, attachment_read_copies, attachment_read_copy_bytes, resolve_copies,
        texture_clears, ring_writes, pushes, buffer_sets_written, buffer_sets_held,
        synchronizations, pipelines_created,
    }

    /// The frame's steps, in order.
    const STEPS: [&str; 7] = [
        "draws",
        "kernels",
        "resolve",
        "blits",
        "own pixels",
        "over a buffer",
        "a new texture",
    ];

    /// The width and the height of the target over a buffer.
    const WIDE: u32 = 64;
    const ROWS: u32 = 4;
    /// The buffers' floats a kernel reads.
    const FLOATS: u32 = 64;

    /// What a device's counts follow from.
    #[derive(Clone, Copy, Debug)]
    struct Form {
        /// It keeps a device copy of a Managed buffer.
        copies: bool,
        /// A pass reads its own attachment through the feedback loop.
        looped: bool,
        /// Without the loop, a pipeline that reads its own attachment orders the read after every
        /// earlier draw's writes itself (`floor::Capabilities::raster_order`).
        ordered: bool,
        /// An image leaves its home layout for its uses and goes back after them: not where
        /// images live in one (`floor::Capabilities::unified_layouts`).
        moves: bool,
        /// A kernel reaches its buffer arguments through set 0
        /// (`DeviceProfile::binds_kernel_buffers`), not their addresses.
        bound: bool,
    }

    /// The host's floats in `buffer` from its `at`th on, named to a Managed buffer.
    fn put(buffer: &Buffer, at: u64, values: &[f32], managed: bool) {
        let bytes = floats(values);
        let contents = buffer.contents().expect("the host's bytes");
        // SAFETY: the range lies in the buffer, which is alive, and no pending work reaches it.
        unsafe {
            (bytes.as_ptr())
                .copy_to_nonoverlapping(contents.as_ptr().add(at as usize * 4), bytes.len())
        };
        if managed {
            (buffer.did_modify_range(at * 4, bytes.len() as u64)).expect("a range of the buffer");
        }
    }

    /// The first `len` bytes of `buffer`, as the host reads them.
    fn held(buffer: &Buffer, len: usize) -> Vec<u8> {
        let contents = buffer.contents().expect("the host's bytes");
        // SAFETY: the buffer is alive, at least `len` bytes long, and its work completed.
        unsafe { std::slice::from_raw_parts(contents.as_ptr(), len) }.to_vec()
    }

    /// A pass of `color` that loads it by `load` and stores it.
    fn pass_of(color: &Texture, load: LoadAction) -> RenderPassDescriptor {
        let mut d = RenderPassDescriptor::default();
        let c = &mut d.color_attachments[0];
        c.texture = Some(color.clone());
        c.load_action = load;
        c.store_action = StoreAction::Store;
        d
    }

    /// Runs the frame three times on `device` and holds the last two's counts to [`expected`].
    fn frames(name: &str, device: &Device, library: &Library) {
        let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
        let format = PixelFormat::RGBA8Unorm;
        let first = IndexClass::Texture.range().start;
        (device.grant_indices(IndexClass::Texture, first, 5))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let plain = state(
            name,
            device,
            &descriptor(library, "colored_fragment", format),
        );
        let own = state(
            name,
            device,
            &descriptor(library, "own_pixel_fragment", format),
        );
        let mut sampled = descriptor(library, "colored_fragment", format);
        sampled.raster_sample_count = 4;
        let sampled = state(name, device, &sampled);
        let kernel = device
            .new_compute_pipeline_state(
                &ComputePipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(
                    library.function("scale_and_offset").expect("the kernel"),
                ))),
                crate::tests::no_constexpr_samplers,
            )
            .unwrap_or_else(|error| panic!("{name}: {error}"));

        let mut buffers = Buffers::new(device);
        let (positions, colors) = vertices(device, &mut buffers);
        let texels = u64::from(SIDE * SIDE * 4);
        let source = buffers.of(device, &[0x40; (SIDE * SIDE * 4) as usize]);
        let copied = buffers.of(device, &[0; (SIDE * SIDE * 4) as usize]);
        let filled = buffers.of(device, &[0; 256]);
        let input = buffers.of(device, &floats(&[2.0; FLOATS as usize]));
        let sums = buffers.of(device, &[0; FLOATS as usize * 4]);
        let host = (device.take_block(MemoryClass::Shared, 8192)).expect("a Shared block");
        let managed_at = |at| {
            (new_managed(device, host.id, at, 4096, 0))
                .unwrap_or_else(|error| panic!("{name}: {error}"))
        };
        let (tints, between) = (managed_at(0), managed_at(4096));

        let color = readable(device, format, 1, first);
        let resolved = readable(device, format, 1, first + 1);
        let from = readable(device, format, 1, first + 2);
        let to = readable(device, format, 1, first + 3);
        let mut d = TextureDescriptor::new(TextureType::Type2DMultisample, format, SIDE, SIDE);
        d.sample_count = 4;
        d.usage = TextureUsage::RENDER_TARGET;
        d.storage_mode = StorageMode::Private;
        let samples = (device.new_texture_for_views(&d))
            .unwrap_or_else(|error| panic!("{name}: Vulkan requires 4 samples: {error}"));

        // A target over a Shared buffer one linear rounding past the device's pitch.
        let align = (device.minimum_linear_texture_alignment(format))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let row = u64::from(WIDE) * 4;
        let pitch = row.next_multiple_of(align) + align;
        let len = u64::from(ROWS - 1) * pitch + row;
        let block = (device.take_block(MemoryClass::Shared, 65_536 + len)).expect("a block");
        let under = (device.new_buffer(block.id, 65_536, len, None))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let mut d = TextureDescriptor::new(TextureType::Type2D, format, WIDE, ROWS);
        d.usage = TextureUsage::RENDER_TARGET;
        let over = (under.new_texture(&d, Some(first + 4), 0, pitch))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert!(
            over.copied_over().is_some(),
            "{name}: a target one rounding past the pitch is in place"
        );

        let mut unrendered = TextureDescriptor::new(
            TextureType::Type2D,
            PixelFormat::Depth32FloatStencil8,
            WIDE,
            WIDE,
        );
        unrendered.usage = TextureUsage::SHADER_READ;
        unrendered.storage_mode = StorageMode::Private;
        let stencil = buffers.of(device, &[0xee; (WIDE * WIDE) as usize]);

        let looped = device.core().capabilities.feedback_loop;
        assert!(
            looped || color.takes_input(),
            "{name}: a pass reads its target through a copy"
        );
        let form = Form {
            copies: !device.has_unified_memory(),
            looped,
            ordered: device.core().capabilities.raster_order,
            moves: !device.core().capabilities.unified_layouts,
            bound: device.translator().profile().binds_kernel_buffers(),
        };
        let queue = device.new_command_queue(4).expect("a queue");
        let counters = device.counters();
        let place = TexturePlace {
            slice: 0,
            level: 0,
            origin: [0; 3],
        };
        let layout = BufferLayout {
            offset: 0,
            bytes_per_row: u64::from(SIDE * 4),
            bytes_per_image: texels,
        };
        let whole = [SIDE, SIDE, 1];
        // A render encoder of `d` whose draws each take `state` and the 3 vertices from `first`.
        let encode = |command_buffer: &CommandBuffer,
                      d: &RenderPassDescriptor,
                      tints: &Buffer,
                      read: Option<&Texture>,
                      draws: &[(&RenderPipelineState, u32)]| {
            let mut encoder = (command_buffer.render_command_encoder(d))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            ok(encoder.set_vertex_buffer(Some(tints), 0, 1));
            if read.is_some() {
                ok(encoder.set_fragment_texture(read, 0));
            }
            for (at, &(state, first)) in draws.iter().enumerate() {
                if at > 0 {
                    ok(encoder.memory_barrier());
                }
                ok(encoder.set_render_pipeline_state(state));
                ok(encoder.draw_primitives(PrimitiveType::Triangle, first, 3, 1, 0));
            }
            encoder.end_encoding();
        };
        let step = |command_buffer: &CommandBuffer, at: usize| match at {
            0 => {
                // The vertices' second triangle red, the third green; then the second blue.
                put(&tints, 12, &[1.0, 0.0, 0.0, 1.0].repeat(3), true);
                put(&tints, 256, &[1.0; 4], true);
                let clear = pass_of(&color, LoadAction::Clear);
                encode(
                    command_buffer,
                    &clear,
                    &tints,
                    None,
                    &[(&plain, 3), (&plain, 3)],
                );
                put(&tints, 24, &[0.0, 1.0, 0.0, 1.0].repeat(3), true);
                let load = pass_of(&color, LoadAction::Load);
                encode(command_buffer, &load, &tints, None, &[(&plain, 6)]);
            }
            1 => {
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                ok(encoder.set_compute_pipeline_state(&kernel));
                for (from, into, scale) in [(&input, &between, 3.0f32), (&between, &sums, 2.0)] {
                    ok(encoder.set_buffer(Some(from), 0, 0));
                    ok(encoder.set_buffer(Some(into), 0, 1));
                    ok(encoder.set_bytes(&scale.to_le_bytes(), 2));
                    ok(encoder.dispatch_threads([FLOATS, 1, 1], [64, 1, 1]));
                }
                encoder.end_encoding();
                let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
                ok(blit.synchronize_resource(Resource::Buffer(&between)));
                blit.end_encoding();
            }
            2 => {
                let mut d = pass_of(&samples, LoadAction::Clear);
                d.color_attachments[0].store_action = StoreAction::MultisampleResolve;
                d.color_attachments[0].resolve_texture = Some(resolved.clone());
                encode(command_buffer, &d, &colors, None, &[(&sampled, 0)]);
                let clear = pass_of(&color, LoadAction::Clear);
                encode(
                    command_buffer,
                    &clear,
                    &colors,
                    Some(&resolved),
                    &[(&own, 3)],
                );
            }
            3 => {
                let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
                ok(blit.copy_from_buffer(&source, layout, whole, &from, place));
                ok(blit.copy_from_texture(&from, place, whole, &to, place));
                ok(blit.copy_from_texture_to_buffer(&to, place, whole, &copied, layout));
                ok(blit.fill_buffer(&filled, 0..256, 0x5A));
                blit.end_encoding();
            }
            4 => {
                // The clear and the reads in passes of their own: RADV without the loop reads a
                // target its own pass clears as it was before the clear (a known driver fault,
                // `extended_range`).
                let clear = pass_of(&color, LoadAction::Clear);
                encode(command_buffer, &clear, &colors, None, &[(&plain, 3)]);
                let load = pass_of(&color, LoadAction::Load);
                let draws = [(&own, 0), (&own, 3), (&own, 0)];
                encode(command_buffer, &load, &colors, Some(&color), &draws);
            }
            5 => {
                let load = pass_of(&over, LoadAction::Load);
                let mut encoder = (command_buffer.render_command_encoder(&load))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                ok(encoder.set_render_pipeline_state(&plain));
                ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                // Its colours the target's buffer: the target's copy back goes first.
                ok(encoder.set_vertex_buffer(Some(&under), 0, 1));
                ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                ok(encoder.draw_primitives(PrimitiveType::Triangle, 6, 3, 1, 0));
                encoder.end_encoding();
            }
            _ => {
                put(&stencil, 0, &[1.0; (WIDE * WIDE / 4) as usize], false);
                let new = (device.new_texture_for_views(&unrendered))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let layout = BufferLayout {
                    offset: 0,
                    bytes_per_row: u64::from(WIDE),
                    bytes_per_image: u64::from(WIDE * WIDE),
                };
                let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
                ok(blit.copy_from_texture_to_buffer_with_options(
                    &new,
                    place,
                    [WIDE, WIDE, 1],
                    &stencil,
                    layout,
                    BlitOption::StencilFromDepthStencil,
                ));
                blit.end_encoding();
            }
        };
        // Whether each step's work reached the host, so a count is never one of work not done.
        let done = |at: usize| match at {
            0 => read(&color, 4) == [0, 255, 0, 255].repeat((SIDE * SIDE) as usize),
            1 => {
                let first: Vec<f32> = (0..FLOATS).map(|i| 6.0 + i as f32).collect();
                let second: Vec<f32> = (first.iter().zip(0..FLOATS))
                    .map(|(x, i)| x * 2.0 + i as f32)
                    .collect();
                held(&between, FLOATS as usize * 4) == floats(&first)
                    && held(&sums, FLOATS as usize * 4) == floats(&second)
            }
            2 => read(&color, 4)[..8] == [0, 255, 255, 255, 0, 255, 255, 255],
            3 => held(&copied, texels as usize) == vec![0x40; texels as usize],
            4 => read(&color, 4)[..4] == [0, 255, 255, 255],
            5 => held(&under, row as usize) == vec![255; row as usize],
            _ => held(&stencil, (WIDE * WIDE) as usize) == vec![0; (WIDE * WIDE) as usize],
        };

        let mut wrong = Vec::new();
        for frame in 0..3 {
            for (at, what) in STEPS.iter().enumerate() {
                settled(device);
                let before = counters.metrics();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                step(&command_buffer, at);
                run(name, &command_buffer);
                drop(command_buffer);
                let got = growth(&before, &counters.metrics());
                if !done(at) {
                    wrong.push(format!("frame {frame}, {what}: other bytes than it writes"));
                }
                if frame == 0 {
                    continue;
                }
                let want = growths(&expected(form, at));
                if got != want {
                    wrong.push(format!(
                        "frame {frame}, {what}: {}; expected {}",
                        shown(&got),
                        shown(&want)
                    ));
                }
            }
        }
        assert!(wrong.is_empty(), "{name}: {form:?}:\n{}", wrong.join("\n"));
        println!("{name}: {form:?}: each step's counts are the form's");
        drop((over, under));
    }

    /// The counts of `got` that are not 0, each by its name.
    fn shown(got: &[u64]) -> String {
        let named = NAMES.iter().zip(got).filter(|(_, count)| **count != 0);
        let named: Vec<String> = named
            .map(|(name, count)| format!("{name} {count}"))
            .collect();
        named.join(", ")
    }

    /// [`NAMES`]' growth where the counters `named` grow by their numbers and no other does.
    fn growths(named: &[(&str, u64)]) -> Vec<u64> {
        for (name, _) in named {
            assert!(NAMES.contains(name), "{name} is no counter of the test's");
        }
        (NAMES.iter())
            .map(|name| (named.iter().find(|(of, _)| of == name)).map_or(0, |&(_, count)| count))
            .collect()
    }

    /// What step `at` of a frame counts on a device of `form`: the counters that grow.
    fn expected(form: Form, at: usize) -> Vec<(&'static str, u64)> {
        let copies = u64::from(form.copies);
        let moves = u64::from(form.moves);
        let mut counts = match at {
            // One capture for the three changed ranges, 48 bytes, 16 and 48, of a buffer no
            // command has written: its 4096 bytes whole.
            0 => vec![
                ("runtime_command_buffers", copies),
                ("passes", 2),
                ("barriers", 2 + copies + 3 * moves),
                ("upload_barriers", copies),
                ("home_moves", 4 * moves),
                ("managed_bytes_captured", 4096 * copies),
                ("pushes", 1),
            ],
            1 => {
                let (pushes, sets) = match form.bound {
                    true => (1, 2),
                    false => (2, 0),
                };
                vec![
                    ("passes", 2),
                    ("barriers", 2 + 2 * copies),
                    ("ring_writes", 2),
                    ("pushes", pushes),
                    ("buffer_sets_written", sets),
                    ("synchronizations", 1),
                ]
            }
            2 => vec![
                ("passes", 2),
                ("barriers", 2 + 3 * moves),
                ("home_moves", 4 * moves),
                ("pushes", 2),
            ],
            // One after each of the four and the end's, and one before each that moves an image:
            // the first two, whose destinations they write whole, and, where a copy takes its
            // source from home, the third.
            3 => vec![
                ("passes", 1),
                ("barriers", 7 + moves),
                ("home_moves", 6 * moves),
            ],
            4 => {
                let (barriers, home) = match (form.looped, form.moves) {
                    (true, true) => (7, 2),
                    (true, false) => (5, 0),
                    (false, true) => (7, 4),
                    (false, false) => (4, 0),
                };
                // Two of them between the three draws, where the pipeline does not order them.
                let barriers = barriers - 2 * u64::from(form.ordered);
                vec![
                    ("passes", 2),
                    ("barriers", barriers),
                    ("home_moves", home),
                    ("pushes", 2),
                ]
            }
            // The buffer into the image, the image back before the draw that reads the buffer, and
            // back again at the pass's end: the target's texels each time.
            5 => {
                let bytes = 3 * u64::from(WIDE * ROWS) * 4;
                vec![
                    ("runtime_command_buffers", 1),
                    ("passes", 1),
                    ("barriers", 8),
                    ("upload_barriers", 3),
                    ("submit_barriers", 3),
                    ("home_moves", 5 * moves),
                    ("bytes_copied", bytes),
                    ("over_copies", 3),
                    ("over_copy_bytes", bytes),
                    ("pushes", 2),
                ]
            }
            // The zeros go in an upload ahead of the blit, copied on every device.
            _ => vec![
                ("runtime_command_buffers", 1),
                ("passes", 1),
                ("barriers", 5 + moves),
                ("upload_barriers", 3),
                ("submit_barriers", 2),
                ("home_moves", 3 * moves),
                ("texture_clears", 1),
            ],
        };
        counts.push(("submissions", 1));
        counts
    }

    /// The frame on each device as it is, and with a device copy of a Managed buffer.
    #[test]
    fn every_device_counts_a_frame_exactly() {
        let Some(library) = examples() else {
            return;
        };
        each_device_in_both_forms(Label::FrameCounts, |name, _, device| {
            frames(name, &device, &library);
        });
    }

    /// The frame on each device as if it had no attachment feedback loop.
    #[test]
    fn every_device_without_the_loop_counts_a_frame_exactly() {
        let Some(library) = examples() else {
            return;
        };
        each_device_with(
            Label::FrameCountsWithoutTheLoop,
            transient_options,
            |name, _, device| {
                frames(name, &device, &library);
            },
        );
    }
}
