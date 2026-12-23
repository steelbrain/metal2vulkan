//! What the barrier after a render pass names (`crate::command`).
//!
//! The images alone that a pass rendered into or resolved into where nothing else reaches their
//! memory; every write of memory after any other: a draw that wrote memory, a target placed in a
//! heap or in place over a buffer. Read off the barrier commands the device's table saw
//! (`crate::tests::layouts`). And between two commands with nothing unordered, none: a run of
//! copies records one barrier between two.
//!
//! The values each order needs are read back on every device: a fresh target read by the next
//! pass's vertex function, at its first draw and at a later one; a target's bytes read through the
//! buffer it lies over; a buffer that a fragment function wrote, as the next pass's indices; a
//! target placed in a heap whose bytes a buffer then writes, and the reverse.
//!
//! `llvm-as` assembles the shaders; without it the tests that draw skip visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{
        descriptor, examples, floats, library, pass, read, readable, run, state, target, texels,
        vertices, Buffers, BLUE, GREEN, SIDE,
    };
    use crate::tests::labels::Label;
    use crate::tests::layouts::{global_barriers, Recording};
    use crate::{
        ColorAttachmentDescriptor, CommandBuffer, CullMode, Error, FunctionDescriptor, HeapRange,
        IndexBuffer, IndexClass, IndexType, Library, LoadAction, MemoryClass, PixelFormat,
        PrimitiveType, RenderPassDescriptor, RenderPipelineDescriptor, StageSource, StorageMode,
        StoreAction, Texture, TextureDescriptor, TextureType, TextureUsage,
    };
    use metal2vulkan::metal::ColorWriteMask;
    use metal2vulkan_devtools::{engine_dir, fixtures_dir};

    fn done(name: &str, result: Result<(), Error>) {
        result.unwrap_or_else(|error| panic!("{name}: {error}"));
    }

    /// Records a pass that clears `color` to `to` and draws nothing.
    fn cleared(name: &str, cb: &CommandBuffer, color: &Texture, to: [f32; 4]) {
        let mut d = pass(color, None);
        d.color_attachments[0].store_action = StoreAction::Store;
        let [red, green, blue, alpha] = to.map(f64::from);
        d.color_attachments[0].clear_color = crate::ClearColor {
            red,
            green,
            blue,
            alpha,
        };
        (cb.render_command_encoder(&d))
            .unwrap_or_else(|error| panic!("{name}: {error}"))
            .end_encoding();
    }

    /// The library's function `name` as a stage of a pipeline.
    fn function(library: &Library, name: &str) -> StageSource {
        StageSource::Function(FunctionDescriptor::new(
            library.function(name).expect("the function"),
        ))
    }

    /// One command buffer of two passes, the second sampling what the first cleared green: the
    /// barriers between them name images alone, on every device, whether they move them or not. So
    /// its only global barrier is its end's. The texel read is the first pass's.
    #[test]
    fn every_device_names_the_images_a_pass_wrote_in_the_barrier_after_it() {
        let Some(examples) = examples() else {
            return;
        };
        let sampling = descriptor(&examples, "first_texel_fragment", PixelFormat::RGBA8Unorm);
        let _recording = Recording::start();
        each_device(Label::PassBarrierImages, |name, _, device| {
            let handle = device.core().device.handle();
            (device.grant_indices(IndexClass::Texture, 4096, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let sampling = state(name, &device, &sampling);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let first = readable(&device, PixelFormat::RGBA8Unorm, 1, 4096);
            let usage = TextureUsage::RENDER_TARGET;
            let second = target(&device, PixelFormat::RGBA8Unorm, usage);
            let queue = device.new_command_queue(4).expect("a queue");
            let before = global_barriers(handle);
            let cb = queue.command_buffer().expect("a command buffer");
            cleared(name, &cb, &first, GREEN);
            let mut encoder = (cb.render_command_encoder(&pass(&second, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            done(name, encoder.set_render_pipeline_state(&sampling));
            done(name, encoder.set_vertex_buffer(Some(&positions), 0, 0));
            done(name, encoder.set_vertex_buffer(Some(&colors), 0, 1));
            done(name, encoder.set_fragment_texture(Some(&first), 0));
            done(
                name,
                encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0),
            );
            encoder.end_encoding();
            run(name, &cb);
            let globals = global_barriers(handle) - before;
            println!("pass barriers: {name}: two passes, {globals} global barriers");
            assert_eq!(
                read(&second, 4),
                texels(|_, _| [0.0, 1.0, 1.0, 1.0]),
                "{name}: the first pass's green plus the draw's blue"
            );
            assert_eq!(globals, 1, "{name}: global barriers, the end's alone");
        });
    }

    /// Three copies between separate buffers in one encoder record four barriers: one before the
    /// first, and one after each, which the next needs no other beside. The bytes are the source's.
    #[test]
    fn every_device_records_one_barrier_between_two_copies() {
        each_device(Label::PassBarrierCopies, |name, _, device| {
            let mut buffers = Buffers::new(&device);
            let chain: Vec<_> = (0..4u8)
                .map(|n| buffers.of(&device, &[7 * n + 1; 64]))
                .collect();
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            let before = counters.metrics().blit_barriers;
            let cb = queue.command_buffer().expect("a command buffer");
            // Something unordered before the first copy.
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            cleared(name, &cb, &color, GREEN);
            let mut blit = cb.blit_command_encoder().expect("a blit encoder");
            for pair in chain.windows(2) {
                done(
                    name,
                    blit.copy_from_buffer_to_buffer(&pair[0], 0, &pair[1], 0, 64),
                );
            }
            blit.end_encoding();
            run(name, &cb);
            let recorded = counters.metrics().blit_barriers - before;
            println!("pass barriers: {name}: three copies, {recorded} blit barriers");
            let last = chain[3].contents().expect("a Shared buffer");
            // SAFETY: the buffer is alive, 64 bytes long, and no pending command reaches it.
            let bytes = unsafe { std::slice::from_raw_parts(last.as_ptr(), 64) };
            assert_eq!(
                bytes, [1; 64],
                "{name}: the first buffer's bytes in the last"
            );
            assert_eq!(recorded, 4, "{name}: blit barriers");
        });
    }

    /// A pass clears a texture, and the next pass's vertex function reads it, at the pass's first
    /// draw and at one behind a draw that does not: each sees the clear's colour. The barrier
    /// between the passes names images alone and reaches the vertex stage all the same.
    #[test]
    fn every_device_reads_a_fresh_target_from_the_next_pass_s_vertex_function() {
        let Some(library) = library(&engine_dir().join("var_reads.ll")) else {
            return;
        };
        let color = |d: &mut RenderPipelineDescriptor| {
            for c in d.color_attachments.iter_mut().take(3) {
                *c = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
            }
        };
        let mut reading = RenderPipelineDescriptor::new(function(&library, "var_probe_read"));
        reading.fragment = Some(function(&library, "var_seen_own"));
        color(&mut reading);
        let mut solid = RenderPipelineDescriptor::new(function(&library, "var_rect"));
        solid.fragment = Some(function(&library, "var_solid"));
        color(&mut solid);
        for c in solid.color_attachments.iter_mut().take(3).skip(1).flatten() {
            c.write_mask = ColorWriteMask::NONE;
        }
        let _recording = Recording::start();
        each_device(Label::PassBarrierVertexReads, |name, _, device| {
            let handle = device.core().device.handle();
            (device.grant_indices(IndexClass::Texture, 4096, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let reading = state(name, &device, &reading);
            let solid = state(name, &device, &solid);
            let fresh = readable(&device, PixelFormat::RGBA8Unorm, 1, 4096);
            let usage = TextureUsage::RENDER_TARGET;
            let seen = [0; 3].map(|_: i32| target(&device, PixelFormat::RGBA8Unorm, usage));
            let queue = device.new_command_queue(4).expect("a queue");
            for later in [false, true] {
                let before = global_barriers(handle);
                let cb = queue.command_buffer().expect("a command buffer");
                cleared(name, &cb, &fresh, if later { BLUE } else { GREEN });
                let mut d = RenderPassDescriptor::default();
                for (c, texture) in d.color_attachments.iter_mut().zip(&seen) {
                    c.texture = Some(texture.clone());
                    c.load_action = LoadAction::Clear;
                    c.store_action = StoreAction::Store;
                }
                let mut encoder = (cb.render_command_encoder(&d))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let whole = [-1.0, -1.0, 1.0, 1.0];
                if later {
                    done(name, encoder.set_render_pipeline_state(&solid));
                    done(name, encoder.set_vertex_bytes(&floats(&whole), 0));
                    done(name, encoder.set_fragment_bytes(&floats(&BLUE), 0));
                    done(
                        name,
                        encoder.draw_primitives(PrimitiveType::Triangle, 0, 6, 1, 0),
                    );
                }
                let mut probe = floats(&whole);
                probe.extend([1u32, 1, 0, 0].iter().flat_map(|word| word.to_le_bytes()));
                done(name, encoder.set_render_pipeline_state(&reading));
                done(name, encoder.set_vertex_bytes(&probe, 0));
                done(name, encoder.set_vertex_texture(Some(&fresh), 0));
                done(name, encoder.set_fragment_bytes(&floats(&GREEN), 0));
                done(name, encoder.set_fragment_texture(Some(&fresh), 0));
                done(
                    name,
                    encoder.draw_primitives(PrimitiveType::Triangle, 0, 6, 1, 0),
                );
                encoder.end_encoding();
                run(name, &cb);
                let globals = global_barriers(handle) - before;
                let want = if later { BLUE } else { GREEN };
                assert_eq!(
                    read(&seen[1], 4),
                    texels(|_, _| want),
                    "{name}: behind a draw {later}: what the vertex function read"
                );
                assert_eq!(globals, 1, "{name}: behind a draw {later}: global barriers");
            }
        });
    }

    /// The writes a barrier of images would not reach, each ordered by a global one: a target in
    /// place over a buffer, whose bytes a blit then copies through the buffer; and a buffer a
    /// fragment function wrote, whose words the next pass draws by as its indices.
    #[test]
    fn every_device_orders_a_pass_s_writes_of_memory_other_resources_reach() {
        let (Some(writes), Some(examples)) = (
            library(&fixtures_dir().join("examples/lost_writes.ll")),
            examples(),
        ) else {
            return;
        };
        let format = PixelFormat::RGBA8Unorm;
        let mut counting = RenderPipelineDescriptor::new(function(&writes, "lw_cover"));
        counting.fragment = Some(function(&writes, "lw_late_write"));
        counting.color_attachments[0] = Some(ColorAttachmentDescriptor::new(format));
        let colored = descriptor(&examples, "colored_fragment", format);
        let _recording = Recording::start();
        each_device(Label::PassBarrierMemory, |name, _, device| {
            let handle = device.core().device.handle();
            (device.grant_indices(IndexClass::Texture, 4096, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let mut buffers = Buffers::new(&device);
            let usage = TextureUsage::RENDER_TARGET;

            let row = 256;
            let bytes = row * u64::from(SIDE);
            let (under, copied) = (
                buffers.of(&device, &vec![0; bytes as usize]),
                buffers.of(&device, &vec![0; bytes as usize]),
            );
            let mut d = TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
            d.usage = usage;
            d.storage_mode = StorageMode::Shared;
            let over = (under.new_texture(&d, Some(4097), 0, row))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let before = global_barriers(handle);
            let cb = queue.command_buffer().expect("a command buffer");
            cleared(name, &cb, &over, GREEN);
            let mut blit = cb.blit_command_encoder().expect("a blit encoder");
            done(
                name,
                blit.copy_from_buffer_to_buffer(&under, 0, &copied, 0, bytes),
            );
            blit.end_encoding();
            run(name, &cb);
            let globals = global_barriers(handle) - before;
            let held = copied.contents().expect("a Shared buffer");
            // SAFETY: the buffer is alive, `bytes` long, and no pending command reaches it.
            let held = unsafe { std::slice::from_raw_parts(held.as_ptr(), bytes as usize) };
            for y in 0..SIDE as usize {
                assert_eq!(
                    held[y * row as usize..][..4 * SIDE as usize],
                    [0, 255, 0, 255].repeat(SIDE as usize),
                    "{name}: row {y} through the buffer the target lies over"
                );
            }
            assert!(globals >= 3, "{name}: over a buffer: {globals} globals");

            // The fragment function adds 1 to the first index for each of its runs, one a pixel.
            let first = 3u32.wrapping_sub(SIDE * SIDE);
            let words: Vec<u8> = ([first, 4, 5].iter().flat_map(|w| w.to_le_bytes())).collect();
            let indices = buffers.of(&device, &words);
            let (positions, colors) = vertices(&device, &mut buffers);
            let counting = state(name, &device, &counting);
            let colored = state(name, &device, &colored);
            let mut d = TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
            d.usage = TextureUsage::SHADER_WRITE;
            d.storage_mode = StorageMode::Private;
            let stored = (device.new_texture(&d, Some(4096)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let [counted, drawn] = [0; 2].map(|_: i32| target(&device, format, usage));
            let before = global_barriers(handle);
            let cb = queue.command_buffer().expect("a command buffer");
            let mut encoder = (cb.render_command_encoder(&pass(&counted, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            encoder.set_cull_mode(CullMode::None);
            done(name, encoder.set_render_pipeline_state(&counting));
            done(name, encoder.set_fragment_texture(Some(&stored), 0));
            done(name, encoder.set_fragment_buffer(Some(&indices), 0, 0));
            let triangle = PrimitiveType::Triangle;
            done(name, encoder.draw_primitives(triangle, 0, 3, 1, 0));
            encoder.end_encoding();
            let mut encoder = (cb.render_command_encoder(&pass(&drawn, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            done(name, encoder.set_render_pipeline_state(&colored));
            done(name, encoder.set_vertex_buffer(Some(&positions), 0, 0));
            done(name, encoder.set_vertex_buffer(Some(&colors), 0, 1));
            let index = IndexBuffer {
                buffer: &indices,
                offset: 0,
                index_type: IndexType::UInt32,
            };
            done(
                name,
                encoder.draw_indexed_primitives(triangle, 3, index, 1, 0, 0),
            );
            encoder.end_encoding();
            run(name, &cb);
            let globals = global_barriers(handle) - before;
            assert_eq!(
                read(&drawn, 4),
                texels(|_, _| BLUE),
                "{name}: the triangle of the indices the fragment function left"
            );
            assert_eq!(globals, 2, "{name}: a draw that wrote memory: globals");
        });
    }

    /// A target placed in a heap, and a buffer over its bytes: a pass renders the target, another
    /// pass renders elsewhere, and a blit fills the buffer, whose bytes are then the fill's; and
    /// the reverse, whose texels are the pass's. The barrier after the pass is a global one, as is
    /// the one ahead of the buffer's write.
    #[test]
    fn every_device_orders_a_heap_target_and_a_buffer_over_its_bytes() {
        let _recording = Recording::start();
        each_device(Label::PassBarrierHeap, |name, _, device| {
            let handle = device.core().device.handle();
            let len = MemoryClass::Private.block_len();
            let block = (device.take_block(MemoryClass::Private, len))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let heap = HeapRange {
                block: block.id,
                offset: 0,
                len,
            };
            const WIDE: u32 = 256;
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, WIDE, WIDE);
            d.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
            d.storage_mode = StorageMode::Private;
            (device.grant_indices(IndexClass::Texture, 4096, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let placed = (device.new_heap_texture(&d, Some(4096), heap, 0))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let bytes = u64::from(WIDE * WIDE * 4);
            let over = (device.new_heap_buffer(heap, 0, bytes))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut buffers = Buffers::sized(&device, MemoryClass::Shared.block_len());
            let out = buffers.of(&device, &vec![0; bytes as usize]);
            let usage = TextureUsage::RENDER_TARGET;
            let elsewhere = target(&device, PixelFormat::RGBA8Unorm, usage);
            let held = || {
                let contents = out.contents().expect("a Shared buffer");
                // SAFETY: the buffer is alive, `bytes` long, and no pending command reaches it.
                unsafe { std::slice::from_raw_parts(contents.as_ptr(), bytes as usize) }.to_vec()
            };
            let queue = device.new_command_queue(4).expect("a queue");
            let before = global_barriers(handle);
            let cb = queue.command_buffer().expect("a command buffer");
            cleared(name, &cb, &placed, GREEN);
            cleared(name, &cb, &elsewhere, BLUE);
            let mut blit = cb.blit_command_encoder().expect("a blit encoder");
            done(name, blit.fill_buffer(&over, 0..bytes, 0x5a));
            done(
                name,
                blit.copy_from_buffer_to_buffer(&over, 0, &out, 0, bytes),
            );
            blit.end_encoding();
            run(name, &cb);
            let globals = global_barriers(handle) - before;
            assert!(
                held().iter().all(|&byte| byte == 0x5a),
                "{name}: the buffer's bytes, written over the target's"
            );
            println!("pass barriers: {name}: a buffer over a heap target: {globals} globals");
            assert!(globals >= 5, "{name}: {globals} global barriers");
            let cb = queue.command_buffer().expect("a command buffer");
            let mut blit = cb.blit_command_encoder().expect("a blit encoder");
            done(name, blit.fill_buffer(&over, 0..bytes, 0x33));
            blit.end_encoding();
            cleared(name, &cb, &placed, GREEN);
            cleared(name, &cb, &elsewhere, BLUE);
            let mut blit = cb.blit_command_encoder().expect("a blit encoder");
            let layout = crate::BufferLayout {
                offset: 0,
                bytes_per_row: u64::from(WIDE * 4),
                bytes_per_image: bytes,
            };
            done(
                name,
                blit.copy_from_texture_to_buffer(
                    &placed,
                    crate::TexturePlace::default(),
                    [WIDE, WIDE, 1],
                    &out,
                    layout,
                ),
            );
            blit.end_encoding();
            run(name, &cb);
            assert_eq!(
                held(),
                [0, 255, 0, 255].repeat((WIDE * WIDE) as usize),
                "{name}: the target's texels, rendered over the buffer's bytes"
            );
            drop((placed, over, elsewhere, out, buffers, queue));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }
}
