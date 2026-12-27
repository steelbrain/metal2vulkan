//! What a pass's stages before its fragments see of the passes before it (`crate::unordered`).
//!
//! Between two passes that wrote their images alone the fragment stages wait and the others run
//! ahead, unless the pass's first draw is of a render pipeline state a stage of which could tell:
//! then every stage waits. Each kind of thing such a stage can tell is read back here behind a pass
//! long enough that a stage that did not wait reads what was there before: an image the pass before
//! renders, read through a texture; a buffer its fragment function writes, read as vertices and as
//! an indirect draw's arguments; and the reverse, a buffer its fragments read that a vertex function
//! writes. Such a state's later draw finds the pass too far ahead: the rendering ends for it once,
//! and the next pass that begins with the same state waits with every stage from its start. A copy
//! after such passes waits for all of them, and nothing is left waiting past a command buffer's end;
//! so do the copy of the visibility results a pass counted and a resolve with no rendering, which is
//! a transfer. Without unified image layouts the barrier that moves a pass's images home at its end
//! has every stage wait, so nothing runs ahead there and the values alone are held.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod on_device {
    use crate::command::LoopEvent;
    use crate::tests::command::on_device::ran;
    use crate::tests::command::on_device::{each_device, each_device_with};
    use crate::tests::draw::on_device::{
        self as draw, examples, floats, library, stage, state, Buffers, BLUE, GREEN,
    };
    use crate::tests::indirect::on_device as indirect;
    use crate::tests::layouts::{fragment_barriers, Recording};
    use crate::{
        Buffer, BufferLayout, ColorAttachmentDescriptor, CommandBuffer, CullMode, Device,
        DeviceOptions, Error, IndexClass, Library, LoadAction, MeshPipelineDescriptor, PixelFormat,
        PrimitiveType, RenderCommandEncoder, RenderPassDescriptor, RenderPipelineDescriptor,
        RenderPipelineState, ScissorRect, StorageMode, StoreAction, Texture, TextureDescriptor,
        TexturePlace, TextureType, TextureUsage, VisibilityResultMode,
    };
    use metal2vulkan::metal::ColorWriteMask;
    use metal2vulkan::pipeline::TessellationDescriptor;
    use metal2vulkan_devtools::{engine_dir, fixtures_dir};

    pub(crate) const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
    /// The long pass's target, texels a side, and how many times it is drawn over.
    pub(crate) const LONG: u32 = 512;
    pub(crate) const TIMES: u32 = 256;
    /// The corners of clip space, as `var_rect` takes them.
    pub(crate) const WHOLE: [f32; 4] = [-1.0, -1.0, 1.0, 1.0];

    pub(crate) fn done<T>(name: &str, result: Result<T, Error>) -> T {
        result.unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    /// A pipeline of `vertex` and `fragment` that renders `colors` attachments and, past the first,
    /// writes them where `writes`.
    pub(crate) fn pipeline(
        library: &Library,
        [vertex, fragment]: [&str; 2],
        (colors, samples): (usize, u32),
        writes: bool,
    ) -> RenderPipelineDescriptor {
        let mut d = RenderPipelineDescriptor::new(stage(library, vertex));
        d.fragment = Some(stage(library, fragment));
        d.raster_sample_count = samples;
        for (at, c) in d.color_attachments.iter_mut().take(colors).enumerate() {
            let mut color = ColorAttachmentDescriptor::new(FORMAT);
            if at > 0 && !writes {
                color.write_mask = ColorWriteMask::NONE;
            }
            *c = Some(color);
        }
        d
    }

    /// A Private target of `side` texels a side, which shaders read through index `index`.
    pub(crate) fn target(device: &Device, side: u32, index: Option<u32>) -> Texture {
        let mut d = TextureDescriptor::new(TextureType::Type2D, FORMAT, side, side);
        d.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
        d.storage_mode = StorageMode::Private;
        match index {
            Some(_) => device.new_texture(&d, index),
            None => device.new_texture_for_views(&d),
        }
        .unwrap_or_else(|error| panic!("a target: {error}"))
    }

    /// A pass over `colors` that clears each to blue and stores it.
    pub(crate) fn blue(colors: &[Texture]) -> RenderPassDescriptor {
        let mut d = RenderPassDescriptor::default();
        for (c, texture) in d.color_attachments.iter_mut().zip(colors) {
            c.texture = Some(texture.clone());
            c.load_action = LoadAction::Clear;
            c.store_action = StoreAction::Store;
            let [red, green, blue, alpha] = BLUE.map(f64::from);
            c.clear_color = crate::ClearColor::new(red, green, blue, alpha);
        }
        d
    }

    /// The long pass: `color` cleared blue, then drawn over green [`TIMES`] times, the colour read
    /// from `from` where it is given.
    pub(crate) fn long(
        name: &str,
        cb: &CommandBuffer,
        color: &Texture,
        solid: &RenderPipelineState,
        from: Option<&Buffer>,
    ) {
        long_open(name, cb, color, solid, from).end_encoding();
    }

    /// The encoder of [`long`], not ended.
    pub(crate) fn long_open(
        name: &str,
        cb: &CommandBuffer,
        color: &Texture,
        solid: &RenderPipelineState,
        from: Option<&Buffer>,
    ) -> RenderCommandEncoder {
        let mut encoder = done(
            name,
            cb.render_command_encoder(&blue(std::slice::from_ref(color))),
        );
        done(name, encoder.set_render_pipeline_state(solid));
        done(name, encoder.set_vertex_bytes(&floats(&WHOLE), 0));
        match from {
            Some(_) => done(name, encoder.set_fragment_buffer(from, 0, 0)),
            None => done(name, encoder.set_fragment_bytes(&floats(&GREEN), 0)),
        }
        done(
            name,
            encoder.draw_primitives(PrimitiveType::Triangle, 0, 6, TIMES, 0),
        );
        encoder
    }

    /// Texel `at` of `texture`, copied by a command buffer of its own.
    pub(crate) fn texel(name: &str, device: &Device, texture: &Texture, at: u32) -> [u8; 4] {
        let mut buffers = Buffers::new(device);
        let into = buffers.of(device, &[7; 256]);
        let queue = device.new_command_queue(1).expect("a queue");
        let cb = queue.command_buffer().expect("a command buffer");
        copy(name, &cb, texture, at, &into);
        ran(name, &cb);
        first(&into)
    }

    /// Records the copy of texel `at` of `texture` to the start of `into`.
    pub(crate) fn copy(name: &str, cb: &CommandBuffer, texture: &Texture, at: u32, into: &Buffer) {
        let mut blit = done(name, cb.blit_command_encoder());
        let from = TexturePlace {
            origin: [at, at, 0],
            ..TexturePlace::default()
        };
        let layout = BufferLayout {
            offset: 0,
            bytes_per_row: 256,
            bytes_per_image: 256,
        };
        done(
            name,
            blit.copy_from_texture_to_buffer(texture, from, [1, 1, 1], into, layout),
        );
        blit.end_encoding();
    }

    pub(crate) fn first(buffer: &Buffer) -> [u8; 4] {
        let held = buffer.contents().expect("a Shared buffer");
        // SAFETY: the buffer is alive, at least 4 bytes long, and no pending command reaches it.
        unsafe { held.cast::<[u8; 4]>().as_ptr().read() }
    }

    pub(crate) const GREEN8: [u8; 4] = [0, 255, 0, 255];

    /// The barriers of the fragment stages alone before `passes` passes, the first of which finds
    /// nothing unordered. Without unified image layouts each pass moves its target from home by one
    /// such barrier, the first too, and its end moves it back by a barrier of every stage.
    fn ahead_of(device: &Device, passes: u64) -> u64 {
        match device.core().capabilities.unified_layouts {
            true => passes - 1,
            false => passes,
        }
    }

    /// The passes counted so far that waited with every stage from their start, by cause: a texture
    /// slot, a write and an address before the fragments, an execution, and what the state of their
    /// first draw remembers.
    fn waited(device: &Device) -> [u64; 5] {
        let m = device.counters().metrics();
        [
            m.early_passes_vertex_texture,
            m.early_passes_vertex_write,
            m.early_passes_vertex_address,
            m.early_passes_execution,
            m.early_passes_remembered,
        ]
    }

    /// Whether a pass waits for the passes before it with every stage where it draws with `state`.
    fn early(state: &RenderPipelineState) -> bool {
        state.inner.compiled.draws.early.is_some()
    }

    /// The draw whose vertex function reads the long pass's last texel through a texture and whose
    /// fragments write it to the pass's second colour.
    pub(crate) fn read_last(
        name: &str,
        encoder: &mut crate::RenderCommandEncoder,
        reading: &RenderPipelineState,
        fresh: &Texture,
    ) {
        let mut probe = floats(&WHOLE);
        probe.extend(([LONG - 1, LONG - 1, 0, 0].iter()).flat_map(|word| word.to_le_bytes()));
        done(name, encoder.set_render_pipeline_state(reading));
        done(name, encoder.set_vertex_bytes(&probe, 0));
        done(name, encoder.set_vertex_texture(Some(fresh), 0));
        done(name, encoder.set_fragment_bytes(&floats(&GREEN), 0));
        done(
            name,
            encoder.draw_primitives(PrimitiveType::Triangle, 0, 6, 1, 0),
        );
    }

    /// A vertex function samples what the last pass drew: the barrier before a pass that starts
    /// with a state that reads so has its stage wait. That state is alive as the passes before it
    /// begin, which draw with another: their vertex stages run ahead.
    #[test]
    fn every_device_reads_the_last_pass_s_image_from_a_vertex_function() {
        let library = library(&engine_dir().join("var_reads.ll"));
        let solid = pipeline(&library, ["var_rect", "var_solid"], (1, 1), true);
        let reading = pipeline(&library, ["var_probe_read", "var_seen"], (2, 1), true);
        let _recording = Recording::start();
        each_device(|name, _, device| {
            let handle = device.core().device.handle();
            done(name, device.grant_indices(IndexClass::Texture, 4096, 1));
            let solid = state(name, &device, &solid);
            let reading = state(name, &device, &reading);
            assert!(early(&reading), "{name}: the state reads early");
            let fresh = target(&device, LONG, Some(4096));
            let seen = [0; 2].map(|_: i32| target(&device, 8, None));
            let queue = device.new_command_queue(4).expect("a queue");
            let before = fragment_barriers(handle);
            let cb = queue.command_buffer().expect("a command buffer");
            long(name, &cb, &fresh, &solid, None);
            long(name, &cb, &fresh, &solid, None);
            let mut encoder = done(name, cb.render_command_encoder(&blue(&seen)));
            read_last(name, &mut encoder, &reading, &fresh);
            encoder.end_encoding();
            ran(name, &cb);
            drop(cb);
            assert_eq!(
                waited(&device),
                [1, 0, 0, 0, 0],
                "{name}: why passes waited"
            );
            let ahead = fragment_barriers(handle) - before;
            assert_eq!(
                texel(name, &device, &seen[1], 0),
                GREEN8,
                "{name}: what the vertex function read"
            );
            assert_eq!(
                ahead,
                ahead_of(&device, 2),
                "{name}: barriers of the fragment stages alone, the passes before's"
            );
        });
    }

    /// The same read behind a draw of another state: the pass began with its vertex stage ahead, so
    /// its rendering ends once for the draw, in one of plain attachments and in a multisampled
    /// memoryless one that resolves. The next pass that starts with the same state begins with
    /// every stage waiting, and its rendering ends for nothing; one that starts with another state
    /// still runs ahead. Without unified image layouts the pass before ends with a barrier of every
    /// stage, which moves its target home: no rendering ends for the read, and nothing is
    /// remembered, without the attachment feedback loop as well, where the pass moves its own
    /// attachments to the general layout for its fragments' input attachments.
    #[test]
    fn every_device_ends_a_rendering_once_for_a_later_draw_that_reads_before_the_fragments() {
        let library = library(&engine_dir().join("var_reads.ll"));
        let _recording = Recording::start();
        each_device(|name, _, device| {
            let handle = device.core().device.handle();
            done(name, device.grant_indices(IndexClass::Texture, 4096, 1));
            let long_state = pipeline(&library, ["var_rect", "var_solid"], (1, 1), true);
            let long_state = state(name, &device, &long_state);
            let fresh = target(&device, LONG, Some(4096));
            let queue = device.new_command_queue(4).expect("a queue");
            let behind = device.core().capabilities.unified_layouts;
            for samples in [1, 4] {
                // The pass shares nothing with the one before until that draw, and waits for
                // nothing where it resolves nothing (`crate::unordered`).
                let apart = u64::from(behind && samples == 1);
                let of = |names, writes| pipeline(&library, names, (2, samples), writes);
                let solid = state(name, &device, &of(["var_rect", "var_solid"], false));
                let reading = state(name, &device, &of(["var_probe_read", "var_seen"], true));
                let seen = [0; 2].map(|_: i32| target(&device, 8, None));
                let mut d = blue(&seen);
                if samples > 1 {
                    for c in d.color_attachments.iter_mut().take(2) {
                        let mut many =
                            TextureDescriptor::new(TextureType::Type2DMultisample, FORMAT, 8, 8);
                        many.sample_count = samples;
                        many.usage = TextureUsage::RENDER_TARGET;
                        many.storage_mode = StorageMode::Memoryless;
                        let many = done(name, device.new_texture_for_views(&many));
                        c.resolve_texture = c.texture.replace(many);
                        c.store_action = StoreAction::MultisampleResolve;
                    }
                }
                let interrupts = || device.counters().metrics().rendering_interrupts;
                for (time, ahead_expected, ended) in [
                    ("first", ahead_of(&device, 2) - apart, u64::from(behind)),
                    ("next", ahead_of(&device, if behind { 1 } else { 2 }), 0),
                ] {
                    let what = format!("{name}: {samples} samples: the {time} pass");
                    let (before, interrupted) = (fragment_barriers(handle), interrupts());
                    let cb = queue.command_buffer().expect("a command buffer");
                    long(name, &cb, &fresh, &long_state, None);
                    let mut encoder = done(name, cb.render_command_encoder(&d));
                    done(name, encoder.set_render_pipeline_state(&solid));
                    done(name, encoder.set_vertex_bytes(&floats(&WHOLE), 0));
                    done(name, encoder.set_fragment_bytes(&floats(&BLUE), 0));
                    let triangle = PrimitiveType::Triangle;
                    done(name, encoder.draw_primitives(triangle, 0, 6, 1, 0));
                    let ahead = fragment_barriers(handle) - before;
                    read_last(name, &mut encoder, &reading, &fresh);
                    read_last(name, &mut encoder, &reading, &fresh);
                    encoder.end_encoding();
                    ran(name, &cb);
                    drop(cb);
                    let interrupted = interrupts() - interrupted;
                    println!(
                        "{what}: {ahead} barriers of the fragment stages alone, {interrupted} \
                         renderings ended, passes that waited {:?}",
                        waited(&device)
                    );
                    assert_eq!(
                        texel(name, &device, &seen[1], 0),
                        GREEN8,
                        "{what}: what the vertex function read"
                    );
                    assert_eq!(
                        texel(name, &device, &seen[0], 0),
                        GREEN8,
                        "{what}: its first colour"
                    );
                    assert_eq!(ahead, ahead_expected, "{what}: its first barrier");
                    assert_eq!(interrupted, ended, "{what}: renderings ended for its draws");
                    let remembered = match behind {
                        true => u64::from(samples > 1) + (1 - ended),
                        false => 0,
                    };
                    assert_eq!(waited(&device), [0, 0, 0, 0, remembered], "{what}: why");
                }
                // What that state remembers is its own: a pass that starts with another runs ahead.
                let before = fragment_barriers(handle);
                let cb = queue.command_buffer().expect("a command buffer");
                long(name, &cb, &fresh, &long_state, None);
                long(name, &cb, &fresh, &long_state, None);
                ran(name, &cb);
                assert_eq!(
                    fragment_barriers(handle) - before,
                    ahead_of(&device, 2),
                    "{name}: {samples} samples: a pass that starts with another state"
                );
            }
        });
    }

    /// A pass's fragment function writes a buffer the next pass's vertex function reads its
    /// positions from, and one an indirect draw takes its arguments from: each is the draw the
    /// write left. The function runs once, at the end of a long pass, and adds 1 to a word.
    #[test]
    fn every_device_draws_by_the_vertices_and_arguments_the_last_pass_wrote() {
        let (reads, writes, examples) = (
            library(&engine_dir().join("var_reads.ll")),
            library(&fixtures_dir().join("examples/lost_writes.ll")),
            examples(),
        );
        let solid = pipeline(&reads, ["var_rect", "var_solid"], (1, 1), true);
        let counting = pipeline(&writes, ["lw_cover", "lw_late_write"], (1, 1), true);
        let colored = pipeline(
            &examples,
            ["colored_vertex", "colored_fragment"],
            (1, 1),
            true,
        );
        let _recording = Recording::start();
        each_device(|name, _, device| {
            done(name, device.grant_indices(IndexClass::Texture, 4096, 1));
            let solid = state(name, &device, &solid);
            let counting = state(name, &device, &counting);
            let colored = state(name, &device, &colored);
            let mut d = TextureDescriptor::new(TextureType::Type2D, FORMAT, LONG, LONG);
            d.usage = TextureUsage::SHADER_WRITE;
            d.storage_mode = StorageMode::Private;
            let stored = done(name, device.new_texture(&d, Some(4096)));
            let (counted, drawn) = (target(&device, LONG, None), target(&device, 8, None));
            let mut buffers = Buffers::new(&device);
            // A triangle of no area at vertex 0 and one over the whole target at vertex 1, one x
            // of which is no number until 1 is added to its word.
            let corners = [-6.0, -1.0, -6.0, -1.0, 0.0, 5.0, 6.0, -1.0];
            let colors = buffers.of(&device, &floats(&[GREEN; 6].concat()));
            let queue = device.new_command_queue(4).expect("a queue");
            for indirect in [false, true] {
                let mut positions = floats(&corners);
                if !indirect {
                    positions[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
                }
                // Three vertices, one instance, from vertex 0, which becomes 1.
                let arguments = [3u32, 1, 0, 0];
                let positions = buffers.of(&device, &positions);
                let words: Vec<u8> = arguments.iter().flat_map(|w| w.to_le_bytes()).collect();
                let arguments = buffers.of(&device, &words);
                let (written, at) = match indirect {
                    true => (&arguments, 8),
                    false => (&positions, 16),
                };
                let cb = queue.command_buffer().expect("a command buffer");
                let pass = blue(std::slice::from_ref(&counted));
                let mut encoder = done(name, cb.render_command_encoder(&pass));
                encoder.set_cull_mode(CullMode::None);
                done(name, encoder.set_render_pipeline_state(&solid));
                done(name, encoder.set_vertex_bytes(&floats(&WHOLE), 0));
                done(name, encoder.set_fragment_bytes(&floats(&GREEN), 0));
                let triangle = PrimitiveType::Triangle;
                done(name, encoder.draw_primitives(triangle, 0, 6, TIMES, 0));
                let one = ScissorRect {
                    x: 0,
                    y: 0,
                    width: 1,
                    height: 1,
                };
                encoder.set_scissor_rect(one);
                done(name, encoder.set_render_pipeline_state(&counting));
                done(name, encoder.set_fragment_texture(Some(&stored), 0));
                done(name, encoder.set_fragment_buffer(Some(written), at, 0));
                done(name, encoder.draw_primitives(triangle, 0, 3, 1, 0));
                encoder.end_encoding();
                let pass = blue(std::slice::from_ref(&drawn));
                let mut encoder = done(name, cb.render_command_encoder(&pass));
                encoder.set_cull_mode(CullMode::None);
                done(name, encoder.set_render_pipeline_state(&colored));
                done(name, encoder.set_vertex_buffer(Some(&positions), 0, 0));
                done(name, encoder.set_vertex_buffer(Some(&colors), 0, 1));
                match indirect {
                    true => done(
                        name,
                        encoder.draw_primitives_indirect(triangle, &arguments, 0),
                    ),
                    false => done(name, encoder.draw_primitives(triangle, 1, 3, 1, 0)),
                }
                encoder.end_encoding();
                ran(name, &cb);
                for at in [0, 7] {
                    assert_eq!(
                        texel(name, &device, &drawn, at),
                        GREEN8,
                        "{name}: indirect {indirect}: texel {at} of the draw"
                    );
                }
            }
        });
    }

    /// A pass's fragments read their colour from a buffer the next pass's vertex function writes,
    /// with no barrier of the program's between the two: every fragment reads what was there
    /// before.
    #[test]
    fn every_device_writes_a_buffer_from_a_vertex_function_after_the_last_pass_read_it() {
        let (reads, bases) = (
            library(&engine_dir().join("var_reads.ll")),
            library(&engine_dir().join("rvc_draw_bases.ll")),
        );
        let solid = pipeline(&reads, ["var_rect", "var_solid"], (1, 1), true);
        let mut writing =
            RenderPipelineDescriptor::new(stage(&bases, "draw_bases_in_a_vertex_function"));
        writing.color_attachments[0] = Some(ColorAttachmentDescriptor::new(FORMAT));
        writing.rasterization_enabled = false;
        let _recording = Recording::start();
        each_device(|name, _, device| {
            let solid = state(name, &device, &solid);
            let writing = state(name, &device, &writing);
            assert!(early(&writing), "{name}: the state writes early");
            let (drawn, other) = (target(&device, LONG, None), target(&device, 8, None));
            let mut buffers = Buffers::new(&device);
            let color = buffers.of(&device, &floats(&[GREEN; 32].concat()));
            let handle = device.core().device.handle();
            let queue = device.new_command_queue(4).expect("a queue");
            let before = fragment_barriers(handle);
            let cb = queue.command_buffer().expect("a command buffer");
            long(name, &cb, &drawn, &solid, Some(&color));
            let pass = blue(std::slice::from_ref(&other));
            let mut encoder = done(name, cb.render_command_encoder(&pass));
            done(name, encoder.set_render_pipeline_state(&writing));
            done(name, encoder.set_vertex_buffer(Some(&color), 0, 0));
            done(
                name,
                encoder.draw_primitives(PrimitiveType::Triangle, 0, 6, 4, 0),
            );
            encoder.end_encoding();
            ran(name, &cb);
            assert_ne!(
                first(&color),
                1.0f32.to_le_bytes(),
                "{name}: the vertex function wrote the buffer"
            );
            assert_eq!(
                waited(&device),
                [0, 1, 0, 0, 0],
                "{name}: why passes waited"
            );
            for at in [0, LONG / 2, LONG - 1] {
                assert_eq!(
                    texel(name, &device, &drawn, at),
                    GREEN8,
                    "{name}: texel {at}, whose fragments read the buffer before"
                );
            }
            let ahead = fragment_barriers(handle) - before;
            assert_eq!(
                ahead,
                ahead_of(&device, 1),
                "{name}: barriers of the fragment stages alone, the pass before's"
            );
        });
    }

    /// Render encoders in a row on one target, the later ones loading it, so that they go on in one
    /// rendering (`crate::joined`), where one's functions write memory another's read, with no
    /// barrier of the program's between: a vertex function that writes the buffer the long pass's
    /// fragments read their colour from; a fragment function that writes the texel they read; and
    /// the long pass's own that writes the word the next one's vertices lack. Each reads what the
    /// order of the encoders gives, across one end of the rendering, with an encoder that writes
    /// nothing between the two and without.
    #[test]
    fn every_device_orders_memory_between_encoders_of_one_target() {
        let engine = |name: &str| library(&engine_dir().join(name));
        let (reads, bases, examples) = (
            engine("var_reads.ll"),
            engine("rvc_draw_bases.ll"),
            examples(),
        );
        let writes = library(&fixtures_dir().join("examples/lost_writes.ll"));
        let solid = pipeline(&reads, ["var_rect", "var_solid"], (1, 1), true);
        let mut vertex_writes =
            RenderPipelineDescriptor::new(stage(&bases, "draw_bases_in_a_vertex_function"));
        vertex_writes.color_attachments[0] = Some(ColorAttachmentDescriptor::new(FORMAT));
        vertex_writes.rasterization_enabled = false;
        // Writes memory alone.
        let mut writer = pipeline(&writes, ["lw_cover", "lw_late_write"], (1, 1), true);
        if let Some(color) = &mut writer.color_attachments[0] {
            color.write_mask = ColorWriteMask::NONE;
        }
        let colored = |fragment| pipeline(&examples, ["colored_vertex", fragment], (1, 1), true);
        let (first_texel, colored) = (colored("first_texel_fragment"), colored("colored_fragment"));
        each_device(|name, _, device| {
            done(name, device.grant_indices(IndexClass::Texture, 4096, 1));
            let [solid, vertex_writes, writer, first_texel, colored] =
                [&solid, &vertex_writes, &writer, &first_texel, &colored]
                    .map(|d| state(name, &device, d));
            let drawn = target(&device, LONG, None);
            let mut d = TextureDescriptor::new(TextureType::Type2D, FORMAT, LONG, LONG);
            d.usage = TextureUsage::RENDER_TARGET
                | TextureUsage::SHADER_READ
                | TextureUsage::SHADER_WRITE;
            d.storage_mode = StorageMode::Private;
            let texels = done(name, device.new_texture(&d, Some(4096)));
            let mut buffers = Buffers::new(&device);
            let whole = [
                -1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0,
            ];
            let corners = buffers.of(&device, &floats(&whole));
            let [none, greens] =
                [[0.0; 4], GREEN].map(|c| buffers.of(&device, &floats(&[c; 6].concat())));
            let queue = device.new_command_queue(4).expect("a queue");
            let triangle = PrimitiveType::Triangle;
            // One fragment that writes texel 0 of `texels` and adds 1 to the word at `at`.
            let write = |encoder: &mut RenderCommandEncoder, words: &Buffer, at: u64| {
                encoder.set_scissor_rect(ScissorRect {
                    x: 0,
                    y: 0,
                    width: 1,
                    height: 1,
                });
                encoder.set_cull_mode(CullMode::None);
                done(name, encoder.set_render_pipeline_state(&writer));
                done(name, encoder.set_fragment_texture(Some(&texels), 0));
                done(name, encoder.set_fragment_buffer(Some(words), at, 0));
                done(name, encoder.draw_primitives(triangle, 0, 3, 1, 0));
            };
            for shape in ["a buffer read", "a texture read", "a buffer written"] {
                for between in [false, true] {
                    let case = format!("{name}: {shape}, an encoder between {between}");
                    let mut clear = blue(std::slice::from_ref(&texels));
                    let [red, green, blue_, alpha] = GREEN.map(f64::from);
                    clear.color_attachments[0].clear_color =
                        crate::ClearColor::new(red, green, blue_, alpha);
                    let cb = queue.command_buffer().expect("a command buffer");
                    done(name, cb.render_command_encoder(&clear)).end_encoding();
                    ran(name, &cb);

                    let color = buffers.of(&device, &floats(&[GREEN; 32].concat()));
                    // The first corner's x is no number until 1 is added to its word.
                    let mut lacking = floats(&[&[0.0], &whole[1..]].concat());
                    lacking[..4].copy_from_slice(&u32::MAX.to_le_bytes());
                    let lacking = buffers.of(&device, &lacking);
                    let words = buffers.of(&device, &[0; 16]);
                    let mut loads = blue(std::slice::from_ref(&drawn));
                    loads.color_attachments[0].load_action = LoadAction::Load;

                    let cb = queue.command_buffer().expect("a command buffer");
                    let mut encoder = match shape {
                        "a texture read" => {
                            let pass = blue(std::slice::from_ref(&drawn));
                            let mut encoder = done(name, cb.render_command_encoder(&pass));
                            encoder.set_cull_mode(CullMode::None);
                            done(name, encoder.set_render_pipeline_state(&first_texel));
                            done(name, encoder.set_vertex_buffer(Some(&corners), 0, 0));
                            done(name, encoder.set_vertex_buffer(Some(&none), 0, 1));
                            done(name, encoder.set_fragment_texture(Some(&texels), 0));
                            done(name, encoder.draw_primitives(triangle, 0, 6, TIMES, 0));
                            encoder
                        }
                        "a buffer read" => long_open(name, &cb, &drawn, &solid, Some(&color)),
                        _ => {
                            let mut encoder = long_open(name, &cb, &drawn, &solid, Some(&none));
                            write(&mut encoder, &lacking, 0);
                            encoder
                        }
                    };
                    encoder.end_encoding();
                    if between {
                        let mut encoder = done(name, cb.render_command_encoder(&loads));
                        done(name, encoder.set_render_pipeline_state(&solid));
                        done(name, encoder.set_vertex_bytes(&floats(&[2.0; 4]), 0));
                        done(name, encoder.set_fragment_bytes(&floats(&BLUE), 0));
                        done(name, encoder.draw_primitives(triangle, 0, 6, 1, 0));
                        encoder.end_encoding();
                    }
                    encoder = done(name, cb.render_command_encoder(&loads));
                    match shape {
                        "a buffer read" => {
                            done(name, encoder.set_render_pipeline_state(&vertex_writes));
                            done(name, encoder.set_vertex_buffer(Some(&color), 0, 0));
                            done(name, encoder.draw_primitives(triangle, 0, 6, 4, 0));
                        }
                        "a texture read" => write(&mut encoder, &words, 0),
                        _ => {
                            encoder.set_cull_mode(CullMode::None);
                            done(name, encoder.set_render_pipeline_state(&colored));
                            done(name, encoder.set_vertex_buffer(Some(&lacking), 0, 0));
                            done(name, encoder.set_vertex_buffer(Some(&greens), 0, 1));
                            done(name, encoder.draw_primitives(triangle, 0, 6, 1, 0));
                        }
                    }
                    encoder.end_encoding();
                    let ends = |event: &&LoopEvent| **event == LoopEvent::End;
                    let renderings = draw::loop_events(&cb).iter().filter(ends).count();
                    ran(name, &cb);
                    let written = match shape {
                        "a buffer read" => first(&color) != 1.0_f32.to_le_bytes(),
                        "a texture read" => {
                            texel(name, &device, &texels, 0) == [0, 0, 64, 255]
                                && first(&words) == [1, 0, 0, 0]
                        }
                        _ => first(&lacking) == [0; 4],
                    };
                    assert!(written, "{case}: the write");
                    println!("{case}: {renderings} rendering(s)");
                    for at in [0, 1, LONG / 4, LONG / 2 + 1, LONG - 1] {
                        let held = texel(name, &device, &drawn, at);
                        assert_eq!(held, GREEN8, "{case}: texel {at}");
                    }
                    assert_eq!(renderings, 2, "{case}: renderings");
                }
            }
        });
    }

    /// Long passes that read nothing before the fragments, each over a target a pass cleared: the
    /// fragment stages of each wait for the clear, and its vertex stage does not. The copies after
    /// them wait for all, whose images a barrier of every stage names, and the next command buffer
    /// has nothing left to wait for.
    #[test]
    fn every_device_copies_the_images_of_two_passes_whose_vertex_stages_ran_ahead() {
        let library = library(&engine_dir().join("var_reads.ll"));
        let solid = pipeline(&library, ["var_rect", "var_solid"], (1, 1), true);
        let _recording = Recording::start();
        each_device(|name, _, device| {
            let handle = device.core().device.handle();
            let solid = state(name, &device, &solid);
            let colors = [0; 3].map(|_: i32| target(&device, LONG, None));
            let mut buffers = Buffers::new(&device);
            let into = [0; 3].map(|_: i32| buffers.of(&device, &[7; 256]));
            let queue = device.new_command_queue(4).expect("a queue");
            let before = fragment_barriers(handle);
            let cb = queue.command_buffer().expect("a command buffer");
            for color in &colors {
                let clear = blue(std::slice::from_ref(color));
                done(name, cb.render_command_encoder(&clear)).end_encoding();
                long(name, &cb, color, &solid, None);
            }
            assert_eq!(
                cb.waits(),
                device.core().capabilities.unified_layouts,
                "{name}: the images the vertex stages did not wait for"
            );
            for (color, into) in colors.iter().zip(&into) {
                copy(name, &cb, color, LONG - 1, into);
            }
            assert!(!cb.waits(), "{name}: behind a copy's barrier");
            ran(name, &cb);
            let ahead = fragment_barriers(handle) - before;
            println!("early stages: {name}: {ahead} barriers of the fragment stages alone");
            for (at, into) in into.iter().enumerate() {
                assert_eq!(first(into), GREEN8, "{name}: pass {at}'s last texel");
            }
            assert_eq!(
                ahead,
                match device.core().capabilities.unified_layouts {
                    true => 3,
                    false => ahead_of(&device, 6),
                },
                "{name}: barriers of the fragment stages alone"
            );
            let next = queue.command_buffer().expect("a command buffer");
            long(name, &next, &colors[0], &solid, None);
            long(name, &next, &colors[1], &solid, None);
            ran(name, &next);
            let next = queue.command_buffer().expect("a command buffer");
            copy(name, &next, &colors[1], LONG - 1, &into[0]);
            assert!(!next.waits(), "{name}: past a command buffer's end");
            ran(name, &next);
            assert_eq!(
                first(&into[0]),
                GREEN8,
                "{name}: from the next command buffer"
            );
        });
    }

    /// A pass that resolves what the long pass drew and draws nothing, on a device that resolves it
    /// with no rendering (`DriverBug::DrawlessResolve`): the resolve is a transfer, which waits
    /// though no state reads before the fragments.
    #[test]
    fn every_device_resolves_what_the_last_pass_drew_with_no_rendering() {
        let library = library(&engine_dir().join("var_reads.ll"));
        let solid = pipeline(&library, ["var_rect", "var_solid"], (1, 4), true);
        let direct = || DeviceOptions {
            driver_bugs: &[crate::floor::DriverBug::DrawlessResolve],
            ..Default::default()
        };
        let _recording = Recording::start();
        each_device_with(direct, |name, _, device| {
            let handle = device.core().device.handle();
            let solid = state(name, &device, &solid);
            let mut d = TextureDescriptor::new(TextureType::Type2DMultisample, FORMAT, LONG, LONG);
            d.sample_count = 4;
            d.usage = TextureUsage::RENDER_TARGET;
            d.storage_mode = StorageMode::Private;
            let many = done(name, device.new_texture_for_views(&d));
            let resolved = target(&device, LONG, None);
            let mut pass = blue(std::slice::from_ref(&many));
            pass.color_attachments[0].load_action = LoadAction::Load;
            pass.color_attachments[0].store_action = StoreAction::MultisampleResolve;
            pass.color_attachments[0].resolve_texture = Some(resolved.clone());
            let queue = device.new_command_queue(4).expect("a queue");
            let skipped = || device.counters().metrics().renderings_not_begun;
            let (before, begun) = (fragment_barriers(handle), skipped());
            let cb = queue.command_buffer().expect("a command buffer");
            long(name, &cb, &many, &solid, None);
            done(name, cb.render_command_encoder(&pass)).end_encoding();
            ran(name, &cb);
            for at in [0, LONG - 1] {
                assert_eq!(
                    texel(name, &device, &resolved, at),
                    GREEN8,
                    "{name}: texel {at} of the resolve"
                );
            }
            assert_eq!(skipped() - begun, 1, "{name}: a resolve with no rendering");
            let ahead = fragment_barriers(handle) - before;
            assert_eq!(ahead, 0, "{name}: barriers of the fragment stages alone");
        });
    }

    /// The states that have every stage wait, by what their stages before the fragments do: one
    /// whose vertex function reads its slots of bytes alone does not, nor one of patches or of a
    /// mesh function that only draws; one that reads a texture there does, one that writes a
    /// buffer there, after tessellation and in a mesh function too, and one that reads there through
    /// an argument buffer, but none whose fragment function alone does. One that indirect commands
    /// may draw does not for that: their execution does.
    #[test]
    fn every_device_tells_the_states_that_have_every_stage_wait() {
        let files = ["var_reads", "rvc_draw_bases", "tess_primitive_ids"];
        let more = ["tess_draw_bases", "mesh_barrier"];
        let open = |file| library(&engine_dir().join(format!("{file}.ll")));
        let [reads, bases, ids] = files.map(open);
        let [patches, meshes] = more.map(open);
        let heap = library(&fixtures_dir().join("examples/heap_draws.ll"));
        let sets = open("abt_descriptor_sets");
        let plain = || pipeline(&reads, ["var_rect", "var_solid"], (1, 1), true);
        let mut commands = plain();
        commands.support_indirect_command_buffers = true;
        let alone = |library, name| {
            let mut d = RenderPipelineDescriptor::new(stage(library, name));
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(FORMAT));
            d.rasterization_enabled = false;
            d
        };
        let mut writes_after = alone(&patches, "draw_bases_after_tessellation");
        writes_after.tessellation = Some(TessellationDescriptor::default());
        let wide = PixelFormat::RGBA32Uint;
        let mut drawn_patches = RenderPipelineDescriptor::new(stage(&ids, "tess_primitive_ids"));
        drawn_patches.fragment = Some(stage(&ids, "tess_primitive_ids_fragment"));
        drawn_patches.color_attachments[0] = Some(ColorAttachmentDescriptor::new(wide));
        drawn_patches.tessellation = Some(TessellationDescriptor::default());
        let rows = [
            ("a vertex function of bytes", plain(), false),
            ("patches", drawn_patches, false),
            (
                "a vertex function that reads a texture",
                pipeline(&reads, ["var_probe_read", "var_seen"], (2, 1), true),
                true,
            ),
            (
                "a vertex function that writes",
                alone(&bases, "draw_bases_in_a_vertex_function"),
                true,
            ),
            (
                "a function after tessellation that writes",
                writes_after,
                true,
            ),
            ("indirect commands", commands, false),
            (
                "a fragment function that reads an argument buffer",
                pipeline(
                    &heap,
                    ["cover_vertex", "read_argument_fragment"],
                    (1, 1),
                    true,
                ),
                false,
            ),
            (
                "a vertex function that reads one",
                alone(&sets, "abt_vert_sets"),
                true,
            ),
        ];
        each_device(|name, _, device| {
            for (what, d, waits) in &rows {
                let made = state(name, &device, d);
                assert_eq!(early(&made), *waits, "{name}: {what}");
            }
            let listed = (device.extensions().iter())
                .any(|enabled| enabled.as_c_str() == ash::ext::mesh_shader::NAME);
            for (mesh, waits) in [("mesh_barrier_cover", false), ("mesh_barrier_writer", true)] {
                let mut d = MeshPipelineDescriptor::new(stage(&meshes, mesh));
                d.fragment = Some(stage(&meshes, "mesh_barrier_fragment"));
                d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(wide));
                if !listed {
                    println!("early stages: {name}: no mesh set, {mesh} not made");
                    continue;
                }
                let samplers = crate::tests::no_constexpr_samplers;
                let made = done(name, device.new_mesh_render_pipeline_state(&d, samplers));
                assert_eq!(early(&made), waits, "{name}: {mesh}");
            }
        });
    }

    /// An execution of indirect commands, by a range the CPU gave and by one a buffer holds, which a
    /// kernel reads ahead of the pass's rendering: its pass waits with every stage. Its state,
    /// alive all along and made for such commands, holds back no pass that draws with another.
    #[test]
    fn every_device_has_every_stage_wait_before_an_execution_alone() {
        let (reads, indexed) = (
            library(&engine_dir().join("var_reads.ll")),
            library(&engine_dir().join("icb_merged_indexed.ll")),
        );
        let solid = pipeline(&reads, ["var_rect", "var_solid"], (1, 1), true);
        let _recording = Recording::start();
        indirect::each_form(|name, _, device| {
            let d = indirect::descriptor(3, 1);
            let Some(commands) = indirect::commands(name, &device, &d, indirect::N) else {
                return;
            };
            let handle = device.core().device.handle();
            let solid = state(name, &device, &solid);
            let entries = ("icb_indexed_vertex", "icb_indexed_fragment");
            let executed = indirect::flagged(name, &device, &indexed, entries);
            let mut buffers = Buffers::new(&device);
            let scene = indirect::Scene::new(&device, &mut buffers, &commands);
            for i in 0..indirect::N {
                indirect::encode_on_cpu(name, &commands, &scene, i, true);
            }
            let range = buffers.of(&device, &indirect::words(&[0, indirect::N]));
            let color = target(&device, 8, None);
            let (wide, usage) = (PixelFormat::RGBA32Uint, TextureUsage::RENDER_TARGET);
            let queue = device.new_command_queue(4).expect("a queue");
            for held in [false, true] {
                let drawn = draw::target(&device, wide, usage);
                let before = fragment_barriers(handle);
                let cb = queue.command_buffer().expect("a command buffer");
                for _ in 0..2 {
                    long(name, &cb, &color, &solid, None);
                }
                let mut encoder = done(name, cb.render_command_encoder(&draw::pass(&drawn, None)));
                encoder.set_cull_mode(CullMode::None);
                done(name, encoder.set_render_pipeline_state(&executed));
                match held {
                    true => done(
                        name,
                        encoder.execute_commands_in_buffer_with_range(&commands, &range, 0),
                    ),
                    false => done(
                        name,
                        encoder.execute_commands_in_buffer(&commands, 0..indirect::N),
                    ),
                }
                encoder.end_encoding();
                ran(name, &cb);
                let ahead = fragment_barriers(handle) - before;
                assert_eq!(
                    indirect::marks(name, &draw::read(&drawn, 16)),
                    indirect::want(&[0, 1, 2, 3]),
                    "{name}: the commands drawn, the range held {held}"
                );
                assert_eq!(
                    ahead,
                    ahead_of(&device, 2),
                    "{name}: barriers of the fragment stages alone, the range held {held}"
                );
                let executions = 1 + u64::from(held);
                assert_eq!(waited(&device), [0, 0, 0, executions, 0], "{name}: why");
            }
        });
    }

    /// A pass with a visibility result buffer runs beside the long pass as any other that shares no
    /// image with it, whose fragments read their colour from that buffer. Where the pass counts its
    /// samples, one barrier of every stage goes before the copy of the count, and the long pass
    /// read the words before it; where it sets no mode, none does, and the words stay.
    #[test]
    fn every_device_runs_a_pass_with_a_visibility_buffer_ahead() {
        let reads = library(&engine_dir().join("var_reads.ll"));
        let solid = pipeline(&reads, ["var_rect", "var_solid"], (1, 1), true);
        let _recording = Recording::start();
        each_device(|name, _, device| {
            let solid = state(name, &device, &solid);
            let (drawn, other) = (target(&device, LONG, None), target(&device, 8, None));
            let mut buffers = Buffers::new(&device);
            let handle = device.core().device.handle();
            let unified = device.core().capabilities.unified_layouts;
            let queue = device.new_command_queue(4).expect("a queue");
            for counts in [false, true] {
                let color = buffers.of(&device, &floats(&GREEN));
                let ahead = fragment_barriers(handle);
                let others = device.counters().metrics().other_barriers;
                let cb = queue.command_buffer().expect("a command buffer");
                long(name, &cb, &drawn, &solid, Some(&color));
                let mut pass = blue(std::slice::from_ref(&other));
                pass.visibility_result_buffer = Some(color.clone());
                let mut encoder = done(name, cb.render_command_encoder(&pass));
                done(name, encoder.set_render_pipeline_state(&solid));
                done(name, encoder.set_vertex_bytes(&floats(&WHOLE), 0));
                done(name, encoder.set_fragment_bytes(&floats(&GREEN), 0));
                if counts {
                    done(
                        name,
                        encoder.set_visibility_result_mode(VisibilityResultMode::Counting, 0),
                    );
                }
                done(
                    name,
                    encoder.draw_primitives(PrimitiveType::Triangle, 0, 6, 1, 0),
                );
                encoder.end_encoding();
                ran(name, &cb);
                let ahead = fragment_barriers(handle) - ahead;
                let others = device.counters().metrics().other_barriers - others;
                assert_eq!(
                    first(&color),
                    match counts {
                        true => 64u32.to_le_bytes(),
                        false => 0.0f32.to_le_bytes(),
                    },
                    "{name}: the word, the pass counting {counts}"
                );
                for at in [0, LONG / 2, LONG - 1] {
                    assert_eq!(
                        texel(name, &device, &drawn, at),
                        GREEN8,
                        "{name}: texel {at}, whose fragments read the words before the count"
                    );
                }
                assert_eq!(
                    [ahead, others],
                    [
                        ahead_of(&device, if unified { 1 } else { 2 }),
                        u64::from(counts && unified)
                    ],
                    "{name}: barriers of the fragment stages alone, and the one before the \
                     results' copy, the pass counting {counts}"
                );
                assert_eq!(waited(&device), [0; 5], "{name}: why passes waited");
            }
        });
    }

    /// Waits that chain through a vertex stage: a pass that waits for the long pass's fence before
    /// it and updates another, which the last encoder waits for, a copy of the long pass's image
    /// or a pass whose vertex function reads it. The last sees the long pass whole, whether the
    /// pass between them waited or ran ahead.
    #[test]
    fn every_device_chains_fences_through_a_pass_between_two_others() {
        let library = library(&engine_dir().join("var_reads.ll"));
        let solid = pipeline(&library, ["var_rect", "var_solid"], (1, 1), true);
        let reading = pipeline(&library, ["var_probe_read", "var_seen"], (2, 1), true);
        let _recording = Recording::start();
        each_device(|name, _, device| {
            let handle = device.core().device.handle();
            done(name, device.grant_indices(IndexClass::Texture, 4096, 1));
            let solid = state(name, &device, &solid);
            let reading = state(name, &device, &reading);
            let fresh = target(&device, LONG, Some(4096));
            let between = target(&device, 8, None);
            let seen = [0; 2].map(|_: i32| target(&device, 8, None));
            let mut buffers = Buffers::new(&device);
            let into = buffers.of(&device, &[7; 256]);
            let queue = device.new_command_queue(4).expect("a queue");
            for copies in [true, false] {
                let fences = [0; 2].map(|_: i32| device.new_fence());
                let before = fragment_barriers(handle);
                let cb = queue.command_buffer().expect("a command buffer");
                let pass = blue(std::slice::from_ref(&fresh));
                let mut encoder = done(name, cb.render_command_encoder(&pass));
                done(name, encoder.set_render_pipeline_state(&solid));
                done(name, encoder.set_vertex_bytes(&floats(&WHOLE), 0));
                done(name, encoder.set_fragment_bytes(&floats(&GREEN), 0));
                let triangle = PrimitiveType::Triangle;
                done(name, encoder.draw_primitives(triangle, 0, 6, TIMES, 0));
                done(name, encoder.update_fence(&fences[0]));
                encoder.end_encoding();
                let pass = blue(std::slice::from_ref(&between));
                let mut encoder = done(name, cb.render_command_encoder(&pass));
                done(name, encoder.wait_for_fence(&fences[0]));
                done(name, encoder.set_render_pipeline_state(&solid));
                done(name, encoder.set_vertex_bytes(&floats(&WHOLE), 0));
                done(name, encoder.set_fragment_bytes(&floats(&BLUE), 0));
                done(name, encoder.draw_primitives(triangle, 0, 6, 1, 0));
                done(name, encoder.update_fence(&fences[1]));
                encoder.end_encoding();
                let ahead = fragment_barriers(handle) - before;
                match copies {
                    true => {
                        let mut blit = done(name, cb.blit_command_encoder());
                        done(name, blit.wait_for_fence(&fences[1]));
                        blit.end_encoding();
                        copy(name, &cb, &fresh, LONG - 1, &into);
                    }
                    false => {
                        let mut encoder = done(name, cb.render_command_encoder(&blue(&seen)));
                        done(name, encoder.wait_for_fence(&fences[1]));
                        read_last(name, &mut encoder, &reading, &fresh);
                        encoder.end_encoding();
                    }
                }
                ran(name, &cb);
                let got = match copies {
                    true => first(&into),
                    false => texel(name, &device, &seen[1], 0),
                };
                assert_eq!(
                    got, GREEN8,
                    "{name}: the long pass's last texel, copied {copies}"
                );
                assert_eq!(
                    ahead,
                    ahead_of(&device, 2),
                    "{name}: ahead, copied {copies}"
                );
            }
        });
    }
}
