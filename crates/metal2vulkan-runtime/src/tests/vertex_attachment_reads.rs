//! A vertex function that reads, through a texture, the colour target its own pass renders, as a
//! fragment function's read beyond its own pixel reads it: through the attachment feedback loop,
//! the pass's first reading draw moves the image to the feedback layout, which orders every
//! earlier command before it, and a reading draw after a memory barrier pays what the barrier
//! owes by ending the rendering around one global barrier, never by a by-region barrier inside
//! it, whose destination is the fragment stage alone; without the loop, each reading draw copies
//! into the image's shadow what it reads, all its texture reaches.
//!
//! The functions are the owned fixture `engine/var_reads`: `var_probe_read` reads its texture at
//! the texel its buffer names and hands what it read to `var_seen_own`, which writes the colour its
//! buffer names to colour 0, what the vertex function read to colour 1 and its own read of its
//! texture, at the fragment's own pixel, to colour 2; `var_rect` with `var_solid` draws a rectangle
//! of one colour. `engine/var_slot_reads` holds the same functions with the vertex function's read
//! at texture slot 4 (`vsr_probe_read`) and the fragment function reading slot 0 at the vertex
//! function's texel (`vsr_seen_both`).

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::blit::on_device::settled;
    use crate::tests::command::on_device::{each_device, each_device_and_without, ran, Without};
    use crate::tests::draw::on_device::{
        floats, library, pass, put, read, readable, state, target, texels, Buffers, SIDE,
    };
    use crate::texture::TextureObject;
    use crate::{
        BarrierScope, ColorAttachmentDescriptor, Error, FunctionDescriptor, IndexBuffer,
        IndexClass, IndexType, LoadAction, PixelFormat, PrimitiveType, RenderPassDescriptor,
        RenderPipelineDescriptor, ScissorRect, StageSource, StorageMode, StoreAction, Texture,
        TextureDescriptor, TextureType, TextureUsage,
    };
    use metal2vulkan::metal::ColorWriteMask;
    use metal2vulkan_devtools::{engine_dir, fixtures_dir};

    /// What the target holds before the pass.
    const PRE: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
    /// What the solid draw writes at the probed texel.
    const SOLID: [f32; 4] = [1.0, 1.0, 0.0, 1.0];
    /// What a reading draw writes into the target over its own rectangle.
    const DRAWN: [f32; 4] = [0.0, 0.0, 1.0, 1.0];
    /// The texel each reading draw's vertex function reads.
    const PROBED: [u32; 2] = [1, 1];

    /// The `RGBA8Unorm` texel of a colour of 0 or 1 channels.
    fn rgba8(color: [f32; 4]) -> [u8; 4] {
        color.map(|c| (c * 255.0) as u8)
    }

    /// The clip-space corners of the target's pixels `x[0]..x[1]` by `y[0]..y[1]`, rows down, as
    /// `var_rect` and a probe take them.
    fn corners(x: [u32; 2], y: [u32; 2]) -> [f32; 4] {
        let across = |p: u32| p as f32 / SIDE as f32 * 2.0 - 1.0;
        let down = |p: u32| 1.0 - p as f32 / SIDE as f32 * 2.0;
        [across(x[0]), down(y[0]), across(x[1]), down(y[1])]
    }

    /// One probe's bytes, `var_reads`' `VarProbe`: the rectangle's corners, then the texel each of
    /// its vertices reads, at level 0.
    fn probe(rect: [f32; 4], texel: [u32; 2]) -> Vec<u8> {
        let mut bytes = floats(&rect);
        for word in [texel[0], texel[1], 0, 0] {
            bytes.extend(word.to_le_bytes());
        }
        bytes
    }

    /// Whether `(x, y)` lies in the pixels `x[0]..x[1]` by `y[0]..y[1]`.
    fn inside(x: u32, y: u32, area: ([u32; 2], [u32; 2])) -> bool {
        (area.0[0]..area.0[1]).contains(&x) && (area.1[0]..area.1[1]).contains(&y)
    }

    /// `texture` filled with `color`.
    fn filled(texture: &Texture, color: [f32; 4]) {
        let bytes = texels(|_, _| color);
        put(texture, 0, 0, &bytes);
    }

    /// The library's function `name` as a stage of a pipeline.
    fn function(library: &crate::Library, name: &str) -> StageSource {
        StageSource::Function(FunctionDescriptor::new(
            library.function(name).expect("the function"),
        ))
    }

    /// Three `RGBA8Unorm` colours, colour 0 written where `writes_all`, colours 1 and 2 written
    /// where `writes_all` and their masks none elsewhere.
    fn colors(d: &mut RenderPipelineDescriptor, writes_all: bool) {
        for (at, color) in d.color_attachments.iter_mut().take(3).enumerate() {
            let mut c = ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm);
            if at > 0 && !writes_all {
                c.write_mask = ColorWriteMask::NONE;
            }
            *color = Some(c);
        }
    }

    /// A pass whose vertex function and fragment function both read, through texture slot 0, the
    /// target the pass renders at colour 0, a shader-read `RGBA8Unorm` render target holding
    /// `PRE`, loaded: a reading draw reads the probed texel from its vertex function (into colour
    /// 1 over its rectangle) and its own pixel from its fragment function (into colour 2), and
    /// writes `DRAWN` into the target over its rectangle; then a solid draw writes `SOLID` at the
    /// probed texel; then a memory barrier; then a second reading draw over another rectangle. No
    /// rectangle covers another's pixel. The first read sees `PRE`, and the read after the barrier
    /// sees `SOLID`, on every device. Through the loop the first reading draw moves the image to
    /// the feedback layout before the rendering begins, the pass loading it, and the second pays
    /// the barrier by the rendering ended and begun again around one global barrier, though its
    /// fragment function reads its own pixel alone, as its vertex function reads beyond it: one
    /// rendering interrupt and no in-pass barrier (`Metrics::rendering_interrupts`,
    /// `Metrics::in_pass_barriers`), both draws through the loop
    /// (`Metrics::attachment_loop_reads` 2). Without the loop, which a device with it runs too, the
    /// vertex function's reads go through the image's shadow, each reading draw copying the whole
    /// texture for it, the second between a rendering ended and begun again around one barrier, which
    /// orders the solid draw before the fragment function's read as well: so one rendering interrupt
    /// and no in-pass barrier, whether that read of its own pixel goes in place
    /// (`Metrics::attachment_in_place_reads`) or through the shadow too. Each device prints its
    /// counts.
    #[test]
    fn every_device_orders_a_vertex_read_after_a_memory_barrier_by_ending_the_rendering() {
        let library = library(&engine_dir().join("var_reads.ll"));
        let mut reading = RenderPipelineDescriptor::new(function(&library, "var_probe_read"));
        reading.fragment = Some(function(&library, "var_seen_own"));
        colors(&mut reading, true);
        let mut solid = RenderPipelineDescriptor::new(function(&library, "var_rect"));
        solid.fragment = Some(function(&library, "var_solid"));
        colors(&mut solid, false);
        // The probed texel, the solid draw's pixel, and the two reading draws' rectangles.
        let point = ([PROBED[0], PROBED[0] + 1], [PROBED[1], PROBED[1] + 1]);
        let first = ([4, 6], [0, 2]);
        let second = ([4, 6], [4, 6]);
        each_device_and_without(Without::FeedbackLoop, |name, _, device| {
            let looped = device.core().capabilities.feedback_loop;
            (device.grant_indices(IndexClass::Texture, 4096, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let reading = state(name, &device, &reading);
            let solid = state(name, &device, &solid);
            let color = readable(&device, PixelFormat::RGBA8Unorm, 1, 4096);
            filled(&color, PRE);
            let seen = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let own = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let mut d = RenderPassDescriptor::default();
            for (at, texture) in [&color, &seen, &own].into_iter().enumerate() {
                let c = &mut d.color_attachments[at];
                c.texture = Some(texture.clone());
                c.load_action = match at {
                    0 => LoadAction::Load,
                    _ => LoadAction::Clear,
                };
                c.store_action = StoreAction::Store;
            }
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            settled(&device);
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&d))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let read_over = |encoder: &mut crate::RenderCommandEncoder,
                             area: ([u32; 2], [u32; 2])| {
                draw(encoder.set_render_pipeline_state(&reading));
                draw(encoder.set_vertex_bytes(&probe(corners(area.0, area.1), PROBED), 0));
                draw(encoder.set_vertex_texture(Some(&color), 0));
                draw(encoder.set_fragment_bytes(&floats(&DRAWN), 0));
                draw(encoder.set_fragment_texture(Some(&color), 0));
                draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 6, 1, 0));
            };
            read_over(&mut encoder, first);
            draw(encoder.set_render_pipeline_state(&solid));
            draw(encoder.set_vertex_bytes(&floats(&corners(point.0, point.1)), 0));
            draw(encoder.set_fragment_bytes(&floats(&SOLID), 0));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 6, 1, 0));
            draw(encoder.memory_barrier());
            read_over(&mut encoder, second);
            encoder.end_encoding();
            ran(name, &command_buffer);
            let after = counters.metrics();
            let grown = |m: fn(&crate::Metrics) -> u64| m(&after) - m(&before);
            let interrupts = grown(|m| m.rendering_interrupts);
            let in_pass = grown(|m| m.in_pass_barriers);
            let loop_reads = grown(|m| m.attachment_loop_reads);
            let whole = grown(|m| m.attachment_read_copy_bytes_whole_texture);
            let own_pixel = grown(|m| m.attachment_read_copy_bytes_own_pixel);
            let in_place = grown(|m| m.attachment_in_place_reads);
            println!(
                "{name}: the loop {looped}: rendering interrupts {interrupts}, in-pass barriers \
                 {in_pass}, loop reads {loop_reads}, in-place reads {in_place}, shadow bytes \
                 {whole} whole texture and {own_pixel} own pixel"
            );
            // What each vertex function read, where its draw wrote colour 1.
            let seen = read(&seen, 4);
            let target = read(&color, 4);
            for (y, x) in (0..SIDE).flat_map(|y| (0..SIDE).map(move |x| (y, x))) {
                let at = 4 * (y * SIDE + x) as usize;
                let texel = |bytes: &[u8]| <[u8; 4]>::try_from(&bytes[at..at + 4]).unwrap();
                if inside(x, y, first) {
                    assert_eq!(
                        texel(&seen),
                        rgba8(PRE),
                        "{name}: the first read at ({x}, {y})"
                    );
                }
                if inside(x, y, second) {
                    assert_eq!(
                        texel(&seen),
                        rgba8(SOLID),
                        "{name}: the read after the barrier at ({x}, {y})"
                    );
                }
                let want = if inside(x, y, point) {
                    SOLID
                } else if inside(x, y, first) || inside(x, y, second) {
                    DRAWN
                } else {
                    PRE
                };
                assert_eq!(
                    texel(&target),
                    rgba8(want),
                    "{name}: the target at ({x}, {y})"
                );
            }
            match looped {
                true => assert_eq!(
                    (interrupts, in_pass, loop_reads),
                    (1, 0, 2),
                    "{name}: rendering interrupts, in-pass barriers and reads through the loop"
                ),
                false => {
                    assert_eq!(
                        (interrupts, in_pass, loop_reads),
                        (1, 0, 0),
                        "{name}: rendering interrupts, in-pass barriers and reads through the loop"
                    );
                    assert!(
                        whole > 0,
                        "{name}: the vertex function's reads copy the whole texture"
                    );
                }
            }
        });
    }

    /// The same pass where the first reading draw of all stands behind the barrier: a solid draw
    /// writes `SOLID` at the probed texel, then a memory barrier over the render targets, then one
    /// draw of `var_probe_read`, whose vertex function reads the texel. It sees `SOLID`, as the
    /// barrier orders, on every device, through the feedback loop and through the copy alike.
    #[test]
    fn every_device_reads_from_a_vertex_function_the_draw_behind_a_barrier_over_the_targets() {
        let library = library(&engine_dir().join("var_reads.ll"));
        let mut reading = RenderPipelineDescriptor::new(function(&library, "var_probe_read"));
        reading.fragment = Some(function(&library, "var_seen_own"));
        colors(&mut reading, true);
        let mut solid = RenderPipelineDescriptor::new(function(&library, "var_rect"));
        solid.fragment = Some(function(&library, "var_solid"));
        colors(&mut solid, false);
        let point = ([PROBED[0], PROBED[0] + 1], [PROBED[1], PROBED[1] + 1]);
        let area = ([4, 6], [0, 2]);
        each_device_and_without(Without::FeedbackLoop, |name, _, device| {
            (device.grant_indices(IndexClass::Texture, 4096, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (reading, solid) = (state(name, &device, &reading), state(name, &device, &solid));
            let color = readable(&device, PixelFormat::RGBA8Unorm, 1, 4096);
            filled(&color, PRE);
            let [seen, own] = [0, 1].map(|_| {
                target(
                    &device,
                    PixelFormat::RGBA8Unorm,
                    TextureUsage::RENDER_TARGET,
                )
            });
            let mut d = RenderPassDescriptor::default();
            for (at, texture) in [&color, &seen, &own].into_iter().enumerate() {
                let c = &mut d.color_attachments[at];
                c.texture = Some(texture.clone());
                c.load_action = match at {
                    0 => LoadAction::Load,
                    _ => LoadAction::Clear,
                };
                c.store_action = StoreAction::Store;
            }
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&d))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            ok(encoder.set_render_pipeline_state(&solid));
            ok(encoder.set_vertex_bytes(&floats(&corners(point.0, point.1)), 0));
            ok(encoder.set_fragment_bytes(&floats(&SOLID), 0));
            ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 6, 1, 0));
            ok(encoder.memory_barrier_with_scope(BarrierScope::RENDER_TARGETS));
            ok(encoder.set_render_pipeline_state(&reading));
            ok(encoder.set_vertex_bytes(&probe(corners(area.0, area.1), PROBED), 0));
            ok(encoder.set_vertex_texture(Some(&color), 0));
            ok(encoder.set_fragment_bytes(&floats(&DRAWN), 0));
            ok(encoder.set_fragment_texture(Some(&color), 0));
            ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 6, 1, 0));
            encoder.end_encoding();
            ran(name, &command_buffer);
            let (seen, left) = (read(&seen, 4), read(&color, 4));
            for (y, x) in (0..SIDE).flat_map(|y| (0..SIDE).map(move |x| (y, x))) {
                let at = 4 * (y * SIDE + x) as usize;
                // Elsewhere colour 1 is as the pass cleared it, opaque black.
                let (read, stored) = match (inside(x, y, area), inside(x, y, point)) {
                    (true, _) => (rgba8(SOLID), DRAWN),
                    (_, true) => ([0, 0, 0, 255], SOLID),
                    _ => ([0, 0, 0, 255], PRE),
                };
                assert_eq!(seen[at..at + 4], read, "{name}: read at ({x}, {y})");
                assert_eq!(
                    left[at..at + 4],
                    rgba8(stored),
                    "{name}: left at ({x}, {y})"
                );
            }
        });
    }

    /// A pass that loads its target, a shader-read `RGBA8Unorm` render target holding `PRE`: a
    /// draw of `examples/icb_direct_arguments`' `plain_vertex` with `plain_fragment`, through a
    /// scissor over the one texel `texture_vertex` reads, (0, 0), writes its colour there; then,
    /// the scissor over the whole target, a draw of `texture_vertex` with `plain_fragment`, handed
    /// the target, writes what its vertex function read over every pixel. Every pixel then holds
    /// the first draw's colour, the colour a draw of `plain_vertex` with `plain_fragment` writes
    /// over a target of its own, on every device: through the loop the reading draw moves the
    /// image to the feedback layout, the rendering ended and begun again around the move, which
    /// orders the first draw before the read (`Metrics::attachment_loop_reads` 1,
    /// `Metrics::rendering_interrupts` 1); without it, the reading draw copies the whole texture
    /// into the image's shadow after the first draw. Each device prints its counts.
    #[test]
    fn every_device_reads_from_a_vertex_function_what_an_earlier_draw_of_its_pass_rendered() {
        let library = library(&fixtures_dir().join("examples/icb_direct_arguments.ll"));
        let pipeline = |vertex: &str| {
            let mut d = RenderPipelineDescriptor::new(function(&library, vertex));
            d.fragment = Some(function(&library, "plain_fragment"));
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
            d
        };
        let plain = pipeline("plain_vertex");
        let reading = pipeline("texture_vertex");
        each_device(|name, _, device| {
            let looped = device.core().capabilities.feedback_loop;
            (device.grant_indices(IndexClass::Texture, 4096, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let plain = state(name, &device, &plain);
            let reading = state(name, &device, &reading);
            let queue = device.new_command_queue(4).expect("a queue");
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            // The colour the plain draw writes, over a target of its own.
            let reference = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&reference, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            draw(encoder.set_render_pipeline_state(&plain));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            encoder.end_encoding();
            ran(name, &command_buffer);
            let written = read(&reference, 4);
            assert!(
                written.chunks(4).all(|texel| texel == &written[..4]),
                "{name}: the plain draw's one colour"
            );
            assert_ne!(
                written[..4],
                rgba8(PRE),
                "{name}: the plain draw's colour is not the target's"
            );
            // The pass: the plain draw at the texel the vertex function reads, then the read.
            let color = readable(&device, PixelFormat::RGBA8Unorm, 1, 4096);
            filled(&color, PRE);
            let mut loaded = pass(&color, None);
            loaded.color_attachments[0].load_action = LoadAction::Load;
            let counters = device.counters();
            settled(&device);
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&loaded))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let scissor = |side: u32| ScissorRect {
                x: 0,
                y: 0,
                width: u64::from(side),
                height: u64::from(side),
            };
            draw(encoder.set_render_pipeline_state(&plain));
            encoder.set_scissor_rect(scissor(1));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            encoder.set_scissor_rect(scissor(SIDE));
            draw(encoder.set_vertex_texture(Some(&color), 0));
            draw(encoder.set_render_pipeline_state(&reading));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            encoder.end_encoding();
            ran(name, &command_buffer);
            let after = counters.metrics();
            assert_eq!(
                read(&color, 4),
                written,
                "{name}: every pixel the plain draw's colour, which the vertex function read"
            );
            let grown = |m: fn(&crate::Metrics) -> u64| m(&after) - m(&before);
            let interrupts = grown(|m| m.rendering_interrupts);
            let loop_reads = grown(|m| m.attachment_loop_reads);
            let whole = grown(|m| m.attachment_read_copy_bytes_whole_texture);
            println!(
                "{name}: the loop {looped}: rendering interrupts {interrupts}, loop reads \
                 {loop_reads}, shadow bytes {whole} whole texture"
            );
            match looped {
                true => assert_eq!(
                    (interrupts, loop_reads),
                    (1, 1),
                    "{name}: rendering interrupts and reads through the loop"
                ),
                false => assert!(
                    loop_reads == 0 && whole > 0,
                    "{name}: the vertex function's read through the shadow, the whole texture"
                ),
            }
        });
    }

    /// An `RGBA8Unorm` render target of Managed storage and shader-read, shader-write,
    /// render-target and pixel-format-view usage (`0x17`), holding `PRE`, read in a draw of 16-bit
    /// indices through vertex texture slot 4 (`vsr_probe_read`, at the probed texel) and fragment
    /// slot 0 (`vsr_seen_both`, at the vertex function's texel): a solid draw writes `SOLID` at
    /// the probed texel, then a memory barrier, then the reading draw, which writes what each
    /// function read into colours 1 and 2 over its rectangle and `DRAWN` into the target there.
    /// Both reads see `SOLID` on every device: through the attachment feedback loop where the
    /// device has it, else through the image's shadow. Each device prints a line for each of its
    /// image format query's answers for the target (`Device::attachment_read_queries`), the form
    /// the target's reads take (through the loop, through the shadow, or the cause of their
    /// refusal), and the counts of the form that ran.
    #[test]
    fn every_device_reads_a_managed_viewed_storage_target_through_two_slots_of_an_indexed_draw() {
        let library = library(&engine_dir().join("var_slot_reads.ll"));
        let mut reading = RenderPipelineDescriptor::new(function(&library, "vsr_probe_read"));
        reading.fragment = Some(function(&library, "vsr_seen_both"));
        colors(&mut reading, true);
        let mut solid = RenderPipelineDescriptor::new(function(&library, "vsr_rect"));
        solid.fragment = Some(function(&library, "vsr_solid"));
        colors(&mut solid, false);
        // The probed texel, the solid draw's pixel, and the reading draw's rectangle.
        let point = ([PROBED[0], PROBED[0] + 1], [PROBED[1], PROBED[1] + 1]);
        let area = ([4, 6], [4, 6]);
        let indices: Vec<u8> = (0u16..6).flat_map(|i| i.to_le_bytes()).collect();
        each_device(|name, _, device| {
            let looped = device.core().capabilities.feedback_loop;
            (device.grant_indices(IndexClass::Texture, 4096, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let reading = state(name, &device, &reading);
            let solid = state(name, &device, &solid);
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, SIDE, SIDE);
            d.usage = TextureUsage::SHADER_READ
                | TextureUsage::SHADER_WRITE
                | TextureUsage::RENDER_TARGET
                | TextureUsage::PIXEL_FORMAT_VIEW;
            d.storage_mode = StorageMode::Managed;
            assert_eq!(d.usage.as_raw(), 0x17);
            for (query, taken) in device.attachment_read_queries(&d) {
                let answer = match taken {
                    true => "taken",
                    false => "refused",
                };
                println!("{name}: attachment read query {query}: {answer} (the loop {looped})");
            }
            let color = (device.new_texture(&d, Some(4096)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            filled(&color, PRE);
            let form = match (color.attachment_read_cause(), color.looped()) {
                (Some(cause), _) => format!("refused, {cause:?}"),
                (None, true) => "through the loop".to_owned(),
                (None, false) => "through the shadow".to_owned(),
            };
            println!(
                "{name}: attachment read form: {form} (the loop {looped}, input usage {})",
                color.takes_input()
            );
            let seen = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let own = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let mut p = RenderPassDescriptor::default();
            for (at, texture) in [&color, &seen, &own].into_iter().enumerate() {
                let c = &mut p.color_attachments[at];
                c.texture = Some(texture.clone());
                c.load_action = match at {
                    0 => LoadAction::Load,
                    _ => LoadAction::Clear,
                };
                c.store_action = StoreAction::Store;
            }
            let mut buffers = Buffers::new(&device);
            let indices = buffers.of(&device, &indices);
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            settled(&device);
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&p))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            draw(encoder.set_render_pipeline_state(&solid));
            draw(encoder.set_vertex_bytes(&floats(&corners(point.0, point.1)), 0));
            draw(encoder.set_fragment_bytes(&floats(&SOLID), 0));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 6, 1, 0));
            draw(encoder.memory_barrier());
            draw(encoder.set_render_pipeline_state(&reading));
            draw(encoder.set_vertex_bytes(&probe(corners(area.0, area.1), PROBED), 0));
            draw(encoder.set_vertex_texture(Some(&color), 4));
            draw(encoder.set_fragment_bytes(&floats(&DRAWN), 0));
            draw(encoder.set_fragment_texture(Some(&color), 0));
            let indexed = IndexBuffer {
                buffer: &indices,
                offset: 0,
                index_type: IndexType::UInt16,
            };
            draw(encoder.draw_indexed_primitives(PrimitiveType::Triangle, 6, indexed, 1, 0, 0));
            encoder.end_encoding();
            ran(name, &command_buffer);
            let after = counters.metrics();
            let grown = |m: fn(&crate::Metrics) -> u64| m(&after) - m(&before);
            let loop_reads = grown(|m| m.attachment_loop_reads);
            let copies = grown(|m| m.attachment_read_copies);
            let whole = grown(|m| m.attachment_read_copy_bytes_whole_texture);
            let own_pixel = grown(|m| m.attachment_read_copy_bytes_own_pixel);
            let in_place = grown(|m| m.attachment_in_place_reads);
            println!(
                "{name}: attachment read counts: loop reads {loop_reads}, shadow copies {copies} \
                 ({whole} bytes whole texture, {own_pixel} own pixel), in-place reads {in_place}"
            );
            let seen = read(&seen, 4);
            let own = read(&own, 4);
            let target = read(&color, 4);
            for (y, x) in (0..SIDE).flat_map(|y| (0..SIDE).map(move |x| (y, x))) {
                let at = 4 * (y * SIDE + x) as usize;
                let texel = |bytes: &[u8]| <[u8; 4]>::try_from(&bytes[at..at + 4]).unwrap();
                if inside(x, y, area) {
                    assert_eq!(
                        texel(&seen),
                        rgba8(SOLID),
                        "{name}: the vertex function's read at ({x}, {y})"
                    );
                    assert_eq!(
                        texel(&own),
                        rgba8(SOLID),
                        "{name}: the fragment function's read at ({x}, {y})"
                    );
                }
                let want = if inside(x, y, point) {
                    SOLID
                } else if inside(x, y, area) {
                    DRAWN
                } else {
                    PRE
                };
                assert_eq!(
                    texel(&target),
                    rgba8(want),
                    "{name}: the target at ({x}, {y})"
                );
            }
            match color.looped() {
                true => assert_eq!(
                    (loop_reads, copies),
                    (1, 0),
                    "{name}: reads through the loop and shadow copies"
                ),
                false => assert!(
                    loop_reads == 0 && whole > 0,
                    "{name}: the vertex function's read through the shadow, the whole texture"
                ),
            }
        });
    }

    /// The vertex reads the left slice, the fragment the right. Store what each
    /// read in the other slice. The first draw needs one copy per loaded slice
    /// and none for a clear, even with both reads in the same shadow image.
    /// As for a single attachment, the runtime orders the clear before the reads.
    #[test]
    fn a_draw_reads_two_slices_of_one_image_in_the_vertex_and_fragment_functions() {
        use crate::tests::command::on_device::each_device_with;
        use crate::tests::draw::on_device::two_slices;
        let library = library(&engine_dir().join("var_slot_reads.ll"));
        let mut d = RenderPipelineDescriptor::new(function(&library, "vsr_probe_read"));
        d.fragment = Some(function(&library, "vsr_seen_both"));
        colors(&mut d, true);
        each_device_with(
            || crate::DeviceOptions {
                without: &[ash::ext::attachment_feedback_loop_layout::NAME],
                ..crate::DeviceOptions::default()
            },
            |name, _, device| {
                let (_, [left, right]) = two_slices(&device);
                let out = target(
                    &device,
                    PixelFormat::RGBA8Unorm,
                    TextureUsage::RENDER_TARGET,
                );
                let state = state(name, &device, &d);
                let queue = device.new_command_queue(4).unwrap();
                let counters = device.counters();
                for loaded in [3u32, 0, 1, 2] {
                    let mut p = pass(&out, None);
                    for (i, t, color) in [(1, &right, DRAWN), (2, &left, PRE)] {
                        let c = &mut p.color_attachments[i];
                        c.texture = Some(t.clone());
                        c.store_action = StoreAction::Store;
                        if loaded & (1 << (i - 1)) != 0 {
                            filled(t, color);
                            c.load_action = LoadAction::Load;
                        } else {
                            let [r, g, b, a] = color.map(f64::from);
                            c.clear_color = crate::ClearColor::new(r, g, b, a);
                            c.load_action = LoadAction::Clear;
                        }
                    }
                    let before = counters.metrics();
                    let cb = queue.command_buffer().unwrap();
                    let mut e = cb.render_command_encoder(&p).unwrap();
                    e.set_render_pipeline_state(&state).unwrap();
                    e.set_vertex_bytes(&probe([-1., -1., 1., 1.], PROBED), 0)
                        .unwrap();
                    e.set_vertex_texture(Some(&left), 4).unwrap();
                    e.set_fragment_bytes(&floats(&SOLID), 0).unwrap();
                    e.set_fragment_texture(Some(&right), 0).unwrap();
                    e.draw_primitives(PrimitiveType::Triangle, 0, 6, 1, 0)
                        .unwrap_or_else(|error| panic!("{name}: {error:?}"));
                    e.end_encoding();
                    ran(name, &cb);
                    let after = counters.metrics();
                    assert_eq!(
                        after.renderings_before_first_draw, before.renderings_before_first_draw,
                        "{name}: clearing a sibling slice should not start a rendering"
                    );
                    let copies = u64::from(loaded.count_ones());
                    let bytes =
                        after.attachment_read_copy_bytes - before.attachment_read_copy_bytes;
                    assert_eq!(
                        after.attachment_read_copies - before.attachment_read_copies,
                        copies,
                        "{name}"
                    );
                    assert_eq!(bytes, copies * u64::from(SIDE * SIDE * 4), "{name}");
                    for (t, color) in [(&left, DRAWN), (&right, PRE)] {
                        assert_eq!(
                            read(t, 4),
                            rgba8(color).repeat((SIDE * SIDE) as usize),
                            "{name}"
                        );
                    }
                    println!("{name}: load mask {loaded}, {copies} copies of {bytes} bytes total");
                }
            },
        );
    }
}
