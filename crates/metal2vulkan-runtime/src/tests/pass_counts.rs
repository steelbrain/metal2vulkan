//! The counts of the work a render encoder records, and of what its rendering's begin at the
//! first command that needs it spares, under a device cfg, on every device of the cfg's kind:
//! each a metric the runtime counts beside its work (`crate::Metrics`), and each printed as a
//! matrix record under its test's label.
//!
//! - `Metrics::renderings_before_first_draw`: an encoder whose first draw reads its own cleared
//!   target through the feedback loop begins its rendering for the clear and ends it before that
//!   draw; into the target's shadow, which takes the clear colour, or in place through the input
//!   attachment, none; an encoder whose first draw reads its loaded target ends none, the move or
//!   the copy going before its rendering; one whose read comes after a draw ends none before its
//!   first. Each pass's texels are read back. A copy back of a render target over a buffer that
//!   the first draw needs ends one only where the pass clears the target, so that the copy reads
//!   the clear; after a load it goes before the rendering. A visibility result mode set before the
//!   first draw begins the rendering once, and the draw ends none. No other cause begins it
//!   before the first draw.
//! - `Metrics::pass_start_barriers`: an encoder whose first draw reads its loaded target through
//!   the feedback loop or the target's shadow records none, the move's or the copy's own barrier
//!   ordering every earlier command and taking the target from home; nor does an encoder that
//!   begins no rendering, which moves nothing home either.
//! - `Metrics::over_copies` of a pass and the reads after it, each in a command buffer of its own
//!   and all in one submission, over a Shared, a Private and a Managed buffer (with one copy and
//!   with two): a target cleared whole takes no copy in, for the reads neither, though its store
//!   does not care; one cleared in part, or read before the clear, takes the one it needs, and
//!   every read finds the texels it is owed. So too of a blit into the texture, from a texture or
//!   a buffer, whole or in part.
//!
//! And of an encoder of one draw, the walks of its pass's attachments (`crate::pass::TARGET_WALKS`).
//!
//! `examples/runtime_examples`' `own_pixel_fragment` reads its texture at the fragment's own pixel
//! and `colored_fragment` writes the vertices' colour.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::blit::on_device::settled;
    use crate::tests::command::on_device::{
        each_device, each_device_in_both_forms, finished, ran, BODY_RUN,
    };
    use crate::tests::draw::on_device::{
        bytes_of, descriptor, examples, pass_of, put, read, readable, state, target, texels,
        vertices, Buffers, BLACK, BLUE, GREEN, SIDE,
    };
    use crate::tests::managed::on_device::new_managed;
    use crate::texture::TextureObject;
    use crate::{
        BlitOption, BufferLayout, ClearColor, CommandBuffer, CullMode, Device, Error, IndexClass,
        LoadAction, MemoryClass, Metrics, PixelFormat, PrimitiveType, RenderPassDescriptor,
        RenderPipelineState, ScissorRect, StorageMode, StoreAction, Texture, TextureDescriptor,
        TexturePlace, TextureType, TextureUsage, Viewport, VisibilityResultMode, Winding,
        YCbCrMatrix, YCbCrRange,
    };

    /// `d`'s render command encoder on `command_buffer`, ended with nothing encoded.
    fn encode(name: &str, command_buffer: &CommandBuffer, d: &RenderPassDescriptor) {
        (command_buffer.render_command_encoder(d))
            .unwrap_or_else(|error| panic!("{name}: {error}"))
            .end_encoding();
    }

    /// `texture`'s `SIDE` by `SIDE` texels, each `texel`.
    fn fill(texture: &Texture, texel: [u8; 4]) {
        let bytes = texel.repeat((SIDE * SIDE) as usize);
        put(texture, 0, 0, &bytes);
    }

    /// `SIDE` by `SIDE` texels, each `texel`.
    fn texels_of(texel: [u8; 4]) -> Vec<u8> {
        texel.repeat((SIDE * SIDE) as usize)
    }

    /// An encoder's rendering begins at its first draw: work its first draw records outside the
    /// rendering first ends none, but where that work reads what the pass's load writes. Over a
    /// target filled red, an encoder that clears it and whose first draw reads it at the
    /// fragment's own pixel, adding green over the top half: through the feedback loop the move
    /// to the feedback layout orders the clear before the read, so the rendering begins before the
    /// move and ends once before the first draw (`Metrics::rendering_interrupts` and
    /// `Metrics::renderings_before_first_draw` each 1); into the target's shadow, the shadow takes
    /// the clear colour in place of a copy, and in place through the input attachment nothing is
    /// recorded outside it, so neither ends one. Then an encoder that loads it and whose first
    /// draw reads it, adding blue everywhere: the move or the copy into the shadow goes before
    /// the rendering, which ends none. Then an encoder whose first draw renders and whose second
    /// reads ends a rendering after its first draw (in place only for a switch to the own
    /// inputs form), none before its first. Each
    /// pass's texels are compared, and each device prints its form.
    #[test]
    fn every_device_counts_the_renderings_an_encoder_ends_before_its_first_draw() {
        let library = examples();
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let own = descriptor(&library, "own_pixel_fragment", PixelFormat::RGBA8Unorm);
        each_device(|name, _, device| {
            let looped = device.core().capabilities.feedback_loop;
            (device.grant_indices(IndexClass::Texture, 4096, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let plain = state(name, &device, &plain);
            let own = state(name, &device, &own);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let color = readable(&device, PixelFormat::RGBA8Unorm, 1, 4096);
            fill(&color, [255, 0, 0, 255]);
            let in_place = !looped && color.takes_input();
            let queue = device.new_command_queue(4).expect("a queue");
            // The upload that moves the new target to its home layout, in a submission apart.
            let upload = queue.command_buffer().expect("a command buffer");
            (upload.record_for_test(&[], |_, _| {})).expect("a command buffer's commands");
            ran(name, &upload);
            let counters = device.counters();
            settled(&device);
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            // An encoder of `load` that draws the fixture's triangles `first` (3 each) with
            // `states` in turn, run in a command buffer of its own.
            let encode = |load: LoadAction, draws: &[(&RenderPipelineState, u32)]| {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&pass_of(&color, load)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                ok(encoder.set_fragment_texture(Some(&color), 0));
                for &(state, first) in draws {
                    ok(encoder.set_render_pipeline_state(state));
                    ok(encoder.draw_primitives(PrimitiveType::Triangle, first, 3, 1, 0));
                }
                encoder.end_encoding();
                ran(name, &command_buffer);
            };
            let counts = |from: &Metrics, to: &Metrics| {
                [
                    to.rendering_interrupts - from.rendering_interrupts,
                    to.renderings_before_first_draw - from.renderings_before_first_draw,
                ]
            };
            let form = match (looped, in_place) {
                (true, _) => "the feedback loop",
                (false, true) => "the input attachment, in place",
                (false, false) => "the target's shadow",
            };
            let before = counters.metrics();
            // The first draw reads the cleared target: the top half green, the rest the clear's
            // black.
            encode(LoadAction::Clear, &[(&own, 0)]);
            let cleared = counters.metrics();
            let half = |top: [f32; 4], bottom: [f32; 4]| {
                texels(move |_, y| match y < SIDE / 2 {
                    true => top,
                    false => bottom,
                })
            };
            assert_eq!(
                read(&color, 4),
                half(GREEN, BLACK),
                "{name}: the clear, read through {form} by the first draw, plus green"
            );
            // The first draw reads the loaded target: blue added everywhere.
            encode(LoadAction::Load, &[(&own, 3)]);
            let loaded = counters.metrics();
            assert_eq!(
                read(&color, 4),
                half([0.0, 1.0, 1.0, 1.0], BLUE),
                "{name}: the loaded texels, read through {form} by the first draw, plus blue"
            );
            // A draw, then one that reads the target.
            encode(LoadAction::Load, &[(&plain, 3), (&own, 0)]);
            let after = counters.metrics();
            let ends = u64::from(
                !in_place
                    || device
                        .core()
                        .has_bug(crate::floor::DriverBug::InputAttachmentReads),
            );
            assert_eq!(
                counts(&before, &cleared),
                [u64::from(looped); 2],
                "{name}: an encoder whose first draw reads its cleared target through {form}: \
                 renderings ended, and of them before its first draw"
            );
            assert_eq!(
                counts(&cleared, &loaded),
                [0, 0],
                "{name}: an encoder whose first draw reads its loaded target through {form}: \
                 renderings ended, and of them before its first draw"
            );
            assert_eq!(
                counts(&loaded, &after),
                [ends, 0],
                "{name}: an encoder that reads its target through {form} after a draw: \
                 renderings ended, and of them before its first draw"
            );
            let [interrupts, empty] = counts(&before, &after);
            println!(
                "pass_counts: {name}: reads through {form}: {interrupts} renderings ended, \
                 {empty} before an encoder's first draw"
            );
            drop(color);
        });
    }

    /// A pass after a blit in its command buffer, over a target filled red. An encoder that loads
    /// it and whose first draw reads it, adding blue, takes it out of home in the barrier of the
    /// move to the feedback layout, or of the copy into its shadow: no first barrier of the pass's
    /// own, one barrier of the move or two around the copy, and one home where it moved. An
    /// encoder that loads and stores and draws nothing records no barrier. The read is at the
    /// fragment's own pixel through the loop, and of the first texel through the shadow, which no
    /// input attachment takes in its place. The texels are read back.
    #[test]
    fn every_device_records_no_first_barrier_where_a_copy_or_a_move_goes_ahead() {
        let library = examples();
        each_device(|name, _, device| {
            let looped = device.core().capabilities.feedback_loop;
            let unified = device.core().capabilities.unified_layouts;
            (device.grant_indices(IndexClass::Texture, 4096, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let reading = match looped {
                true => "own_pixel_fragment",
                false => "first_texel_fragment",
            };
            let reading = descriptor(&library, reading, PixelFormat::RGBA8Unorm);
            let reading = state(name, &device, &reading);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let filled = buffers.of(&device, &[0; 64]);
            let color = readable(&device, PixelFormat::RGBA8Unorm, 1, 4096);
            fill(&color, [255, 0, 0, 255]);
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            // The barriers of a loading pass after a blit, each cause's: the pass's first, its
            // move home and those of what it records between.
            let barriers = |draws: bool| {
                settled(&device);
                let before = counters.metrics();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
                ok(blit.fill_buffer(&filled, 0..64, 1));
                blit.end_encoding();
                let d = pass_of(&color, LoadAction::Load);
                let mut encoder = (command_buffer.render_command_encoder(&d))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                if draws {
                    ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                    ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                    ok(encoder.set_fragment_texture(Some(&color), 0));
                    ok(encoder.set_render_pipeline_state(&reading));
                    ok(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
                }
                encoder.end_encoding();
                ran(name, &command_buffer);
                let after = counters.metrics();
                [
                    after.pass_start_barriers - before.pass_start_barriers,
                    after.pass_home_barriers - before.pass_home_barriers,
                    after.other_barriers - before.other_barriers,
                ]
            };
            let drawn = barriers(true);
            assert_eq!(
                read(&color, 4),
                texels(|_, _| [1.0, 0.0, 1.0, 1.0]),
                "{name}: the loaded red, read by the first draw, plus blue"
            );
            let empty = barriers(false);
            println!(
                "pass_counts: {name}: feedback loop {looped}, unified layouts {unified}: a pass \
                 whose first draw reads its loaded target records {drawn:?} barriers (start, \
                 home, other), one without draws {empty:?}"
            );
            // Through the loop the image goes home in the command buffer's end barrier.
            let want = match looped {
                true => [0, 0, 1],
                false => [0, u64::from(!unified), 2],
            };
            assert_eq!(drawn, want, "{name}: the reading pass's barriers");
            assert_eq!(empty, [0; 3], "{name}: the pass without draws' barriers");
            drop(color);
        });
    }

    /// An encoder that ends with no draw begins its pass's rendering only where the rendering
    /// does what Metal defines, once, and ends none inside it (`Metrics::rendering_interrupts`
    /// 0); the others count in `Metrics::renderings_not_begun`. Over a colour target filled red,
    /// a clear to blue stores blue; a load that stores, and one that does not care to store, begin
    /// none, the stored texels red. A multisample target's clear to blue resolves into a target
    /// filled red. A depth and stencil target's clear (depth 0.25, stencil 0x5a), then its load
    /// of depth beside a clear of stencil (0xa5), each begin one, and a load of both begins none:
    /// its depth reads back 0.25 and its stencil 0xa5. A visibility result mode set on a loading
    /// pass writes its result, 0, over bytes of 0xff.
    #[test]
    fn every_device_begins_a_rendering_without_draws_only_where_it_owes_one() {
        each_device(|name, _, device| {
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let resolved = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let red = [255, 0, 0, 255];
            fill(&color, red);
            fill(&resolved, red);
            let samples = {
                let mut d = TextureDescriptor::new(
                    TextureType::Type2DMultisample,
                    PixelFormat::RGBA8Unorm,
                    SIDE,
                    SIDE,
                );
                d.sample_count = 4;
                d.usage = TextureUsage::RENDER_TARGET;
                d.storage_mode = StorageMode::Private;
                (device.new_texture_for_views(&d)).unwrap_or_else(|e| panic!("{name}: {e}"))
            };
            let tests = {
                let format = PixelFormat::Depth32FloatStencil8;
                let mut d = TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
                d.usage = TextureUsage::RENDER_TARGET;
                d.storage_mode = StorageMode::Private;
                (device.new_texture_for_views(&d)).unwrap_or_else(|e| panic!("{name}: {e}"))
            };
            let texels = (SIDE * SIDE) as usize;
            let mut buffers = Buffers::new(&device);
            let results = buffers.of(&device, &[0xff; 16]);
            let depths = buffers.of(&device, &vec![0; 4 * texels]);
            let stencils = buffers.of(&device, &vec![0; texels]);
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            settled(&device);
            // `d`'s encoder, a Boolean visibility result mode at offset 0 set where `query`,
            // ended with no draw in a command buffer of its own: renderings not begun, and those
            // ended inside it.
            let ended = |what: &str, d: &RenderPassDescriptor, query: bool| {
                let before = counters.metrics();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(d))
                    .unwrap_or_else(|error| panic!("{name}: {what}: {error}"));
                if query {
                    (encoder.set_visibility_result_mode(VisibilityResultMode::Boolean, 0))
                        .unwrap_or_else(|error| panic!("{name}: {what}: {error}"));
                }
                encoder.end_encoding();
                ran(name, &command_buffer);
                let after = counters.metrics();
                [
                    after.renderings_not_begun - before.renderings_not_begun,
                    after.rendering_interrupts - before.rendering_interrupts,
                ]
            };
            let mut cleared = pass_of(&color, LoadAction::Clear);
            cleared.color_attachments[0].clear_color = ClearColor::new(0.0, 0.0, 1.0, 1.0);
            let blue = texels_of([0, 0, 255, 255]);
            let mut not_stored = pass_of(&color, LoadAction::Load);
            not_stored.color_attachments[0].store_action = StoreAction::DontCare;
            let mut resolving = pass_of(&samples, LoadAction::Clear);
            let c = &mut resolving.color_attachments[0];
            c.clear_color = ClearColor::new(0.0, 0.0, 1.0, 1.0);
            c.store_action = StoreAction::MultisampleResolve;
            c.resolve_texture = Some(resolved.clone());
            let tested = |depth: LoadAction, stencil: LoadAction, value: u32| {
                let mut d = RenderPassDescriptor::default();
                let a = &mut d.depth_attachment;
                a.texture = Some(tests.clone());
                a.load_action = depth;
                a.store_action = StoreAction::Store;
                a.clear_depth = 0.25;
                let a = &mut d.stencil_attachment;
                a.texture = Some(tests.clone());
                a.load_action = stencil;
                a.store_action = StoreAction::Store;
                a.clear_stencil = value;
                d
            };
            let mut queried = pass_of(&color, LoadAction::Load);
            queried.visibility_result_buffer = Some(results.clone());
            let cases = [
                ("a colour cleared", &cleared, false, [0, 0]),
                (
                    "a colour loaded and stored",
                    &pass_of(&color, LoadAction::Load),
                    false,
                    [1, 0],
                ),
                ("a colour loaded, not stored", &not_stored, false, [1, 0]),
                (
                    "a multisample colour cleared and resolved",
                    &resolving,
                    false,
                    [0, 0],
                ),
                (
                    "depth and stencil cleared",
                    &tested(LoadAction::Clear, LoadAction::Clear, 0x5a),
                    false,
                    [0, 0],
                ),
                (
                    "depth loaded, stencil cleared",
                    &tested(LoadAction::Load, LoadAction::Clear, 0xa5),
                    false,
                    [0, 0],
                ),
                (
                    "depth and stencil loaded",
                    &tested(LoadAction::Load, LoadAction::Load, 0),
                    false,
                    [1, 0],
                ),
                ("a visibility result mode", &queried, true, [0, 0]),
            ];
            let mut not_begun = 0;
            for (what, d, query, want) in cases {
                let got = ended(what, d, query);
                not_begun += got[0];
                assert_eq!(
                    got, want,
                    "{name}: {what}, no draw: renderings not begun, and ended inside the encoder"
                );
                if what == "a colour cleared" {
                    assert_eq!(read(&color, 4), blue, "{name}: {what}: the clear's blue");
                    fill(&color, red);
                }
                if what == "a colour loaded and stored" {
                    assert_eq!(read(&color, 4), texels_of(red), "{name}: {what}: red kept");
                }
            }
            assert_eq!(
                read(&resolved, 4),
                blue,
                "{name}: the resolve of the clear's blue"
            );
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut blit = (command_buffer.blit_command_encoder())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            for (out, unit, option) in [
                (&depths, 4, BlitOption::DepthFromDepthStencil),
                (&stencils, 1, BlitOption::StencilFromDepthStencil),
            ] {
                let row = u64::from(SIDE * unit);
                let layout = BufferLayout {
                    offset: 0,
                    bytes_per_row: row,
                    bytes_per_image: row * u64::from(SIDE),
                };
                (blit.copy_from_texture_to_buffer_with_options(
                    &tests,
                    TexturePlace::default(),
                    [SIDE, SIDE, 1],
                    out,
                    layout,
                    option,
                ))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            }
            blit.end_encoding();
            ran(name, &command_buffer);
            assert_eq!(
                bytes_of(&depths),
                0.25f32.to_le_bytes().repeat(texels),
                "{name}: the depth cleared, then loaded"
            );
            assert_eq!(
                bytes_of(&stencils),
                vec![0xa5u8; texels],
                "{name}: the stencil cleared again beside the loaded depth, then loaded"
            );
            assert_eq!(
                bytes_of(&results)[..8].to_vec(),
                vec![0u8; 8],
                "{name}: the visibility result of a pass with no draw"
            );
            println!(
                "pass_counts: {name}: {not_begun} of 8 encoders with no draw began no rendering"
            );
            drop((
                color, resolved, samples, tests, results, depths, stencils, queue,
            ));
        });
    }

    /// The dynamic state setters count a call that sets the value the encoder holds
    /// (`Metrics::repeated_state_sets`), whether Metal's default or one set before, and no other:
    /// the default viewport by `set_viewport` and by `set_viewports`, the default scissor by
    /// `set_scissor_rect` (as it is, and as a larger rectangle cut to the render area) and by
    /// `set_scissor_rects`, no cull, clockwise winding, a stencil reference of 0 and a blend
    /// colour of 0; then a back cull twice, a reference of 300 (saturated to 255) then of 255,
    /// two viewports twice, and one viewport after two, a blend colour and a winding of their own:
    /// 12 of 20 calls.
    #[test]
    fn every_device_counts_setter_calls_that_set_the_value_the_encoder_holds() {
        each_device(|name, _, device| {
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let side = f64::from(SIDE);
            let viewport = Viewport {
                origin_x: 0.0,
                origin_y: 0.0,
                width: side,
                height: side,
                znear: 0.0,
                zfar: 1.0,
            };
            let whole = ScissorRect {
                x: 0,
                y: 0,
                width: u64::from(SIDE),
                height: u64::from(SIDE),
            };
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer
                .render_command_encoder(&pass_of(&color, LoadAction::Clear)))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            // Each sets the value held: 9.
            ok(encoder.set_viewport(viewport));
            ok(encoder.set_viewports(&[viewport]));
            encoder.set_scissor_rect(whole);
            encoder.set_scissor_rect(ScissorRect {
                width: 1000,
                height: 1000,
                ..whole
            });
            ok(encoder.set_scissor_rects(&[whole]));
            encoder.set_cull_mode(CullMode::None);
            encoder.set_front_facing_winding(Winding::Clockwise);
            encoder.set_stencil_reference_value(0);
            encoder.set_blend_color(0.0, 0.0, 0.0, 0.0);
            // A new value, then the same: 3 of 6.
            encoder.set_cull_mode(CullMode::Back);
            encoder.set_cull_mode(CullMode::Back);
            encoder.set_stencil_reference_value(300);
            encoder.set_stencil_front_back_reference_value(255, 255);
            ok(encoder.set_viewports(&[viewport, viewport]));
            ok(encoder.set_viewports(&[viewport, viewport]));
            // Each a new value: none of 5.
            ok(encoder.set_viewport(viewport));
            encoder.set_blend_color(1.0, 0.0, 0.0, 1.0);
            encoder.set_front_facing_winding(Winding::CounterClockwise);
            encoder.set_scissor_rect(ScissorRect { x: 1, ..whole });
            encoder.set_cull_mode(CullMode::Front);
            encoder.end_encoding();
            ran(name, &command_buffer);
            let repeated = counters.metrics().repeated_state_sets - before.repeated_state_sets;
            assert_eq!(
                repeated, 12,
                "{name}: setter calls that set the value the encoder held"
            );
            println!("pass_counts: {name}: {repeated} of 20 setter calls repeated the value held");
            drop(color);
        });
    }

    /// The buffer's offset in its block: a multiple of every answer and memory alignment.
    const AT: u64 = 65_536;
    /// The render target's width: wider than one 32-pixel reach, so a pass 8 pixels wide clears
    /// part of it.
    const WIDE: u32 = 64;
    /// The render target's height.
    const ROWS: u32 = 4;

    /// A render target over a Shared buffer one linear rounding past the device's pitch, which
    /// every device holds in an image of its own (`OverCause::Pitch`), takes no copy in before a
    /// pass whose load writes it whole, `Clear` or `DontCare` over its one level and slice
    /// (`Metrics::over_copies_before_clears` 0 throughout, and its bytes). In one command
    /// buffer, a pass that clears part of it (8 pixels wide): the submission's leading copy in,
    /// and its copy back at the end (`Metrics::over_copies` 2). In the next: a pass that clears it
    /// whole to blue and stores, its first use there, leaning on no leading copy; a pass that
    /// loads it and does not care to store; a blit fill of the buffer, which takes the image's
    /// copy back and makes the image stale; a pass that clears it whole to blue again, taking no
    /// copy in; and a pass that loads it and stores; the copy back at the end (2 copies), the
    /// buffer's texels the clear's blue. In a third: a blit fill of the buffer, then a pass that
    /// does not care to load it and stores, its first use there, taking no copy in though the
    /// fill wrote its buffer, and the copy back at the end (1 copy).
    #[test]
    fn every_device_copies_nothing_into_a_target_its_pass_writes_whole() {
        each_device(|name, _, device| {
            let format = PixelFormat::RGBA8Unorm;
            let align = (device.minimum_linear_texture_alignment(format))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let pitch = (u64::from(WIDE) * 4).next_multiple_of(align) + align;
            let len = u64::from(ROWS - 1) * pitch + u64::from(WIDE) * 4;
            let block = (device.take_block(MemoryClass::Shared, AT + len))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let buffer = (device.new_buffer(block.id, AT, len, None))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut d = TextureDescriptor::new(TextureType::Type2D, format, WIDE, ROWS);
            d.usage = TextureUsage::RENDER_TARGET;
            let index = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, index, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let over = (buffer.new_texture(&d, Some(index), 0, pitch))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            if over.copied_over().is_none() {
                panic!("{name}: a render target one rounding past the pitch is in place");
            }
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            settled(&device);
            let counted = |from: &Metrics, to: &Metrics| {
                [
                    to.over_copies_before_clears - from.over_copies_before_clears,
                    to.over_copy_bytes_before_clears - from.over_copy_bytes_before_clears,
                    to.over_copies - from.over_copies,
                ]
            };
            let fill = |command_buffer: &CommandBuffer| {
                let mut blit = (command_buffer.blit_command_encoder())
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                (blit.fill_buffer(&buffer, 0..len, 0x5A)).unwrap_or_else(|e| panic!("{name}: {e}"));
                blit.end_encoding();
            };
            let mut blue = pass_of(&over, LoadAction::Clear);
            blue.color_attachments[0].clear_color = ClearColor::new(0.0, 0.0, 1.0, 1.0);
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut part = pass_of(&over, LoadAction::Clear);
            part.render_target_width = 8;
            encode(name, &command_buffer, &part);
            ran(name, &command_buffer);
            let parted = counters.metrics();
            assert_eq!(
                counted(&before, &parted),
                [0, 0, 2],
                "{name}: a pass that clears part of the target: copies in before a whole clear, \
                 their bytes, and all copies"
            );

            let command_buffer = queue.command_buffer().expect("a command buffer");
            encode(name, &command_buffer, &blue);
            let mut discarding = pass_of(&over, LoadAction::Load);
            discarding.color_attachments[0].store_action = StoreAction::DontCare;
            encode(name, &command_buffer, &discarding);
            fill(&command_buffer);
            encode(name, &command_buffer, &blue);
            encode(name, &command_buffer, &pass_of(&over, LoadAction::Load));
            ran(name, &command_buffer);
            let cleared = counters.metrics();
            assert_eq!(
                counted(&parted, &cleared),
                [0, 0, 2],
                "{name}: two whole clears: copies in before a whole clear, their bytes, and all \
                 copies"
            );
            let bytes = bytes_of(&buffer);
            let row = |y: u32| {
                let at = (u64::from(y) * pitch) as usize;
                bytes[at..at + WIDE as usize * 4].to_vec()
            };
            for y in 0..ROWS {
                assert_eq!(
                    row(y),
                    [0u8, 0, 255, 255].repeat(WIDE as usize),
                    "{name}: the buffer's row {y} after the whole clears"
                );
            }

            let command_buffer = queue.command_buffer().expect("a command buffer");
            fill(&command_buffer);
            let mut undefined = pass_of(&over, LoadAction::DontCare);
            undefined.color_attachments[0].store_action = StoreAction::Store;
            encode(name, &command_buffer, &undefined);
            ran(name, &command_buffer);
            let after = counters.metrics();
            assert_eq!(
                counted(&cleared, &after),
                [0, 0, 1],
                "{name}: a whole pass that does not care to load after a fill: copies in before \
                 a whole clear, their bytes, and all copies"
            );
            let [clears, _, _] = counted(&before, &after);
            let copies = after.over_copies - before.over_copies;
            println!(
                "pass_counts: {name}: {clears} copies in before a whole clear, of {copies} copies"
            );
            drop((over, buffer, command_buffer, queue));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// The byte of every host-written texel of [`written_in_one_submission`]'s buffers.
    const HOST: u8 = 0x5A;

    /// What a command buffer of [`written_in_one_submission`] does: clears the texture to red,
    /// `whole` or 8 pixels wide, and stores it or does not care to; copies red texels into it out
    /// of a texture, or out of a buffer (`bytes`), `whole` or 8 pixels wide; or reads it.
    #[derive(Clone, Copy)]
    enum Does {
        Clears { whole: bool, stores: bool },
        Blits { whole: bool, bytes: bool },
        Reads,
    }

    /// A case of [`written_in_one_submission`]: its name, its command buffers and the copies in it
    /// is owed.
    type Written<'a> = (&'a str, &'a [Does], u64);

    /// Whether a texture over a buffer of storage mode `mode`, new, in an image of its own, takes
    /// a copy in where a command buffer writes it and later ones of the same submission read it,
    /// of a buffer whose every byte is [`HOST`]. Each of `cases` is a texture and a buffer of its
    /// own, the texels a write in part does not reach the buffer's in the reads after it. Beside
    /// the copies in, one copy back a write at its segment's end, but over a Managed buffer's
    /// device copy, whose copy back waits for a reader of the buffer. The rows' padding stays the
    /// buffer's. Answers each case with the copies in and back it made and those it owed.
    fn written_in_one_submission(
        name: &str,
        device: &Device,
        mode: StorageMode,
        first: u32,
        cases: &[Written<'_>],
    ) -> Vec<(String, u64, u64)> {
        let format = PixelFormat::RGBA8Unorm;
        let align = (device.minimum_linear_texture_alignment(format))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let row = u64::from(WIDE) * 4;
        let pitch = row.next_multiple_of(align) + align;
        let len = pitch * u64::from(ROWS);
        let two = mode == StorageMode::Managed && !device.has_unified_memory();
        let queue = device.new_command_queue(8).expect("a queue");
        let shared = || {
            let block = (device.take_block(MemoryClass::Shared, len))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let buffer = (device.new_buffer(block.id, 0, len, Some(0)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            (block, buffer)
        };
        let mut d = TextureDescriptor::new(TextureType::Type2D, format, WIDE, ROWS);
        d.usage = TextureUsage::RENDER_TARGET;
        let red = [0xff, 0, 0, 0xff];
        let host = [HOST; 4];
        use Does::{Blits, Clears, Reads};
        // The blits' sources, red throughout: a buffer, and a texture filled from it.
        let (red_block, red_bytes) = shared();
        let contents = red_bytes.contents().expect("a Shared buffer");
        // SAFETY: the buffer is `len` bytes long, at least `ROWS` rows, and no command reaches it.
        let written = unsafe { std::slice::from_raw_parts_mut(contents.as_ptr(), len as usize) };
        for texel in written.as_chunks_mut::<4>().0 {
            *texel = red;
        }
        let packed = BufferLayout {
            offset: 0,
            bytes_per_row: row,
            bytes_per_image: 0,
        };
        let mut plain = d;
        plain.storage_mode = StorageMode::Private;
        let red_texture = (device.new_texture_for_views(&plain))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let filled = queue.command_buffer().expect("a command buffer");
        let mut blit = filled.blit_command_encoder().expect("an encoder");
        let (origin, all) = (TexturePlace::default(), [WIDE, ROWS, 1]);
        (blit.copy_from_buffer(&red_bytes, packed, all, &red_texture, origin))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        blit.end_encoding();
        ran(name, &filled);
        let mut kept = Vec::new();
        let mut counts = Vec::new();
        for (index, &(what, does, copies_in)) in (first..).zip(cases) {
            let what = format!("{name}: {mode:?}: {what}");
            let class = match mode {
                StorageMode::Private => MemoryClass::Private,
                _ => MemoryClass::Shared,
            };
            let block =
                (device.take_block(class, len)).unwrap_or_else(|error| panic!("{what}: {error}"));
            let buffer = match mode {
                StorageMode::Managed => new_managed(device, block.id, 0, len, 0),
                _ => device.new_buffer(block.id, 0, len, None),
            }
            .unwrap_or_else(|error| panic!("{what}: {error}"));
            let fill = queue.command_buffer().expect("a command buffer");
            match buffer.contents() {
                Some(contents) => {
                    // SAFETY: the buffer is as long, and no command reaches it.
                    unsafe { contents.as_ptr().write_bytes(HOST, len as usize) };
                    (buffer.did_modify_range(0, len))
                        .unwrap_or_else(|error| panic!("{what}: {error}"));
                    (fill.record_for_test(&[&buffer], |_, _| {})).expect("its commands");
                }
                None => {
                    let mut blit = fill.blit_command_encoder().expect("an encoder");
                    (blit.fill_buffer(&buffer, 0..len, HOST))
                        .unwrap_or_else(|error| panic!("{what}: {error}"));
                    blit.end_encoding();
                }
            }
            fill.commit().expect("a commit");
            finished(&what, &fill);
            let texture = (buffer.new_texture(&d, Some(index), 0, pitch))
                .unwrap_or_else(|error| panic!("{what}: {error}"));
            assert!(texture.copied_over().is_some(), "{what}: in place");
            settled(device);

            let before = device.counters().metrics().over_copies;
            let mut reads = Vec::new();
            let core = device.core();
            let given = core.work.assigned().len();
            core.work.pause();
            // The fill's own GPU time does not decide whether the command buffers go together.
            let probe = queue.command_buffer().expect("a command buffer");
            probe.queue().set_run_for_test(BODY_RUN);
            drop(probe);
            let work: Vec<CommandBuffer> = (does.iter())
                .map(|&does| {
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    match does {
                        Clears { whole, stores } => {
                            let mut pass = pass_of(&texture, LoadAction::Clear);
                            let target = &mut pass.color_attachments[0];
                            target.clear_color = ClearColor::new(1.0, 0.0, 0.0, 1.0);
                            if !stores {
                                target.store_action = StoreAction::DontCare;
                            }
                            if !whole {
                                pass.render_target_width = 8;
                            }
                            encode(&what, &command_buffer, &pass);
                        }
                        Blits { whole, bytes } => {
                            let mut blit = command_buffer.blit_command_encoder().expect("one");
                            let size = [if whole { WIDE } else { 8 }, ROWS, 1];
                            match bytes {
                                true => blit
                                    .copy_from_buffer(&red_bytes, packed, size, &texture, origin),
                                false => blit.copy_from_texture(
                                    &red_texture,
                                    origin,
                                    size,
                                    &texture,
                                    origin,
                                ),
                            }
                            .unwrap_or_else(|error| panic!("{what}: the blit: {error}"));
                            blit.end_encoding();
                        }
                        Reads => {
                            let out = shared();
                            let mut blit = command_buffer.blit_command_encoder().expect("one");
                            let layout = BufferLayout {
                                offset: 0,
                                bytes_per_row: row,
                                bytes_per_image: 0,
                            };
                            (blit.copy_from_texture_to_buffer(
                                &texture,
                                TexturePlace::default(),
                                [WIDE, ROWS, 1],
                                &out.1,
                                layout,
                            ))
                            .unwrap_or_else(|error| panic!("{what}: the read: {error}"));
                            blit.end_encoding();
                            reads.push(out);
                        }
                    }
                    command_buffer.commit().expect("a commit");
                    command_buffer
                })
                .collect();
            core.work.resume();
            for command_buffer in &work {
                finished(&what, command_buffer);
                assert_eq!(command_buffer.error(), None, "{what}");
            }
            let values = core.work.assigned().split_off(given);
            assert!(
                values.len() == work.len() && values.iter().all(|value| value.1 == values[0].1),
                "{what}: one submission: {values:?}"
            );
            settled(device);
            let copies = device.counters().metrics().over_copies - before;
            counts.push((what.clone(), copies, copies_in + u64::from(!two)));

            // The texels each read is owed, by the clears before it.
            let mut texels = vec![host; WIDE as usize];
            let mut read = reads.iter();
            let mut known = true;
            for does in does {
                match does {
                    Blits { whole, .. } => {
                        texels[..if *whole { WIDE as usize } else { 8 }].fill(red);
                    }
                    Clears { whole, stores } => {
                        known = *stores;
                        let reach = if *whole { WIDE as usize } else { 32 };
                        texels[..reach].fill(red);
                    }
                    Reads => {
                        let (_, out) = read.next().expect("its read");
                        if !known {
                            continue;
                        }
                        let bytes = bytes_of(out);
                        for y in 0..ROWS as usize {
                            let got = &bytes[y * row as usize..][..row as usize];
                            assert_eq!(got, texels.concat(), "{what}: a read's row {y}");
                        }
                    }
                }
            }
            if !two && mode != StorageMode::Private {
                let bytes = bytes_of(&buffer);
                for (y, bytes) in bytes.chunks(pitch as usize).enumerate() {
                    let (got, past) = bytes.split_at(row as usize);
                    if known {
                        assert_eq!(got, texels.concat(), "{what}: the buffer's row {y}");
                    }
                    assert!(past.iter().all(|&b| b == HOST), "{what}: row {y}'s padding");
                }
            }
            kept.push((texture, buffer, block, reads));
        }
        for (what, copies, owed) in &counts {
            println!("pass_counts: {what}: {copies} copies in and back, {owed} owed");
        }
        drop((red_texture, red_bytes, red_block));
        counts
    }

    /// [`written_in_one_submission`] of `cases` under `label`, over a buffer of each storage mode,
    /// in both forms of a Managed buffer: every case makes the copies it is owed.
    fn copies_owed(cases: &[Written<'_>]) {
        let mut wrong = Vec::new();
        each_device_in_both_forms(|name, _, device| {
            let modes = [
                StorageMode::Shared,
                StorageMode::Private,
                StorageMode::Managed,
            ];
            let first = IndexClass::Texture.range().start;
            let each = cases.len() as u32;
            let _grant = (device.grant_indices(IndexClass::Texture, first, each * 3))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            for (at, mode) in (0..).zip(modes) {
                wrong.extend(
                    written_in_one_submission(name, &device, mode, first + each * at, cases)
                        .into_iter()
                        .filter(|(_, copies, owed)| copies != owed),
                );
            }
        });
        assert!(
            wrong.is_empty(),
            "copies in and back, and those owed: {wrong:?}"
        );
    }

    /// A target cleared whole and read takes no copy in, its store caring or not; one cleared in
    /// part, or read first, takes one ([`written_in_one_submission`]).
    #[test]
    fn every_device_copies_nothing_into_a_target_cleared_earlier_in_its_submission() {
        use Does::{Clears, Reads};
        const fn clears(whole: bool, stores: bool) -> Does {
            Clears { whole, stores }
        }
        copies_owed(&[
            ("cleared whole", &[clears(true, true), Reads], 0),
            ("cleared, not stored", &[clears(true, false), Reads], 0),
            ("cleared in part", &[clears(false, true), Reads], 1),
            ("read first", &[Reads, clears(true, true), Reads], 1),
        ]);
    }

    /// A texture a blit writes whole, from a texture or from a buffer, and later command buffers
    /// read takes no copy in: the blit writes every texel one would bring. One a blit writes in
    /// part, or read before the blit, takes one ([`written_in_one_submission`]).
    #[test]
    fn every_device_copies_nothing_into_a_texture_blitted_whole_earlier_in_its_submission() {
        use Does::{Blits, Reads};
        const fn blits(whole: bool, bytes: bool) -> Does {
            Blits { whole, bytes }
        }
        copies_owed(&[
            ("a texture's blit whole", &[blits(true, false), Reads], 0),
            ("a buffer's blit whole", &[blits(true, true), Reads], 0),
            ("a texture's blit in part", &[blits(false, false), Reads], 1),
            ("a buffer's blit in part", &[blits(false, true), Reads], 1),
            (
                "a read, then a blit",
                &[Reads, blits(true, false), Reads],
                1,
            ),
        ]);
    }

    /// A texture of `RGB10A8_2P_XR10` over a surface's two planes (`Buffer::new_ycbcr_texture`), of
    /// render-target and shader-read usage, each plane's rows one rounding past the device's pitch,
    /// which every device holds in an image of its own (`OverCause::Pitch`), as
    /// [`alpha_plane_copies`] counts it.
    #[test]
    fn every_device_copies_no_alpha_plane_into_a_two_plane_target_its_pass_writes_whole() {
        alpha_plane_copies(TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ);
    }

    /// The same texture of render-target usage alone, which no shader reads here: its passes copy
    /// as the shader-read target's do ([`alpha_plane_copies`]).
    #[test]
    fn every_device_copies_no_alpha_plane_into_a_two_plane_target_shaders_do_not_read() {
        alpha_plane_copies(TextureUsage::RENDER_TARGET);
    }

    /// Under `label`, on every device, a texture of `RGB10A8_2P_XR10` over a surface's two planes
    /// of `usage`, each plane's rows one rounding past the device's pitch, in an image of its own:
    /// its alpha plane, which a pass renders as an attachment of its own under the colour's load
    /// and store actions over the pass's reach, takes no copy in before a pass that clears the
    /// texture whole, though a blit fill wrote the buffer first
    /// (`Metrics::over_copies_before_clears` 0, and the two copies back at the end), and both
    /// planes take their copy in before a pass that clears part of it (8 pixels wide) after a fill
    /// (2 copies in, 2 back). The buffer's bytes: the clear's in both planes after the whole clear;
    /// after the part, the clear's within its reach, 32 pixels wide, and the fill's past it. A blit
    /// that then writes the colour words whole leaves the alpha bytes a fill before it wrote,
    /// which a pass that loads the texture stores again. The texture counts among those held in two
    /// planes that shaders read where its usage has `ShaderRead`, and one of render-target usage
    /// alone not while no encoder declares a read of it (`Gauges::two_plane_textures` rises by one,
    /// or by none).
    fn alpha_plane_copies(usage: TextureUsage) {
        use metal2vulkan::metal::format::ExtendedRange;
        each_device(|name, _, device| {
            let two = PixelFormat::RGB10A82PXR10;
            let align = |format| {
                (device.minimum_linear_texture_alignment(format))
                    .unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"))
            };
            let past = |row: u64, format| row.next_multiple_of(align(format)) + align(format);
            let rows = [
                past(u64::from(WIDE) * 4, two),
                past(u64::from(WIDE), PixelFormat::R8Unorm),
            ];
            let mut alpha =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::R8Unorm, WIDE, ROWS);
            alpha.usage = usage;
            let memory = device.linear_memory_alignment(&alpha).unwrap_or(4096);
            let colour_end = rows[0] * u64::from(ROWS - 1) + u64::from(WIDE) * 4;
            let at = [0, colour_end.next_multiple_of(memory)];
            // Whole 4-byte words, which a blit's fill takes.
            let len = (at[1] + rows[1] * u64::from(ROWS - 1) + u64::from(WIDE)).next_multiple_of(4);
            let block = (device.take_block(MemoryClass::Shared, AT + len))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let buffer = (device.new_buffer(block.id, AT, len, None))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut d = TextureDescriptor::new(TextureType::Type2D, two, WIDE, ROWS);
            d.usage = alpha.usage;
            let index = IndexClass::Texture.range().start;
            let grant = (device.grant_indices(IndexClass::Texture, index, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let planes = [(at[0], rows[0]), (at[1], rows[1])];
            let conversion = (YCbCrRange::Full, YCbCrMatrix::Bt601);
            let planed = || device.counters().gauges().two_plane_textures;
            let unplaned = planed();
            let surfaced = (buffer.new_ycbcr_texture(&d, Some(index), planes, conversion))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let read = usage.contains(TextureUsage::SHADER_READ);
            assert_eq!(
                planed() - unplaned,
                u64::from(read),
                "{name}: {usage:?}: textures whose alpha plane is their element of set 2"
            );
            let alpha_plane = (surfaced.object().alpha_plane()).expect("its alpha plane");
            if surfaced.copied_over().is_none() || alpha_plane.copied_over().is_none() {
                panic!("{name}: a plane one rounding past its pitch is in place");
            }
            // The clear's colour word and alpha byte: blue, opaque.
            let code = |v: f32, alpha| {
                (ExtendedRange::Planes { srgb: false }.write_code(v, alpha)).expect("a code")
            };
            let word = (code(0.0, false) << 20) | (code(0.0, false) << 10) | code(1.0, false);
            let cleared = (word.to_le_bytes(), code(1.0, true) as u8);
            let filled = ([0x5A; 4], 0x5A);
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            settled(&device);
            let counted = |from: &Metrics, to: &Metrics| {
                [
                    to.over_copies_before_clears - from.over_copies_before_clears,
                    to.over_copy_bytes_before_clears - from.over_copy_bytes_before_clears,
                    to.over_copies - from.over_copies,
                ]
            };
            let fill = |command_buffer: &CommandBuffer| {
                let mut blit = (command_buffer.blit_command_encoder())
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                (blit.fill_buffer(&buffer, 0..len, 0x5A)).unwrap_or_else(|e| panic!("{name}: {e}"));
                blit.end_encoding();
            };
            // Each texel's colour word and alpha byte in the buffer, against `want(x)`'s.
            let check = |what: &str, want: &dyn Fn(u32) -> ([u8; 4], u8)| {
                let bytes = bytes_of(&buffer);
                for (x, y) in (0..ROWS).flat_map(|y| (0..WIDE).map(move |x| (x, y))) {
                    let colour = (at[0] + u64::from(y) * rows[0] + 4 * u64::from(x)) as usize;
                    let alpha = (at[1] + u64::from(y) * rows[1] + u64::from(x)) as usize;
                    let got = (
                        <[u8; 4]>::try_from(&bytes[colour..colour + 4]).expect("a word"),
                        bytes[alpha],
                    );
                    assert_eq!(got, want(x), "{name}: {what}: texel ({x}, {y})");
                }
            };
            let mut blue = pass_of(&surfaced, LoadAction::Clear);
            blue.color_attachments[0].clear_color = ClearColor::new(0.0, 0.0, 1.0, 1.0);

            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            fill(&command_buffer);
            encode(name, &command_buffer, &blue);
            ran(name, &command_buffer);
            let whole = counters.metrics();
            assert_eq!(
                counted(&before, &whole),
                [0, 0, 2],
                "{name}: a whole clear after a fill: copies in before a whole clear, their bytes, \
                 and all copies"
            );
            check("the whole clear", &|_| cleared);

            let command_buffer = queue.command_buffer().expect("a command buffer");
            fill(&command_buffer);
            let mut part = blue.clone();
            part.render_target_width = 8;
            encode(name, &command_buffer, &part);
            ran(name, &command_buffer);
            let parted = counters.metrics();
            assert_eq!(
                counted(&whole, &parted),
                [0, 0, 4],
                "{name}: a part's clear after a fill: copies in before a whole clear, their bytes, \
                 and all copies"
            );
            check("the part's clear", &|x| {
                if x < 32 {
                    cleared
                } else {
                    filled
                }
            });

            // A blit writes the colour words whole and no alpha byte, so the alpha plane still
            // takes its copy in, for the pass after it to load: both planes in and both back.
            let mut words = Buffers::sized(&device, u64::from(WIDE * ROWS * 4));
            let texels = (WIDE * ROWS) as usize;
            let source = words.of(&device, &0x1234_5678u32.to_le_bytes().repeat(texels));
            let command_buffer = queue.command_buffer().expect("a command buffer");
            fill(&command_buffer);
            let mut blit = (command_buffer.blit_command_encoder())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let layout = BufferLayout {
                offset: 0,
                bytes_per_row: u64::from(WIDE) * 4,
                bytes_per_image: 0,
            };
            let (size, to) = ([WIDE, ROWS, 1], TexturePlace::default());
            (blit.copy_from_buffer(&source, layout, size, &surfaced, to))
                .unwrap_or_else(|error| panic!("{name}: the blit: {error}"));
            blit.end_encoding();
            encode(name, &command_buffer, &pass_of(&surfaced, LoadAction::Load));
            ran(name, &command_buffer);
            let blitted = counters.metrics();
            assert_eq!(
                counted(&parted, &blitted),
                [0, 0, 4],
                "{name}: a whole blit of the colour words after a fill: copies in before a whole \
                 clear, their bytes, and all copies"
            );
            check("the blit's words, the fill's alpha", &|_| {
                (0x1234_5678u32.to_le_bytes(), 0x5A)
            });
            drop((source, words));
            println!(
                "pass_counts: {name}: an RGB10A8_2P_XR10 surface's planes in images of their own, \
                 {usage:?}: no copy in before a whole clear, 2 before a part's; an element of set \
                 2: {read}"
            );
            drop((surfaced, buffer, command_buffer, queue, grant));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// A render target over a Shared buffer in an image of its own (`OverCause::Pitch`), whose
    /// pass's first draw reads the buffer as its vertices' colours, so the draw copies the
    /// image's texels back into the buffer first. Where the pass loads the target, that copy
    /// reads nothing the load writes: it goes before the rendering, which begins once, at the
    /// draw (`Metrics::rendering_interrupts` and `Metrics::renderings_before_first_draw` 0).
    /// Where the pass clears it, the copy reads what the clear writes: the rendering begins
    /// first and ends once before the first draw (1 and 1), as it began and ended before the lazy
    /// begin. Texel bytes `00 00 80 3f` are the float 1.0: the loaded target holds them, as does
    /// the clear, over a buffer of zeros, so a draw of colours copied back from either covers the
    /// target in white, where colours copied before the clear would leave it 0. The draw's white
    /// reaches the buffer by the target's copy back at the command buffer's end, owed again after
    /// the draw's copy back took the pass's.
    #[test]
    fn every_device_begins_twice_only_for_a_first_draws_copy_of_what_its_load_clears() {
        let library = examples();
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device(|name, _, device| {
            let format = PixelFormat::RGBA8Unorm;
            let align = (device.minimum_linear_texture_alignment(format))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let pitch = (u64::from(WIDE) * 4).next_multiple_of(align) + align;
            let len = u64::from(ROWS - 1) * pitch + u64::from(WIDE) * 4;
            let block = (device.take_block(MemoryClass::Shared, AT + len))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let buffer = (device.new_buffer(block.id, AT, len, None))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut d = TextureDescriptor::new(TextureType::Type2D, format, WIDE, ROWS);
            d.usage = TextureUsage::RENDER_TARGET;
            let index = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, index, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let over = (buffer.new_texture(&d, Some(index), 0, pitch))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            if over.copied_over().is_none() {
                panic!("{name}: a render target one rounding past the pitch is in place");
            }
            let plain = state(name, &device, &plain);
            let mut buffers = Buffers::new(&device);
            let (positions, _) = vertices(&device, &mut buffers);
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            settled(&device);
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let one = 1.0f32.to_le_bytes();
            // With the buffer's texels each `held`, written by the host, `load`'s pass of the
            // target, whose one draw covers it in the colours the buffer holds at the draw:
            // renderings ended, and of them before its first draw; and the buffer's first row once
            // the command buffer ran.
            let drawn = |load: LoadAction, held: [u8; 4]| {
                let bytes = held.repeat(len as usize / 4);
                let contents = buffer.contents().expect("a Shared buffer");
                // SAFETY: the buffer is alive, `len` bytes long, and no pending command reaches it.
                unsafe {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), contents.as_ptr(), bytes.len())
                };
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut d = pass_of(&over, load);
                d.color_attachments[0].clear_color =
                    ClearColor::new(0.0, 0.0, 128.0 / 255.0, 63.0 / 255.0);
                let before = counters.metrics();
                let mut encoder = (command_buffer.render_command_encoder(&d))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                ok(encoder.set_render_pipeline_state(&plain));
                ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                ok(encoder.set_vertex_buffer(Some(&buffer), 0, 1));
                ok(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
                encoder.end_encoding();
                let after = command_buffer.metrics_for_test();
                ran(name, &command_buffer);
                let counts = [
                    after.rendering_interrupts - before.rendering_interrupts,
                    after.renderings_before_first_draw - before.renderings_before_first_draw,
                ];
                (counts, bytes_of(&buffer)[..WIDE as usize * 4].to_vec())
            };
            let white = vec![255u8; WIDE as usize * 4];
            let (loaded, drawn_over_load) = drawn(LoadAction::Load, one);
            assert_eq!(
                loaded,
                [0, 0],
                "{name}: a loading pass whose first draw copies its target back first: renderings \
                 ended, and of them before its first draw"
            );
            assert_eq!(
                drawn_over_load, white,
                "{name}: the draw's colours, the loaded texels copied back, drawn and copied back"
            );
            let (cleared, drawn_over_clear) = drawn(LoadAction::Clear, [0; 4]);
            assert_eq!(
                cleared,
                [1, 1],
                "{name}: a clearing pass whose first draw copies its target back first: renderings \
                 ended, and of them before its first draw"
            );
            assert_eq!(
                drawn_over_clear, white,
                "{name}: the draw's colours, the clear's texels copied back after the clear, drawn \
                 and copied back"
            );
            println!(
                "pass_counts: {name}: a first draw's copy back of its target: {} renderings ended \
                 before it after a load, {} after a clear",
                loaded[1], cleared[1]
            );
            drop((over, buffer, queue));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// A visibility result mode set before an encoder's first draw begins its rendering, whose
    /// query the rendering holds, once: the draw ends none (`Metrics::rendering_interrupts` and
    /// `Metrics::renderings_before_first_draw` 0). The draw covers the loaded target, so its
    /// `Boolean` result is not 0.
    #[test]
    fn every_device_begins_once_for_a_visibility_query_before_its_first_draw() {
        let library = examples();
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device(|name, _, device| {
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let plain = state(name, &device, &plain);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let results = buffers.of(&device, &[0; 16]);
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            settled(&device);
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut d = pass_of(&color, LoadAction::Load);
            d.visibility_result_buffer = Some(results.clone());
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&d))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            ok(encoder.set_visibility_result_mode(VisibilityResultMode::Boolean, 0));
            ok(encoder.set_render_pipeline_state(&plain));
            ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            ok(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            encoder.end_encoding();
            let after = command_buffer.metrics_for_test();
            ran(name, &command_buffer);
            let counts = [
                after.rendering_interrupts - before.rendering_interrupts,
                after.renderings_before_first_draw - before.renderings_before_first_draw,
            ];
            assert_eq!(
                counts,
                [0, 0],
                "{name}: a visibility query set before the first draw: renderings ended, and of \
                 them before its first draw"
            );
            let result = bytes_of(&results)[..8].to_vec();
            assert_ne!(
                result,
                vec![0u8; 8],
                "{name}: the Boolean result of a draw over the whole target"
            );
            println!(
                "pass_counts: {name}: a visibility query before the first draw: {} renderings \
                 ended",
                counts[0]
            );
            drop((color, results, queue));
        });
    }

    /// The walks of a pass's attachments ([`Pass::targets`](crate::pass::Pass::targets)) that an
    /// encoder of one draw makes from its making to its end, over a target the pass holds in its
    /// home layout, on a device where no texture over a Managed buffer's device copy lives: one of
    /// the pass's checks (its samples and its extent), one of the encoder's making (what the
    /// command buffer keeps) and its end's. A target over a buffer or in a Shared heap's block
    /// takes one more, for the marks of what the pass writes, and while a texture over a buffer in
    /// an image of its own lives two more look for the copies it owes.
    const WALKS: u64 = 3;

    /// An encoder of one draw walks its pass's attachments [`WALKS`] times: its first barrier walks
    /// them only where one has to leave its home layout (`Metrics::home_moves`), one time more,
    /// and its making looks for a texture over a Managed buffer's device copy only while one lives.
    /// Where a pass through render pass objects begins without its inputs
    /// (`DriverBug::InputAttachmentReads`), choosing so walks them once more.
    ///
    /// Over a target that is only rendered to and over one a shader reads too, the third pass of
    /// each, whose lists have their room.
    #[test]
    fn every_device_walks_a_pass_s_attachments_only_for_what_they_owe() {
        let library = examples();
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device(|name, _, device| {
            (device.grant_indices(IndexClass::Texture, 4096, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let plain = state(name, &device, &plain);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let rendered = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let read = readable(&device, PixelFormat::RGBA8Unorm, 1, 4096);
            let queue = device.new_command_queue(4).expect("a queue");
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            for (what, color) in [("rendered to", &rendered), ("read too", &read)] {
                let mut last = (0, 0);
                for _ in 0..3 {
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let before = device.counters().metrics().home_moves;
                    let walks = || crate::pass::TARGET_WALKS.with(std::cell::Cell::get);
                    let from = walks();
                    let d = pass_of(color, LoadAction::Clear);
                    let mut encoder = (command_buffer.render_command_encoder(&d))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    ok(encoder.set_render_pipeline_state(&plain));
                    ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                    ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                    ok(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
                    encoder.end_encoding();
                    // Whatever comes next but another pass of these attachments ends the rendering
                    // the encoder's end left open (`crate::joined`), with its end's walk.
                    let next = command_buffer.compute_command_encoder(crate::DispatchType::Serial);
                    next.expect("a compute encoder").end_encoding();
                    let walked = walks() - from;
                    last = (
                        walked,
                        command_buffer.metrics_for_test().home_moves - before,
                    );
                    ran(name, &command_buffer);
                }
                let (walked, moved) = last;
                println!(
                    "pass_counts: {name}: a target {what}: {walked} walks of the attachments, \
                     {moved} moves of home"
                );
                let bug = crate::floor::DriverBug::InputAttachmentReads;
                let core = device.core();
                let chooses = !core.capabilities.feedback_loop && core.has_bug(bug);
                assert_eq!(
                    walked,
                    WALKS + u64::from(moved > 0) + u64::from(chooses),
                    "{name}: a target {what}: the walks of the attachments, {moved} moves of home"
                );
            }
            drop((rendered, read, queue));
        });
    }
}
