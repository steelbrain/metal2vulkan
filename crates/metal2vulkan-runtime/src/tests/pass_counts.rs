//! The counts of the work a render encoder records that one rendering, or the values already
//! held, would spare, under a device cfg, on every device of the cfg's kind: each a metric the
//! runtime counts beside its work and changes nothing of (`crate::Metrics`), and each printed as
//! a matrix record under its test's label.
//!
//! - `Metrics::renderings_before_first_draw`: an encoder whose first draw reads its own target
//!   through a texture ends its rendering before that draw, through the feedback loop or into the
//!   target's shadow (none where the read goes in place through the input attachment); an
//!   encoder whose read comes after a draw ends none before its first.
//! - `Metrics::fusable_passes` and `Metrics::fusable_pass_barriers`: a pass that loads every
//!   attachment right after a pass on the same attachments in the same Vulkan command buffer, its
//!   colour and its depth, with the barriers between them; not after a pass that clears one, a
//!   blit encoder, a pass on other attachments, a signal, or a pass that resolved.
//! - `Metrics::repeated_state_sets`: the viewport, scissor, cull, winding, stencil reference and
//!   blend colour setters' calls that set the value the encoder holds.
//! - `Metrics::held_state_records` and `Metrics::held_state_records_at_first_draws`: the dynamic
//!   state a draw records with the value its Vulkan command buffer holds, at an encoder's first
//!   draw after an earlier encoder's, and after a repeated cull mode; none in a new command buffer.
//! - `Metrics::over_copies_before_clears` and `Metrics::over_backs_after_dont_care`: of a render
//!   target over a buffer in an image of its own, the copy in that a pass clearing it whole
//!   overwrites, at its first use in a submission and after a write of its buffer, and the copy
//!   back a `DontCare` store leaves owed; not a pass that clears part of it, nor one that stores.
//!
//! `examples/runtime_examples`' `own_pixel_fragment` reads its texture at the fragment's own
//! pixel and `colored_fragment` writes the vertices' colour. `llvm-as` assembles them; without it
//! the tests that draw skip visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::blit::on_device::settled;
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{
        descriptor, examples, readable, run, state, target, vertices, Buffers, SIDE,
    };
    use crate::tests::labels::Label;
    use crate::texture::TextureObject;
    use crate::{
        CommandBuffer, CullMode, Device, Error, IndexClass, LoadAction, MemoryClass, Metrics,
        PixelFormat, PrimitiveType, RenderPassDescriptor, ScissorRect, StorageMode, StoreAction,
        Texture, TextureDescriptor, TextureType, TextureUsage, Viewport, Winding,
    };

    /// `d`'s render command encoder on `command_buffer`, ended with nothing encoded.
    fn encode(name: &str, command_buffer: &CommandBuffer, d: &RenderPassDescriptor) {
        (command_buffer.render_command_encoder(d))
            .unwrap_or_else(|error| panic!("{name}: {error}"))
            .end_encoding();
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

    /// A Private texture of `format`, `SIDE` a side, `samples` samples, rendered to alone.
    fn private_target(device: &Device, format: PixelFormat, samples: u32) -> Texture {
        let kind = match samples {
            1 => TextureType::Type2D,
            _ => TextureType::Type2DMultisample,
        };
        let mut d = TextureDescriptor::new(kind, format, SIDE, SIDE);
        d.sample_count = samples;
        d.usage = TextureUsage::RENDER_TARGET;
        d.storage_mode = StorageMode::Private;
        (device.new_texture_for_views(&d)).unwrap_or_else(|error| panic!("{format:?}: {error}"))
    }

    /// An encoder whose first draw reads its own target through a texture, at the fragment's own
    /// pixel, ends the rendering it began before that draw, once, through the feedback loop (the
    /// move to the feedback layout) or without it (the copy into the target's shadow), and in
    /// place through the target's input attachment ends none: `Metrics::rendering_interrupts`
    /// and `Metrics::renderings_before_first_draw` each grow by 1, or by 0 in place. An encoder
    /// whose first draw renders and whose second reads ends a rendering after its first draw
    /// (none in place): no rendering before its first draw. Each device prints its form.
    #[test]
    fn every_device_counts_the_renderings_an_encoder_ends_before_its_first_draw() {
        let Some(library) = examples() else {
            return;
        };
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let own = descriptor(&library, "own_pixel_fragment", PixelFormat::RGBA8Unorm);
        let label = Label::PassCountsFirstDraw;
        each_device(label, |name, _, device| {
            let looped = device.core().feedback_loop;
            (device.grant_indices(IndexClass::Texture, 4096, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let plain = state(name, &device, &plain);
            let own = state(name, &device, &own);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let color = readable(&device, PixelFormat::RGBA8Unorm, 1, 4096);
            let in_place = !looped && color.takes_input();
            let queue = device.new_command_queue(4).expect("a queue");
            // The upload that moves the new target to its home layout, in a submission apart.
            let upload = queue.command_buffer().expect("a command buffer");
            (upload.record_for_test(&[], |_, _| {})).expect("a command buffer's commands");
            run(name, &upload);
            let counters = device.counters();
            settled(&device);
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let before = counters.metrics();
            // The first draw reads the target.
            let mut encoder = (command_buffer
                .render_command_encoder(&pass_of(&color, LoadAction::Clear)))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            ok(encoder.set_fragment_texture(Some(&color), 0));
            ok(encoder.set_render_pipeline_state(&own));
            ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            encoder.end_encoding();
            let first = counters.metrics();
            // A draw, then one that reads the target.
            let mut encoder = (command_buffer
                .render_command_encoder(&pass_of(&color, LoadAction::Load)))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            ok(encoder.set_fragment_texture(Some(&color), 0));
            ok(encoder.set_render_pipeline_state(&plain));
            ok(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            ok(encoder.set_render_pipeline_state(&own));
            ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            encoder.end_encoding();
            run(name, &command_buffer);
            let after = counters.metrics();
            let counts = |from: &Metrics, to: &Metrics| {
                [
                    to.rendering_interrupts - from.rendering_interrupts,
                    to.renderings_before_first_draw - from.renderings_before_first_draw,
                ]
            };
            let ends = u64::from(!in_place);
            let form = match (looped, in_place) {
                (true, _) => "the feedback loop",
                (false, true) => "the input attachment, in place",
                (false, false) => "the target's shadow",
            };
            assert_eq!(
                counts(&before, &first),
                [ends, ends],
                "{name}: an encoder whose first draw reads its target through {form}: \
                 renderings ended, and of them before its first draw"
            );
            assert_eq!(
                counts(&first, &after),
                [ends, 0],
                "{name}: an encoder that reads its target through {form} after a draw: \
                 renderings ended, and of them before its first draw"
            );
            let [interrupts, empty] = counts(&before, &after);
            println!("M2V-MATRIX metric {label}/rendering_interrupts {interrupts}");
            println!("M2V-MATRIX metric {label}/renderings_before_first_draw {empty}");
            println!(
                "pass_counts: {name}: reads through {form}: {interrupts} renderings ended, \
                 {empty} before an encoder's first draw"
            );
            drop((color, command_buffer));
        });
    }

    /// A pass that loads its colour target right after a pass that cleared and stored it, in one
    /// command buffer, is one fusable pair (`Metrics::fusable_passes`), with the barriers between
    /// them (`Metrics::fusable_pass_barriers`: the first pass's home move, where its target
    /// moves, and the second's first barrier); so is a pass that loads a colour and a depth
    /// target after one that loaded both. None of these is: a pass that clears its target after
    /// one on it, a pass after a blit encoder, a pass on another target, a pass after a signal
    /// (in another Vulkan command buffer), a pass after one that resolved, and a pass that
    /// clears its depth target and loads its colour.
    #[test]
    fn every_device_counts_adjacent_passes_on_the_same_attachments_that_load_them() {
        let label = Label::PassCountsFusable;
        each_device(label, |name, _, device| {
            let x = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ,
            );
            let y = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let ms = private_target(&device, PixelFormat::RGBA8Unorm, 4);
            let depth = private_target(&device, PixelFormat::Depth32Float, 1);
            let event = device.new_event().expect("an event");
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            settled(&device);
            let with_depth = |load: LoadAction| {
                let mut d = pass_of(&y, LoadAction::Load);
                d.depth_attachment.texture = Some(depth.clone());
                d.depth_attachment.load_action = load;
                d.depth_attachment.store_action = StoreAction::Store;
                d
            };

            // A pair, then the same pair with a depth target, each in a command buffer of its
            // own.
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            encode(name, &command_buffer, &pass_of(&x, LoadAction::Clear));
            encode(name, &command_buffer, &pass_of(&x, LoadAction::Load));
            run(name, &command_buffer);
            let pair = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            encode(name, &command_buffer, &with_depth(LoadAction::Clear));
            encode(name, &command_buffer, &with_depth(LoadAction::Load));
            run(name, &command_buffer);
            let pairs = counters.metrics();
            // Each pair's barriers: the first pass's start barrier where its target moves (it
            // opens the command buffer), the second's always, and each one's home move where its
            // target moves.
            let between = |from: &Metrics, to: &Metrics| {
                let homes = to.pass_home_barriers - from.pass_home_barriers;
                homes / 2 + 1
            };
            let counted = |from: &Metrics, to: &Metrics| {
                [
                    to.fusable_passes - from.fusable_passes,
                    to.fusable_pass_barriers - from.fusable_pass_barriers,
                ]
            };
            assert_eq!(
                counted(&before, &pair),
                [1, between(&before, &pair)],
                "{name}: a pass that loads its target after one that cleared it: fusable passes \
                 and their barriers"
            );
            assert_eq!(
                counted(&pair, &pairs),
                [1, between(&pair, &pairs)],
                "{name}: a pass that loads its colour and depth after one on both: fusable passes \
                 and their barriers"
            );

            // None of these.
            let command_buffer = queue.command_buffer().expect("a command buffer");
            encode(name, &command_buffer, &pass_of(&x, LoadAction::Clear));
            encode(name, &command_buffer, &pass_of(&x, LoadAction::Clear));
            (command_buffer.blit_command_encoder())
                .unwrap_or_else(|error| panic!("{name}: {error}"))
                .end_encoding();
            encode(name, &command_buffer, &pass_of(&x, LoadAction::Load));
            encode(name, &command_buffer, &pass_of(&y, LoadAction::Load));
            (command_buffer.encode_signal_event(&event, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            encode(name, &command_buffer, &pass_of(&y, LoadAction::Load));
            encode(name, &command_buffer, &with_depth(LoadAction::Load));
            encode(name, &command_buffer, &with_depth(LoadAction::Clear));
            let mut resolving = pass_of(&ms, LoadAction::Clear);
            resolving.color_attachments[0].store_action = StoreAction::StoreAndMultisampleResolve;
            resolving.color_attachments[0].resolve_texture = Some(y.clone());
            encode(name, &command_buffer, &resolving);
            encode(name, &command_buffer, &pass_of(&ms, LoadAction::Load));
            run(name, &command_buffer);
            let after = counters.metrics();
            assert_eq!(
                counted(&pairs, &after),
                [0, 0],
                "{name}: after a clear, a blit encoder, other attachments, a signal, a depth \
                 clear and a resolve: fusable passes and their barriers"
            );
            let [fusable, barriers] = counted(&before, &after);
            println!("M2V-MATRIX metric {label}/fusable_passes {fusable}");
            println!("M2V-MATRIX metric {label}/fusable_pass_barriers {barriers}");
            println!("pass_counts: {name}: {fusable} fusable passes, {barriers} barriers between");
            drop((x, y, ms, depth, event, queue));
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
        let label = Label::PassCountsRepeatedSets;
        each_device(label, |name, _, device| {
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
            run(name, &command_buffer);
            let repeated = counters.metrics().repeated_state_sets - before.repeated_state_sets;
            assert_eq!(
                repeated, 12,
                "{name}: setter calls that set the value the encoder held"
            );
            println!("M2V-MATRIX metric {label}/repeated_state_sets {repeated}");
            println!("pass_counts: {name}: {repeated} of 20 setter calls repeated the value held");
            drop(color);
        });
    }

    /// The dynamic state commands a draw records with the value its Vulkan command buffer holds
    /// from an earlier draw in it (`Metrics::held_state_records`): none at the command buffer's
    /// first draw; at a draw after a repeated cull mode, the cull mode (1); at a second encoder's
    /// first draw, every command an encoder's first draw records under Metal's default state
    /// (`Metrics::held_state_records_at_first_draws`, 21: the viewport, the scissor, the cull
    /// mode, the front face, the depth test's three, the stencil test's enable and each face's
    /// operations, compare mask and write mask, each face's reference, the blend constants, the
    /// depth bias and its enable, the topology and the primitive restart); and none at an
    /// encoder's first draw in a new command buffer.
    #[test]
    fn every_device_counts_state_a_draw_records_with_the_value_its_command_buffer_holds() {
        let Some(library) = examples() else {
            return;
        };
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let label = Label::PassCountsHeldRecords;
        each_device(label, |name, _, device| {
            let plain = state(name, &device, &plain);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            settled(&device);
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let held = |from: &Metrics, to: &Metrics| {
                [
                    to.held_state_records - from.held_state_records,
                    to.held_state_records_at_first_draws - from.held_state_records_at_first_draws,
                ]
            };
            // An encoder that draws once, or once, repeats the cull mode, and draws again.
            let draws = |command_buffer: &CommandBuffer, load, repeat: bool| {
                let mut encoder = (command_buffer.render_command_encoder(&pass_of(&color, load)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                ok(encoder.set_render_pipeline_state(&plain));
                ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                if repeat {
                    encoder.set_cull_mode(CullMode::None);
                    ok(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
                }
                encoder.end_encoding();
            };
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            draws(&command_buffer, LoadAction::Clear, true);
            let first = counters.metrics();
            draws(&command_buffer, LoadAction::Load, false);
            run(name, &command_buffer);
            let second = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            draws(&command_buffer, LoadAction::Load, false);
            run(name, &command_buffer);
            let after = counters.metrics();
            assert_eq!(
                held(&before, &first),
                [1, 0],
                "{name}: the command buffer's first encoder: commands recorded with the value \
                 held, and of them at its first draw"
            );
            assert_eq!(
                held(&first, &second),
                [21, 21],
                "{name}: a second encoder's first draw: commands recorded with the value held, \
                 and of them at its first draw"
            );
            assert_eq!(
                held(&second, &after),
                [0, 0],
                "{name}: a new command buffer's first draw: commands recorded with the value held"
            );
            let [records, at_first] = held(&before, &after);
            println!("M2V-MATRIX metric {label}/held_state_records {records}");
            println!("M2V-MATRIX metric {label}/held_state_records_at_first_draws {at_first}");
            println!(
                "pass_counts: {name}: {records} state commands recorded with the value held, \
                 {at_first} at an encoder's first draw"
            );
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
    /// every device holds in an image of its own (`OverCause::Pitch`). In one command buffer, a
    /// pass that clears part of it (8 pixels wide) counts nothing. In the next: a pass that clears
    /// it whole and stores, its first use there (the submission's leading copy, which the clear
    /// overwrites: `Metrics::over_copies_before_clears` 1); a pass that loads it and does not care
    /// to store (its copy back owed as it ends: `Metrics::over_backs_after_dont_care` 1); a blit
    /// fill of the buffer (which takes that copy back, then makes the image stale); a pass that
    /// clears it whole (its copy in: `Metrics::over_copies_before_clears` 2); and a pass that
    /// loads it and stores, which counts nothing. Each count's bytes are the texture's copy's.
    #[test]
    fn every_device_counts_copies_a_whole_clear_or_a_dont_care_store_leaves_unneeded() {
        let label = Label::PassCountsOverCopies;
        each_device(label, |name, _, device| {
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
            let Some((_, copy)) = over.copied_over() else {
                panic!("{name}: a render target one rounding past the pitch is in place");
            };
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            settled(&device);
            let counted = |from: &Metrics, to: &Metrics| {
                [
                    to.over_copies_before_clears - from.over_copies_before_clears,
                    to.over_copy_bytes_before_clears - from.over_copy_bytes_before_clears,
                    to.over_backs_after_dont_care - from.over_backs_after_dont_care,
                    to.over_back_bytes_after_dont_care - from.over_back_bytes_after_dont_care,
                ]
            };
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut part = pass_of(&over, LoadAction::Clear);
            part.render_target_width = 8;
            encode(name, &command_buffer, &part);
            run(name, &command_buffer);
            let parted = counters.metrics();
            assert_eq!(
                counted(&before, &parted),
                [0; 4],
                "{name}: a pass that clears part of the target"
            );

            let command_buffer = queue.command_buffer().expect("a command buffer");
            encode(name, &command_buffer, &pass_of(&over, LoadAction::Clear));
            let mut discarding = pass_of(&over, LoadAction::Load);
            discarding.color_attachments[0].store_action = StoreAction::DontCare;
            encode(name, &command_buffer, &discarding);
            let mut blit = (command_buffer.blit_command_encoder())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            (blit.fill_buffer(&buffer, 0..len, 0x5A)).unwrap_or_else(|e| panic!("{name}: {e}"));
            blit.end_encoding();
            encode(name, &command_buffer, &pass_of(&over, LoadAction::Clear));
            encode(name, &command_buffer, &pass_of(&over, LoadAction::Load));
            run(name, &command_buffer);
            let after = counters.metrics();
            let bytes = copy.bytes;
            assert_eq!(
                counted(&parted, &after),
                [2, 2 * bytes, 1, bytes],
                "{name}: copies in before a whole clear and their bytes, copies back after a \
                 DontCare store and their bytes"
            );
            let [clears, _, discards, _] = counted(&before, &after);
            let copies = after.over_copies - before.over_copies;
            println!("M2V-MATRIX metric {label}/over_copies_before_clears {clears}");
            println!("M2V-MATRIX metric {label}/over_backs_after_dont_care {discards}");
            println!(
                "pass_counts: {name}: {clears} copies in before a whole clear, {discards} copies \
                 back after a DontCare store, of {copies} copies of {bytes} bytes"
            );
            drop((over, buffer, command_buffer, queue));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }
}
