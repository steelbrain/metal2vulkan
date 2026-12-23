//! A render target over a buffer in an image of its own (`crate::over`) whose pass's work takes
//! the target's copy back into its buffer before the pass ends: what the pass draws after that
//! copy reaches the buffer at the command buffer's end, the target owing its copy back again.
//! Under a device cfg, on every device of the cfg's kind: an RGBA8Unorm target over a Shared
//! buffer whose rows lie one alignment past the device's own pitch, which no linear image takes
//! (`OverCause::Pitch`).
//!
//! - A draw whose vertex buffer is the target's buffer takes the copy back before it; a later
//!   draw covers the target in white: the buffer's rows hold white, after a pass that loads the
//!   target and after one that clears it.
//! - A visibility result mode whose result buffer is the target's buffer takes the copy back as
//!   it is set, before the pass's draw, which covers the target in white: the buffer's rows hold
//!   white, and the draw's result is not 0.
//! - That copy back, taken as a visibility result mode is set in a pass that clears the target,
//!   leaves it owing its copy back again only once a draw writes it: with no draw after, the
//!   clear's colour reaches the buffer by that one copy back (`Metrics::over_copies` 1); with a
//!   draw after, the draw's white reaches it by the copy back at the command buffer's end (2).
//! - A target that shaders read too, on a device without unified image layouts, whose pass holds
//!   it out of its home layout: the copy back names the layout the pass holds it in, the
//!   attachment's or, once a draw read it, the feedback loop's. The validation layer compares the
//!   layouts, and the draw the copy goes before takes its colours from the bytes it wrote.
//!
//! `examples/runtime_examples`' `colored_fragment` writes the vertices' colour, and
//! `own_pixel_fragment` adds its texture's texel at the fragment's own pixel to it. `llvm-as`
//! assembles them; without it the tests skip visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::blit::on_device::settled;
    use crate::tests::command::on_device::{each_device, each_device_with};
    use crate::tests::draw::on_device::{
        descriptor, examples, floats, run, state, vertices, Buffers,
    };
    use crate::tests::labels::Label;
    use crate::texture::TextureObject;
    use crate::{
        Buffer, ClearColor, Device, DeviceOptions, Error, IndexClass, LoadAction, MemoryClass,
        PixelFormat, PrimitiveType, RenderPassDescriptor, StoreAction, Texture, TextureDescriptor,
        TextureType, TextureUsage, VisibilityResultMode,
    };

    /// The target's width: wider than one 32-pixel reach.
    const WIDE: u32 = 64;
    /// The target's rows.
    const ROWS: u32 = 4;
    /// The buffer's offset in its block: a multiple of every answer and memory alignment.
    const AT: u64 = 65_536;
    /// The bytes the buffer holds past the target's rows, a visibility result at their start.
    const TAIL: u64 = 64;
    /// The usage and the size of a target no shader reads.
    const RENDERED: (TextureUsage, [u32; 2]) = (TextureUsage::RENDER_TARGET, [WIDE, ROWS]);
    /// Those of one that shaders read too, of more than 512 by 512 texels: RADV holds a clear of
    /// a smaller colour image in its texels, never in the image's compression metadata, where
    /// the layout a copy names decides whether the copy sees it.
    const READ: (TextureUsage, [u32; 2]) = (
        TextureUsage::RENDER_TARGET.union(TextureUsage::SHADER_READ),
        [1024, 576],
    );

    /// Runs `body` with a target over a Shared buffer one linear rounding past the device's
    /// pitch, in an image of its own of `usage` and size, its buffer, its pitch and the offset of the
    /// buffer's first byte past its rows (a multiple of 8).
    fn with_target(
        name: &str,
        device: &Device,
        (usage, [width, height]): (TextureUsage, [u32; 2]),
        body: impl FnOnce(&Texture, &Buffer, u64, u64),
    ) {
        let format = PixelFormat::RGBA8Unorm;
        let align = (device.minimum_linear_texture_alignment(format))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let pitch = (u64::from(width) * 4).next_multiple_of(align) + align;
        let past = (u64::from(height - 1) * pitch + u64::from(width) * 4).next_multiple_of(8);
        let len = past + TAIL;
        let block = (device.take_block(MemoryClass::Shared, AT + len))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let buffer = (device.new_buffer(block.id, AT, len, None))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let mut d = TextureDescriptor::new(TextureType::Type2D, format, width, height);
        d.usage = usage;
        let index = IndexClass::Texture.range().start;
        (device.grant_indices(IndexClass::Texture, index, 1))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let over = (buffer.new_texture(&d, Some(index), 0, pitch))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        if over.copied_over().is_none() {
            panic!("{name}: a render target one rounding past the pitch is in place");
        }
        body(&over, &buffer, pitch, past);
        drop((over, buffer));
        (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
    }

    /// The host writes every byte of `buffer` as 0.
    fn zero(buffer: &Buffer) {
        let contents = buffer.contents().expect("a Shared buffer");
        // SAFETY: the buffer is alive, `length` bytes long, and no pending command reaches it.
        unsafe { std::ptr::write_bytes(contents.as_ptr(), 0, buffer.length() as usize) };
    }

    /// The buffer's bytes, as the host reads them.
    fn held(buffer: &Buffer) -> Vec<u8> {
        let contents = buffer.contents().expect("a Shared buffer");
        // SAFETY: the buffer is alive, `length` bytes long, and no pending command reaches it.
        unsafe { std::slice::from_raw_parts(contents.as_ptr(), buffer.length() as usize) }.to_vec()
    }

    /// Whether each of the rows of a target of `size` in `bytes`, `pitch` apart, is white.
    fn white(bytes: &[u8], pitch: u64, [width, height]: [u32; 2]) -> bool {
        (0..u64::from(height)).all(|y| {
            let at = (y * pitch) as usize;
            bytes[at..at + width as usize * 4].iter().all(|&b| b == 255)
        })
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

    /// A draw whose vertex colours are the target's buffer takes the target's copy back before
    /// it; the next draw covers the target in white, which the buffer holds once the command
    /// buffer completed, after a load and after a clear.
    #[test]
    fn every_device_takes_a_target_back_again_after_a_draw_took_it_in_its_pass() {
        let Some(library) = examples() else {
            return;
        };
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device(Label::OverDrawBack, |name, _, device| {
            let plain = state(name, &device, &plain);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let queue = device.new_command_queue(4).expect("a queue");
            settled(&device);
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            with_target(name, &device, RENDERED, |over, buffer, pitch, _| {
                for (what, load) in [("loaded", LoadAction::Load), ("cleared", LoadAction::Clear)] {
                    zero(buffer);
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut encoder = (command_buffer.render_command_encoder(&pass_of(over, load)))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    ok(encoder.set_render_pipeline_state(&plain));
                    ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                    // Its colours the target's buffer: the target's copy back goes first.
                    ok(encoder.set_vertex_buffer(Some(buffer), 0, 1));
                    ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                    // White over the whole target.
                    ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                    ok(encoder.draw_primitives(PrimitiveType::Triangle, 6, 3, 1, 0));
                    encoder.end_encoding();
                    run(name, &command_buffer);
                    assert!(
                        white(&held(buffer), pitch, RENDERED.1),
                        "{name}: the {what} target's rows in its buffer after a draw took its copy \
                         back and a later draw covered it in white: {:?}",
                        &held(buffer)[..16]
                    );
                }
            });
        });
    }

    /// A visibility result mode whose result buffer is the target's buffer takes the target's
    /// copy back as it is set; the pass's draw then covers the target in white, which the buffer
    /// holds once the command buffer completed, beside the draw's result.
    #[test]
    fn every_device_takes_a_target_back_again_after_a_visibility_mode_took_it_in_its_pass() {
        let Some(library) = examples() else {
            return;
        };
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device(Label::OverQueryBack, |name, _, device| {
            let plain = state(name, &device, &plain);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let queue = device.new_command_queue(4).expect("a queue");
            settled(&device);
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            with_target(name, &device, RENDERED, |over, buffer, pitch, past| {
                zero(buffer);
                let mut d = pass_of(over, LoadAction::Load);
                d.visibility_result_buffer = Some(buffer.clone());
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&d))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                ok(encoder.set_visibility_result_mode(VisibilityResultMode::Boolean, past));
                ok(encoder.set_render_pipeline_state(&plain));
                ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                ok(encoder.draw_primitives(PrimitiveType::Triangle, 6, 3, 1, 0));
                encoder.end_encoding();
                run(name, &command_buffer);
                let bytes = held(buffer);
                assert!(
                    white(&bytes, pitch, RENDERED.1),
                    "{name}: the target's rows in its buffer after a visibility mode took its copy \
                     back and a draw covered it in white: {:?}",
                    &bytes[..16]
                );
                let at = past as usize;
                assert_ne!(
                    bytes[at..at + 8].to_vec(),
                    vec![0u8; 8],
                    "{name}: the Boolean result of a draw over the whole target"
                );
            });
        });
    }

    /// A visibility result mode whose result buffer is the target's buffer, set in a pass that
    /// clears the target to blue, takes the target's copy back as it is set, after the clear.
    /// With no draw after it, nothing writes the target again: that one copy back carries the
    /// clear's blue to the buffer, and the command buffer's end owes none
    /// (`Metrics::over_copies` 1, the pass taking no copy in before its whole clear). With a
    /// draw after it that covers the target in white, the draw writes the target again, which
    /// owes its copy back at the command buffer's end: 2 copies, the buffer's rows white.
    #[test]
    fn every_device_takes_a_target_back_again_after_a_visibility_mode_only_once_a_draw_writes_it() {
        let Some(library) = examples() else {
            return;
        };
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device(Label::OverQueryBackOnce, |name, _, device| {
            let plain = state(name, &device, &plain);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            settled(&device);
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            with_target(name, &device, RENDERED, |over, buffer, pitch, past| {
                let blue = [0u8, 0, 255, 255].repeat(WIDE as usize);
                for (what, draws, copies) in [("no draw", false, 1), ("a draw", true, 2)] {
                    zero(buffer);
                    let mut d = pass_of(over, LoadAction::Clear);
                    d.color_attachments[0].clear_color = ClearColor::new(0.0, 0.0, 1.0, 1.0);
                    d.visibility_result_buffer = Some(buffer.clone());
                    let before = counters.metrics();
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut encoder = (command_buffer.render_command_encoder(&d))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    ok(encoder.set_visibility_result_mode(VisibilityResultMode::Boolean, past));
                    if draws {
                        ok(encoder.set_render_pipeline_state(&plain));
                        ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                        ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                        ok(encoder.draw_primitives(PrimitiveType::Triangle, 6, 3, 1, 0));
                    }
                    encoder.end_encoding();
                    run(name, &command_buffer);
                    let after = counters.metrics();
                    assert_eq!(
                        after.over_copies - before.over_copies,
                        copies,
                        "{name}: a cleared target's copies after a visibility mode took its copy \
                         back, with {what} after it"
                    );
                    let bytes = held(buffer);
                    for y in 0..ROWS {
                        let at = (u64::from(y) * pitch) as usize;
                        let row = &bytes[at..at + WIDE as usize * 4];
                        match draws {
                            true => assert!(
                                row.iter().all(|&b| b == 255),
                                "{name}: the target's row {y} in its buffer after a draw covered \
                                 it in white: {:?}",
                                &row[..16]
                            ),
                            false => assert_eq!(
                                row,
                                &blue[..],
                                "{name}: the target's row {y} in its buffer after its clear to \
                                 blue and no draw"
                            ),
                        }
                    }
                    println!(
                        "over_attachment_backs: {name}: a cleared target's copies after a \
                         visibility mode took its copy back, with {what} after it: {}",
                        after.over_copies - before.over_copies
                    );
                }
            });
        });
    }

    /// What sends the target's copy back in its pass.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Taken {
        /// The draw that takes its colours from the buffer, after the clear.
        Cleared,
        /// The same, after a draw that reads the target at its own pixel.
        Read,
        /// A visibility result mode whose result buffer is the target's.
        Mode,
    }

    /// A target that shaders read too, cleared to the bytes of the float 1.0, whose copy back is
    /// taken in its pass while the pass holds the image out of its home layout, on each device
    /// opened without unified image layouts: the draw that then takes its vertices' colours from
    /// the buffer covers the target in white, which the buffer holds once the command buffer
    /// completed. The copy back is taken after the clear, after a draw that read the target at
    /// its own pixel, and as a visibility result mode is set.
    #[test]
    fn every_device_takes_a_target_back_from_the_layout_its_pass_holds_it_in() {
        let Some(library) = examples() else {
            return;
        };
        let format = PixelFormat::RGBA8Unorm;
        let plain = descriptor(&library, "colored_fragment", format);
        let own = descriptor(&library, "own_pixel_fragment", format);
        let options = || DeviceOptions {
            without: crate::floor::UNIFIED_LAYOUT_EXTENSIONS,
            ..DeviceOptions::default()
        };
        each_device_with(Label::OverHeldBack, options, |name, _, device| {
            assert!(!device.core().unified_layouts, "{name}");
            let (plain, own) = (state(name, &device, &plain), state(name, &device, &own));
            let mut buffers = Buffers::new(&device);
            let whole = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
            let positions = buffers.of(&device, &floats(&whole));
            let nothing = buffers.of(&device, &floats(&[0.0; 12]));
            let queue = device.new_command_queue(4).expect("a queue");
            settled(&device);
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            with_target(name, &device, READ, |over, buffer, pitch, past| {
                for taken in [Taken::Cleared, Taken::Read, Taken::Mode] {
                    zero(buffer);
                    let mut d = pass_of(over, LoadAction::Clear);
                    // Each texel is the bytes of the float 1.0.
                    let [r, g, b, a] = 1.0f32.to_le_bytes().map(|byte| f64::from(byte) / 255.0);
                    d.color_attachments[0].clear_color = ClearColor::new(r, g, b, a);
                    if taken == Taken::Mode {
                        d.visibility_result_buffer = Some(buffer.clone());
                    }
                    let before = device.counters().metrics();
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut encoder = (command_buffer.render_command_encoder(&d))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                    match taken {
                        Taken::Cleared => {}
                        Taken::Read => {
                            ok(encoder.set_render_pipeline_state(&own));
                            ok(encoder.set_vertex_buffer(Some(&nothing), 0, 1));
                            ok(encoder.set_fragment_texture(Some(over), 0));
                            ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                            ok(encoder.set_fragment_texture(None, 0));
                        }
                        Taken::Mode => {
                            let mode = VisibilityResultMode::Boolean;
                            ok(encoder.set_visibility_result_mode(mode, past));
                        }
                    }
                    ok(encoder.set_render_pipeline_state(&plain));
                    ok(encoder.set_vertex_buffer(Some(buffer), 0, 1));
                    ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                    encoder.end_encoding();
                    run(name, &command_buffer);
                    let after = device.counters().metrics();
                    let counted = [
                        after.over_copies - before.over_copies,
                        after.rendering_interrupts - before.rendering_interrupts,
                    ];
                    println!(
                        "over_attachment_backs: {name}: a target shaders read too, {taken:?}: \
                         copies and interrupts {counted:?}"
                    );
                    assert_eq!(counted[0], 2, "{name}: {taken:?}: the copies back");
                    assert!(
                        white(&held(buffer), pitch, READ.1),
                        "{name}: {taken:?}: the target's rows in its buffer after a draw took its \
                         colours from what the copy back wrote there: {:?}",
                        &held(buffer)[..16]
                    );
                }
            });
        });
    }
}
