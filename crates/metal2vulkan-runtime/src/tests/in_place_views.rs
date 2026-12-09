//! A texture over a buffer made in place alone with no index (`Buffer::new_texture_in_place` with
//! `index` None), under a device cfg, on every device of the cfg's kind, as the consumer makes a
//! surface shape's image: an RGBA8Unorm texture of 8 by 8 at the device's pitch over a Shared
//! buffer, in place on every device, which takes no index of its own and is reached through its
//! views alone, as `Device::new_texture_for_views` makes one. Made with `ShaderRead` usage, and
//! with `PixelFormatView` too where the device makes that one in place (else the make is refused
//! for the cause `Buffer::texture_copy_cause` answers, and the case is printed):
//!
//! - a view at the guest's index in its own format, which a draw samples texel for texel, and one
//!   in its sRGB sibling and, with `PixelFormatView` usage, one in `R32Uint`, a format of the
//!   texel's size, each of whose blit copies out reads the buffer's bytes;
//! - a retarget from it: a blit copies it into a Private image for views, a view of that image
//!   takes the index of its own-format view, which then goes, and a draw sampling the index reads
//!   the copy;
//! - a retarget onto it: a view of it takes the index of a view of another Private image for
//!   views, filled by a blit from a buffer, which then goes, and a draw sampling the index reads
//!   the buffer's texels;
//! - a blit copy into it from a buffer writes the buffer's bytes at the pitch, and a blit copy out
//!   of it and a draw sampling its view read them.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{
        descriptor, examples, pass, read, run, target, vertices, Buffers, CONSTEXPR, SIDE,
    };
    use crate::tests::labels::Label;
    use crate::texture::TextureObject;
    use crate::{
        Buffer, BufferLayout, CommandQueue, Device, Error, IndexClass, MemoryClass, PixelFormat,
        PrimitiveType, Refusal, RenderPipelineState, StorageMode, Texture, TextureDescriptor,
        TexturePlace, TextureType, TextureUsage,
    };

    const ROW: u64 = SIDE as u64 * 4;
    /// The buffers' offset in their blocks: a multiple of every linear image's memory alignment.
    const AT: u64 = 65_536;
    /// The first texture index the test grants.
    const FIRST: u32 = 4096;

    /// The texels of `salt`, packed `ROW` bytes a row.
    fn texels(salt: u8) -> Vec<u8> {
        (0..SIDE)
            .flat_map(|y| (0..SIDE).map(move |x| (x, y)))
            .flat_map(|(x, y)| {
                [
                    (x * 31 + y * 7) as u8 ^ salt,
                    (y * 29 + 3) as u8,
                    (x * 13 + y * 17 + 5) as u8 ^ salt,
                    255,
                ]
            })
            .collect()
    }

    /// The bytes of `buffer` from `offset`, rows `pitch` apart, packed `ROW` bytes a row.
    fn rows_of(buffer: &Buffer, offset: u64, pitch: u64) -> Vec<u8> {
        let contents = buffer.contents().expect("Shared");
        (0..u64::from(SIDE))
            .flat_map(|y| (0..ROW).map(move |x| offset + y * pitch + x))
            // SAFETY: every byte lies inside the buffer, which no command writes any more.
            .map(|at| unsafe { contents.as_ptr().add(at as usize).read() })
            .collect()
    }

    /// Writes `bytes`, packed `ROW` bytes a row, into `buffer` from `offset`, rows `pitch` apart.
    fn write_rows(buffer: &Buffer, offset: u64, pitch: u64, bytes: &[u8]) {
        let contents = buffer.contents().expect("Shared");
        for (at, &byte) in bytes.iter().enumerate() {
            let (y, x) = (at as u64 / ROW, at as u64 % ROW);
            // SAFETY: every byte lies inside the buffer, which no command uses yet.
            unsafe {
                contents
                    .as_ptr()
                    .add((offset + y * pitch + x) as usize)
                    .write(byte)
            };
        }
    }

    /// A Shared buffer of `len` bytes at [`AT`] in a block of its own.
    fn shared(name: &str, device: &Device, len: u64) -> Buffer {
        let block = (device.take_block(MemoryClass::Shared, AT + len))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        (device.new_buffer(block.id, AT, len, None))
            .unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    /// What a draw sampling `view` writes into a target of its size, packed.
    fn sampled(
        name: &str,
        device: &Device,
        queue: &CommandQueue,
        state: &RenderPipelineState,
        view: &Texture,
    ) -> Vec<u8> {
        let mut buffers = Buffers::new(device);
        let (positions, colors) = vertices(device, &mut buffers);
        let color = target(device, PixelFormat::RGBA8Unorm, TextureUsage::RENDER_TARGET);
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
        draw(encoder.set_render_pipeline_state(state));
        draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
        draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
        draw(encoder.set_fragment_texture(Some(view), 0));
        draw(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
        encoder.end_encoding();
        run(name, &command_buffer);
        read(&color, 4)
    }

    /// A blit copy of `texture` into `out`, packed: its bytes.
    fn copied_out(name: &str, queue: &CommandQueue, texture: &Texture, out: &Buffer) -> Vec<u8> {
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
        let layout = BufferLayout {
            offset: 0,
            bytes_per_row: ROW,
            bytes_per_image: 0,
        };
        (encoder.copy_from_texture_to_buffer(
            texture,
            TexturePlace::default(),
            [SIDE, SIDE, 1],
            out,
            layout,
        ))
        .unwrap_or_else(|error| panic!("{name}: a copy out: {error}"));
        encoder.end_encoding();
        run(name, &command_buffer);
        rows_of(out, 0, ROW)
    }

    /// A blit copy of `source`, packed, into `texture`.
    fn copied_in(name: &str, queue: &CommandQueue, source: &Buffer, texture: &Texture) {
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
        let layout = BufferLayout {
            offset: 0,
            bytes_per_row: ROW,
            bytes_per_image: 0,
        };
        (encoder.copy_from_buffer(
            source,
            layout,
            [SIDE, SIDE, 1],
            texture,
            TexturePlace::default(),
        ))
        .unwrap_or_else(|error| panic!("{name}: a copy in: {error}"));
        encoder.end_encoding();
        run(name, &command_buffer);
    }

    /// A view of `texture` in `format` at `index`.
    fn view(name: &str, texture: &Texture, format: PixelFormat, index: u32) -> Texture {
        (texture.new_texture_view(format, TextureType::Type2D, 0..1, 0..1, Some(index)))
            .unwrap_or_else(|error| panic!("{name}: a {format:?} view at {index}: {error}"))
    }

    #[test]
    fn every_device_views_retargets_and_copies_a_texture_made_in_place_with_no_index() {
        let Some(library) = examples() else {
            return;
        };
        let sd = descriptor(&library, "sampled_fragment", PixelFormat::RGBA8Unorm);
        each_device(Label::InPlaceViews, |name, _, device| {
            (device.grant_indices(IndexClass::Texture, FIRST, 8))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            (device.grant_indices(IndexClass::Sampler, 1, 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let state = (device.new_render_pipeline_state(&sd, |_| Ok(vec![CONSTEXPR])))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let align = (device.minimum_linear_texture_alignment(PixelFormat::RGBA8Unorm))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let pitch = ROW.next_multiple_of(align);
            let out = shared(name, &device, ROW * u64::from(SIDE));
            let source = shared(name, &device, ROW * u64::from(SIDE));
            let read_usage = TextureUsage::SHADER_READ;
            let mut found = Vec::new();
            for (what, usage) in [
                ("ShaderRead", read_usage),
                (
                    "ShaderRead and PixelFormatView",
                    read_usage | TextureUsage::PIXEL_FORMAT_VIEW,
                ),
            ] {
                let label = format!("{name}: {what}");
                let mut d = TextureDescriptor::new(
                    TextureType::Type2D,
                    PixelFormat::RGBA8Unorm,
                    SIDE,
                    SIDE,
                );
                d.usage = usage;
                let memory = (device.linear_memory_alignment(&d)).expect("a linear image");
                let buffer = shared(name, &device, memory + u64::from(SIDE - 1) * pitch + ROW);
                write_rows(&buffer, memory, pitch, &texels(0));
                let answer = (buffer.texture_copy_cause(&d, memory, pitch))
                    .unwrap_or_else(|error| panic!("{label}: the answer: {error}"));
                let texture = match (answer, buffer.new_texture_in_place(&d, None, memory, pitch)) {
                    (None, Ok(texture)) => texture,
                    (Some(cause), Err(Error::Refused(Refusal::TextureNotInPlace { cause: c })))
                        if c == cause =>
                    {
                        assert!(
                            usage != read_usage,
                            "{label}: in place at the device's pitch over a Shared buffer"
                        );
                        found.push(format!("{what}: refused for {cause:?}"));
                        continue;
                    }
                    (answer, made) => panic!(
                        "{label}: answered {answer:?}, made in place alone: {:?}",
                        made.map(|texture| texture.copied_over().map(|(_, c)| c.kind.cause))
                    ),
                };
                assert!(texture.copied_over().is_none(), "{label}: in place");
                assert_eq!(
                    texture.gpu_resource_id().index,
                    0,
                    "{label}: no index of its own"
                );

                // Views at the guest's indices.
                let own = view(&label, &texture, PixelFormat::RGBA8Unorm, FIRST);
                assert_eq!(
                    sampled(&label, &device, &queue, &state, &own),
                    texels(0),
                    "{label}: a draw sampling its own-format view"
                );
                let srgb = view(&label, &texture, PixelFormat::RGBA8UnormSRGB, FIRST + 1);
                assert_eq!(
                    copied_out(&label, &queue, &srgb, &out),
                    texels(0),
                    "{label}: a copy out of its sRGB view"
                );
                if usage.contains(TextureUsage::PIXEL_FORMAT_VIEW) {
                    let other = view(&label, &texture, PixelFormat::R32Uint, FIRST + 2);
                    assert_eq!(
                        copied_out(&label, &queue, &other, &out),
                        texels(0),
                        "{label}: a copy out of its R32Uint view"
                    );
                }

                // A retarget from it: a Private image for views takes its view's index.
                let mut private = d;
                private.storage_mode = StorageMode::Private;
                let from = (device.new_texture_for_views(&private))
                    .unwrap_or_else(|error| panic!("{label}: {error}"));
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
                (encoder.copy_from_texture(
                    &texture,
                    TexturePlace::default(),
                    [SIDE, SIDE, 1],
                    &from,
                    TexturePlace::default(),
                ))
                .unwrap_or_else(|error| panic!("{label}: a copy out of it: {error}"));
                encoder.end_encoding();
                run(&label, &command_buffer);
                let moved = view(&label, &from, PixelFormat::RGBA8Unorm, FIRST);
                drop(own);
                assert_eq!(
                    sampled(&label, &device, &queue, &state, &moved),
                    texels(0),
                    "{label}: a draw sampling the index retargeted from it"
                );

                // A retarget onto it: its view takes the index of another image's view.
                let onto = (device.new_texture_for_views(&private))
                    .unwrap_or_else(|error| panic!("{label}: {error}"));
                write_rows(&source, 0, ROW, &texels(0x5a));
                copied_in(&label, &queue, &source, &onto);
                let before = view(&label, &onto, PixelFormat::RGBA8Unorm, FIRST + 3);
                assert_eq!(
                    sampled(&label, &device, &queue, &state, &before),
                    texels(0x5a),
                    "{label}: a draw sampling the other image's view"
                );
                let after = view(&label, &texture, PixelFormat::RGBA8Unorm, FIRST + 3);
                drop(before);
                assert_eq!(
                    sampled(&label, &device, &queue, &state, &after),
                    texels(0),
                    "{label}: a draw sampling the index retargeted onto it"
                );

                // A blit copy into it writes the buffer's bytes at the pitch.
                write_rows(&source, 0, ROW, &texels(0xa5));
                copied_in(&label, &queue, &source, &texture);
                assert_eq!(
                    rows_of(&buffer, memory, pitch),
                    texels(0xa5),
                    "{label}: the buffer's bytes after a copy into it"
                );
                assert_eq!(
                    copied_out(&label, &queue, &texture, &out),
                    texels(0xa5),
                    "{label}: a copy out of it"
                );
                assert_eq!(
                    sampled(&label, &device, &queue, &state, &after),
                    texels(0xa5),
                    "{label}: a draw sampling its view after the copy into it"
                );
                found.push(format!("{what}: in place, viewed, retargeted and copied"));
            }
            println!("in place views: {name}: {found:?}");
        });
    }
}
