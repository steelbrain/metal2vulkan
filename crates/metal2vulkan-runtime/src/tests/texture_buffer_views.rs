//! Views of a texture buffer (`newTextureViewWithPixelFormat:textureType:levels:slices:swizzle:` of
//! an `MTLTextureTypeTextureBuffer`) and texture buffers made with a swizzle, under a device cfg on
//! every device of the cfg's kind, each read whole by the owned fixture
//! `tbv_read_int` over eight threads, three or four of them past the texture buffer's width:
//!
//! - an `R32Sint` texture buffer of four texels over a Managed buffer, made to be read, written and
//!   viewed in another format (usage `0x13`), as an OpenGL game client's layer makes one, on a
//!   device with unified memory and through the two-copy view (`each_device_in_both_forms`), and
//!   an `R16Sint` one of five texels: each view of its own format as a texture buffer, through
//!   none, the identity, or any of the 18 swizzles that leave the read unchanged (red from red,
//!   green and blue each from zero, green or blue, alpha from one or alpha), reads what the
//!   texture buffer reads, each texel's value then 0, 0, 1 inside it and 0, 0, 0, 1 past it; so
//!   do a view of a view, a view whose texture buffer and buffer handles are gone, and a texture
//!   buffer made over the same bytes with each such swizzle. Each view and each such texture
//!   buffer raises the textures gauge by one, its own buffer view, takes its own index and the
//!   texture buffer's word, and answers the swizzle it was made with;
//! - the same `R16Sint` views on a device whose texel buffers take no access without a format,
//!   which holds `R16Sint` as words: each view raises the gauge of texture buffers held as words
//!   by one, and its dispatch reads through the words;
//! - a swizzle that changes the read is `Gap::TextureBufferSwizzle` naming it, on a view and on a
//!   texture buffer's descriptor; a view as another type `Gap::TextureView` of
//!   `TextureViewKind::TextureBuffer`; one in a format Metal does not view it in
//!   `Refusal::TextureViewFormat`; one past its one level or slice `Refusal::TextureViewRange`;
//! - a view in another format of the same bytes a texel, `RGBA8Unorm` and `R32Uint` texture buffers
//!   viewed as `RGBA8Sint`, `RG16Sint` and `R32Sint`, the second without `PixelFormatView`: each
//!   reads the bytes as the view's format does.
//!
//! The device's gauges read zero once each test's device is gone (`each_device`), every view's
//! buffer view freed with it. `llvm-as` assembles the fixture; without it the tests skip visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{
        each_device_in_both_forms, each_device_with, finished, within,
    };
    use crate::tests::labels::Label;
    use crate::tests::managed::on_device::new_managed;
    use crate::tests::texture_buffers::on_device::{
        described, library, no_formatless_texel_buffers, state,
    };
    use crate::{
        Buffer, ComputePipelineState, Device, DispatchType, Error, Gap, IndexClass, MemoryClass,
        PixelFormat, Refusal, Texture, TextureDescriptor, TextureSwizzle, TextureSwizzleChannels,
        TextureType, TextureUsage, TextureViewKind,
    };
    use metal2vulkan::metal::format::{self as formats, TexelBufferForm};
    use metal2vulkan_devtools::{engine_dir, llvm_assemble};

    /// The threads of each dispatch: the texels and the reads past them.
    const THREADS: usize = 8;
    /// The texture buffers' bytes, from the start of their buffer.
    const LEN: u64 = 256;
    /// Where the answers lie in the Shared block.
    const OUT_AT: u64 = 4096;
    /// The guest's usage: read, written and viewed in another format.
    const USAGE: TextureUsage = TextureUsage::SHADER_READ
        .union(TextureUsage::SHADER_WRITE)
        .union(TextureUsage::PIXEL_FORMAT_VIEW);

    /// A one-channel integer format's texels: its format, its values and their bytes.
    struct Texels {
        format: PixelFormat,
        values: Vec<i32>,
        bytes: Vec<u8>,
    }

    fn r32() -> Texels {
        let values = vec![-7, 0x1234_5678, i32::MIN, 1];
        let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        Texels {
            format: PixelFormat::R32Sint,
            values,
            bytes,
        }
    }

    fn r16() -> Texels {
        let halves: [i16; 5] = [-5, 300, i16::MIN, 7, -1];
        let bytes = halves.iter().flat_map(|v| v.to_le_bytes()).collect();
        Texels {
            format: PixelFormat::R16Sint,
            values: halves.iter().map(|&h| i32::from(h)).collect(),
            bytes,
        }
    }

    /// The 18 swizzles of a one-channel format that read as the identity, the identity among them,
    /// built from the channels' own constants rather than from the rule under test.
    fn unchanged() -> Vec<TextureSwizzleChannels> {
        use TextureSwizzle::{Alpha, Blue, Green, One, Red, Zero};
        let mut out = Vec::new();
        for green in [Zero, Green, Blue] {
            for blue in [Zero, Green, Blue] {
                for alpha in [One, Alpha] {
                    out.push(TextureSwizzleChannels::new(Red, green, blue, alpha));
                }
            }
        }
        out
    }

    /// What `tbv_read_int` reads of `texels` at each thread: each value then 0, 0, 1, and past the
    /// width 0, 0, 0, 1.
    fn wanted(texels: &Texels) -> Vec<[i32; 4]> {
        (0..THREADS)
            .map(|t| texels.values.get(t).map_or([0, 0, 0, 1], |&v| [v, 0, 0, 1]))
            .collect()
    }

    /// One dispatch of `kernel` reading `texture` into `out`, committed and finished: the four
    /// channels each thread read.
    fn read(
        device: &Device,
        kernel: &ComputePipelineState,
        texture: &Texture,
        out: &Buffer,
    ) -> Vec<[i32; 4]> {
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder =
            (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
        (encoder.set_compute_pipeline_state(kernel)).expect("the state");
        (encoder.set_texture(Some(texture), 0)).expect("the texture");
        (encoder.set_buffer(Some(out), 0, 0)).expect("the buffer");
        let threads = u32::try_from(THREADS).expect("threads");
        (encoder.dispatch_threadgroups([1, 1, 1], [threads, 1, 1])).expect("the dispatch");
        encoder.end_encoding();
        command_buffer.commit().expect("a commit");
        finished("texture buffer views", &command_buffer);
        assert_eq!(command_buffer.error(), None);
        let contents = out.contents().expect("a Shared buffer");
        // SAFETY: the buffer is alive, Shared, of `THREADS` int4s, and no work in flight writes it.
        let words =
            unsafe { std::slice::from_raw_parts(contents.cast::<i32>().as_ptr(), 4 * THREADS) };
        words.as_chunks::<4>().0.to_vec()
    }

    /// A texture buffer's descriptor: `width` texels of `pixel_format`, of `usage`.
    fn descriptor(pixel_format: PixelFormat, width: u32, usage: TextureUsage) -> TextureDescriptor {
        let mut d = TextureDescriptor::new(TextureType::TextureBuffer, pixel_format, width, 1);
        d.usage = usage;
        d
    }

    /// What a texture made over `texels`' bytes answers: its word, and whether the device holds
    /// it as words.
    #[derive(Clone, Copy)]
    struct Held {
        word: u32,
        words: bool,
    }

    /// Runs `texels`' views on `device`: each reads what the texture buffer reads, raises the
    /// textures gauge by one and, where the device holds the format as words, the gauge of texture
    /// buffers held as words too. Whether the device held the texture buffer as words.
    fn run(
        name: &str,
        device: &Device,
        kernel: &ComputePipelineState,
        (texels, first): (&Texels, u32),
    ) -> bool {
        // Indices of this run's own, as an index is free again only once its texture is gone.
        let _grant = (device.grant_indices(IndexClass::Texture, first, 64))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let block = (device.take_block(MemoryClass::Shared, 16 << 10)).expect("a block");
        // The texels' bytes, written through a Shared buffer over them, then the Managed buffer's
        // first bytes, which its device copy, where it keeps one, takes at the next commit.
        let seed = (device.new_buffer(block.id, 0, LEN, None)).expect("a buffer");
        let contents = seed.contents().expect("a Shared buffer");
        // SAFETY: the buffer is alive, Shared, of `LEN` bytes, and no work reaches it.
        let bytes = unsafe { std::slice::from_raw_parts_mut(contents.as_ptr(), LEN as usize) };
        bytes.fill(0x5a);
        bytes[..texels.bytes.len()].copy_from_slice(&texels.bytes);
        drop(seed);
        let managed = (new_managed(device, block.id, 0, LEN, LEN))
            .unwrap_or_else(|error| panic!("{name}: the Managed buffer: {error}"));
        let out =
            (device.new_buffer(block.id, OUT_AT, 16 * THREADS as u64, Some(0))).expect("a buffer");
        let format = texels.format;
        let width = u32::try_from(texels.values.len()).expect("a width");
        let row = u64::try_from(texels.bytes.len()).expect("a row");
        let want = wanted(texels);
        let gauges = || device.counters().gauges();
        let profile = device.translator().profile();
        let words = |usage| {
            matches!(
                formats::texel_buffer_form(format, usage, profile),
                Some(TexelBufferForm::Words(_))
            )
        };
        let read_only = USAGE.difference(TextureUsage::SHADER_WRITE);
        let over = |swizzle, usage| {
            let managed = &managed;
            move |index| {
                let mut d = descriptor(format, width, usage);
                d.swizzle = swizzle;
                managed.new_texture(&d, Some(index), 0, row)
            }
        };
        // The texture buffer, as the guest makes it, and one made to be read alone, unswizzled,
        // over the same bytes: the word and form each answers.
        let unswizzled = TextureSwizzleChannels::DEFAULT;
        let made = |usage, index| {
            let texture = (over(unswizzled, usage))(index)
                .unwrap_or_else(|error| panic!("{name}: a texture buffer: {error}"));
            assert_eq!(
                read(device, kernel, &texture, &out),
                want,
                "{name}: a texture buffer"
            );
            let held = Held {
                word: texture.gpu_resource_id().word,
                words: words(usage),
            };
            (texture, held)
        };
        let (parent, parent_held) = made(USAGE, first);
        let (alone, alone_held) = made(read_only, first + 1);
        // Every texture lives to the end, so no free of one moves a gauge between another's
        // readings.
        let mut kept = vec![alone];
        // The storage mode a texture over the Managed buffer answers on this device.
        let storage = parent.descriptor().storage_mode;
        // Past the two texture buffers' indices, each texture made over their bytes: one more
        // buffer view, at its own index, of the word and form `held`, reading what the texture
        // buffer reads.
        let mut index = first + 1;
        let mut check = |what: &str, make: &dyn Fn(u32) -> Result<Texture, Error>, held: Held| {
            index += 1;
            // Every texture let go before, the last run's too, gone from the gauges first: its
            // last holder may be a command buffer, which lets it go as it retires, and its view
            // leaves the textures gauge on the reaper thread (`crate::reaper::free`), so a
            // reading with no command buffer live and no release waiting comes after both.
            within("every release done", || {
                let now = gauges();
                now.command_buffers == 0 && now.releases_waiting == 0
            });
            let before = gauges();
            let texture = make(index).unwrap_or_else(|error| panic!("{name}: {what}: {error}"));
            let after = gauges();
            assert_eq!(after.textures, before.textures + 1, "{name}: {what}");
            let words = after.word_texture_buffers - before.word_texture_buffers;
            assert_eq!(words, u64::from(held.words), "{name}: {what}");
            let id = texture.gpu_resource_id();
            assert_eq!((id.index, id.word), (index, held.word), "{name}: {what}");
            let d = texture.descriptor();
            assert_eq!(
                (d.texture_type, d.pixel_format, d.width, d.storage_mode),
                (TextureType::TextureBuffer, format, width, storage),
                "{name}: {what}"
            );
            assert_eq!(read(device, kernel, &texture, &out), want, "{name}: {what}");
            texture
        };
        let view = |of: &Texture, swizzle: Option<TextureSwizzleChannels>, index: u32| {
            let kind = TextureType::TextureBuffer;
            match swizzle {
                Some(s) => {
                    of.new_texture_view_with_swizzle(format, kind, 0..1, 0..1, s, Some(index))
                }
                None => of.new_texture_view(format, kind, 0..1, 0..1, Some(index)),
            }
        };
        let plain = check("a view", &|i| view(&parent, None, i), parent_held);
        assert_eq!(plain.descriptor().swizzle, unswizzled, "{name}");
        assert_eq!(plain.descriptor().usage, USAGE, "{name}");
        for swizzle in unchanged() {
            let swizzled = check(
                "a swizzled view",
                &|i| view(&parent, Some(swizzle), i),
                parent_held,
            );
            assert_eq!(swizzled.descriptor().swizzle, swizzle, "{name}");
            let own = check(
                "a swizzled texture buffer",
                &over(swizzle, read_only),
                alone_held,
            );
            assert_eq!(own.descriptor().swizzle, swizzle, "{name}");
            kept.extend([swizzled, own]);
        }
        // A view of a view, and one whose texture buffer and buffer handles are gone: it keeps
        // the bytes as the texture buffer does.
        let last = unchanged()[unchanged().len() - 1];
        let of_view = check(
            "a view of a view",
            &|i| view(&plain, Some(last), i),
            parent_held,
        );
        drop((parent, managed, plain, kept));
        assert_eq!(
            read(device, kernel, &of_view, &out),
            want,
            "{name}: the bytes kept"
        );
        println!(
            "{name}: {} views and texture buffers of {format:?} read as it does{}",
            index - first - 1,
            if parent_held.words {
                ", held as words"
            } else {
                ""
            }
        );
        parent_held.words
    }

    /// `tbv_read_int`'s state, or None where `llvm-as` is missing.
    fn kernel_library() -> Option<crate::Library> {
        let name = "tbv_read_int.ll";
        library(name, llvm_assemble(&engine_dir().join(name)))
    }

    #[test]
    fn every_device_reads_a_texture_buffer_through_its_views() {
        let Some(library) = kernel_library() else {
            return;
        };
        each_device_in_both_forms(Label::TextureBufferViews, |name, _, device| {
            let kernel = state(&device, &library, "tbv_read_int");
            run(name, &device, &kernel, (&r32(), 1));
            run(name, &device, &kernel, (&r16(), 101));
            refusals(name, &device, 201);
            casts(name, &device, &kernel, 301);
        });
    }

    #[test]
    fn views_of_a_texture_buffer_held_as_words_read_through_the_words() {
        let Some(library) = kernel_library() else {
            return;
        };
        let edit = described(no_formatless_texel_buffers);
        each_device_with(Label::TextureBufferViewsAsWords, edit, |name, _, device| {
            let kernel = state(&device, &library, "tbv_read_int");
            assert!(
                run(name, &device, &kernel, (&r16(), 1)),
                "{name}: R16Sint is held as words without formatless texel buffers"
            );
            casts(name, &device, &kernel, 101);
        });
    }

    /// Views of texture buffers of four texels in other formats of the same bytes a texel: each
    /// reads the parent's bytes as its own format does, and a view of a view in the first's format
    /// what the parent's bytes hold there.
    fn casts(name: &str, device: &Device, kernel: &ComputePipelineState, first: u32) {
        const TEXELS: usize = 4;
        let _grant = (device.grant_indices(IndexClass::Texture, first, 64))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let block = (device.take_block(MemoryClass::Shared, 16 << 10)).expect("a block");
        let data = (device.new_buffer(block.id, 0, LEN, Some(0))).expect("a buffer");
        let out =
            (device.new_buffer(block.id, OUT_AT, 16 * THREADS as u64, Some(1))).expect("a buffer");
        let texels: [[u8; 4]; TEXELS] = [
            [0x01, 0x80, 0xff, 0x7f],
            [0x78, 0x56, 0x34, 0x12],
            [0x00, 0x00, 0x00, 0x80],
            [0xfe, 0xff, 0xff, 0xff],
        ];
        let contents = data.contents().expect("a Shared buffer");
        // SAFETY: the buffer is alive, Shared, of `LEN` bytes, and no work reaches it.
        let bytes = unsafe { std::slice::from_raw_parts_mut(contents.as_ptr(), LEN as usize) };
        bytes[..4 * TEXELS].copy_from_slice(texels.as_flattened());
        type Reads = fn([u8; 4]) -> [i32; 4];
        let views: [(PixelFormat, Reads); 3] = [
            (PixelFormat::RGBA8Sint, |t| t.map(|b| i32::from(b as i8))),
            (PixelFormat::RG16Sint, |t| {
                let [a, b, c, d] = t;
                let [red, green] = [[a, b], [c, d]].map(|half| i32::from(i16::from_le_bytes(half)));
                [red, green, 0, 1]
            }),
            (PixelFormat::R32Sint, |t| [i32::from_le_bytes(t), 0, 0, 1]),
        ];
        let kind = TextureType::TextureBuffer;
        let mut index = first;
        // Metal makes the views without `PixelFormatView` too; its validation layer asks for it.
        let plain = USAGE.difference(TextureUsage::PIXEL_FORMAT_VIEW);
        for (parent_format, usage) in [
            (PixelFormat::RGBA8Unorm, USAGE),
            (PixelFormat::R32Uint, plain),
        ] {
            let d = descriptor(parent_format, TEXELS as u32, usage);
            let parent = (data.new_texture(&d, Some(index), 0, 4 * TEXELS as u64))
                .unwrap_or_else(|error| panic!("{name}: {parent_format:?}: {error}"));
            index += 1;
            let mut last = parent.clone();
            for (format, reads) in views {
                // Of the parent, then of the view before, in yet another format.
                for of in [&parent, &last.clone()] {
                    let what = format!("{name}: {parent_format:?} viewed as {format:?}");
                    let view = (of.new_texture_view(format, kind, 0..1, 0..1, Some(index)))
                        .unwrap_or_else(|error| panic!("{what}: {error}"));
                    index += 1;
                    let d = view.descriptor();
                    assert_eq!(
                        (d.texture_type, d.pixel_format, d.width),
                        (kind, format, TEXELS as u32),
                        "{what}"
                    );
                    let read = read(device, kernel, &view, &out);
                    assert_eq!(read[..TEXELS], texels.map(reads), "{what}");
                    last = view;
                }
            }
        }
        println!(
            "{name}: {} views of texture buffers in other formats",
            index - first - 2
        );
    }

    /// What Metal refuses of a texture buffer's view, and the swizzles not built.
    fn refusals(name: &str, device: &Device, first: u32) {
        use TextureSwizzle::{One, Red};
        let _grant = (device.grant_indices(IndexClass::Texture, first, 2))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let block = (device.take_block(MemoryClass::Shared, 16 << 10)).expect("a block");
        let data = (device.new_buffer(block.id, 0, LEN, Some(0))).expect("a buffer");
        let format = PixelFormat::R32Sint;
        let texels = (data.new_texture(&descriptor(format, 4, USAGE), Some(first), 0, 16))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let kind = TextureType::TextureBuffer;
        let gray = TextureSwizzleChannels::new(Red, Red, Red, One);
        let next = Some(first + 1);
        let gray_view = texels.new_texture_view_with_swizzle(format, kind, 0..1, 0..1, gray, next);
        let refused = |result: Result<Texture, Error>| match result {
            Ok(_) => panic!("{name}: made"),
            Err(error) => error,
        };
        assert!(matches!(
            refused(gray_view),
            Error::Unsupported(Gap::TextureBufferSwizzle {
                pixel_format: PixelFormat::R32Sint,
                swizzle,
            }) if swizzle == gray
        ));
        let mut d = descriptor(format, 4, TextureUsage::SHADER_READ);
        d.swizzle = gray;
        assert!(matches!(
            refused(data.new_texture(&d, next, 0, 16)),
            Error::Unsupported(Gap::TextureBufferSwizzle { swizzle, .. }) if swizzle == gray
        ));
        // A swizzle that reads unchanged is still Metal's refusal beside writes.
        d.swizzle = unchanged()[1];
        d.usage = USAGE;
        assert!(matches!(
            refused(data.new_texture(&d, next, 0, 16)),
            Error::Refused(Refusal::TextureSwizzleWithWrites)
        ));
        let gap = |error: Error| {
            matches!(
                error,
                Error::Unsupported(Gap::TextureView {
                    kind: TextureViewKind::TextureBuffer
                })
            )
        };
        let typed = texels.new_texture_view(format, TextureType::Type1D, 0..1, 0..1, next);
        assert!(gap(refused(typed)), "{name}: another type");
        assert!(matches!(
            refused(texels.new_texture_view(PixelFormat::R8Sint, kind, 0..1, 0..1, next)),
            Error::Refused(Refusal::TextureViewFormat {
                texture: PixelFormat::R32Sint,
                view: PixelFormat::R8Sint,
            })
        ));
        assert!(matches!(
            refused(texels.new_texture_view(format, kind, 0..2, 0..1, next)),
            Error::Refused(Refusal::TextureViewRange { .. })
        ));
        println!("{name}: a texture buffer's views refused as Metal refuses them and as not built");
    }
}
