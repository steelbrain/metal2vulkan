//! An 8-bit sRGB texture's storage alias is its UNORM twin (`tests::storage_alias`), and a
//! kernel's write at a slot bound to it runs the kernel's variant that declares the slot as the
//! twin and encodes in the shader (`LoweringInputs::storage_images`, `StorageImageClass::
//! SrgbEncode`): one form on every device.
//!
//! Under a device cfg, on every device of the cfg's kind, through the owned fixture
//! `fpv_srgb_storage`'s `fpv_srgb_write` and `fpv_srgb_write_half` over a [`WIDTH`] by 1 texture
//! of `RGBA8Unorm_sRGB` and one of `BGRA8Unorm_sRGB`, of shader-write usage:
//!
//! - each state's precision notes hold `PrecisionNote::DevicePackConversion` from its creation,
//!   and so do those of a kernel that reads and writes its slot, which the alias serves too (the
//!   owned fixture `format_scout`'s `scout_read_write_f`, `t.write(t.read(g).yxwz, g)`);
//! - the texture has its twin as its storage alias exactly where its image took the storage usage
//!   (the device's image format query takes the image extended with it); there each dispatch
//!   runs and the texture's bytes hold, in the format's channel order, the MSL transfer's encode
//!   of each value written within one code, and its alpha linear; elsewhere the dispatch is
//!   `Gap::StorageElement` of slot 0, `StorageElementCase::Absent`;
//! - a kernel's sRGB variant is lowered at its first dispatch onto a twin and kept in the
//!   device's map of contents and by its state: a second dispatch onto the same texture, or one
//!   onto an `RGBA8Unorm` texture, lowers nothing; filled past a cap of 2, the map holds 2, a
//!   variant it forgot that its state keeps lowers nothing at the state's next dispatch onto a
//!   twin, and one neither keeps, of a new state of the kernel once the first is gone, is
//!   lowered again (on a device whose textures have their twins). It prints the translation time
//!   of the float kernel's state and of its variant;
//! - a draw whose vertex or fragment function writes such a texture at a slot it does not read
//!   runs the render state's sRGB variant: through the owned fixture `fpv_srgb_draw_storage`'s
//!   `fpv_srgb_fragment_write` and `fpv_srgb_fragment_write_half` behind `fpv_srgb_cover`'s one
//!   triangle over a [`WIDTH`] by 1 `RGBA8Unorm` attachment, and its `fpv_srgb_vertex_write` of
//!   [`WIDTH`] points with rasterization off, each state's notes hold
//!   `PrecisionNote::DevicePackConversion` from its creation, the texture's bytes hold the encode
//!   as a kernel's do, and a variant is lowered once for each storage choice the twins take, at
//!   the state's first draw onto such a twin (`Metrics::translations_at_encode` rises by one
//!   each), a draw onto an `RGBA8Unorm` texture lowering nothing; where the texture has no twin
//!   the draw is `Gap::StorageElement` of slot 0, `StorageElementCase::Absent`. It prints,
//!   per device and function, the variant's make and the largest distance from the MSL encode;
//! - a render state's sRGB variant is kept in the device's map of contents beside its content,
//!   and by its state: filled past a cap of 2 by another state's content and variant, the map
//!   holds 2, a variant it forgot that its state keeps is made at no draw, and one neither keeps,
//!   of a new state of the writer once the first is gone, is lowered again at its next draw onto a
//!   twin (on a device whose textures have their twins); with the device dropped every render content is gone (the
//!   gauges' settle in `each_device`). It prints the translation time of the float fragment
//!   writer's state and of its variant.
//!
//! `llvm-as` assembles the fixture; without it the tests skip visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod on_device {
    use crate::tests::command::on_device::{each_device, finished};
    use crate::tests::draw::on_device::Buffers;
    use crate::tests::labels::Label;
    use crate::texture::TextureObject;
    use crate::{
        Buffer, ColorAttachmentDescriptor, ComputePipelineDescriptor, ComputePipelineState, Device,
        DispatchType, Error, FunctionDescriptor, Gap, IndexClass, Library, LoadAction, PixelFormat,
        PrecisionNote, PrimitiveType, Region, RenderPassDescriptor, RenderPipelineDescriptor,
        RenderPipelineState, StageSource, StorageElementCase, StorageMode, Texture,
        TextureDescriptor, TextureType, TextureUsage,
    };
    use ash::vk;
    use metal2vulkan_devtools::{engine_dir, llvm_assemble, llvm_assemble_text, AssembleError};

    /// The textures' width, a multiple of 16.
    pub(crate) const WIDTH: u32 = 64;

    /// The formats written, each with the byte each of red, green, blue and alpha takes in a
    /// texel.
    const FORMATS: [(PixelFormat, [usize; 4]); 2] = [
        (PixelFormat::RGBA8UnormSRGB, [0, 1, 2, 3]),
        (PixelFormat::BGRA8UnormSRGB, [2, 1, 0, 3]),
    ];

    /// The kernels' fixture's library, or None where `llvm-as` is missing.
    fn library() -> Option<Library> {
        fixture("fpv_srgb_storage")
    }

    /// The library of the owned fixture `name`, or None where `llvm-as` is missing.
    pub(crate) fn fixture(name: &str) -> Option<Library> {
        match llvm_assemble(&engine_dir().join(format!("{name}.ll"))) {
            Ok(bitcode) => Some(Library::from_air(&bitcode).expect("the library")),
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                None
            }
            Err(error) => panic!("{name}.ll: {error:?}"),
        }
    }

    /// The kernel `kernel`'s state.
    pub(crate) fn state(device: &Device, library: &Library, kernel: &str) -> ComputePipelineState {
        let function = library.function(kernel).expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        (device.new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers))
            .unwrap_or_else(|error| panic!("{kernel}: {error}"))
    }

    /// A [`WIDTH`] by 1 texture of `format` and shader-write usage at texture index `index`.
    fn texture(name: &str, device: &Device, format: PixelFormat, index: u32) -> Texture {
        let mut d = TextureDescriptor::new(TextureType::Type2D, format, WIDTH, 1);
        d.usage = TextureUsage::SHADER_WRITE;
        d.storage_mode = StorageMode::Shared;
        (device.new_texture(&d, Some(index))).unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    /// The linear value the sRGB transfer decodes code `code` to.
    fn center(code: u32) -> f32 {
        let c = f64::from(code) / 255.0;
        let linear = match c <= 0.04045 {
            true => c / 12.92,
            false => ((c + 0.055) / 1.055).powf(2.4),
        };
        linear as f32
    }

    /// The values written, a texel each: two of channels past either end, then codes' values
    /// in three orders, alpha rising.
    fn values() -> Vec<[f32; 4]> {
        let mut out = vec![[-1.0, 2.0, 1.5, 1.25], [0.0, -0.5, 1.0, -0.25]];
        for i in 2..WIDTH {
            let code = i * 4;
            let rest = [255 - code, (code * 37) & 255].map(center);
            out.push([center(code), rest[0], rest[1], i as f32 / 63.0]);
        }
        out
    }

    /// `value`'s `half` bits, its significand cut: `value` is 0 or of a normal `half`'s size.
    pub(crate) fn half(value: f32) -> u16 {
        if value == 0.0 {
            return 0;
        }
        let bits = value.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exponent = (((bits >> 23) & 0xff) + 15 - 127) as u16;
        sign | (exponent << 10) | ((bits >> 13) & 0x3ff) as u16
    }

    /// The value of `bits`, a `half` that [`half`] made.
    pub(crate) fn unhalf(bits: u16) -> f32 {
        let sign = u32::from(bits & 0x8000) << 16;
        if bits & 0x7fff == 0 {
            return f32::from_bits(sign);
        }
        let exponent = u32::from((bits >> 10) & 0x1f) + 127 - 15;
        f32::from_bits(sign | (exponent << 23) | (u32::from(bits & 0x3ff) << 13))
    }

    /// Buffer 0's bytes for `kernel`, and the values its write takes: each `float4`, or each
    /// `half4`'s.
    fn written(kernel: &str) -> (Vec<u8>, Vec<[f32; 4]>) {
        let mut bytes = Vec::new();
        let mut taken = Vec::new();
        for texel in values() {
            match kernel.ends_with("_half") {
                true => {
                    let bits = texel.map(half);
                    bytes.extend(bits.iter().flat_map(|bits| bits.to_le_bytes()));
                    taken.push(bits.map(unhalf));
                }
                false => {
                    bytes.extend(texel.iter().flat_map(|value| value.to_le_bytes()));
                    taken.push(texel);
                }
            }
        }
        (bytes, taken)
    }

    /// The code the MSL transfer encodes `value` to, clamped to `[0, 1]` first, or, for alpha,
    /// the linear code.
    fn code(value: f32, alpha: bool) -> f64 {
        let v = f64::from(value).clamp(0.0, 1.0);
        let c = match (alpha, v < 0.0031308) {
            (true, _) => v,
            (false, true) => 12.92 * v,
            (false, false) => 1.055 * v.powf(1.0 / 2.4) - 0.055,
        };
        (c * 255.0).round()
    }

    /// One dispatch of `state` over [`WIDTH`] threads with `texture` at slot 0, `values` at
    /// buffer 0 and `width` at buffer 1, committed and finished: the encoder's answer.
    pub(crate) fn dispatch(
        device: &Device,
        state: &ComputePipelineState,
        texture: &Texture,
        values: &Buffer,
        width: &Buffer,
    ) -> Result<(), Error> {
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder =
            (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
        encoder
            .set_compute_pipeline_state(state)
            .expect("the state");
        encoder.set_texture(Some(texture), 0).expect("a texture");
        encoder.set_buffer(Some(values), 0, 0).expect("a buffer");
        encoder.set_buffer(Some(width), 0, 1).expect("a buffer");
        let dispatched = encoder.dispatch_threadgroups([WIDTH / 16, 1, 1], [16, 1, 1]);
        encoder.end_encoding();
        command_buffer.commit().expect("a commit");
        finished("sRGB twins", &command_buffer);
        assert_eq!(command_buffer.error(), None);
        dispatched
    }

    #[test]
    fn every_device_writes_an_8_bit_srgb_texture_through_its_unorm_twin_encoded() {
        let Some(library) = library() else {
            return;
        };
        each_device(Label::SrgbTwins, |name, _, device| {
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            // A slot read and written is written through the alias as well, so its state notes
            // the encode from its creation as a write-only slot's does.
            if let Some(scout) = fixture("format_scout") {
                assert!(
                    (state(&device, &scout, "scout_read_write_f").precision_notes())
                        .contains(&PrecisionNote::DevicePackConversion),
                    "{name}: scout_read_write_f: the note"
                );
            }
            let mut buffers = Buffers::new(&device);
            let width = buffers.of(&device, &WIDTH.to_le_bytes());
            let mut off = 0.0f64;
            for (at, (format, order)) in FORMATS.into_iter().enumerate() {
                let texture = texture(name, &device, format, 1 + at as u32);
                let usage = texture.object().image_usage();
                let extended = usage.contains(vk::ImageUsageFlags::STORAGE);
                assert_eq!(
                    texture.alias().is_some(),
                    extended,
                    "{name}: {format:?}: the twin, the image of the storage usage {extended}"
                );
                for kernel in ["fpv_srgb_write", "fpv_srgb_write_half"] {
                    let state = state(&device, &library, kernel);
                    assert!(
                        (state.precision_notes()).contains(&PrecisionNote::DevicePackConversion),
                        "{name}: {kernel}: the note"
                    );
                    let (bytes, taken) = written(kernel);
                    let values = buffers.of(&device, &bytes);
                    match (
                        texture.alias().is_some(),
                        dispatch(&device, &state, &texture, &values, &width),
                    ) {
                        (true, Ok(())) => {}
                        (
                            false,
                            Err(Error::Unsupported(Gap::StorageElement {
                                slot: Some(0),
                                pixel_format,
                                case: StorageElementCase::Absent,
                                ..
                            })),
                        ) if pixel_format == format => {
                            println!("{name}: {format:?}: {kernel}: no twin, refused");
                            continue;
                        }
                        (encodes, other) => {
                            panic!("{name}: {format:?}: {kernel}, a twin {encodes}: {other:?}")
                        }
                    }
                    let mut stored = vec![0; WIDTH as usize * 4];
                    let region = Region {
                        origin: [0; 3],
                        size: [WIDTH, 1, 1],
                    };
                    let pitch = u64::from(WIDTH) * 4;
                    (texture.get_bytes(&mut stored, pitch, pitch, region, 0, 0))
                        .unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"));
                    for (i, value) in taken.iter().enumerate() {
                        for (channel, &byte) in order.iter().enumerate() {
                            let want = code(value[channel], channel == 3);
                            let got = f64::from(stored[i * 4 + byte]);
                            assert!(
                                (got - want).abs() <= 1.0,
                                "{name}: {format:?}: {kernel}: texel {i} channel {channel}: \
                                 {value:?} stored {got}, the encode {want}"
                            );
                            off = off.max((got - want).abs());
                        }
                    }
                }
            }
            println!(
                "{name}: 8-bit sRGB written through the UNORM twin, every code within {off} of \
                 the MSL encode"
            );
        });
    }

    #[test]
    fn every_device_keeps_a_kernels_srgb_variant_in_the_bounded_map_of_contents() {
        let Some(library) = library() else {
            return;
        };
        each_device(Label::SrgbVariants, |name, _, device| {
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 3))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let [rgba, bgra] =
                [0, 1].map(|at| texture(name, &device, FORMATS[at].0, 1 + at as u32));
            if !(rgba.alias().is_some() && bgra.alias().is_some()) {
                println!("{name}: a texture without its twin; nothing to keep");
                return;
            }
            let unorm = texture(name, &device, PixelFormat::RGBA8Unorm, 3);
            device.core().kernels.set_cap(2);
            let counters = device.counters();
            let entries = || counters.gauges().kernel_entries;
            let lowered = || counters.metrics().translations;
            let at_encode = || counters.metrics().translations_at_encode;
            let nanos = || counters.metrics().translation_nanos;
            let mut buffers = Buffers::new(&device);
            let width = buffers.of(&device, &WIDTH.to_le_bytes());
            let begun = nanos();
            let float = state(&device, &library, "fpv_srgb_write");
            let plain = nanos() - begun;
            let values = buffers.of(&device, &written("fpv_srgb_write").0);
            let run = |state: &ComputePipelineState, texture: &Texture| {
                (dispatch(&device, state, texture, &values, &width))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
            };
            let (start, begun, encoded) = (lowered(), nanos(), at_encode());
            run(&float, &rgba);
            let (each, variant) = (lowered() - start, nanos() - begun);
            assert_eq!(at_encode() - encoded, 1, "{name}: one make at encode");
            assert!(
                each > 0,
                "{name}: the variant lowered at its first dispatch"
            );
            run(&float, &rgba);
            run(&float, &unorm);
            assert_eq!(lowered() - start, each, "{name}: one variant, kept");
            assert_eq!(at_encode() - encoded, 1, "{name}: a reuse makes nothing");
            assert_eq!(entries(), 2, "{name}: the state's content and its variant");
            // The half kernel's content and its variant fill the map past its cap: the float
            // kernel's content goes, then its variant.
            let half = state(&device, &library, "fpv_srgb_write_half");
            let made = lowered();
            (dispatch(&device, &half, &rgba, &values, &width))
                .unwrap_or_else(|error| panic!("{name}: half: {error}"));
            assert!(lowered() > made, "{name}: the half variant lowered");
            assert_eq!(entries(), 2, "{name}: the map holds its cap");
            let forgotten = lowered();
            run(&float, &rgba);
            assert_eq!(
                lowered(),
                forgotten,
                "{name}: a variant the map forgot and its state keeps lowers nothing"
            );
            // A new state of the kernel, the first gone, keeps none: the variant the map forgot
            // is lowered again.
            drop(float);
            let again = state(&device, &library, "fpv_srgb_write");
            let made = lowered();
            run(&again, &rgba);
            assert_eq!(
                lowered() - made,
                each,
                "{name}: a variant neither the map nor a state keeps lowered again"
            );
            assert_eq!(entries(), 2, "{name}: the map holds its cap");
            drop((again, half, rgba, bgra, unorm));
            println!(
                "{name}: one sRGB variant a kernel, kept in a map of 2 filled past its cap and by \
                 its state, one neither keeps lowered again; fpv_srgb_write's state took {plain} \
                 ns of translation, its sRGB variant {variant} ns"
            );
        });
    }

    /// The draw fixture's functions: each fragment writer drawn behind the cover, and the vertex
    /// writer alone with rasterization off.
    const DRAWN: [(&str, Option<&str>); 3] = [
        ("fpv_srgb_cover", Some("fpv_srgb_fragment_write")),
        ("fpv_srgb_cover", Some("fpv_srgb_fragment_write_half")),
        ("fpv_srgb_vertex_write", None),
    ];

    /// The state of `vertex` with `fragment`, or with rasterization off where there is none, over
    /// one `RGBA8Unorm` colour attachment.
    pub(crate) fn render_state(
        name: &str,
        device: &Device,
        library: &Library,
        (vertex, fragment): (&str, Option<&str>),
    ) -> RenderPipelineState {
        let function = |entry| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(entry).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(function(vertex));
        d.fragment = fragment.map(function);
        d.rasterization_enabled = fragment.is_some();
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        (device.new_render_pipeline_state(&d, crate::tests::no_constexpr_samplers))
            .unwrap_or_else(|error| panic!("{name}: {vertex} + {fragment:?}: {error}"))
    }

    /// One draw of `state` into a [`WIDTH`] by 1 `RGBA8Unorm` attachment, with `texture` at slot
    /// 0, `values` at buffer 0 and `width` at buffer 1 of the function that writes (the fragment
    /// function where `fragment`, else the vertex function): the cover's triangle, or [`WIDTH`]
    /// points; committed and finished, the encoder's answer.
    pub(crate) fn draw(
        device: &Device,
        (state, fragment): (&RenderPipelineState, bool),
        texture: &Texture,
        values: &Buffer,
        width: &Buffer,
    ) -> Result<(), Error> {
        let mut td = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, WIDTH, 1);
        td.usage = TextureUsage::RENDER_TARGET;
        td.storage_mode = StorageMode::Private;
        let attachment = (device.new_texture_for_views(&td)).expect("an attachment");
        let mut d = RenderPassDescriptor::default();
        let c = &mut d.color_attachments[0];
        c.texture = Some(attachment);
        c.load_action = LoadAction::Clear;
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = (command_buffer.render_command_encoder(&d)).expect("an encoder");
        encoder.set_render_pipeline_state(state).expect("the state");
        let drawn = match fragment {
            true => {
                encoder
                    .set_fragment_texture(Some(texture), 0)
                    .expect("a texture");
                encoder
                    .set_fragment_buffer(Some(values), 0, 0)
                    .expect("a buffer");
                encoder
                    .set_fragment_buffer(Some(width), 0, 1)
                    .expect("a buffer");
                encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
            }
            false => {
                encoder
                    .set_vertex_texture(Some(texture), 0)
                    .expect("a texture");
                encoder
                    .set_vertex_buffer(Some(values), 0, 0)
                    .expect("a buffer");
                encoder
                    .set_vertex_buffer(Some(width), 0, 1)
                    .expect("a buffer");
                encoder.draw_primitives(PrimitiveType::Point, 0, WIDTH, 1, 0)
            }
        };
        encoder.end_encoding();
        command_buffer.commit().expect("a commit");
        finished("sRGB draws", &command_buffer);
        assert_eq!(command_buffer.error(), None);
        drawn
    }

    #[test]
    fn every_device_draws_an_8_bit_srgb_texture_through_its_unorm_twin_encoded() {
        let Some(library) = fixture("fpv_srgb_draw_storage") else {
            return;
        };
        each_device(Label::SrgbDraws, |name, _, device| {
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 3))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let textures: Vec<Texture> = (FORMATS.iter().enumerate())
                .map(|(at, &(format, _))| texture(name, &device, format, 1 + at as u32))
                .collect();
            let unorm = texture(name, &device, PixelFormat::RGBA8Unorm, 3);
            let counters = device.counters();
            let at_encode = || counters.metrics().translations_at_encode;
            let mut buffers = Buffers::new(&device);
            let width = buffers.of(&device, &WIDTH.to_le_bytes());
            for functions in DRAWN {
                let (vertex, fragment) = functions;
                let writer = fragment.unwrap_or(vertex);
                let state = render_state(name, &device, &library, functions);
                let (bytes, taken) = written(writer);
                let values = buffers.of(&device, &bytes);
                let made = at_encode();
                let mut off = 0.0f64;
                let mut twins = 0;
                let mut forms = Vec::new();
                for (texture, (format, order)) in textures.iter().zip(FORMATS) {
                    let drawn = draw(
                        &device,
                        (&state, fragment.is_some()),
                        texture,
                        &values,
                        &width,
                    );
                    match (texture.alias(), drawn) {
                        (Some(alias), Ok(())) => {
                            twins += 1;
                            if !forms.contains(&alias.form) {
                                forms.push(alias.form);
                            }
                        }
                        (
                            None,
                            Err(Error::Unsupported(Gap::StorageElement {
                                slot: Some(0),
                                pixel_format,
                                case: StorageElementCase::Absent,
                                ..
                            })),
                        ) if pixel_format == format => {
                            println!("{name}: {format:?}: {writer}: no twin, refused");
                            continue;
                        }
                        (alias, other) => {
                            let alias = alias.map(|a| a.form);
                            panic!("{name}: {format:?}: {writer}, a twin {alias:?}: {other:?}")
                        }
                    }
                    let mut stored = vec![0; WIDTH as usize * 4];
                    let region = Region {
                        origin: [0; 3],
                        size: [WIDTH, 1, 1],
                    };
                    let pitch = u64::from(WIDTH) * 4;
                    (texture.get_bytes(&mut stored, pitch, pitch, region, 0, 0))
                        .unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"));
                    for (i, value) in taken.iter().enumerate() {
                        for (channel, &byte) in order.iter().enumerate() {
                            let want = code(value[channel], channel == 3);
                            let got = f64::from(stored[i * 4 + byte]);
                            assert!(
                                (got - want).abs() <= 1.0,
                                "{name}: {format:?}: {writer}: texel {i} channel {channel}: \
                                 {value:?} stored {got}, the encode {want}"
                            );
                            off = off.max((got - want).abs());
                        }
                    }
                }
                // The plain texture draws through the state's own content.
                (draw(
                    &device,
                    (&state, fragment.is_some()),
                    &unorm,
                    &values,
                    &width,
                ))
                .unwrap_or_else(|error| panic!("{name}: RGBA8Unorm: {writer}: {error}"));
                assert!(
                    (state.precision_notes()).contains(&PrecisionNote::DevicePackConversion),
                    "{name}: {writer}: the note"
                );
                let makes = at_encode() - made;
                assert_eq!(
                    makes,
                    forms.len() as u64,
                    "{name}: {writer}: one variant made for each twin's choice, kept"
                );
                if twins > 0 {
                    println!(
                        "{name}: {writer}: drawn through the render state's sRGB variant onto \
                         {twins} twins ({makes} make at encode), every code within {off} of the \
                         MSL encode"
                    );
                }
            }
        });
    }

    /// The draw fixture's library with its vertex writer returning the cover's position beside its
    /// write, or None where `llvm-as` is missing.
    fn covering_writer() -> Option<Library> {
        let path = engine_dir().join("fpv_srgb_draw_storage.ll");
        let mut text = std::fs::read_to_string(path).expect("the fixture");
        for (from, to) in [
            (
                "define void @fpv_srgb_vertex_write(",
                "define <{ <4 x float> }> @fpv_srgb_vertex_write(",
            ),
            (
                "  ret void\n",
                "  %13 = shl i32 %0, 2
  %14 = and i32 %13, 4
  %15 = tail call fast float @air.convert.f.f32.u.i32(i32 %14) #4
  %16 = insertelement <4 x float> <float undef, float undef, float 0.0, float 1.0>, \
                 float %15, i64 0
  %17 = shl i32 %0, 1
  %18 = and i32 %17, 4
  %19 = tail call fast float @air.convert.f.f32.u.i32(i32 %18) #4
  %20 = insertelement <4 x float> %16, float %19, i64 1
  %21 = fadd fast <4 x float> %20, <float -1.0, float -1.0, float 0.0, float 0.0>
  %22 = insertvalue <{ <4 x float> }> undef, <4 x float> %21, 0
  ret <{ <4 x float> }> %22\n",
            ),
            (
                "!{ptr @fpv_srgb_vertex_write, !15, !16}",
                "!{ptr @fpv_srgb_vertex_write, !10, !16}",
            ),
        ] {
            assert_eq!(text.matches(from).count(), 1, "{from}");
            text = text.replace(from, to);
        }
        match llvm_assemble_text(&text) {
            Ok(bitcode) => Some(Library::from_air(&bitcode).expect("the library")),
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                None
            }
            Err(error) => panic!("the covering writer: {error:?}"),
        }
    }

    /// A draw whose vertex function writes a texture held through its storage alias, and whose
    /// fragment function pushes fields of its own: the variant's vertex function pushes more than
    /// the state's own does, and the fragment function's fields go past them. The vertices' texels
    /// hold the encode of their values, and the fragments', of an `RGBA8Unorm` texture, theirs.
    #[test]
    fn every_device_draws_a_vertex_write_of_a_twin_before_a_fragment_function_that_pushes() {
        let Some(library) = covering_writer() else {
            return;
        };
        each_device(Label::SrgbDrawPushes, |name, _, device| {
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let srgb = texture(name, &device, PixelFormat::RGBA8UnormSRGB, 1);
            let unorm = texture(name, &device, PixelFormat::RGBA8Unorm, 2);
            if srgb.alias().is_none() {
                println!("SKIPPED: srgb_draw_pushes: {name}: a texture without its twin");
                return;
            }
            let writers = ("fpv_srgb_vertex_write", Some("fpv_srgb_fragment_write"));
            let state = render_state(name, &device, &library, writers);
            let mut buffers = Buffers::new(&device);
            let width = buffers.of(&device, &WIDTH.to_le_bytes());
            let (bytes, taken) = written(writers.0);
            let values = buffers.of(&device, &bytes);
            let mut td =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, WIDTH, 1);
            td.usage = TextureUsage::RENDER_TARGET;
            td.storage_mode = StorageMode::Private;
            let mut d = RenderPassDescriptor::default();
            d.color_attachments[0].texture =
                Some((device.new_texture_for_views(&td)).expect("an attachment"));
            d.color_attachments[0].load_action = LoadAction::Clear;
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&d)).expect("an encoder");
            let ok = |result: Result<(), Error>| {
                result.unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            ok(encoder.set_render_pipeline_state(&state));
            ok(encoder.set_vertex_texture(Some(&srgb), 0));
            ok(encoder.set_vertex_buffer(Some(&values), 0, 0));
            ok(encoder.set_vertex_buffer(Some(&width), 0, 1));
            ok(encoder.set_fragment_texture(Some(&unorm), 0));
            ok(encoder.set_fragment_buffer(Some(&values), 0, 0));
            ok(encoder.set_fragment_buffer(Some(&width), 0, 1));
            ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            for (texture, texels, encoded) in [(&srgb, 3, true), (&unorm, WIDTH as usize, false)] {
                let mut stored = vec![0; WIDTH as usize * 4];
                let region = Region {
                    origin: [0; 3],
                    size: [WIDTH, 1, 1],
                };
                let pitch = u64::from(WIDTH) * 4;
                ok(texture.get_bytes(&mut stored, pitch, pitch, region, 0, 0));
                for (i, value) in taken.iter().enumerate().take(texels) {
                    for (channel, &v) in value.iter().enumerate() {
                        let want = code(v, channel == 3 || !encoded);
                        let got = f64::from(stored[i * 4 + channel]);
                        assert!(
                            (got - want).abs() <= 1.0,
                            "{name}: encoded {encoded}: texel {i} channel {channel}: {v} stored \
                             {got}, want {want}"
                        );
                    }
                }
            }
            println!("{name}: a vertex function's twin written before a fragment that pushes");
        });
    }

    #[test]
    fn every_device_keeps_a_render_states_srgb_variant_in_the_bounded_map_of_contents() {
        let Some(library) = fixture("fpv_srgb_draw_storage") else {
            return;
        };
        each_device(Label::SrgbDrawVariants, |name, _, device| {
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 3))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let [rgba, bgra] =
                [0, 1].map(|at| texture(name, &device, FORMATS[at].0, 1 + at as u32));
            if !(rgba.alias().is_some() && bgra.alias().is_some()) {
                println!("{name}: a texture without its twin; nothing to keep");
                return;
            }
            let unorm = texture(name, &device, PixelFormat::RGBA8Unorm, 3);
            device.core().kernels.set_cap(2);
            let counters = device.counters();
            let entries = || counters.gauges().kernel_entries;
            let at_encode = || counters.metrics().translations_at_encode;
            let nanos = || counters.metrics().translation_nanos;
            let mut buffers = Buffers::new(&device);
            let width = buffers.of(&device, &WIDTH.to_le_bytes());
            let values = buffers.of(&device, &written("fpv_srgb_fragment_write").0);
            let fragment = |writer| ("fpv_srgb_cover", Some(writer));
            let begun = nanos();
            let float = render_state(name, &device, &library, fragment("fpv_srgb_fragment_write"));
            let plain = nanos() - begun;
            let run = |state: &RenderPipelineState, texture: &Texture| {
                (draw(&device, (state, true), texture, &values, &width))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
            };
            let (begun, encoded) = (nanos(), at_encode());
            run(&float, &rgba);
            let variant = nanos() - begun;
            assert_eq!(at_encode() - encoded, 1, "{name}: one make at encode");
            run(&float, &rgba);
            run(&float, &unorm);
            assert_eq!(at_encode() - encoded, 1, "{name}: a reuse makes nothing");
            assert_eq!(entries(), 2, "{name}: the state's content and its variant");
            // The half writer's content and its variant fill the map past its cap: the float
            // writer's content goes, then its variant.
            let half = render_state(
                name,
                &device,
                &library,
                fragment("fpv_srgb_fragment_write_half"),
            );
            run(&half, &rgba);
            assert_eq!(at_encode() - encoded, 2, "{name}: the half variant made");
            assert_eq!(entries(), 2, "{name}: the map holds its cap");
            run(&float, &rgba);
            assert_eq!(
                at_encode() - encoded,
                2,
                "{name}: a variant the map forgot and its state keeps made at no draw"
            );
            // A new state of the writer, the first gone, keeps none: the variant the map forgot
            // is made again.
            drop(float);
            let again = render_state(name, &device, &library, fragment("fpv_srgb_fragment_write"));
            run(&again, &rgba);
            assert_eq!(
                at_encode() - encoded,
                3,
                "{name}: a variant neither the map nor a state keeps made again"
            );
            assert_eq!(entries(), 2, "{name}: the map holds its cap");
            drop((again, half, rgba, bgra, unorm));
            println!(
                "{name}: one sRGB variant a render state, kept in a map of 2 filled past its cap \
                 and by its state, one neither keeps made again at its next draw; \
                 fpv_srgb_fragment_write's state took {plain} ns of translation, its sRGB variant \
                 {variant} ns"
            );
        });
    }
}
