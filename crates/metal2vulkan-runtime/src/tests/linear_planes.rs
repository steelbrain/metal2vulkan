//! Surface planes that render as linear colour attachments alone, under a device cfg, on every
//! device of the cfg's kind that exports the opaque handle: a surface of two `RGBA8Unorm` planes is
//! marked exactly where it lies in place and the device's linear tiling of the format lacks the
//! colour attachment feature, so it renders through `LINEAR_COLOR_ATTACHMENT_NV`, and the device
//! then enabled `VK_NV_linear_color_attachment`. On every device a draw into one plane, cut by a
//! scissor, and a clear of both planes as two colour attachments of one pass render, each texel
//! read back through a blit and compared. A plane beside another colour attachment, a draw into a
//! plane beside a depth attachment, and a multisample attachment resolving into a plane render too,
//! compared: a marked plane through its stand-in, an optimal image of the runtime's
//! (`crate::pass`), each copy between them counted, and a plane not marked in place, with no copy.
//! Eight such passes over one plane make one stand-in, freed with the plane. Every device test runs
//! under the validation layer, which fails it on any message. `llvm-as` assembles the draw's
//! fixture (`examples/runtime_examples.ll`).
//!
//! The census: a one-plane surface of each of 16 plane formats at four usages (shader read, with
//! render target, with shader write, with both), in each handle the device exports. A plane in
//! place is an image with the colour attachment usage whatever its uses, so it lies in place only
//! where its tiling renders it through a feature Vulkan defines for that image: the colour
//! attachment feature in the tiling's own features (`LINEAR`'s for an opaque handle, the
//! `DRM_FORMAT_MOD_LINEAR` modifier's for a dma-buf, each read by the test itself), or
//! `LINEAR_COLOR_ATTACHMENT_NV` in an opaque handle's `LINEAR` tiling on a device that enabled
//! `linearColorAttachment`. Each format's two bits and each handle's count of forms are printed.
//!
//! A guest's pass, from a recording's refused descriptor: a view of the luma plane of an exported
//! 1920x1080 two-plane surface as colour 0 beside an ordinary chroma texture as colour 1, one
//! draw writing both, renders on every device, both read back and compared: where the luma plane
//! is marked, through its stand-in, copied in and out, 1920 x 1080 bytes each way.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod on_device {
    use crate::tests::command::on_device::ran;
    use crate::tests::command::on_device::{each_device, each_device_and_without, within, Without};
    use crate::tests::draw::on_device::{
        descriptor, examples, state, vertices, Buffers, CONSTEXPR,
    };
    use crate::tests::layouts::{followed, named, Recording};
    use crate::tests::skips::skipped;
    use crate::tests::surface::on_device::{exports_for, OPAQUE};
    use crate::texture::TextureObject;
    use crate::{
        AttachmentReadCause, BarrierScope, BufferLayout, ClearColor, ColorAttachmentDescriptor,
        CommandQueue, CompareFunction, DepthStencilDescriptor, Device, DrawKind, Error,
        ExportHandle, FunctionDescriptor, Gap, IndexClass, Library, LoadAction, MemoryClass,
        PixelFormat, PlaneSpec, PrimitiveType, RenderCommandEncoder, RenderPassDescriptor,
        RenderPipelineDescriptor, Resource, ScissorRect, StageSource, StorageMode, StoreAction,
        SurfaceForm, SurfaceSpec, Texture, TextureDescriptor, TexturePlace, TextureType,
        TextureUsage,
    };
    use ash::vk;
    use metal2vulkan_devtools::llvm_assemble_text;

    /// The planes' side.
    const SIDE: u32 = 64;
    /// The draw's scissor, from the origin, each side.
    const DRAWN: u32 = 32;

    const RED: [u8; 4] = [255, 0, 0, 255];
    const GREEN: [u8; 4] = [0, 255, 0, 255];
    const BLUE: [u8; 4] = [0, 0, 255, 255];

    fn clear(texel: [u8; 4]) -> ClearColor {
        let [r, g, b, a] = texel.map(|c| f64::from(c) / 255.0);
        ClearColor::new(r, g, b, a)
    }

    /// A Private render target of `format`, `SIDE` a side, of `samples`, with no index of its
    /// own: the test renders into it and reads it through a blit, and no shader reaches it.
    fn texture(device: &Device, format: PixelFormat, samples: u32) -> Texture {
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

    /// `texture`'s texels, read through a blit into a Shared buffer.
    fn read(name: &str, device: &Device, queue: &CommandQueue, texture: &Texture) -> Vec<u8> {
        let len = u64::from(SIDE * SIDE * 4);
        let block = (device.take_block(MemoryClass::Shared, len)).expect("a block");
        let buffer = (device.new_buffer(block.id, 0, len, None)).expect("a buffer");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
        let layout = BufferLayout {
            offset: 0,
            bytes_per_row: u64::from(SIDE * 4),
            bytes_per_image: 0,
        };
        (encoder.copy_from_texture_to_buffer(
            texture,
            TexturePlace::default(),
            [SIDE, SIDE, 1],
            &buffer,
            layout,
        ))
        .unwrap_or_else(|error| panic!("{name}: the read: {error}"));
        encoder.end_encoding();
        ran(name, &command_buffer);
        let contents = buffer.contents().expect("Shared");
        // SAFETY: the buffer's bytes, which no pending command reaches.
        unsafe { std::slice::from_raw_parts(contents.as_ptr(), len as usize) }.to_vec()
    }

    /// Asserts each texel of `got` is `want(x, y)`, naming how many differ and the first.
    fn texels_are(name: &str, what: &str, got: &[u8], want: impl Fn(u32, u32) -> [u8; 4]) {
        let wrong: Vec<(u32, u32)> = (0..SIDE)
            .flat_map(|y| (0..SIDE).map(move |x| (x, y)))
            .filter(|&(x, y)| {
                let at = ((y * SIDE + x) * 4) as usize;
                got[at..at + 4] != want(x, y)
            })
            .collect();
        if let Some(&(x, y)) = wrong.first() {
            let at = ((y * SIDE + x) * 4) as usize;
            panic!(
                "{name}: {what}: {} of {} texels differ, the first at ({x}, {y}): {:?}, not {:?}",
                wrong.len(),
                SIDE * SIDE,
                &got[at..at + 4],
                want(x, y)
            );
        }
    }

    /// Begins `pass`, `what`, and ends it at once.
    fn begin(name: &str, what: &str, queue: &CommandQueue, pass: &RenderPassDescriptor) {
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let encoder = (command_buffer.render_command_encoder(pass))
            .unwrap_or_else(|error| panic!("{name}: {what}: {error}"));
        encoder.end_encoding();
        ran(name, &command_buffer);
    }

    /// The device's plane copies so far: into stand-ins and their bytes, out of them and theirs.
    fn plane_copies(device: &Device) -> [u64; 4] {
        let m = device.counters().metrics();
        [
            m.plane_copies_in,
            m.plane_copy_in_bytes,
            m.plane_copies_out,
            m.plane_copy_out_bytes,
        ]
    }

    /// Asserts the plane copies since `before`: where the plane is `marked`, `copies` in and out,
    /// each of `bytes`; else none, the plane rendered in place. Printed.
    fn copied(
        name: &str,
        what: &str,
        device: &Device,
        before: [u64; 4],
        marked: bool,
        copies: [u64; 2],
        bytes: u64,
    ) {
        let now = plane_copies(device);
        let got: [u64; 4] = std::array::from_fn(|at| now[at] - before[at]);
        let [into, out] = copies.map(|c| c * u64::from(marked));
        let want = [into, into * bytes, out, out * bytes];
        assert_eq!(
            got, want,
            "{name}: {what}, marked {marked}: plane copies in, bytes, out, bytes"
        );
        println!(
            "linear planes: {name}: {what}, marked {marked}: plane copies in {} ({} bytes), out {} \
             ({} bytes)",
            got[0], got[1], got[2], got[3]
        );
    }

    /// The census's plane formats.
    const FORMATS: [PixelFormat; 16] = [
        PixelFormat::R8Unorm,
        PixelFormat::RG8Unorm,
        PixelFormat::R16Unorm,
        PixelFormat::RG16Unorm,
        PixelFormat::R16Float,
        PixelFormat::RG16Float,
        PixelFormat::R32Float,
        PixelFormat::BGRA8Unorm,
        PixelFormat::BGRA8UnormSRGB,
        PixelFormat::RGBA8Unorm,
        PixelFormat::RGBA8UnormSRGB,
        PixelFormat::RGB10A2Unorm,
        PixelFormat::BGR10A2Unorm,
        PixelFormat::RGBA16Float,
        PixelFormat::RGBA16Unorm,
        PixelFormat::RGBA32Float,
    ];

    /// The census's plane usages.
    const USAGES: [(&str, TextureUsage); 4] = [
        ("read", TextureUsage::SHADER_READ),
        (
            "read+rt",
            TextureUsage::SHADER_READ.union(TextureUsage::RENDER_TARGET),
        ),
        (
            "read+write",
            TextureUsage::SHADER_READ.union(TextureUsage::SHADER_WRITE),
        ),
        (
            "read+write+rt",
            TextureUsage::SHADER_READ
                .union(TextureUsage::SHADER_WRITE)
                .union(TextureUsage::RENDER_TARGET),
        ),
    ];

    /// The format features of `format` in the tiling of `handle`'s planes: `LINEAR`'s for an
    /// opaque handle, the `DRM_FORMAT_MOD_LINEAR` modifier's for a dma-buf; `None` where the device
    /// lists no such modifier for the format, or enabled no modifier extension.
    fn own_features(
        device: &Device,
        handle: ExportHandle,
        format: vk::Format,
    ) -> Option<vk::FormatFeatureFlags2> {
        let core = device.core();
        if handle != ExportHandle::DmaBuf {
            return Some(core.format_features(format).0);
        }
        if !core.exports.modifiers {
            return None;
        }
        let (instance, physical) = (core.instance.vk(), core.physical);
        let mut count = vk::DrmFormatModifierPropertiesList2EXT::default();
        let mut properties = vk::FormatProperties2::default().push_next(&mut count);
        // SAFETY: the physical device is the instance's, of Vulkan 1.3, and lists the modifier
        // extension, which the device enabled.
        unsafe {
            instance.get_physical_device_format_properties2(physical, format, &mut properties)
        };
        let mut entries = vec![
            vk::DrmFormatModifierProperties2EXT::default();
            count.drm_format_modifier_count as usize
        ];
        let written = {
            let mut list = vk::DrmFormatModifierPropertiesList2EXT::default()
                .drm_format_modifier_properties(&mut entries);
            let mut properties = vk::FormatProperties2::default().push_next(&mut list);
            // SAFETY: as above; `entries` holds the count the device answered.
            unsafe {
                instance.get_physical_device_format_properties2(physical, format, &mut properties)
            };
            list.drm_format_modifier_count as usize
        };
        (entries.iter().take(written))
            .find(|entry| entry.drm_format_modifier == 0)
            .map(|entry| entry.drm_format_modifier_tiling_features)
    }

    #[test]
    fn every_plane_in_place_renders_through_a_feature_its_tiling_defines() {
        type F = vk::FormatFeatureFlags2;
        each_device(|name, _, device| {
            let core = device.core();
            let enabled =
                (core.capabilities.features.linear_attachment).linear_color_attachment == vk::TRUE;
            println!("plane census: {name}: linearColorAttachment enabled {enabled}");
            for handle in [OPAQUE, ExportHandle::DmaBuf] {
                if !exports_for(name, &device, "a plane as", handle) {
                    continue;
                }
                let (pitch_multiple, start_multiple) = match handle {
                    ExportHandle::DmaBuf => (256, 256),
                    _ => (4, 1),
                };
                let mut forms = std::collections::BTreeMap::<String, u32>::new();
                for format in FORMATS {
                    let mut d = TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
                    let plan = match device.plane_plan(&d) {
                        Ok(plan) => plan,
                        Err(error) => {
                            println!("plane census: {name}: {handle:?} {format:?}: {error}");
                            continue;
                        }
                    };
                    let own = own_features(&device, handle, plan.format);
                    let plain = own.is_some_and(|f| f.contains(F::COLOR_ATTACHMENT));
                    let nv = own.is_some_and(|f| f.contains(F::LINEAR_COLOR_ATTACHMENT_NV));
                    let linear = handle != ExportHandle::DmaBuf && enabled && nv;
                    let own = own.map_or("none".to_owned(), |f| format!("{:#x}", f.as_raw()));
                    let mut line = format!(
                        "plane census: {name}: {handle:?} {format:?}: own features {own}: colour \
                         attachment {plain}, linear colour attachment {nv};"
                    );
                    for (label, usage) in USAGES {
                        d.usage = usage;
                        let planes = [PlaneSpec {
                            descriptor: d,
                            index: None,
                            rows_below: 0,
                        }];
                        let spec = SurfaceSpec {
                            handle,
                            pitch_multiple,
                            start_multiple,
                            planes: &planes,
                            modifiers: &[],
                        };
                        let form = match device.new_exported_surface(&spec) {
                            Ok((surface, export)) => {
                                (surface.wait_until_ready())
                                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                                assert!(
                                    export.form != SurfaceForm::InPlace || plain || linear,
                                    "{name}: {handle:?} {format:?} {label} in place, its tiling's \
                                     features {own}, linearColorAttachment {enabled}"
                                );
                                format!("{:?}", export.form)
                            }
                            Err(error) => format!("refused ({error})"),
                        };
                        line += &format!(" {label} {form};");
                        *forms.entry(form).or_default() += 1;
                    }
                    println!("{line}");
                }
                println!("plane census: {name}: {handle:?}: {forms:?}");
            }
        });
    }

    /// The two-plane `RGBA8Unorm` surface in the opaque handle, its marking printed: `None` where
    /// the device does not export the handle.
    fn rgba_surface(name: &str, device: &Device) -> Option<(crate::Surface, bool)> {
        surface_at(name, device, None)
    }

    /// [`rgba_surface`], its first plane at `index` of the device's texture array.
    fn surface_at(
        name: &str,
        device: &Device,
        index: Option<u32>,
    ) -> Option<(crate::Surface, bool)> {
        if !device.core().exports.offers(OPAQUE) {
            skipped(name, format_args!("{OPAQUE:?} not exported"));
            return None;
        }
        let specs = [index, None].map(|index| {
            let mut descriptor =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, SIDE, SIDE);
            descriptor.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
            PlaneSpec {
                descriptor,
                index,
                rows_below: 0,
            }
        });
        let spec = SurfaceSpec {
            handle: OPAQUE,
            pitch_multiple: 4,
            start_multiple: 1,
            planes: &specs,
            modifiers: &[],
        };
        let (surface, export) = (device.new_exported_surface(&spec))
            .unwrap_or_else(|error| panic!("{name}: the surface: {error}"));
        let (linear, _) = device.core().format_features(vk::Format::R8G8B8A8_UNORM);
        let plain = linear.contains(vk::FormatFeatureFlags2::COLOR_ATTACHMENT);
        let nv = linear.contains(vk::FormatFeatureFlags2::LINEAR_COLOR_ATTACHMENT_NV);
        let enabled = (device.extensions().iter())
            .any(|n| n.as_c_str() == ash::nv::linear_color_attachment::NAME);
        let marked = export.form == SurfaceForm::InPlace && !plain;
        println!(
            "linear planes: {name}: form {:?}; linear RGBA8 features {:#x}: colour attachment \
             {plain}, linear colour attachment {nv}; VK_NV_linear_color_attachment enabled \
             {enabled}; marked {marked}",
            export.form,
            linear.as_raw()
        );
        assert!(
            !marked || (nv && enabled),
            "{name}: a marked plane's device"
        );
        Some((surface, marked))
    }

    /// The pass that clears `plane` alone to `texel`, stored.
    fn plane_pass(plane: &Texture, texel: [u8; 4]) -> RenderPassDescriptor {
        let mut pass = RenderPassDescriptor::default();
        let c = &mut pass.color_attachments[0];
        c.texture = Some(plane.clone());
        c.load_action = LoadAction::Clear;
        c.store_action = StoreAction::Store;
        c.clear_color = clear(texel);
        pass
    }

    /// Where the resolve needs a stand-in, the pass copies the single-sample image alone.
    #[test]
    fn a_transient_resolve_into_a_plane_stores_the_resolve_and_discards_the_samples() {
        use crate::render_pass::log_begins;
        use crate::tests::transient_resolve::each;

        let library = examples();
        let format = PixelFormat::RGBA8Unorm;
        let mut pipeline = descriptor(&library, "colored_fragment", format);
        pipeline.raster_sample_count = 4;
        each(|name, device| {
            let Some((surface, marked)) = rgba_surface(name, &device) else {
                return;
            };
            let plane = &surface.planes()[0];
            let queue = device.new_command_queue(4).unwrap();
            let mut td = TextureDescriptor::new(TextureType::Type2DMultisample, format, SIDE, SIDE);
            td.sample_count = 4;
            td.usage = TextureUsage::RENDER_TARGET;
            td.storage_mode = StorageMode::Memoryless;
            let samples = device.new_texture_for_views(&td).unwrap();
            let mut pass = plane_pass(&samples, RED);
            let c = &mut pass.color_attachments[0];
            c.store_action = StoreAction::MultisampleResolve;
            c.resolve_texture = Some(plane.clone());

            let state = state(name, &device, &pipeline);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let before = plane_copies(&device);
            let cmd = queue.command_buffer().unwrap();
            log_begins();
            let mut encoder = cmd.render_command_encoder(&pass).unwrap();
            encoder.set_render_pipeline_state(&state).unwrap();
            encoder.set_vertex_buffer(Some(&positions), 0, 0).unwrap();
            encoder.set_vertex_buffer(Some(&colors), 0, 1).unwrap();
            encoder
                .draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                .unwrap();
            encoder.end_encoding();
            let begins = device.core().render_passes.begins();
            ran(name, &cmd);
            let what = "a transient colour resolved into a plane";
            copied(
                name,
                what,
                &device,
                before,
                marked,
                [0, 1],
                u64::from(SIDE * SIDE * 4),
            );
            texels_are(name, what, &read(name, &device, &queue, plane), |_, y| {
                if y < SIDE / 2 {
                    GREEN
                } else {
                    RED
                }
            });
            assert_eq!(
                begins,
                ["secondary clear/discard any/store"],
                "{name}: marked {marked}"
            );
        });
    }

    /// Every pass shape over a plane of the two-plane `RGBA8Unorm` surface renders, each texel
    /// read back through a blit and compared: a draw into one plane alone, cut by a scissor; a
    /// clear of both planes as two colour attachments of one pass; a clear of a plane beside
    /// another colour attachment, that one compared too; and a multisample attachment resolving
    /// into a plane. A marked plane renders in the first two in place, no plane copy counted, and
    /// in the other two through its stand-in (`crate::pass`), its copy out of the whole plane
    /// counted; a plane not marked renders in place in all four, no plane copy counted. A draw
    /// beside a depth attachment is `every_device_draws_into_a_plane_beside_a_depth_attachment`'s.
    #[test]
    fn every_device_renders_a_plane_in_every_pass_shape() {
        let library = examples();
        let d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device(|name, _, device| {
            let Some((surface, marked)) = rgba_surface(name, &device) else {
                return;
            };
            let queue = device.new_command_queue(4).expect("a queue");
            let [one, two] = [&surface.planes()[0], &surface.planes()[1]];

            // A draw into one plane alone: cleared red, a quarter drawn blue.
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let pass = plane_pass(one, RED);
            let before = plane_copies(&device);
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass))
                .unwrap_or_else(|error| panic!("{name}: one plane: {error}"));
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            draw(encoder.set_render_pipeline_state(&state));
            draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            encoder.set_scissor_rect(ScissorRect {
                x: 0,
                y: 0,
                width: u64::from(DRAWN),
                height: u64::from(DRAWN),
            });
            // The fixture's second triangle covers the whole of clip space, in blue.
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            encoder.end_encoding();
            assert!(command_buffer.orders_memory(), "{name}: a plane's bytes");
            ran(name, &command_buffer);
            copied(name, "one plane drawn", &device, before, marked, [0, 0], 0);
            let quarter = |x: u32, y: u32| match x < DRAWN && y < DRAWN {
                true => BLUE,
                false => RED,
            };
            texels_are(
                name,
                "one plane drawn",
                &read(name, &device, &queue, one),
                quarter,
            );
            println!("linear planes: {name}: a draw into one plane renders, exact");

            // Both planes of the picture as two colour attachments of one pass.
            let mut pass = RenderPassDescriptor::default();
            for (at, (plane, texel)) in [(one, GREEN), (two, BLUE)].into_iter().enumerate() {
                let c = &mut pass.color_attachments[at];
                c.texture = Some(plane.clone());
                c.load_action = LoadAction::Clear;
                c.store_action = StoreAction::Store;
                c.clear_color = clear(texel);
            }
            let before = plane_copies(&device);
            begin(name, "two planes", &queue, &pass);
            copied(name, "two planes", &device, before, marked, [0, 0], 0);
            texels_are(
                name,
                "plane 0 of two",
                &read(name, &device, &queue, one),
                |_, _| GREEN,
            );
            texels_are(
                name,
                "plane 1 of two",
                &read(name, &device, &queue, two),
                |_, _| BLUE,
            );
            println!("linear planes: {name}: both planes in one pass render, exact");

            // A plane cleared red beside another colour attachment cleared green, and a
            // multisample attachment cleared red resolving into the plane.
            let other = texture(&device, PixelFormat::RGBA8Unorm, 1);
            let samples = texture(&device, PixelFormat::RGBA8Unorm, 4);
            let mut beside = plane_pass(one, RED);
            let c = &mut beside.color_attachments[1];
            c.texture = Some(other.clone());
            c.load_action = LoadAction::Clear;
            c.store_action = StoreAction::Store;
            c.clear_color = clear(GREEN);
            let mut resolved = RenderPassDescriptor::default();
            let c = &mut resolved.color_attachments[0];
            c.texture = Some(samples.clone());
            c.load_action = LoadAction::Clear;
            c.store_action = StoreAction::MultisampleResolve;
            c.clear_color = clear(RED);
            c.resolve_texture = Some(one.clone());
            for (shape, pass) in [
                ("beside another colour", beside),
                ("resolved into", resolved),
            ] {
                // The plane starts green, so a pass that renders leaves red. The pass clears the
                // plane, so a marked one's stand-in is copied out alone.
                begin(name, "the plane alone", &queue, &plane_pass(one, GREEN));
                let before = plane_copies(&device);
                begin(name, shape, &queue, &pass);
                let bytes = u64::from(SIDE * SIDE * 4);
                copied(name, shape, &device, before, marked, [0, 1], bytes);
                texels_are(name, shape, &read(name, &device, &queue, one), |_, _| RED);
                println!("linear planes: {name}: a plane {shape}, marked {marked}: renders, exact");
            }
            texels_are(
                name,
                "the colour beside the plane",
                &read(name, &device, &queue, &other),
                |_, _| GREEN,
            );
        });
    }

    /// A pass over a plane that ends with no draw begins its rendering only where it owes one
    /// (`Metrics::renderings_not_begun` counts the others), once, and ends none inside it
    /// (`Metrics::rendering_interrupts`), a marked plane in a mixed pass through its stand-in.
    /// Over the plane cleared green beside another colour cleared blue: a pass that loads both
    /// and stores them begins none, both kept; one that clears the plane red beside the other
    /// loaded begins one, the plane red; and a multisample attachment clearing blue and
    /// resolving into the plane begins one, the plane blue. Each texel is read back.
    #[test]
    fn every_device_renders_a_plane_pass_with_no_draw_only_where_it_owes_one() {
        each_device(|name, _, device| {
            let Some((surface, marked)) = rgba_surface(name, &device) else {
                return;
            };
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            let one = &surface.planes()[0];
            let other = texture(&device, PixelFormat::RGBA8Unorm, 1);
            let samples = texture(&device, PixelFormat::RGBA8Unorm, 4);
            begin(name, "the plane alone", &queue, &plane_pass(one, GREEN));
            begin(name, "the other alone", &queue, &plane_pass(&other, BLUE));
            let mut kept = plane_pass(one, GREEN);
            kept.color_attachments[0].load_action = LoadAction::Load;
            let c = &mut kept.color_attachments[1];
            c.texture = Some(other.clone());
            c.load_action = LoadAction::Load;
            c.store_action = StoreAction::Store;
            let mut cleared = kept.clone();
            cleared.color_attachments[0].load_action = LoadAction::Clear;
            cleared.color_attachments[0].clear_color = clear(RED);
            let mut resolved = RenderPassDescriptor::default();
            let c = &mut resolved.color_attachments[0];
            c.texture = Some(samples.clone());
            c.load_action = LoadAction::Clear;
            c.store_action = StoreAction::MultisampleResolve;
            c.clear_color = clear(BLUE);
            c.resolve_texture = Some(one.clone());
            for (what, pass, not_begun, texel) in [
                ("a plane and a colour loaded", &kept, 1, GREEN),
                ("a plane cleared beside a colour loaded", &cleared, 0, RED),
                (
                    "a multisample colour resolved into the plane",
                    &resolved,
                    0,
                    BLUE,
                ),
            ] {
                let before = counters.metrics();
                begin(name, what, &queue, pass);
                let after = counters.metrics();
                assert_eq!(
                    [
                        after.renderings_not_begun - before.renderings_not_begun,
                        after.rendering_interrupts - before.rendering_interrupts,
                    ],
                    [not_begun, 0],
                    "{name}: {what}, no draw, marked {marked}: renderings not begun, and ended \
                     inside the encoder"
                );
                texels_are(name, what, &read(name, &device, &queue, one), |_, _| texel);
                println!("linear planes: {name}: {what}, no draw, marked {marked}: exact");
            }
            texels_are(
                name,
                "the colour beside the plane",
                &read(name, &device, &queue, &other),
                |_, _| BLUE,
            );
        });
    }

    /// The stand-ins' bound: one for each format of a marked plane that a pass mixing it renders,
    /// made at the first such pass and freed with the plane. Eight passes of a plane beside
    /// another colour attachment, each clearing the plane to its own value, read back and
    /// compared, make one stand-in on a device that marks the plane, its eight copies out counted,
    /// and none on a device that does not; without the attachment feedback loop they make one
    /// framebuffer, of the stand-in's view or the plane's, which the device keeps for the seven
    /// after it. Once the surface drops the stand-in is freed, its gauges back to zero, and
    /// `each_device` checks every gauge is zero at the device's drop.
    #[test]
    fn every_device_keeps_one_stand_in_for_a_plane_until_the_plane_drops() {
        each_device_and_without(Without::FeedbackLoop, |name, _, device| {
            let Some((surface, marked)) = rgba_surface(name, &device) else {
                return;
            };
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            let gauges = || {
                let g = counters.gauges();
                [g.plane_stand_ins, g.plane_stand_in_bytes]
            };
            assert_eq!(gauges(), [0, 0], "{name}: stand-ins before a mixed pass");
            let other = texture(&device, PixelFormat::RGBA8Unorm, 1);
            let plane = &surface.planes()[0];
            let bytes = u64::from(SIDE * SIDE * 4);
            let before = plane_copies(&device);
            let framed = || crate::render_pass::FRAMEBUFFERS_MADE.with(std::cell::Cell::get);
            let framebuffers = framed();
            for at in 0..8u8 {
                let texel = [at * 32, 255 - at * 32, at, 255];
                let mut pass = plane_pass(plane, texel);
                let c = &mut pass.color_attachments[1];
                c.texture = Some(other.clone());
                c.load_action = LoadAction::Clear;
                c.store_action = StoreAction::Store;
                c.clear_color = clear(GREEN);
                begin(name, "a plane beside another colour", &queue, &pass);
                let got = read(name, &device, &queue, plane);
                texels_are(name, "the plane", &got, |_, _| texel);
                let [made, held] = gauges();
                assert!(
                    made == u64::from(marked) && (made == 0) == (held == 0),
                    "{name}: pass {at}, marked {marked}: {made} stand-ins of {held} bytes"
                );
            }
            let what = "eight passes beside another colour";
            copied(name, what, &device, before, marked, [0, 8], bytes);
            assert_eq!(
                framed() - framebuffers,
                u64::from(!device.core().capabilities.feedback_loop),
                "{name}: {what}, marked {marked}: framebuffers made"
            );
            let [made, held] = gauges();
            println!(
                "linear planes: {name}: {what}, marked {marked}: {made} stand-ins, {held} bytes"
            );
            drop(surface);
            within("the stand-in's free", || gauges() == [0, 0]);
            println!("linear planes: {name}: the plane dropped, its stand-in freed");
        });
    }

    /// A draw into a plane of the two-plane `RGBA8Unorm` surface beside a depth attachment, under
    /// a depth test that passes and writes: the plane, loaded green, reads blue everywhere the
    /// fixture's whole-clip-space triangle drew, each texel compared. An RTX 3090 lost the device
    /// rendering a marked plane, a linear colour attachment, beside a depth attachment; a marked
    /// plane renders in such a pass through its stand-in, an optimal image (`crate::pass`).
    #[test]
    fn every_device_draws_into_a_plane_beside_a_depth_attachment() {
        let library = examples();
        let mut d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        d.depth_format = Some(PixelFormat::Depth32Float);
        each_device(|name, _, device| {
            let Some((surface, marked)) = rgba_surface(name, &device) else {
                return;
            };
            let queue = device.new_command_queue(4).expect("a queue");
            let plane = &surface.planes()[0];
            begin(name, "the plane alone", &queue, &plane_pass(plane, GREEN));
            let state = state(name, &device, &d);
            let mut tests = DepthStencilDescriptor::default();
            tests.depth_compare_function = CompareFunction::Less;
            tests.depth_write_enabled = true;
            let tests = device.new_depth_stencil_state(&tests);
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let depth = texture(&device, PixelFormat::Depth32Float, 1);
            let mut pass = plane_pass(plane, GREEN);
            pass.color_attachments[0].load_action = LoadAction::Load;
            pass.depth_attachment.texture = Some(depth.clone());
            pass.depth_attachment.load_action = LoadAction::Clear;
            pass.depth_attachment.clear_depth = 1.0;
            let before = plane_copies(&device);
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder =
                (command_buffer.render_command_encoder(&pass)).unwrap_or_else(|error| {
                    panic!("{name}: a plane beside a depth attachment, marked {marked}: {error}")
                });
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            draw(encoder.set_render_pipeline_state(&state));
            draw(encoder.set_depth_stencil_state(Some(&tests)));
            draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            // The fixture's second triangle covers the whole of clip space, in blue, at depth 0.
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            encoder.end_encoding();
            ran(name, &command_buffer);
            // The pass loads and stores the plane: a marked one's stand-in is copied in and out.
            let what = "a plane beside a depth attachment";
            copied(
                name,
                what,
                &device,
                before,
                marked,
                [1, 1],
                u64::from(SIDE * SIDE * 4),
            );
            texels_are(
                name,
                "a plane drawn beside a depth attachment",
                &read(name, &device, &queue, plane),
                |_, _| BLUE,
            );
            println!(
                "linear planes: {name}: a draw into a plane beside a depth attachment, marked \
                 {marked}: renders, exact"
            );
        });
    }

    /// A barrier of a pass that renders the texture, between two of its draws.
    type Barrier = fn(&mut RenderCommandEncoder, &Texture) -> Result<(), Error>;

    /// No barrier and each form of one, and whether it orders a read of the texture after what the
    /// pass rendered before it: a barrier of no scope, one of a scope with render targets, or one
    /// that names the texture.
    pub(crate) const BARRIERS: [(Barrier, bool); 7] = [
        (|_, _| Ok(()), false),
        (|e, _| e.memory_barrier(), true),
        (
            |e, _| e.memory_barrier_with_scope(BarrierScope::BUFFERS | BarrierScope::TEXTURES),
            false,
        ),
        (
            |e, _| e.memory_barrier_with_scope(BarrierScope::RENDER_TARGETS),
            true,
        ),
        // The scopes add up: the second barrier, with no draw behind the first, covers the draw.
        (
            |e, _| {
                e.memory_barrier_with_scope(BarrierScope::BUFFERS)?;
                e.memory_barrier_with_scope(BarrierScope::RENDER_TARGETS)
            },
            true,
        ),
        (|e, _| e.memory_barrier_with_resources(&[]), false),
        (
            |e, texture| e.memory_barrier_with_resources(&[Resource::Texture(texture)]),
            true,
        ),
    ];

    /// A draw that reads the plane its pass renders beside a depth attachment. The plane is red
    /// over a last quarter of blue; one draw of the pass turns the first quarter white, and the
    /// next fills the second with what it samples at the plane's last rows, which no draw of the
    /// pass writes. A marked plane, whose stand-in holds what the pass renders, is read as it was
    /// before the pass, behind a memory barrier of buffers and textures too, and refused after one
    /// over render targets, or over the plane by name, that follows the first draw; any other is
    /// read in place.
    #[test]
    fn every_device_reads_a_plane_its_pass_renders_beside_a_depth_attachment() {
        const WHITE: [u8; 4] = [255; 4];
        /// A quarter of the plane's rows.
        const ROWS: u32 = SIDE / 4;
        let library = examples();
        let format = PixelFormat::RGBA8Unorm;
        let alone = descriptor(&library, "colored_fragment", format);
        let mut colored = alone.clone();
        let mut reading = descriptor(&library, "first_level_fragment", format);
        colored.depth_format = Some(PixelFormat::Depth32Float);
        reading.depth_format = Some(PixelFormat::Depth32Float);
        each_device(|name, _, device| {
            for (class, first) in [(IndexClass::Texture, 4096), (IndexClass::Sampler, 1)] {
                device.grant_indices(class, first, 4).expect("a grant");
            }
            let Some((surface, marked)) = surface_at(name, &device, Some(4096)) else {
                return;
            };
            let plane = &surface.planes()[0];
            let queue = device.new_command_queue(4).expect("a queue");
            let [alone, colored, reading] = [
                (&alone, vec![]),
                (&colored, vec![]),
                (&reading, vec![CONSTEXPR]),
            ]
            .map(|(d, samplers)| {
                (device.new_render_pipeline_state(d, |_| Ok(samplers.clone())))
                    .unwrap_or_else(|e| panic!("{name}: a pipeline: {e}"))
            });
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let depth = texture(&device, PixelFormat::Depth32Float, 1);
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            // The triangle of `vertices` from vertex `first`, over quarter `quarter` of the rows.
            let draw = |e: &mut RenderCommandEncoder, state, quarter: u32, first| {
                ok(e.set_render_pipeline_state(state));
                ok(e.set_vertex_buffer(Some(&positions), 0, 0));
                ok(e.set_vertex_buffer(Some(&colors), 0, 1));
                e.set_scissor_rect(ScissorRect {
                    x: 0,
                    y: u64::from(quarter * ROWS),
                    width: u64::from(SIDE),
                    height: u64::from(ROWS),
                });
                e.draw_primitives(PrimitiveType::Triangle, first, 3, 1, 0)
            };
            for (barrier, late) in BARRIERS {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let begun = |pass: &RenderPassDescriptor| {
                    (command_buffer.render_command_encoder(pass))
                        .unwrap_or_else(|e| panic!("{name}: a pass: {e}"))
                };
                let mut first = begun(&plane_pass(plane, RED));
                ok(draw(&mut first, &alone, 3, 3));
                first.end_encoding();
                let mut pass = plane_pass(plane, RED);
                pass.color_attachments[0].load_action = LoadAction::Load;
                pass.depth_attachment.texture = Some(depth.clone());
                pass.depth_attachment.load_action = LoadAction::Clear;
                pass.depth_attachment.clear_depth = 1.0;
                let mut encoder = begun(&pass);
                ok(draw(&mut encoder, &colored, 0, 6));
                ok(barrier(&mut encoder, plane));
                ok(encoder.set_fragment_texture(Some(plane), 0));
                let read_back = draw(&mut encoder, &reading, 1, 6);
                encoder.end_encoding();
                ran(name, &command_buffer);
                let refused = matches!(
                    read_back,
                    Err(Error::Unsupported(Gap::Draw {
                        kind: DrawKind::AttachmentRead {
                            cause: AttachmentReadCause::StandIn
                        }
                    }))
                );
                assert_eq!(refused, marked && late, "{name}: {read_back:?}");
                assert!(refused || read_back.is_ok(), "{name}: {read_back:?}");
                texels_are(
                    name,
                    "a plane its pass reads beside a depth attachment",
                    &read(name, &device, &queue, plane),
                    |_, y| match y / ROWS {
                        0 => WHITE,
                        1 if !refused => BLUE,
                        3 => BLUE,
                        _ => RED,
                    },
                );
            }
            println!("linear planes: {name}: a plane read by a draw of its pass, marked {marked}");
        });
    }

    /// `cover`, the triangle that covers clip space, and `luma_chroma`, whose fragment writes 1
    /// to render target 0 and (1, 0) to render target 1.
    const LUMA_CHROMA: &str = r#"; Owned synthetic shaders.
source_filename = "linear_planes.metal"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define <{ <4 x float>, <4 x float> }> @cover(i32 noundef %id) {
entry:
  %one = icmp eq i32 %id, 1
  %two = icmp eq i32 %id, 2
  %px = select i1 %one, float 3.000000e+00, float -1.000000e+00
  %py = select i1 %two, float 3.000000e+00, float -1.000000e+00
  %p0 = insertelement <4 x float> <float 0.000000e+00, float 0.000000e+00, float 0.000000e+00, float 1.000000e+00>, float %px, i64 0
  %p = insertelement <4 x float> %p0, float %py, i64 1
  %o0 = insertvalue <{ <4 x float>, <4 x float> }> undef, <4 x float> %p, 0
  %o = insertvalue <{ <4 x float>, <4 x float> }> %o0, <4 x float> zeroinitializer, 1
  ret <{ <4 x float>, <4 x float> }> %o
}

define <{ <4 x float>, <4 x float> }> @luma_chroma(<4 x float> %pos) {
entry:
  %o0 = insertvalue <{ <4 x float>, <4 x float> }> undef, <4 x float> <float 1.000000e+00, float 0.000000e+00, float 0.000000e+00, float 1.000000e+00>, 0
  %o = insertvalue <{ <4 x float>, <4 x float> }> %o0, <4 x float> <float 1.000000e+00, float 0.000000e+00, float 0.000000e+00, float 1.000000e+00>, 1
  ret <{ <4 x float>, <4 x float> }> %o
}

!air.vertex = !{!0}
!air.fragment = !{!6}
!air.version = !{!12}
!air.language_version = !{!13}
!0 = !{ptr @cover, !1, !4}
!1 = !{!2, !3}
!2 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!3 = !{!"air.vertex_output", !"generated(5colorDv4_f)", !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}
!4 = !{!5}
!5 = !{i32 0, !"air.vertex_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"id"}
!6 = !{ptr @luma_chroma, !7, !10}
!7 = !{!8, !9}
!8 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"luma"}
!9 = !{!"air.render_target", i32 1, i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"chroma"}
!10 = !{!11}
!11 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"pos"}
!12 = !{i32 2, i32 8, i32 0}
!13 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

    /// `texture`'s `size` texels of `texel` bytes, read through a blit into a Shared buffer.
    fn read_texels(
        name: &str,
        (device, queue): (&Device, &CommandQueue),
        texture: &Texture,
        size: [u32; 2],
        texel: u64,
    ) -> Vec<u8> {
        let row = u64::from(size[0]) * texel;
        let len = row * u64::from(size[1]);
        let block = (device.take_block(MemoryClass::Shared, len)).expect("a block");
        let buffer = (device.new_buffer(block.id, 0, len, None)).expect("a buffer");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
        let layout = BufferLayout {
            offset: 0,
            bytes_per_row: row,
            bytes_per_image: 0,
        };
        (encoder.copy_from_texture_to_buffer(
            texture,
            TexturePlace::default(),
            [size[0], size[1], 1],
            &buffer,
            layout,
        ))
        .unwrap_or_else(|error| panic!("{name}: the read: {error}"));
        encoder.end_encoding();
        ran(name, &command_buffer);
        let contents = buffer.contents().expect("Shared");
        // SAFETY: the buffer's bytes, which no pending command reaches.
        unsafe { std::slice::from_raw_parts(contents.as_ptr(), len as usize) }.to_vec()
    }

    /// Asserts every texel of `got`, of `texel.len()` bytes, is `texel`, naming how many differ
    /// and the first.
    fn all_texels(name: &str, what: &str, got: &[u8], texel: &[u8]) {
        let mut texels = got.chunks_exact(texel.len());
        let first = texels.position(|t| t != texel);
        if let Some(at) = first {
            let wrong = got
                .chunks_exact(texel.len())
                .filter(|t| *t != texel)
                .count();
            let start = at * texel.len();
            panic!(
                "{name}: {what}: {wrong} of {} texels differ, the first at {at}: {:?}, not \
                 {texel:?}",
                got.len() / texel.len(),
                &got[start..start + texel.len()]
            );
        }
    }

    /// A guest's pass, from a recording's refused descriptor: colour 0 a view (its own format,
    /// level 0, slice 0) of the luma plane of an exported 1920x1080 two-plane surface in the
    /// opaque handle (`R8Unorm`, then `RG8Unorm` chroma at half size), colour 1 an ordinary
    /// Private `RG8Unorm` texture of 1920x1080, both loaded and stored, one sample, no depth or
    /// stencil. Each is cleared alone first (luma 0, chroma (0, 1)); then one draw over the whole
    /// of both writes luma 1 and chroma (1, 0), and both are read back through a blit, every texel
    /// compared. Metal runs this pass, so it renders on every device. Printed: the surface's form,
    /// each plane format's `LINEAR` colour attachment bits, whether the device enabled
    /// `VK_NV_linear_color_attachment`, and whether the luma plane is marked (in place and its
    /// `LINEAR` tiling lacking the plain colour attachment feature).
    #[test]
    fn every_device_renders_a_plane_view_beside_an_ordinary_colour_attachment() {
        let library = Library::from_air(&llvm_assemble_text(LUMA_CHROMA)).expect("the library");
        let _recording = Recording::start();
        each_device(|name, _, device| {
            if !device.core().exports.offers(OPAQUE) {
                skipped(name, format_args!("{OPAQUE:?} not exported"));
                return;
            }
            let (width, height) = (1920, 1080);
            let plane = |format, size: [u32; 2], usage| {
                let mut descriptor =
                    TextureDescriptor::new(TextureType::Type2D, format, size[0], size[1]);
                descriptor.usage = usage;
                PlaneSpec {
                    descriptor,
                    index: None,
                    rows_below: 0,
                }
            };
            let read_target = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            let specs = [
                plane(
                    PixelFormat::R8Unorm,
                    [width, height],
                    read_target | TextureUsage::PIXEL_FORMAT_VIEW,
                ),
                plane(PixelFormat::RG8Unorm, [width / 2, height / 2], read_target),
            ];
            let spec = SurfaceSpec {
                handle: OPAQUE,
                pitch_multiple: 4,
                start_multiple: 1,
                planes: &specs,
                modifiers: &[],
            };
            let (surface, export) = (device.new_exported_surface(&spec))
                .unwrap_or_else(|error| panic!("{name}: the surface: {error}"));
            let bits = |format| {
                let (linear, _) = device.core().format_features(format);
                (
                    linear.contains(vk::FormatFeatureFlags2::COLOR_ATTACHMENT),
                    linear.contains(vk::FormatFeatureFlags2::LINEAR_COLOR_ATTACHMENT_NV),
                )
            };
            let (r8, rg8) = (bits(vk::Format::R8_UNORM), bits(vk::Format::R8G8_UNORM));
            let enabled = (device.extensions().iter())
                .any(|n| n.as_c_str() == ash::nv::linear_color_attachment::NAME);
            let marked = export.form == SurfaceForm::InPlace && !r8.0;
            println!(
                "linear plane beside: {name}: form {:?}; LINEAR (colour attachment, linear colour \
                 attachment): R8 {r8:?}, RG8 {rg8:?}; VK_NV_linear_color_attachment enabled \
                 {enabled}; luma marked {marked}",
                export.form
            );
            let queue = device.new_command_queue(4).expect("a queue");
            // The view and the chroma texture each take an index, as shaders may read them.
            let first = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, first, 2))
                .unwrap_or_else(|error| panic!("{name}: a texture grant: {error}"));
            let luma = (surface.planes()[0].new_texture_view(
                PixelFormat::R8Unorm,
                TextureType::Type2D,
                0..1,
                0..1,
                Some(first),
            ))
            .unwrap_or_else(|error| panic!("{name}: the luma view: {error}"));
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RG8Unorm, width, height);
            d.usage = read_target;
            d.storage_mode = StorageMode::Private;
            let chroma = (device.new_texture(&d, Some(first + 1)))
                .unwrap_or_else(|error| panic!("{name}: the chroma texture: {error}"));

            // Each cleared alone.
            for (texture, color) in [(&luma, [0.0, 0.0]), (&chroma, [0.0, 1.0])] {
                let mut pass = RenderPassDescriptor::default();
                let c = &mut pass.color_attachments[0];
                c.texture = Some(texture.clone());
                c.load_action = LoadAction::Clear;
                c.store_action = StoreAction::Store;
                c.clear_color = ClearColor::new(color[0], color[1], 0.0, 1.0);
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let encoder = (command_buffer.render_command_encoder(&pass))
                    .unwrap_or_else(|error| panic!("{name}: a clear alone: {error}"));
                encoder.end_encoding();
                ran(name, &command_buffer);
            }

            // The guest's pass: one draw writes both.
            let function = |f: &str| {
                StageSource::Function(FunctionDescriptor::new(
                    library.function(f).expect("the function"),
                ))
            };
            let mut d = RenderPipelineDescriptor::new(function("cover"));
            d.fragment = Some(function("luma_chroma"));
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::R8Unorm));
            d.color_attachments[1] = Some(ColorAttachmentDescriptor::new(PixelFormat::RG8Unorm));
            let state = (device.new_render_pipeline_state(&d, crate::tests::no_constexpr_samplers))
                .unwrap_or_else(|error| panic!("{name}: the state: {error}"));
            (state.finish_pipeline()).unwrap_or_else(|error| panic!("{name}: finished: {error}"));
            let mut pass = RenderPassDescriptor::default();
            for (at, texture) in [&luma, &chroma].into_iter().enumerate() {
                let c = &mut pass.color_attachments[at];
                c.texture = Some(texture.clone());
                c.load_action = LoadAction::Load;
                c.store_action = StoreAction::Store;
            }
            let before = plane_copies(&device);
            let handle = device.core().device.handle();
            let kept = named(handle, chroma.image()).len();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder =
                (command_buffer.render_command_encoder(&pass)).unwrap_or_else(|error| {
                    panic!("{name}: the guest's pass, luma marked {marked}: {error}")
                });
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            draw(encoder.set_render_pipeline_state(&state));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            encoder.end_encoding();
            ran(name, &command_buffer);
            // The chroma texture, which the pass loads, leaves its home with its texels, through a
            // barrier the pass's begin records where the luma plane is marked.
            let (moves, broken) = followed(&named(handle, chroma.image()), kept);
            println!("linear plane beside: {name}: {moves} moves of the chroma texture");
            assert!(broken.is_empty(), "{name}: the chroma texture: {broken:?}");
            // The pass loads and stores the luma plane: a marked one's stand-in is copied in and
            // out, 1920 x 1080 bytes each way.
            let bytes = u64::from(width * height);
            copied(
                name,
                "the guest's pass",
                &device,
                before,
                marked,
                [1, 1],
                bytes,
            );
            let on = (&device, &queue);
            let size = [width, height];
            all_texels(
                name,
                "the luma plane",
                &read_texels(name, on, &surface.planes()[0], size, 1),
                &[255],
            );
            all_texels(
                name,
                "the chroma texture",
                &read_texels(name, on, &chroma, size, 2),
                &[255, 0],
            );
            println!(
                "linear plane beside: {name}: the guest's pass renders, luma marked {marked}, exact"
            );
        });
    }
}
