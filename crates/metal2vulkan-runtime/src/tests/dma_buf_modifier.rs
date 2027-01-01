//! Textures over a buffer in a dma-buf's one import, on every Linux device of the cfg's kind that
//! imports a dma-buf, where the host has `/dev/udmabuf`: the form the device's queries give each,
//! in order (a linear image made for the dma-buf, where the external image query offers it; else
//! an explicit `DRM_FORMAT_MOD_LINEAR` image on its own import of the dma-buf, where the device
//! lists that modifier for the format with the features the texture's uses use and its external
//! image query offers it; else the counted copy), the texels it reads, before and after the CPU
//! writes the dma-buf again, and the copies it counts.
//!
//! The test asks the device's queries itself, in the order the runtime asks them, and prints the
//! form each texture takes, so lavapipe's leg says which one it takes there. Each test runs two
//! arms: the device's own queries, and the device tests' stand-in for an external image query
//! that refuses a linear image made for a dma-buf (`Stands::linear_dma_buf_refused`), under which
//! a device that offers the explicit modifier image takes it, lavapipe among them.

#[cfg(all(target_os = "linux", any(m2v_gpu, m2v_cpu_icd)))]
mod on_device {
    use crate::tests::command::on_device::each_device;
    use crate::tests::command::on_device::ran;
    use crate::tests::draw::on_device::{descriptor, examples, floats, state, Buffers};
    use crate::tests::import::on_device::{import_memfd, memfd, releasing, udmabuf, wait_until};
    use crate::tests::real_size::on_device::{kernel_read, Pack, Readers};
    use crate::tests::skips::skipped;
    use crate::texture::{misread_pitch, TextureObject};
    use crate::{
        Block, BufferLayout, ColorAttachmentDescriptor, CommandQueue, Device, Error, ExportHandle,
        FunctionDescriptor, IndexClass, Limit, LoadAction, MemoryClass, Metrics, OverCause,
        PixelFormat, PlaneLayoutCause, PlaneSpec, PrimitiveType, RenderCommandEncoder,
        RenderPassDescriptor, RenderPipelineDescriptor, StageSource, StorageMode, StoreAction,
        SurfaceForm, SurfaceSpec, Texture, TextureDescriptor, TexturePlace, TextureType,
        TextureUsage,
    };
    use ash::vk;
    use std::fs::File;
    use std::os::unix::fs::FileExt;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    /// The copies `metrics` counts under `OverCause::PlaneLayout`, of whichever
    /// `PlaneLayoutCause`.
    fn plane_layout(metrics: &Metrics) -> u64 {
        (metrics.over(OverCause::PlaneLayout(PlaneLayoutCause::Moved))).copies
    }

    /// The copies `metrics` counts under `OverCause::Allocations`.
    fn allocations(metrics: &Metrics) -> u64 {
        metrics.over(OverCause::Allocations).copies
    }

    /// A texture the tests lay over a dma-buf: its pixel format, the image format the runtime
    /// holds it in, its texel's bytes, and its size.
    #[derive(Clone, Copy)]
    struct Shape {
        pixel_format: PixelFormat,
        format: vk::Format,
        texel: u64,
        width: u32,
        height: u32,
    }

    /// The shapes: a glyph-sized `A8Unorm` (held in `R8_UNORM`), an `RG8Unorm` whose row is no
    /// multiple of 64 bytes, and a `BGRA8Unorm`.
    const SHAPES: [Shape; 3] = [
        Shape {
            pixel_format: PixelFormat::A8Unorm,
            format: vk::Format::R8_UNORM,
            texel: 1,
            width: 96,
            height: 24,
        },
        Shape {
            pixel_format: PixelFormat::RG8Unorm,
            format: vk::Format::R8G8_UNORM,
            texel: 2,
            width: 84,
            height: 24,
        },
        Shape {
            pixel_format: PixelFormat::BGRA8Unorm,
            format: vk::Format::B8G8R8A8_UNORM,
            texel: 4,
            width: 64,
            height: 16,
        },
    ];

    impl Shape {
        fn row(self) -> u64 {
            u64::from(self.width) * self.texel
        }

        fn descriptor(self) -> TextureDescriptor {
            let mut d = TextureDescriptor::new(
                TextureType::Type2D,
                self.pixel_format,
                self.width,
                self.height,
            );
            d.usage = TextureUsage::SHADER_READ;
            d
        }
    }

    /// The form the device's queries give a texture over a dma-buf, as the runtime asks them.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Route {
        /// A linear image made for the dma-buf, bound in its import.
        Linear,
        /// An explicit `DRM_FORMAT_MOD_LINEAR` image on an import of its own.
        Explicit,
        /// The counted copy.
        Copy,
    }

    /// The arms each test runs: the device's own queries, and the device tests' stand-in for an
    /// external image query that refuses a linear image made for a dma-buf
    /// (`Stands::linear_dma_buf_refused`), set while the arm runs ([`refusing`]).
    const ARMS: [(bool, &str); 2] = [(false, "its own query"), (true, "the linear image refused")];

    /// Sets the stand-in that refuses a linear image made for a dma-buf (`refused`).
    fn refusing(device: &Device, refused: bool) {
        (device.core().stands.linear_dma_buf_refused).store(refused, Ordering::Relaxed);
    }

    /// The usage of a sampled texture's linear image: sampled, and both transfers, as a blit's
    /// copies are.
    fn usage() -> vk::ImageUsageFlags {
        vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST
    }

    /// The features a sampled texture's linear image keeps of its format's optimal tiling's
    /// (`crate::texture::kept_features`).
    fn kept(device: &Device, format: vk::Format) -> vk::FormatFeatureFlags2 {
        let (_, optimal) = device.core().format_features(format);
        optimal & crate::texture::kept_features(format, usage())
    }

    /// The external image query's answer for a 2D image of `format` and the sampled usage, in
    /// `tiling`, for the dma-buf's handle, of `modifier` where the tiling is the modifier one:
    /// importable and compatible, and its largest extent; with whether it is dedicated only.
    fn external(
        device: &Device,
        format: vk::Format,
        tiling: vk::ImageTiling,
        modifier: Option<u64>,
    ) -> Option<(vk::Extent3D, bool)> {
        let core = device.core();
        let handle = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
        let mut external = vk::PhysicalDeviceExternalImageFormatInfo::default().handle_type(handle);
        let mut listed = vk::PhysicalDeviceImageDrmFormatModifierInfoEXT::default()
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let mut info = vk::PhysicalDeviceImageFormatInfo2::default()
            .format(format)
            .ty(vk::ImageType::TYPE_2D)
            .tiling(tiling)
            .usage(usage())
            .push_next(&mut external);
        if let Some(modifier) = modifier {
            listed = listed.drm_format_modifier(modifier);
            info = info.push_next(&mut listed);
        }
        let mut answer = vk::ExternalImageFormatProperties::default();
        let max = {
            let mut properties = vk::ImageFormatProperties2::default().push_next(&mut answer);
            // SAFETY: the physical device is the instance's, which is Vulkan 1.3, and the
            // handle's extensions are enabled (the device imports a dma-buf); a modifier is asked
            // where the device enabled the modifier extension.
            unsafe {
                (core.instance.vk()).get_physical_device_image_format_properties2(
                    core.physical,
                    &info,
                    &mut properties,
                )
            }
            .ok()?;
            properties.image_format_properties.max_extent
        };
        let memory = answer.external_memory_properties;
        let features = memory.external_memory_features;
        let binds = features.contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
            && memory.compatible_handle_types.contains(handle);
        let dedicated = features.contains(vk::ExternalMemoryFeatureFlags::DEDICATED_ONLY);
        binds.then_some((max, dedicated))
    }

    /// `DRM_FORMAT_MOD_LINEAR`'s entry of the modifiers the device lists for `format`: its
    /// memory planes and its tiling features.
    fn mod_linear(device: &Device, format: vk::Format) -> Option<(u32, vk::FormatFeatureFlags2)> {
        let core = device.core();
        let count = {
            let mut list = vk::DrmFormatModifierPropertiesList2EXT::default();
            let mut properties = vk::FormatProperties2::default().push_next(&mut list);
            // SAFETY: as above; the device enabled the modifier extension.
            unsafe {
                (core.instance.vk()).get_physical_device_format_properties2(
                    core.physical,
                    format,
                    &mut properties,
                )
            };
            list.drm_format_modifier_count as usize
        };
        let mut entries = vec![vk::DrmFormatModifierProperties2EXT::default(); count];
        let mut list = vk::DrmFormatModifierPropertiesList2EXT::default()
            .drm_format_modifier_properties(&mut entries);
        let mut properties = vk::FormatProperties2::default().push_next(&mut list);
        // SAFETY: as above; `entries` holds the count the device answered.
        unsafe {
            (core.instance.vk()).get_physical_device_format_properties2(
                core.physical,
                format,
                &mut properties,
            )
        };
        let written = list.drm_format_modifier_count as usize;
        (entries[..written].iter())
            .find(|entry| entry.drm_format_modifier == 0)
            .map(|entry| {
                (
                    entry.drm_format_modifier_plane_count,
                    entry.drm_format_modifier_tiling_features,
                )
            })
    }

    /// The route the device's queries give a sampled texture of `shape` over a dma-buf's import:
    /// the linear image where the external query offers it, not dedicated only, and the linear
    /// tiling keeps the features; else the explicit modifier image where the device has the
    /// foreign queue family and the modifier extension, lists `DRM_FORMAT_MOD_LINEAR` for the
    /// format with one plane and the features, and the external query offers its image; else the
    /// copy. A device without the foreign queue family takes the copy. Under the stand-in that
    /// refuses the linear image (`refused`, [`ARMS`]), the linear image is not asked.
    fn route(device: &Device, shape: Shape, refused: bool) -> Route {
        let core = device.core();
        if !core.exports.foreign {
            return Route::Copy;
        }
        let fits = |max: vk::Extent3D| shape.width <= max.width && shape.height <= max.height;
        let needed = kept(device, shape.format);
        let (linear, _) = core.format_features(shape.format);
        let linear_image = external(device, shape.format, vk::ImageTiling::LINEAR, None);
        if !refused
            && linear_image.is_some_and(|(max, dedicated)| fits(max) && !dedicated)
            && linear.contains(needed)
        {
            return Route::Linear;
        }
        if !core.exports.modifiers {
            return Route::Copy;
        }
        let tiling = vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT;
        let listed = mod_linear(device, shape.format)
            .is_some_and(|(planes, features)| planes == 1 && features.contains(needed));
        let modifier_image = external(device, shape.format, tiling, Some(0));
        match listed && modifier_image.is_some_and(|(max, _)| fits(max)) {
            true => Route::Explicit,
            false => Route::Copy,
        }
    }

    /// The byte at `at` of the dma-buf in `round`: the low byte of a mix of the two (SplitMix64's
    /// finalizer), so the bytes repeat at no period, and a texture read at one pitch never matches
    /// its texels at another, as a pattern of period 256 bytes would at a pitch 256 bytes off.
    fn byte(at: u64, round: u32) -> u8 {
        let mut x = at.wrapping_add(u64::from(round).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (x ^ (x >> 31)) as u8
    }

    /// The dma-buf's `len` bytes in `round`.
    fn round_bytes(len: u64, round: u32) -> Vec<u8> {
        (0..len).map(|at| byte(at, round)).collect()
    }

    /// The texels a texture of `shape` at `at` in the dma-buf, rows `pitch` apart, holds in
    /// `round`, tightly packed.
    fn texels(shape: Shape, at: u64, pitch: u64, round: u32) -> Vec<u8> {
        (0..u64::from(shape.height))
            .flat_map(|y| (0..shape.row()).map(move |x| byte(at + y * pitch + x, round)))
            .collect()
    }

    /// `texture`'s texels, read by a blit into a Shared buffer, tightly packed.
    fn read(
        name: &str,
        device: &Device,
        queue: &CommandQueue,
        texture: &Texture,
        shape: Shape,
    ) -> Vec<u8> {
        let len = shape.row() * u64::from(shape.height);
        let block = (device.take_block(MemoryClass::Shared, len))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let out = (device.new_buffer(block.id, 0, len, None)).expect("a buffer");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
        let layout = BufferLayout {
            offset: 0,
            bytes_per_row: shape.row(),
            bytes_per_image: 0,
        };
        (encoder.copy_from_texture_to_buffer(
            texture,
            TexturePlace::default(),
            [shape.width, shape.height, 1],
            &out,
            layout,
        ))
        .unwrap_or_else(|error| panic!("{name}: the read: {error}"));
        encoder.end_encoding();
        ran(name, &command_buffer);
        let contents = out.contents().expect("Shared");
        // SAFETY: the buffer's bytes, which no command writes any more.
        unsafe { std::slice::from_raw_parts(contents.as_ptr(), len as usize) }.to_vec()
    }

    /// The form a texture took: in place, or copied with its cause's name.
    fn form(texture: &Texture) -> String {
        match texture.copied_over() {
            None => "in place".into(),
            Some((_, copy)) => format!("copied, {:?}", copy.kind.cause),
        }
    }

    /// The pitch the plane layout test's stand-in for a driver that lays its own pitch
    /// (`Stands::plane_layout_own_pitch`) lays its plane at, as AMDVLK 2025.Q2.1 lays an
    /// `A8Unorm` 96x24 plane, below the [`PAST_PITCH`] asked.
    const DRIVERS_PITCH: u64 = 256;

    /// The pitch of the plane layout test's texture whose plane ends past the dma-buf: a
    /// multiple of 256 bytes, as RADV takes a plane's pitch, past the 96 bytes of its row.
    const PAST_PITCH: u64 = 512;

    /// The import's length for textures of every shape at `pitch_of(shape)`, each at two places:
    /// a buffer at the import's first byte with the texture at its first byte, and a buffer
    /// `BUFFER_AT` in with the texture two rows into it.
    const BUFFER_AT: u64 = 4096;

    /// The forms test's arms: [`ARMS`], then the linear image refused under the device tests'
    /// stand-in for a driver that lays each explicit image's plane at a pitch of its own
    /// (`Stands::plane_layout_own_pitch`), [`FORMS_OWN_PITCH`], no shape's asked pitch.
    const FORMS_ARMS: [(bool, u64, &str); 3] = [
        (ARMS[0].0, 0, ARMS[0].1),
        (ARMS[1].0, 0, ARMS[1].1),
        (
            true,
            FORMS_OWN_PITCH,
            "the linear image refused, the driver at a pitch of its own",
        ),
    ];

    /// The pitch the forms test's stand-in driver lays every plane at ([`FORMS_ARMS`]).
    const FORMS_OWN_PITCH: u64 = 1024;

    /// A texture of each shape over a dma-buf's buffer, at a pitch of its row rounded up to the
    /// runtime's linear alignment answer and at a place in the dma-buf that is a multiple of it
    /// (the dma-buf's first byte, and two rows into a buffer 4,096 bytes in), takes the form the
    /// device's queries give ([`route`]), in each arm ([`FORMS_ARMS`]): in place over the linear image
    /// or the explicit modifier image, with one acquire and no copy, else the counted copy. Over
    /// the explicit image, the form follows the driver's own answer to the plane asked
    /// ([`drivers_answer`]): where it lays the plane at another place or pitch, or refuses it,
    /// the counted copy under `PlaneLayoutCause::Moved` or `Refused`, as on AMDVLK 2025.Q2.1. A
    /// texture in place over the explicit image holds one over import
    /// (`Gauges::over_imports`), one over the linear image or copied none. Its texels read exact;
    /// the CPU then writes the dma-buf again after that use, and the next read sees the new
    /// bytes, in place with no copy counted.
    #[test]
    fn every_device_lays_a_texture_over_a_dma_buf_in_the_form_its_queries_give() {
        each_device(|name, _, device| {
            let pitches: Vec<u64> = (SHAPES.iter())
                .map(|shape| {
                    let answer = (device.minimum_linear_texture_alignment(shape.pixel_format))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    shape.row().next_multiple_of(answer)
                })
                .collect();
            let span = (SHAPES.iter().zip(&pitches))
                .map(|(shape, pitch)| pitch * (u64::from(shape.height) + 2))
                .max()
                .unwrap_or(0);
            let len = (BUFFER_AT + span).next_multiple_of(4096);
            let Some((block, file, released)) =
                import_memfd(name, &device, &round_bytes(len, 0), len)
            else {
                return;
            };
            let first = IndexClass::Texture.range().start;
            let places = 2 * SHAPES.len() as u32;
            let arms = FORMS_ARMS.len() as u32;
            (device.grant_indices(IndexClass::Texture, first, arms * places)).expect("a grant");
            let whole = (device.new_buffer(block.id, 0, len, None)).expect("a buffer");
            let inner =
                (device.new_buffer(block.id, BUFFER_AT, len - BUFFER_AT, None)).expect("a buffer");
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            let mut index = first;
            let mut round = 0;
            for (refused, own, arm) in FORMS_ARMS {
                refusing(&device, refused);
                (device.core().stands.plane_layout_own_pitch).store(own, Ordering::Relaxed);
                let held = counters.gauges().over_imports;
                // Every texture of the arm lives until its end, so the over imports only rise.
                let mut textures = Vec::new();
                for (&shape, &pitch) in SHAPES.iter().zip(&pitches) {
                    let routed = route(&device, shape, refused);
                    for (buffer, base, offset) in [(&whole, 0, 0), (&inner, BUFFER_AT, 2 * pitch)] {
                        let at = base + offset;
                        // Over the explicit image, the driver's own answer to the plane asked:
                        // where it lays the plane elsewhere or refuses it, the texture is copied.
                        let answer = (routed == Route::Explicit)
                            .then(|| drivers_answer(name, &device, shape, at, pitch));
                        let said = match answer {
                            None => "not asked".to_string(),
                            Some(Some((laid, laid_pitch))) => {
                                format!("laid at {laid}, pitch {laid_pitch}")
                            }
                            Some(None) => "refused".to_string(),
                        };
                        let before = counters.metrics();
                        let imports = counters.gauges().over_imports;
                        let texture =
                            (buffer.new_texture(&shape.descriptor(), Some(index), offset, pitch))
                                .unwrap_or_else(|error| {
                                    panic!("{name}: a texture over the dma-buf: {error}")
                                });
                        index += 1;
                        let imported =
                            i128::from(counters.gauges().over_imports) - i128::from(imports);
                        assert_eq!(
                            texture.descriptor().storage_mode,
                            StorageMode::Shared,
                            "{name}"
                        );
                        let taken = form(&texture);
                        let what = format!(
                            "{name}: {arm}: {:?} {}x{} at {at}, pitch {pitch}",
                            shape.pixel_format, shape.width, shape.height
                        );
                        let plane = |cause| format!("copied, {:?}", OverCause::PlaneLayout(cause));
                        let (want, imports_wanted) = match (routed, answer) {
                            (Route::Linear, _) => ("in place".to_string(), 0),
                            (Route::Explicit, Some(Some(laid))) if laid == (at, pitch) => {
                                ("in place".to_string(), 1)
                            }
                            (Route::Explicit, Some(Some(_))) => (plane(PlaneLayoutCause::Moved), 0),
                            (Route::Explicit, _) => (plane(PlaneLayoutCause::Refused), 0),
                            (Route::Copy, _) => ("copied, DmaBuf".to_string(), 0),
                        };
                        let in_place = want == "in place";
                        assert_eq!(
                            taken, want,
                            "{what}: the form the queries give ({routed:?}), the driver's answer: \
                             {said}"
                        );
                        assert_eq!(
                            imported, imports_wanted,
                            "{what}: the over imports the texture holds ({routed:?})"
                        );
                        let got = read(name, &device, &queue, &texture, shape);
                        assert!(
                            got == texels(shape, at, pitch, round),
                            "{what}: {taken}, the driver's answer: {said}: the blit read the \
                             CPU's texels"
                        );
                        // The CPU writes the dma-buf again after that use.
                        round += 1;
                        (file.write_all_at(&round_bytes(len, round), 0)).expect("the CPU's bytes");
                        let got = read(name, &device, &queue, &texture, shape);
                        assert!(
                            got == texels(shape, at, pitch, round),
                            "{what}: the blit read the CPU's next write"
                        );
                        let after = counters.metrics();
                        let copies = after.over_copies - before.over_copies;
                        let acquires = after.external_acquires - before.external_acquires;
                        match in_place {
                            true => assert_eq!(
                                (copies, acquires),
                                (0, 1),
                                "{what}: in place: copies, acquires"
                            ),
                            false => {
                                assert!(copies >= 2, "{what}: copied: {copies} copies")
                            }
                        }
                        println!(
                            "dma_buf_modifier: {what}: route {routed:?}, the driver's answer: \
                             {said}; {taken}, {imported} over imports, {copies} copies, \
                             {acquires} acquires; two reads exact, the second after the CPU's \
                             write"
                        );
                        textures.push(texture);
                    }
                }
                drop(textures);
                wait_until(&device, "the over imports' free", || {
                    counters.gauges().over_imports == held
                });
            }
            refusing(&device, false);
            (device.core().stands.plane_layout_own_pitch).store(0, Ordering::Relaxed);
            drop((queue, whole, inner, block));
            wait_until(&device, "the release", || released.load(Ordering::SeqCst));
            drop(file);
        });
    }

    /// The pitches test's shapes: rows no multiple of 64 bytes, each wider than a row of 256
    /// bytes, so the pitches past a row that a driver may take for an explicit image (multiples of
    /// 64 bytes and more) are not all its own linear image's: two `BGRA8Unorm` (3662 and 1831
    /// texels wide), and an `RGBA16Unorm` of 8-byte texels.
    const WIDE: [Shape; 3] = [
        Shape {
            pixel_format: PixelFormat::BGRA8Unorm,
            format: vk::Format::B8G8R8A8_UNORM,
            texel: 4,
            width: 3662,
            height: 7,
        },
        Shape {
            pixel_format: PixelFormat::BGRA8Unorm,
            format: vk::Format::B8G8R8A8_UNORM,
            texel: 4,
            width: 1831,
            height: 7,
        },
        Shape {
            pixel_format: PixelFormat::RGBA16Unorm,
            format: vk::Format::R16G16B16A16_UNORM,
            texel: 8,
            width: 1831,
            height: 7,
        },
    ];

    /// The pitches test's pitches of `shape`: its row rounded up to 64 bytes, that plus 64, its
    /// row rounded up to 256 bytes, and that plus 256, each once, in order.
    fn wide_pitches(shape: Shape) -> Vec<u64> {
        let row = shape.row();
        let mut pitches = vec![
            row.next_multiple_of(64),
            row.next_multiple_of(64) + 64,
            row.next_multiple_of(256),
            row.next_multiple_of(256) + 256,
        ];
        pitches.sort_unstable();
        pitches.dedup();
        pitches
    }

    /// The pitches the pitches test tries for the rows a read of a texture of `shape` at `pitch`
    /// took, in bytes, the asked one first: it rounded up to 16 and to 64 texels (where the Radeon
    /// RX 550 reads an explicit linear plane of 4 and of 7 rows), and to 256 bytes, and the
    /// shape's row rounded up to 64 and to 256 bytes (a pitch the driver lays its own linear image
    /// at).
    fn strides(shape: Shape, pitch: u64) -> Vec<u64> {
        let mut tried = Vec::new();
        for p in [
            pitch,
            pitch.next_multiple_of(16 * shape.texel),
            pitch.next_multiple_of(64 * shape.texel),
            pitch.next_multiple_of(256),
            shape.row().next_multiple_of(64),
            shape.row().next_multiple_of(256),
        ] {
            if !tried.contains(&p) {
                tried.push(p);
            }
        }
        tried
    }

    /// `texels`, tightly packed `BGRA8Unorm` texels, as a reader of [`real_size`]'s kernels packs
    /// each into its word: red, green, blue and alpha from the lowest byte up.
    ///
    /// [`real_size`]: crate::tests::real_size
    fn packed_rgba(texels: &[u8]) -> Vec<u8> {
        let (texels, _) = texels.as_chunks::<4>();
        (texels.iter())
            .flat_map(|&[b, g, r, a]| [r, g, b, a])
            .collect()
    }

    /// The pitches test's second place: a buffer this far into the dma-buf, the texture at its
    /// first byte, so the explicit image's plane lies there in the dma-buf.
    const FAR: u64 = 0x40_0000;

    /// A texture over a dma-buf, of each shape of [`WIDE`] at each of its pitches
    /// ([`wide_pitches`]), at the dma-buf's first byte and [`FAR`] into it (at the first byte of a
    /// buffer there), in each arm ([`ARMS`]), reads its texels at
    /// its own pitch in every read that reaches it: a blit out; of the `BGRA8Unorm` shapes a
    /// kernel's `read()` and a kernel's sample (nearest, normalized, at each texel's centre); and
    /// two draws into a target of the texture's size and format that a blit then reads, one that
    /// reads each texel at its fragment's own pixel (`own_pixel_fragment`, with no colour added),
    /// and one that samples it there (nearest, normalized, at the pixel's centre:
    /// `real_size_overs`' `loop_fragment`, which draws one less the texel, so the target holds
    /// each byte's complement), each exact in a float at 8 and 16 bits a channel.
    /// Each case prints the route the device's queries give ([`route`]), the driver's answer to
    /// the explicit image's plane where that is the route ([`drivers_answer`]), and what the
    /// runtime's counters say it took: the form, the over imports it holds
    /// (`Gauges::over_imports`: 1 in place over the explicit image's own import, 0 over the
    /// linear image or copied) and its copies (`Metrics::over_copies`, those under
    /// `OverCause::PlaneLayout` among them); then each read's answer, with the pitch its rows were
    /// read at in texels: the asked one where it is right, else the first of [`strides`] whose
    /// texels it read, or none. The test fails once every case has printed, naming each wrong
    /// read.
    #[test]
    fn a_texture_over_a_dma_buf_reads_its_rows_at_its_pitch_in_every_read() {
        let examples = examples();
        let kernels = crate::tests::real_size::on_device::library();
        let overs = crate::tests::real_size_overs::on_device::library();
        let function = |f: &str| {
            StageSource::Function(FunctionDescriptor::new(
                overs.function(f).expect("the function"),
            ))
        };
        // Each shape's format's two draws: the read at the pixel, and the sample at its centre.
        let mut formats: Vec<PixelFormat> = WIDE.iter().map(|shape| shape.pixel_format).collect();
        formats.dedup();
        let draws: Vec<_> = (formats.into_iter())
            .map(|format| {
                let own_pixel = descriptor(&examples, "own_pixel_fragment", format);
                let mut centre = RenderPipelineDescriptor::new(function("cover"));
                centre.fragment = Some(function("loop_fragment"));
                centre.color_attachments[0] = Some(ColorAttachmentDescriptor::new(format));
                (format, own_pixel, centre)
            })
            .collect();
        each_device(|name, _, device| {
            let test = "dma_buf_modifier pitches";
            let span = (WIDE.iter())
                .flat_map(|&shape| {
                    (wide_pitches(shape).into_iter()).map(move |p| p * u64::from(shape.height))
                })
                .max()
                .unwrap_or(0);
            let len = (FAR + span).next_multiple_of(4096);
            let Some((block, file, released)) =
                import_memfd(name, &device, &round_bytes(len, 0), len)
            else {
                return;
            };
            let cases: usize = WIDE.iter().map(|&shape| wide_pitches(shape).len()).sum();
            let first = IndexClass::Texture.range().start;
            let count = u32::try_from(2 * cases * ARMS.len()).expect("a count");
            (device.grant_indices(IndexClass::Texture, first, count)).expect("a grant");
            let readers = Readers::new(name, &device, &kernels);
            let states: Vec<_> = (draws.iter())
                .map(|(format, own_pixel, centre)| {
                    let reading = state(name, &device, own_pixel);
                    (*format, reading, state(name, &device, centre))
                })
                .collect();
            let whole = (device.new_buffer(block.id, 0, len, None)).expect("a buffer");
            let far = (device.new_buffer(block.id, FAR, len - FAR, None)).expect("a buffer");
            let queue = device.new_command_queue(4).expect("a queue");
            let mut buffers = Buffers::new(&device);
            // One triangle over the whole target, its colour none.
            let positions = buffers.of(&device, &floats(&[-1.0, -1.0, 3.0, -1.0, -1.0, 3.0]));
            let colors = buffers.of(&device, &floats(&[0.0; 12]));
            let counters = device.counters();
            let mut index = first;
            let mut wrong = Vec::new();
            for (refused, arm) in ARMS {
                refusing(&device, refused);
                let held = counters.gauges().over_imports;
                for &shape in &WIDE {
                    let routed = route(&device, shape, refused);
                    let (near, deep) = (&whole, &far);
                    let places = (wide_pitches(shape).into_iter())
                        .flat_map(move |pitch| [(near, 0, pitch), (deep, FAR, pitch)]);
                    for (buffer, at, pitch) in places {
                        let what = format!(
                            "{name}: {arm}: {:?} {}x{} at {at}, pitch {pitch}",
                            shape.pixel_format, shape.width, shape.height
                        );
                        let said = match (routed == Route::Explicit)
                            .then(|| drivers_answer(name, &device, shape, at, pitch))
                        {
                            None => "not asked".to_string(),
                            Some(Some((laid, laid_pitch))) => {
                                format!("laid at {laid}, pitch {laid_pitch}")
                            }
                            Some(None) => "refused".to_string(),
                        };
                        let before = counters.metrics();
                        let imports = counters.gauges().over_imports;
                        let texture =
                            (buffer.new_texture(&shape.descriptor(), Some(index), 0, pitch))
                                .unwrap_or_else(|error| panic!("{what}: {error}"));
                        index += 1;
                        let imported =
                            i128::from(counters.gauges().over_imports) - i128::from(imports);
                        let taken = form(&texture);
                        let want = texels(shape, at, pitch, 0);
                        // The pitch in texels a read's rows were read at, of `got` as `expect`
                        // gives a read of the texels at each of the pitches tried.
                        let tried = strides(shape, pitch);
                        let stride = |got: &[u8], expect: &dyn Fn(Vec<u8>) -> Vec<u8>| {
                            let read_at =
                                (tried.iter()).find(|&&p| expect(texels(shape, at, p, 0)) == got);
                            match read_at {
                                Some(p) => format!("rows {} texels apart", p / shape.texel),
                                None => "rows at none of the pitches tried".to_string(),
                            }
                        };
                        let same = |bytes: Vec<u8>| bytes;
                        let blit = read(name, &device, &queue, &texture, shape);
                        let mut reads = vec![("blit", blit == want, stride(&blit, &same))];
                        if shape.pixel_format == PixelFormat::BGRA8Unorm {
                            let on = (&device, &queue);
                            let size = [shape.width, shape.height];
                            let pack = Pack::unorm(8, 4);
                            let words = packed_rgba(&want);
                            let packed = |bytes: Vec<u8>| packed_rgba(&bytes);
                            let kernel = |got: Result<Vec<u8>, String>| {
                                let got = got.unwrap_or_else(|error| panic!("{what}: {error}"));
                                (got == words, stride(&got, &packed))
                            };
                            let by_read = kernel_read(
                                name,
                                on,
                                (&readers.read, None),
                                (&texture, size),
                                &pack,
                                &words,
                            );
                            let (right, rows) = kernel(by_read);
                            reads.push(("kernel read()", right, rows));
                            let by_sample = kernel_read(
                                name,
                                on,
                                (&readers.sample, Some(&readers.sampler)),
                                (&texture, size),
                                &pack,
                                &words,
                            );
                            let (right, rows) = kernel(by_sample);
                            reads.push(("kernel sample", right, rows));
                        }
                        let (_, reading, sampling) = (states.iter())
                            .find(|(format, _, _)| *format == shape.pixel_format)
                            .expect("the shape's draws");
                        let by_draw = drawn(&what, (&device, &queue), shape, |encoder| {
                            encoder.set_vertex_buffer(Some(&positions), 0, 0)?;
                            encoder.set_vertex_buffer(Some(&colors), 0, 1)?;
                            encoder.set_fragment_texture(Some(&texture), 0)?;
                            encoder.set_render_pipeline_state(reading)?;
                            encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                        });
                        reads.push(("draw read()", by_draw == want, stride(&by_draw, &same)));
                        // One, then the reciprocals of the width and the height.
                        let constants = floats(&[
                            1.0,
                            1.0,
                            1.0,
                            1.0,
                            1.0 / shape.width as f32,
                            1.0 / shape.height as f32,
                            0.0,
                            0.0,
                        ]);
                        let by_sample = drawn(&what, (&device, &queue), shape, |encoder| {
                            encoder.set_render_pipeline_state(sampling)?;
                            encoder.set_fragment_texture(Some(&texture), 0)?;
                            encoder.set_fragment_sampler_state(Some(&readers.sampler), 0)?;
                            encoder.set_fragment_bytes(&constants, 0)?;
                            encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                        });
                        // One less a normalized channel is its complement, at 8 bits and at 16.
                        let complemented =
                            |bytes: Vec<u8>| bytes.iter().map(|byte| !byte).collect::<Vec<u8>>();
                        let complement = complemented(want.clone());
                        let rows = stride(&by_sample, &complemented);
                        reads.push(("draw sample", by_sample == complement, rows));
                        let after = counters.metrics();
                        let copies = after.over_copies - before.over_copies;
                        let plane = plane_layout(&after) - plane_layout(&before);
                        let answers = (reads.iter())
                            .map(|(read, right, rows)| match right {
                                true => format!("{read} right ({rows})"),
                                false => format!("{read} WRONG ({rows})"),
                            })
                            .collect::<Vec<_>>()
                            .join(", ");
                        println!(
                            "{test}: {what}: route {routed:?}, the driver's answer: {said}; \
                             {taken}, {imported} over imports, {copies} copies ({plane} under \
                             PlaneLayout); {answers}"
                        );
                        if reads.iter().any(|(_, right, _)| !right) {
                            wrong.push(format!(
                                "{what}: {taken}, the driver's answer: {said}: {answers}"
                            ));
                        }
                    }
                }
                wait_until(&device, "the over imports' free", || {
                    counters.gauges().over_imports == held
                });
            }
            refusing(&device, false);
            drop((queue, whole, far, buffers, block));
            wait_until(&device, "the release", || released.load(Ordering::SeqCst));
            drop(file);
            assert!(
                wrong.is_empty(),
                "{name}: textures over a dma-buf read off their pitch: {wrong:#?}"
            );
        });
    }

    /// What a draw that `encode` encodes (its state, its resources and the draw) writes into a
    /// target of `shape`'s size and format, cleared first, read by a blit, tightly packed.
    fn drawn(
        what: &str,
        (device, queue): (&Device, &CommandQueue),
        shape: Shape,
        encode: impl FnOnce(&mut RenderCommandEncoder) -> Result<(), Error>,
    ) -> Vec<u8> {
        let mut d = TextureDescriptor::new(
            TextureType::Type2D,
            shape.pixel_format,
            shape.width,
            shape.height,
        );
        d.usage = TextureUsage::RENDER_TARGET;
        let target =
            (device.new_texture_for_views(&d)).unwrap_or_else(|error| panic!("{what}: {error}"));
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut pass = RenderPassDescriptor::default();
        let c = &mut pass.color_attachments[0];
        c.texture = Some(target.clone());
        c.load_action = LoadAction::Clear;
        c.store_action = StoreAction::Store;
        let mut encoder = (command_buffer.render_command_encoder(&pass))
            .unwrap_or_else(|error| panic!("{what}: {error}"));
        encode(&mut encoder).unwrap_or_else(|error| panic!("{what}: the draw: {error}"));
        encoder.end_encoding();
        ran(what, &command_buffer);
        read(what, device, queue, &target, shape)
    }

    /// The driver's answer to an explicit `DRM_FORMAT_MOD_LINEAR` image of `shape` for the
    /// dma-buf's handle, its one plane asked at `offset` with rows `pitch` apart, as a sampled
    /// texture's: the place and pitch it lays that plane at (`VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT`,
    /// `vkGetImageSubresourceLayout`), or `None` where it answers
    /// `VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT`. A driver that validates the plane
    /// lays it where asked or refuses it; AMDVLK 2025.Q2.1 takes the asked place alone and lays
    /// the rows at a pitch of its own. Under the device tests' stand-in for such a driver
    /// (`Stands::plane_layout_own_pitch`), its pitch.
    fn drivers_answer(
        name: &str,
        device: &Device,
        shape: Shape,
        offset: u64,
        pitch: u64,
    ) -> Option<(u64, u64)> {
        let core = device.core();
        let planes = [vk::SubresourceLayout {
            offset,
            size: 0,
            row_pitch: pitch,
            array_pitch: 0,
            depth_pitch: 0,
        }];
        let mut layout = vk::ImageDrmFormatModifierExplicitCreateInfoEXT::default()
            .drm_format_modifier(0)
            .plane_layouts(&planes);
        let mut external = vk::ExternalMemoryImageCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(shape.format)
            .extent(vk::Extent3D {
                width: shape.width,
                height: shape.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
            .usage(usage())
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut external)
            .push_next(&mut layout);
        // SAFETY: the device's queries offer the modifier's image for the handle ([`route`]).
        match unsafe { core.device.create_image(&info, None) } {
            Ok(image) => {
                let plane = vk::ImageSubresource {
                    aspect_mask: vk::ImageAspectFlags::MEMORY_PLANE_0_EXT,
                    mip_level: 0,
                    array_layer: 0,
                };
                // SAFETY: the image is the device's, of the modifier tiling, of one plane.
                let laid = unsafe { core.device.get_image_subresource_layout(image, plane) };
                // SAFETY: nothing holds the image, bound to nothing.
                unsafe { core.device.destroy_image(image, None) };
                // The stand-in for a driver that lays its own pitch answers here too.
                let pitch = match (core.stands.plane_layout_own_pitch).load(Ordering::Relaxed) {
                    0 => laid.row_pitch,
                    own => own,
                };
                Some((laid.offset, pitch))
            }
            Err(vk::Result::ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT) => None,
            Err(result) => panic!("{name}: vkCreateImage: {result:?}"),
        }
    }

    /// The pitch the driver lays the rows of a linear image of `shape` for the dma-buf's handle at
    /// (`vkGetImageSubresourceLayout`), which no caller chooses.
    fn linear_pitch(name: &str, device: &Device, shape: Shape) -> u64 {
        let core = device.core();
        let mut external = vk::ExternalMemoryImageCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(shape.format)
            .extent(vk::Extent3D {
                width: shape.width,
                height: shape.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::LINEAR)
            .usage(usage())
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut external);
        let color = vk::ImageSubresource {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            array_layer: 0,
        };
        // SAFETY: the device's queries offer the linear image for the handle ([`route`]); it is the
        // device's, and nothing holds it, bound to nothing.
        unsafe {
            let image = (core.device.create_image(&info, None))
                .unwrap_or_else(|error| panic!("{name}: vkCreateImage: {error:?}"));
            let laid = core.device.get_image_subresource_layout(image, color);
            core.device.destroy_image(image, None);
            laid.row_pitch
        }
    }

    /// The device tests' stand-in a place of the plane layout test runs under.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Stand {
        /// None: the driver answers for itself.
        Off,
        /// The driver refuses the plane (`Stands::plane_layout_refused`).
        Refused,
        /// The driver makes the image and lays its plane at a pitch of its own
        /// (`Stands::plane_layout_moved`).
        Moved,
    }

    /// Where the device's queries give a texture over a dma-buf its explicit modifier image
    /// ([`Route::Explicit`]), in either arm ([`ARMS`]), a texture whose plane the driver refuses
    /// at its place or pitch (`VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT`), or makes
    /// but lays at another place or pitch (its plane's subresource layout read from the image),
    /// each asked here of the device or answered by the device tests' stand-ins ([`Stand`]), or
    /// whose plane ends past the dma-buf (its place plus its height of rows at its pitch) though
    /// its last row ends within it, is the counted copy under `OverCause::PlaneLayout` of the
    /// cause found first, in the order the making checks them (`PlaneLayoutCause::PastDmaBuf`,
    /// `Refused`, `Moved`), its copies counted under `OverCause::PlaneLayout`; one the
    /// driver takes and lays where asked
    /// within the dma-buf is in place. Asked: an `A8Unorm` 96x24 at its tight row of 96 bytes, at
    /// its row rounded up to the linear alignment answer 64 bytes into the dma-buf, at a pitch of
    /// 512 bytes at the dma-buf's first byte, under each stand-in, under the stand-in for a driver
    /// that lays a pitch of its own (`Stands::plane_layout_own_pitch`, [`DRIVERS_PITCH`]) alone and
    /// with the moving one, and then without them, and at
    /// that pitch where its plane ends 256 bytes past the dma-buf; the last three places and
    /// pitches are multiples of 256 bytes, as RADV takes a plane. Its texels read exact either
    /// way.
    #[test]
    fn a_texture_over_a_dma_buf_off_its_drivers_plane_layout_is_copied_under_its_cause() {
        each_device(|name, _, device| {
            let shape = SHAPES[0];
            let test = "dma_buf_modifier plane layout";
            let answer = (device.minimum_linear_texture_alignment(shape.pixel_format))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let rounded = shape.row().next_multiple_of(answer);
            let rows = u64::from(shape.height);
            let len = (64 + rounded * rows)
                .max(PAST_PITCH * rows)
                .next_multiple_of(4096);
            // There its last row ends 160 bytes short of the dma-buf's end, its plane 256 bytes
            // past it.
            let past = len - PAST_PITCH * rows + 256;
            let first = IndexClass::Texture.range().start;
            // The stand-in driver of a pitch of its own lays the plane at 256 bytes, as AMDVLK
            // 2025.Q2.1 lays this one, below the pitch asked.
            let own = DRIVERS_PITCH;
            let places = [
                (0, shape.row(), Stand::Off, 0),
                (64, rounded, Stand::Off, 0),
                (0, PAST_PITCH, Stand::Refused, 0),
                (0, PAST_PITCH, Stand::Moved, 0),
                (0, PAST_PITCH, Stand::Off, own),
                (0, PAST_PITCH, Stand::Moved, own),
                (0, PAST_PITCH, Stand::Off, 0),
                (past, PAST_PITCH, Stand::Off, 0),
            ];
            let count = u32::try_from(2 * places.len()).expect("a count");
            (device.grant_indices(IndexClass::Texture, first, count)).expect("a grant");
            let mut index = first;
            for (refused, arm) in ARMS {
                let routed = route(&device, shape, refused);
                if routed != Route::Explicit {
                    skipped(
                        name,
                        format_args!("{arm}: route {routed:?}, not the explicit image"),
                    );
                    continue;
                }
                refusing(&device, refused);
                let Some((block, file, released)) =
                    import_memfd(name, &device, &round_bytes(len, 0), len)
                else {
                    refusing(&device, false);
                    return;
                };
                let buffer = (device.new_buffer(block.id, 0, len, None)).expect("a buffer");
                let queue = device.new_command_queue(4).expect("a queue");
                let counters = device.counters();
                for (offset, pitch, stand, own) in places {
                    let core = device.core();
                    (core.stands.plane_layout_own_pitch).store(own, Ordering::Relaxed);
                    let answer = drivers_answer(name, &device, shape, offset, pitch);
                    let taken_by_driver = answer == Some((offset, pitch));
                    let said = match answer {
                        Some((at, laid_pitch)) => format!("laid at {at}, pitch {laid_pitch}"),
                        None => "refused".into(),
                    };
                    let ends_past = offset + rows * pitch > len;
                    let before = counters.metrics();
                    (core.stands.plane_layout_refused)
                        .store(stand == Stand::Refused, Ordering::Relaxed);
                    (core.stands.plane_layout_moved)
                        .store(stand == Stand::Moved, Ordering::Relaxed);
                    let made = buffer.new_texture(&shape.descriptor(), Some(index), offset, pitch);
                    (core.stands.plane_layout_refused).store(false, Ordering::Relaxed);
                    (core.stands.plane_layout_moved).store(false, Ordering::Relaxed);
                    (core.stands.plane_layout_own_pitch).store(0, Ordering::Relaxed);
                    let texture = made.unwrap_or_else(|error| {
                        panic!("{name}: a texture over the dma-buf: {error}")
                    });
                    index += 1;
                    // The causes in the order the making checks them: the bound, the driver's
                    // create (or the refusing stand-in), the plane as laid (or the moving one).
                    let cause = match (ends_past, answer, stand) {
                        (true, _, _) => Some(PlaneLayoutCause::PastDmaBuf),
                        (false, None, _) | (false, _, Stand::Refused) => {
                            Some(PlaneLayoutCause::Refused)
                        }
                        (false, Some(_), Stand::Moved) => Some(PlaneLayoutCause::Moved),
                        (false, Some(_), Stand::Off) if !taken_by_driver => {
                            Some(PlaneLayoutCause::Moved)
                        }
                        (false, Some(_), Stand::Off) => None,
                    };
                    let in_place = cause.is_none();
                    let taken = form(&texture);
                    let what = format!(
                        "{name}: {arm}: A8Unorm 96x24 at {offset}, pitch {pitch}, the stand-in \
                         {stand:?}, the stand-in driver's own pitch {own} (0: none)"
                    );
                    let want = match cause {
                        None => "in place".to_string(),
                        Some(cause) => format!("copied, {:?}", OverCause::PlaneLayout(cause)),
                    };
                    assert_eq!(
                        taken, want,
                        "{what}: the driver's answer: {said}; it ends past the dma-buf: \
                         {ends_past}"
                    );
                    let got = read(name, &device, &queue, &texture, shape);
                    assert!(
                        got == texels(shape, offset, pitch, 0),
                        "{what}: {taken}, the driver's answer: {said}: the blit read the CPU's \
                         texels"
                    );
                    let after = counters.metrics();
                    let counted = plane_layout(&after) - plane_layout(&before);
                    match in_place {
                        true => assert_eq!(counted, 0, "{what}"),
                        false => {
                            assert!(counted >= 1, "{what}: {counted} copies under PlaneLayout")
                        }
                    }
                    println!(
                        "{test}: {what}: route {routed:?}, the driver's answer: {said}, it \
                         ends past the dma-buf: {ends_past}; {taken}, {counted} copies under \
                         PlaneLayout"
                    );
                }
                refusing(&device, false);
                drop((queue, buffer, block));
                wait_until(&device, "the release", || released.load(Ordering::SeqCst));
                drop(file);
            }
        });
    }

    /// The misread test's shapes and pitches, by the rule of [`misread_pitch`] (a plane's pitch in
    /// texels times its rows no multiple of 64 texels, nor of 256 bytes' texels), each as the
    /// Radeon RX 550 read it: an `RGBA16Uint` 40x8 (8-byte texels) at 40, 48, 56 and 64 texels,
    /// whose 8 rows make every pitch's slice a multiple of 64 texels; a `BGRA8Unorm` 64x16 at 64,
    /// 68 and 80 texels, 68 no multiple of 64 bytes, which RADV refuses on every GPU before the
    /// driver-bug row is asked; the four layouts the repro (`linear_pitch_repro`) read wrong, an
    /// `RGBA16Uint` 1831x4 at 14,656 and 14,912 bytes and an `RGBA32Uint` 1831x4 at 29,312 and
    /// 29,568 bytes; and 7 rows: a `BGRA8Unorm` 3662x7 at 14,656 bytes (3,664 texels), read at
    /// 3,712, and at 14,848, and an `RGBA16Uint` 1831x7 at 14,720 and 15,104 bytes (1,840 and 1,888
    /// texels, the second a multiple of 256 bytes), read at 1,856 and 1,920, and at 14,848.
    const MISREAD: [(Shape, &[u64]); 6] = [
        (
            Shape {
                pixel_format: PixelFormat::RGBA16Uint,
                format: vk::Format::R16G16B16A16_UINT,
                texel: 8,
                width: 40,
                height: 8,
            },
            &[320, 384, 448, 512],
        ),
        (SHAPES[2], &[256, 272, 320]),
        (
            Shape {
                pixel_format: PixelFormat::RGBA16Uint,
                format: vk::Format::R16G16B16A16_UINT,
                texel: 8,
                width: 1831,
                height: 4,
            },
            &[14656, 14912],
        ),
        (
            Shape {
                pixel_format: PixelFormat::RGBA32Uint,
                format: vk::Format::R32G32B32A32_UINT,
                texel: 16,
                width: 1831,
                height: 4,
            },
            &[29312, 29568],
        ),
        (WIDE[0], &[14656, 14848]),
        (
            Shape {
                pixel_format: PixelFormat::RGBA16Uint,
                format: vk::Format::R16G16B16A16_UINT,
                texel: 8,
                width: 1831,
                height: 7,
            },
            &[14720, 14848, 15104],
        ),
    ];

    /// Where the device's queries give a texture over a dma-buf its explicit modifier image
    /// ([`Route::Explicit`]), in either arm ([`ARMS`]), with the driver-bug row
    /// `DriverBug::LinearPlanePitch` applying (on RADV, and on every
    /// device under the device tests' stand-in `Stands::driver_bugs`), a texture whose
    /// plane the driver takes and lays where asked, its pitch in texels times its rows no multiple
    /// of the slice [`misread_pitch`] names, is the counted copy under
    /// `OverCause::PlaneLayout(PlaneLayoutCause::Misread)`, its copies counted under
    /// `OverCause::PlaneLayout`; any other is in place; one the driver refuses or lays
    /// elsewhere keeps that cause (`Refused`, `Moved`), checked first.
    /// Without the row each plane the driver takes and lays where asked is in place. Every texture
    /// reads its texels exact by a blit ([`MISREAD`]'s shapes and pitches, at the dma-buf's first
    /// byte).
    #[test]
    fn a_texture_over_a_dma_buf_at_a_pitch_its_driver_misreads_is_copied_under_misread() {
        each_device(|name, _, device| {
            let test = "dma_buf_modifier misread";
            let len = (MISREAD.iter())
                .flat_map(|(shape, pitches)| {
                    pitches.iter().map(|pitch| pitch * u64::from(shape.height))
                })
                .max()
                .expect("a pitch")
                .next_multiple_of(4096);
            let cases: usize = MISREAD.iter().map(|(_, pitches)| pitches.len()).sum();
            let first = IndexClass::Texture.range().start;
            let count = u32::try_from(2 * 2 * cases).expect("a count");
            (device.grant_indices(IndexClass::Texture, first, count)).expect("a grant");
            let mut index = first;
            let drivers_row = device
                .core()
                .has_bug(crate::floor::DriverBug::LinearPlanePitch);
            for (refused, arm) in ARMS {
                refusing(&device, refused);
                let Some((block, file, released)) =
                    import_memfd(name, &device, &round_bytes(len, 0), len)
                else {
                    refusing(&device, false);
                    return;
                };
                let buffer = (device.new_buffer(block.id, 0, len, None)).expect("a buffer");
                let queue = device.new_command_queue(4).expect("a queue");
                let counters = device.counters();
                for (shape, pitches) in MISREAD {
                    let routed = route(&device, shape, refused);
                    if routed != Route::Explicit {
                        skipped(
                            name,
                            format_args!(
                                "{arm}: {:?}: route {routed:?}, not the explicit image",
                                shape.pixel_format
                            ),
                        );
                        continue;
                    }
                    for (&pitch, stand) in pitches.iter().flat_map(|p| [(p, false), (p, true)]) {
                        let core = device.core();
                        let answer = drivers_answer(name, &device, shape, 0, pitch);
                        let said = match answer {
                            Some((at, laid_pitch)) => format!("laid at {at}, pitch {laid_pitch}"),
                            None => "refused".into(),
                        };
                        let row = drivers_row || stand;
                        let off = misread_pitch(pitch, u64::from(shape.height), shape.texel);
                        let cause = match answer {
                            None => Some(PlaneLayoutCause::Refused),
                            Some(laid) if laid != (0, pitch) => Some(PlaneLayoutCause::Moved),
                            Some(_) if row && off => Some(PlaneLayoutCause::Misread),
                            Some(_) => None,
                        };
                        let before = counters.metrics();
                        if stand {
                            crate::device::lock(&core.stands.driver_bugs)
                                .push(crate::floor::DriverBug::LinearPlanePitch);
                        }
                        let made = buffer.new_texture(&shape.descriptor(), Some(index), 0, pitch);
                        crate::device::lock(&core.stands.driver_bugs).clear();
                        let texture = made.unwrap_or_else(|error| {
                            panic!("{name}: a texture over the dma-buf: {error}")
                        });
                        index += 1;
                        let taken = form(&texture);
                        let what = format!(
                            "{name}: {arm}: {:?} {}x{} at pitch {pitch} ({} texels), the \
                             driver's row {drivers_row}, the stand-in {stand}",
                            shape.pixel_format,
                            shape.width,
                            shape.height,
                            pitch / shape.texel
                        );
                        let want = match cause {
                            None => "in place".to_string(),
                            Some(cause) => format!("copied, {:?}", OverCause::PlaneLayout(cause)),
                        };
                        let got = read(name, &device, &queue, &texture, shape);
                        let right = got == texels(shape, 0, pitch, 0);
                        let after = counters.metrics();
                        let counted = plane_layout(&after) - plane_layout(&before);
                        println!(
                            "{test}: {what}: the driver's answer: {said}; {taken}, {counted} \
                             copies under PlaneLayout; the blit read {}",
                            if right { "right" } else { "WRONG" }
                        );
                        assert_eq!(taken, want, "{what}: the driver's answer: {said}");
                        assert!(right, "{what}: {taken}: the blit read the CPU's texels");
                        match cause {
                            None => assert_eq!(counted, 0, "{what}"),
                            Some(_) => {
                                assert!(counted >= 1, "{what}: {counted} copies under PlaneLayout")
                            }
                        }
                    }
                }
                refusing(&device, false);
                drop((queue, buffer, block));
                wait_until(&device, "the release", || released.load(Ordering::SeqCst));
                drop(file);
            }
        });
    }

    /// Sets the device tests' stand-in for a process with no fd to spare, which refuses each
    /// duplicate the runtime makes of a dma-buf's fd while it is set
    /// (`Stands::dma_buf_dups_refused`).
    fn sparing_no_fd(device: &Device, refused: bool) {
        (device.core().stands.dma_buf_dups_refused).store(refused, Ordering::Relaxed);
    }

    /// Where the device makes a linear image for a dma-buf ([`Route::Linear`]) but lays its rows
    /// closer than a texture's lie, and takes them as the plane of an explicit modifier image
    /// ([`drivers_answer`]), the texture is that image: in place on an import of its own, with no
    /// copy, its texels read exact by a blit, before and after the CPU writes them again. Asked at
    /// the linear image's own pitch it is the linear image, with no import of its own. Where the
    /// driver refuses the plane (`Stands::plane_layout_refused`), and over a block that holds no fd
    /// for that import ([`sparing_no_fd`]), it stays the linear image's counted copy under
    /// `OverCause::Pitch`. The explicit image is asked where the linear one missed alone:
    /// `Buffer::new_texture` makes no image to ask with at either pitch, and
    /// `Buffer::texture_copy_cause` makes one at the linear image's own pitch and without an fd,
    /// and two where it asks both (`Stands::fit_images`). A Vulkan failure of either question
    /// (`Stands::fail_fit_image`) is `texture_copy_cause`'s error, never an answer of the place:
    /// the next call finds the image. A `BGRA8Unorm` 64x16 at the dma-buf's first byte.
    #[test]
    fn a_texture_over_a_dma_buf_at_a_pitch_its_linear_image_lacks_takes_the_explicit_image() {
        each_device(|name, _, device| {
            let shape = SHAPES[2];
            let d = shape.descriptor();
            let test = "dma_buf_modifier pitch rescue";
            let routed = route(&device, shape, false);
            // The explicit image's offer, as the runtime asks it where the linear image is refused.
            let explicit = route(&device, shape, true);
            if (routed, explicit) != (Route::Linear, Route::Explicit) {
                skipped(
                    name,
                    format_args!("{test}: routes {routed:?} and {explicit:?}"),
                );
                return;
            }
            // The driver's own pitch, and one it does not lay by itself. Both are multiples of 256
            // bytes, which every linear texture alignment divides.
            let own = linear_pitch(name, &device, shape);
            if own < shape.row() || !own.is_multiple_of(256) {
                skipped(
                    name,
                    format_args!("{test}: the linear image's rows lie {own} bytes apart"),
                );
                return;
            }
            let wide = own + 256;
            let len = (wide * u64::from(shape.height)).next_multiple_of(4096);
            let Some((block, file, released)) =
                import_memfd(name, &device, &round_bytes(len, 0), len)
            else {
                return;
            };
            if drivers_answer(name, &device, shape, 0, wide) != Some((0, wide)) {
                skipped(
                    name,
                    format_args!("{test}: the driver takes no plane at {wide}"),
                );
                return;
            }
            let first = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, first, 4)).expect("a grant");
            let buffer = (device.new_buffer(block.id, 0, len, None)).expect("a buffer");
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            let stands = &device.core().stands;
            let imports = || counters.gauges().over_imports;
            let copies = || counters.metrics().over_copies;
            let ask = |pitch| buffer.texture_copy_cause(&d, 0, pitch);
            let asked = || stands.fit_images.load(Ordering::Relaxed);
            let answers = |what: &str, pitch, want: Option<OverCause>, images| {
                let before = asked();
                let got = ask(pitch).unwrap_or_else(|error| panic!("{name}: {what}: {error}"));
                assert_eq!(
                    (got, asked() - before),
                    (want, images),
                    "{name}: {what}: the cause, and the images made to ask"
                );
            };

            // Before any texture: the linear image's own pitch, and the wide one.
            let (held, copied, questions) = (imports(), copies(), asked());
            let linear = (buffer.new_texture(&d, Some(first), 0, own)).expect("a texture");
            assert_eq!(
                (form(&linear).as_str(), imports()),
                ("in place", held),
                "{name}"
            );
            let texture = (buffer.new_texture(&d, Some(first + 1), 0, wide)).expect("a texture");
            assert_eq!(
                (form(&texture).as_str(), imports()),
                ("in place", held + 1),
                "{name}"
            );
            assert_eq!(asked(), questions, "{name}: a making asks with no image");
            answers("the linear image's pitch", own, None, 1);
            answers("the wide pitch", wide, None, 2);
            for round in 0..2 {
                file.write_all_at(&round_bytes(len, round), 0)
                    .expect("the CPU's bytes");
                let got = read(name, &device, &queue, &texture, shape);
                assert!(
                    got == texels(shape, 0, wide, round),
                    "{name}: round {round}"
                );
            }
            assert_eq!(copies(), copied, "{name}: no copy");

            // A failure of the question about the linear image, then of the one about the explicit.
            for at in 1..=2 {
                stands.fail_fit_image.store(at, Ordering::Relaxed);
                assert!(
                    matches!(ask(wide), Err(Error::Vulkan { .. })),
                    "{name}: question {at}"
                );
                assert_eq!(
                    stands.fail_fit_image.load(Ordering::Relaxed),
                    0,
                    "{name}: asked"
                );
            }
            answers("after the failures", wide, None, 2);
            assert_eq!(imports(), held + 1, "{name}: after the failures");

            // The driver refuses the plane.
            stands.plane_layout_refused.store(true, Ordering::Relaxed);
            let refused = buffer.new_texture(&d, Some(first + 2), 0, wide);
            answers("the plane refused", wide, Some(OverCause::Pitch), 2);
            stands.plane_layout_refused.store(false, Ordering::Relaxed);
            let refused = refused.expect("a texture");
            assert_eq!(form(&refused), "copied, Pitch", "{name}: the plane refused");
            let got = read(name, &device, &queue, &refused, shape);
            assert!(
                got == texels(shape, 0, wide, 1),
                "{name}: the plane refused"
            );
            drop((linear, texture, refused, buffer, block));
            wait_until(&device, "the release", || released.load(Ordering::SeqCst));

            // A block with no fd of the dma-buf.
            sparing_no_fd(&device, true);
            let bare = import_memfd(name, &device, &round_bytes(len, 0), len);
            sparing_no_fd(&device, false);
            let (block, _file, released) = bare.expect("a dma-buf, as before");
            assert!(!holds_duplicate(&block), "{name}");
            let buffer = (device.new_buffer(block.id, 0, len, None)).expect("a buffer");
            let texture = (buffer.new_texture(&d, Some(first + 3), 0, wide)).expect("a texture");
            assert_eq!(form(&texture), "copied, Pitch", "{name}: no fd");
            let before = asked();
            let cause = (buffer.texture_copy_cause(&d, 0, wide)).expect("an answer");
            assert_eq!(
                (cause, asked() - before),
                (Some(OverCause::Pitch), 1),
                "{name}: no fd: the linear image alone is asked"
            );
            let got = read(name, &device, &queue, &texture, shape);
            assert!(got == texels(shape, 0, wide, 0), "{name}: no fd");
            assert_eq!(imports(), held, "{name}: no import of its own");
            drop((texture, buffer, block));
            wait_until(&device, "the release", || released.load(Ordering::SeqCst));
            println!("{test}: {name}: in place at pitch {wide}, the linear image at {own}");
        });
    }

    /// Whether `block`, a dma-buf's one import, holds its own duplicate of the dma-buf's fd
    /// (`memory::Block::dma_buf`).
    fn holds_duplicate(block: &Block) -> bool {
        let (_, held) = block.held().expect("a live block");
        let (import, _) = held.beneath().expect("the import beneath it");
        import.dma_buf.is_some()
    }

    /// Where the device's queries give a texture over a dma-buf its explicit modifier image
    /// ([`Route::Explicit`]), in either arm ([`ARMS`]), a texture whose own import of the dma-buf
    /// finds no fd to spare is the counted copy under `OverCause::Allocations`, which
    /// `Buffer::texture_copy_cause` answers before it is made, its copies counted
    /// under it: over a block whose import found no fd to spare, which
    /// holds no duplicate of the dma-buf's fd, and over a block that holds its duplicate while the
    /// texture's own duplicate finds none. With fds to spare again, the texture over the second
    /// block is in place, and the answer `None`. Where they give the linear image
    /// ([`Route::Linear`]), which takes no fd of its own, each texture is in place. The device
    /// tests' stand-in for a process with no fd to spare, `Stands::dma_buf_dups_refused`, refuses
    /// each duplicate while it is set ([`sparing_no_fd`]). A `BGRA8Unorm` 64x16 at the dma-buf's
    /// first byte, its rows 256 bytes apart, as RADV takes a plane; its texels read exact in
    /// every form.
    #[test]
    fn a_texture_over_a_dma_buf_with_no_fd_to_spare_is_copied_under_allocations() {
        each_device(|name, _, device| {
            let shape = SHAPES[2];
            let test = "dma_buf_modifier no spare fd";
            let pitch = shape.row().next_multiple_of(256);
            let len = (pitch * u64::from(shape.height)).next_multiple_of(4096);
            let d = shape.descriptor();
            let first = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, first, 6)).expect("a grant");
            let mut index = first;
            for (refused, arm) in ARMS {
                let routed = route(&device, shape, refused);
                if routed == Route::Copy {
                    skipped(
                        name,
                        format_args!("{arm}: route {routed:?}, no image in place"),
                    );
                    continue;
                }
                refusing(&device, refused);
                // A block whose import found no fd to spare, and one that found one.
                sparing_no_fd(&device, true);
                let spent = import_memfd(name, &device, &round_bytes(len, 0), len);
                sparing_no_fd(&device, false);
                let Some((spent, spent_file, spent_released)) = spent else {
                    refusing(&device, false);
                    return;
                };
                let Some((spare, spare_file, spare_released)) =
                    import_memfd(name, &device, &round_bytes(len, 0), len)
                else {
                    refusing(&device, false);
                    return;
                };
                // A block holds a duplicate on a device that may lay the explicit image.
                let core = device.core();
                let duplicates = core.exports.foreign && core.exports.modifiers;
                let held = (holds_duplicate(&spent), holds_duplicate(&spare));
                assert_eq!(
                    held,
                    (false, duplicates),
                    "{name}: {arm}: the blocks' duplicates, with no fd to spare and with one"
                );
                let queue = device.new_command_queue(4).expect("a queue");
                let counters = device.counters();
                let mut textures = Vec::new();
                for (block, spared) in [(&spent, true), (&spare, false), (&spare, true)] {
                    let holds = holds_duplicate(block);
                    let buffer = (device.new_buffer(block.id, 0, len, None)).expect("a buffer");
                    let before = counters.metrics();
                    sparing_no_fd(&device, !spared);
                    let cause = buffer.texture_copy_cause(&d, 0, pitch);
                    let made = buffer.new_texture(&d, Some(index), 0, pitch);
                    sparing_no_fd(&device, false);
                    let cause = cause.unwrap_or_else(|error| panic!("{name}: the cause: {error}"));
                    let texture = made.unwrap_or_else(|error| {
                        panic!("{name}: a texture over the dma-buf: {error}")
                    });
                    index += 1;
                    let taken = form(&texture);
                    let what = format!(
                        "{name}: {arm}: BGRA8Unorm 64x16, pitch {pitch}, the block holds its \
                         duplicate: {holds}, the texture's own finds an fd: {spared}"
                    );
                    let spends = routed == Route::Explicit && !(holds && spared);
                    let (want, cause_wanted) = match spends {
                        true => ("copied, Allocations", Some(crate::OverCause::Allocations)),
                        false => ("in place", None),
                    };
                    assert_eq!(taken, want, "{what}: route {routed:?}");
                    assert_eq!(cause, cause_wanted, "{what}: route {routed:?}: the answer");
                    let got = read(name, &device, &queue, &texture, shape);
                    assert!(
                        got == texels(shape, 0, pitch, 0),
                        "{what}: the blit read the CPU's texels"
                    );
                    let counted = allocations(&counters.metrics()) - allocations(&before);
                    match spends {
                        true => assert!(counted >= 1, "{what}: {counted} copies under Allocations"),
                        false => assert_eq!(counted, 0, "{what}"),
                    }
                    println!(
                        "{test}: {what}: route {routed:?}, answered {cause:?}, {taken}, {counted} \
                         copies under Allocations"
                    );
                    textures.push((texture, buffer));
                }
                refusing(&device, false);
                drop((textures, queue, spent, spare));
                wait_until(&device, "the releases", || {
                    spent_released.load(Ordering::SeqCst) && spare_released.load(Ordering::SeqCst)
                });
                drop((spent_file, spare_file));
            }
        });
    }

    /// Where the device's queries give a texture over a dma-buf its explicit modifier image
    /// ([`Route::Explicit`]), in either arm ([`ARMS`]), each such texture in place holds its own
    /// import of the dma-buf, one live allocation ([`Gauges::blocks`](crate::Gauges::blocks)) and
    /// one of `Gauges::over_imports`, its pages counted once: the dma-buf's import's bytes and the
    /// surface imports' gauges do not move. The over imports take at most half the device's
    /// allocation count, the rest left for everything else: with the device tests' allocation
    /// cap at twice two past the live allocations, standing for the device's
    /// `maxMemoryAllocationCount`, the textures take imports up to half the cap, the next two
    /// are the counted copy under `OverCause::Allocations`, their texels read exact, and the live
    /// allocations stay two short of the cap. Once all are dropped, the gauges fall back.
    #[test]
    fn a_texture_over_a_dma_buf_takes_its_own_import_below_the_allocation_bound_and_the_copy_past_it(
    ) {
        each_device(|name, _, device| {
            let shape = SHAPES[0];
            let test = "dma_buf_modifier allocations";
            let answer = (device.minimum_linear_texture_alignment(shape.pixel_format))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let pitch = shape.row().next_multiple_of(answer);
            let len = (pitch * u64::from(shape.height)).next_multiple_of(4096);
            let first = IndexClass::Texture.range().start;
            const GRANTED: u32 = 128;
            (device.grant_indices(IndexClass::Texture, first, GRANTED)).expect("a grant");
            let mut index = first;
            for (refused, arm) in ARMS {
                let routed = route(&device, shape, refused);
                if routed != Route::Explicit {
                    skipped(
                        name,
                        format_args!("{arm}: route {routed:?}, not the explicit image"),
                    );
                    continue;
                }
                refusing(&device, refused);
                let Some((block, file, released)) =
                    import_memfd(name, &device, &round_bytes(len, 0), len)
                else {
                    refusing(&device, false);
                    return;
                };
                let buffer = (device.new_buffer(block.id, 0, len, None)).expect("a buffer");
                let queue = device.new_command_queue(4).expect("a queue");
                let counters = device.counters();
                // A Private texture of the shape made and read first, so the copies below take no
                // allocation the cap would refuse: their images' place in a texture block, and the
                // reads' Shared memory.
                let warm = (device.new_texture(&shape.descriptor(), Some(index)))
                    .unwrap_or_else(|error| panic!("{name}: a Private texture: {error}"));
                index += 1;
                read(name, &device, &queue, &warm, shape);
                let core = std::sync::Arc::clone(device.core());
                // The block-maker thread's internals made and its makes ahead of need held: the
                // allocations counted below are the textures' alone.
                core.pool.await_internals();
                let _ahead = core.pool.hold_ahead();
                let before = counters.gauges();
                let cap = u32::try_from(2 * (before.blocks + 2)).expect("a cap");
                let bound = u64::from(cap / 2);
                core.stands.allocation_cap.store(cap, Ordering::Relaxed);
                // The textures in place up to the bound, and two past it.
                let in_place = bound - before.over_imports;
                let made = u32::try_from(in_place + 2).expect("a count");
                assert!(
                    index - first + made <= GRANTED,
                    "{name}: {arm}: {made} textures past the grant"
                );
                let metrics = counters.metrics();
                let textures: Vec<Texture> = (0..made)
                    .map(|at| {
                        (buffer.new_texture(&shape.descriptor(), Some(index + at), 0, pitch))
                            .unwrap_or_else(|error| {
                                panic!("{name}: a texture over the dma-buf: {error}")
                            })
                    })
                    .collect();
                index += made;
                let forms: Vec<String> = textures.iter().map(form).collect();
                let during = counters.gauges();
                for texture in &textures {
                    let got = read(name, &device, &queue, texture, shape);
                    assert!(
                        got == texels(shape, 0, pitch, 0),
                        "{name}: {arm}: the blit read the CPU's texels"
                    );
                }
                let counted = allocations(&counters.metrics()) - allocations(&metrics);
                core.stands.allocation_cap.store(0, Ordering::Relaxed);
                println!(
                    "{test}: {name}: {arm}: route {routed:?}, cap {cap}, bound {bound}: forms \
                     {forms:?}; blocks {} -> {}, over imports {} -> {}, import bytes {} -> {}, surface import bytes \
                     {} -> {}; {counted} copies under Allocations",
                    before.blocks,
                    during.blocks,
                    before.over_imports,
                    during.over_imports,
                    before.import_bytes,
                    during.import_bytes,
                    before.surface_import_bytes,
                    during.surface_import_bytes,
                );
                let mut wanted = vec!["in place"; in_place as usize];
                wanted.extend(["copied, Allocations"; 2]);
                assert_eq!(
                    forms, wanted,
                    "{name}: {arm}: the forms up to half the cap and past it"
                );
                assert_eq!(
                    (during.blocks, during.over_imports),
                    (before.blocks + in_place, bound),
                    "{name}: {arm}: one allocation and one over import a texture in place"
                );
                assert!(
                    during.blocks + 2 <= u64::from(cap),
                    "{name}: {arm}: {} of {cap} allocations live: none left for the rest",
                    during.blocks
                );
                assert_eq!(
                    (
                        during.imports,
                        during.import_bytes,
                        during.surface_imports,
                        during.surface_import_bytes
                    ),
                    (
                        before.imports,
                        before.import_bytes,
                        before.surface_imports,
                        before.surface_import_bytes
                    ),
                    "{name}: {arm}: the dma-buf's pages counted once"
                );
                assert!(
                    counted >= 2,
                    "{name}: {arm}: {counted} copies under Allocations"
                );
                drop(textures);
                wait_until(&device, "the over imports' free", || {
                    counters.gauges().over_imports == before.over_imports
                });
                assert_eq!(
                    counters.gauges().blocks,
                    before.blocks,
                    "{name}: {arm}: the blocks fall back"
                );
                refusing(&device, false);
                drop((queue, warm, buffer, block));
                wait_until(&device, "the release", || released.load(Ordering::SeqCst));
                drop(file);
            }
        });
    }

    /// The process's open file descriptors: how many, and the numbers of those that name the
    /// file `of` names (its device and inode).
    fn open_fds(of: (u64, u64)) -> (usize, Vec<i32>) {
        use std::os::unix::fs::MetadataExt;
        let entries: Vec<_> = (std::fs::read_dir("/proc/self/fd").expect("the process's fds"))
            .filter_map(Result::ok)
            .collect();
        let naming = (entries.iter())
            .filter(|entry| {
                (std::fs::metadata(entry.path())).is_ok_and(|meta| (meta.dev(), meta.ino()) == of)
            })
            .filter_map(|entry| entry.file_name().to_str()?.parse().ok())
            .collect();
        (entries.len(), naming)
    }

    /// A dma-buf's import as [`import_counted`] makes it.
    struct Counted {
        block: Block,
        /// The memfd under the dma-buf.
        file: File,
        /// Set once the import's release ran.
        released: Arc<AtomicBool>,
        /// The file the dma-buf is: its device and inode.
        of: (u64, u64),
        /// The numbers of the fds that named the dma-buf just before the import.
        before: Vec<i32>,
    }

    /// A dma-buf of `len` bytes, the CPU's bytes of round 0 written, imported
    /// ([`Device::import_dma_buf`]); `None`, said, where the device or the host
    /// takes none.
    fn import_counted(name: &str, device: &Device, len: u64) -> Option<Counted> {
        use std::os::unix::fs::MetadataExt;
        if device.core().imports.dma_buf.is_none() {
            skipped(name, "imports no dma-buf");
            return None;
        }
        let memfd = memfd(len);
        let Some(fd) = udmabuf(&memfd, 0, len) else {
            skipped(name, "no /dev/udmabuf here");
            return None;
        };
        let meta = File::from(fd.try_clone().expect("a duplicate"))
            .metadata()
            .expect("the dma-buf's metadata");
        let of = (meta.dev(), meta.ino());
        let file = File::from(memfd);
        (file.write_all_at(&round_bytes(len, 0), 0)).expect("the CPU's bytes");
        let (release, released) = releasing();
        let (_, before) = open_fds(of);
        match device.import_dma_buf((fd, len), len, release) {
            Ok((block, _)) => Some(Counted {
                block,
                file,
                released,
                of,
                before,
            }),
            Err(Error::Limit(Limit::ImportType { .. } | Limit::ImportCoherence { .. })) => {
                skipped(name, "no type taken for the dma-buf");
                None
            }
            Err(error) => panic!("{name}: the import: {error}"),
        }
    }

    /// Where the device's queries give a texture over a dma-buf its explicit modifier image
    /// ([`Route::Explicit`]), in either arm ([`ARMS`]), a texture whose own import of the dma-buf
    /// fails is refused with the driver's error, holding no allocation and no over import
    /// ([`Gauges::blocks`](crate::Gauges::blocks), `Gauges::over_imports`), and the runtime closes
    /// its duplicate of the dma-buf's fd only where that number still names the dma-buf: a driver
    /// that fails the import with the fd left open (the device tests' stand-in,
    /// `Stands::over_import_refused`) leaves the fds naming the dma-buf as they were before the
    /// texture, the duplicate closed; a driver that fails it after closing the fd, whose number
    /// another file has taken since (`Stands::over_import_fd_reused`, which gives the number to
    /// `/dev/null`), leaves that number open, naming that file. With neither, the texture is in
    /// place. A `BGRA8Unorm` 64x16 at the dma-buf's first byte, its rows 256 bytes apart.
    #[test]
    fn a_texture_whose_own_dma_buf_import_fails_closes_only_its_own_fd() {
        each_device(|name, _, device| {
            use std::os::fd::{FromRawFd, OwnedFd};
            use std::os::unix::fs::MetadataExt;
            let shape = SHAPES[2];
            let test = "dma_buf_modifier import failure";
            let pitch = shape.row().next_multiple_of(256);
            let len = (pitch * u64::from(shape.height)).next_multiple_of(4096);
            let d = shape.descriptor();
            let null = std::fs::metadata("/dev/null").expect("/dev/null");
            let null_of = (null.dev(), null.ino());
            let first = IndexClass::Texture.range().start;
            // Three textures in each arm: the two refused, then the one in place.
            (device.grant_indices(IndexClass::Texture, first, 6)).expect("a grant");
            let mut index = first;
            let counters = device.counters();
            for (refused, arm) in ARMS {
                let routed = route(&device, shape, refused);
                if routed != Route::Explicit {
                    skipped(
                        name,
                        format_args!("{arm}: route {routed:?}, not the explicit image"),
                    );
                    continue;
                }
                refusing(&device, refused);
                let Some(Counted {
                    block,
                    file,
                    released,
                    of,
                    ..
                }) = import_counted(name, &device, len)
                else {
                    refusing(&device, false);
                    return;
                };
                let buffer = (device.new_buffer(block.id, 0, len, None)).expect("a buffer");
                let core = device.core();
                // The block-maker thread's internals made and its makes ahead of need held: the
                // allocations counted below are the textures' alone.
                core.pool.await_internals();
                let _ahead = core.pool.hold_ahead();
                for reused in [false, true] {
                    let stand_in = match reused {
                        false => &core.stands.over_import_refused,
                        true => &core.stands.over_import_fd_reused,
                    };
                    let (_, dma_buf_before) = open_fds(of);
                    let (_, null_before) = open_fds(null_of);
                    let gauges = counters.gauges();
                    stand_in.store(true, Ordering::Relaxed);
                    let made = buffer.new_texture(&d, Some(index), 0, pitch);
                    stand_in.store(false, Ordering::Relaxed);
                    index += 1;
                    let (_, dma_buf_after) = open_fds(of);
                    let (_, null_after) = open_fds(null_of);
                    let taken: Vec<i32> = (null_after.iter())
                        .filter(|number| !null_before.contains(number))
                        .copied()
                        .collect();
                    // The numbers `/dev/null` took are the test's to close.
                    for &number in &taken {
                        // SAFETY: an fd no one else owns: the stand-in opened it, and the runtime
                        // left it open.
                        drop(unsafe { OwnedFd::from_raw_fd(number) });
                    }
                    let what = format!(
                        "{name}: {arm}: the driver closed the fd and another file took its \
                         number: {reused}"
                    );
                    let error = match made {
                        Ok(_) => panic!("{what}: the texture was made"),
                        Err(error) => error,
                    };
                    assert!(
                        matches!(
                            error,
                            Error::Vulkan {
                                result: vk::Result::ERROR_INVALID_EXTERNAL_HANDLE,
                                ..
                            }
                        ),
                        "{what}: refused with the driver's error: {error}"
                    );
                    let after = counters.gauges();
                    assert_eq!(
                        (after.blocks, after.over_imports),
                        (gauges.blocks, gauges.over_imports),
                        "{what}: the allocations and over imports"
                    );
                    assert_eq!(
                        dma_buf_after, dma_buf_before,
                        "{what}: the fds naming the dma-buf"
                    );
                    assert_eq!(
                        taken.len(),
                        usize::from(reused),
                        "{what}: the numbers left open naming /dev/null ({taken:?})"
                    );
                    println!(
                        "{test}: {what}: route {routed:?}, refused: {error}; fds naming the \
                         dma-buf {dma_buf_before:?} before, {dma_buf_after:?} after; numbers left \
                         open naming /dev/null: {taken:?}"
                    );
                }
                let texture = (buffer.new_texture(&d, Some(index), 0, pitch))
                    .unwrap_or_else(|error| panic!("{name}: a texture over the dma-buf: {error}"));
                index += 1;
                let taken = form(&texture);
                assert_eq!(taken, "in place", "{name}: {arm}: with neither stand-in");
                println!("{test}: {name}: {arm}: route {routed:?}, with neither stand-in: {taken}");
                refusing(&device, false);
                drop((texture, buffer, block));
                // The texture's own import too, which the block-maker thread frees apart from the
                // block's: the next arm counts no fall of it.
                wait_until(&device, "the releases", || {
                    released.load(Ordering::SeqCst) && counters.gauges().over_imports == 0
                });
                drop(file);
            }
        });
    }

    /// Where the device makes a dma-buf surface in place, one whose plane's own import of the
    /// surface's dma-buf fails is refused with the driver's error, holding no allocation and no
    /// import, and the runtime closes the fd it gave that import only where its number still names
    /// the dma-buf, under the two stand-ins of
    /// `a_texture_whose_own_dma_buf_import_fails_closes_only_its_own_fd`: the process holds as many
    /// fds after the refusal as before, and one more where the driver closed the fd and
    /// `/dev/null` took its number, which stays open. With neither, the surface is in place again.
    /// One `BGRA8Unorm` plane of 64x16.
    #[test]
    fn a_surface_whose_own_dma_buf_import_fails_closes_only_its_own_fd() {
        each_device(|name, _, device| {
            use std::os::fd::{FromRawFd, OwnedFd};
            use std::os::unix::fs::MetadataExt;
            let test = "dma_buf surface import failure";
            let null = std::fs::metadata("/dev/null").expect("/dev/null");
            let null_of = (null.dev(), null.ino());
            let planes = [PlaneSpec {
                descriptor: SHAPES[2].descriptor(),
                index: None,
                rows_below: 0,
            }];
            let spec = SurfaceSpec::new(ExportHandle::DmaBuf, &planes);
            let form = || {
                let (_surface, export) = match device.new_exported_surface(&spec) {
                    Ok(made) => made,
                    Err(Error::Limit(limit)) => {
                        println!("{test}: {name}: {limit:?}");
                        return None;
                    }
                    Err(error) => panic!("{name}: a surface: {error}"),
                };
                Some(export.form)
            };
            let first = form();
            if first != Some(SurfaceForm::InPlace) {
                skipped(
                    name,
                    format_args!("no dma-buf surface in place ({first:?})"),
                );
                return;
            }
            let core = device.core();
            let counters = device.counters();
            let held = || {
                let gauges = counters.gauges();
                (gauges.surface_imports, gauges.surface_import_bytes)
            };
            wait_until(&device, "the first surface's free", || held() == (0, 0));
            core.pool.await_internals();
            let _ahead = core.pool.hold_ahead();
            for reused in [false, true] {
                let stand_in = match reused {
                    false => &core.stands.over_import_refused,
                    true => &core.stands.over_import_fd_reused,
                };
                let blocks = counters.gauges().blocks;
                let (fds, null_before) = open_fds(null_of);
                stand_in.store(true, Ordering::Relaxed);
                let made = device.new_exported_surface(&spec);
                stand_in.store(false, Ordering::Relaxed);
                let (fds_after, null_after) = open_fds(null_of);
                let taken: Vec<i32> = (null_after.iter())
                    .filter(|number| !null_before.contains(number))
                    .copied()
                    .collect();
                // The numbers `/dev/null` took are the test's to close.
                for &number in &taken {
                    // SAFETY: an fd no one else owns: the stand-in opened it, and the runtime left
                    // it open.
                    drop(unsafe { OwnedFd::from_raw_fd(number) });
                }
                let what = format!(
                    "{name}: the driver closed the fd and another file took its number: {reused}"
                );
                let error = match made {
                    Ok(_) => panic!("{what}: the surface was made"),
                    Err(error) => error,
                };
                assert!(
                    matches!(
                        error,
                        Error::Vulkan {
                            result: vk::Result::ERROR_INVALID_EXTERNAL_HANDLE,
                            ..
                        }
                    ),
                    "{what}: refused with the driver's error: {error}"
                );
                assert_eq!(
                    (counters.gauges().blocks, held()),
                    (blocks, (0, 0)),
                    "{what}: the allocations and the surface's imports"
                );
                assert_eq!(
                    (taken.len(), fds_after),
                    (usize::from(reused), fds + usize::from(reused)),
                    "{what}: the numbers left open naming /dev/null ({taken:?}), and the \
                     process's fds"
                );
                println!("{test}: {what}: refused: {error}; numbers left open {taken:?}");
            }
            assert_eq!(form(), Some(SurfaceForm::InPlace), "{name}: with neither");
        });
    }

    /// Where a texture over a dma-buf may take the explicit modifier image (the device has the
    /// foreign queue family and the modifier extension), each dma-buf import holds exactly one
    /// duplicate of the dma-buf's fd, its own (`memory::Block::dma_buf`): an fd that names the
    /// dma-buf, at a number no fd held just before the import. The fds a driver keeps of an
    /// import are counted on a control import made in each arm ([`ARMS`]) with no fd to spare
    /// (the device tests' stand-in, `Stands::dma_buf_dups_refused`), whose block holds no
    /// duplicate. Counted exactly against it, with the dma-buf's fd alone naming it before the
    /// import: the import leaves the control's count and one; a texture over it in place over
    /// the explicit image ([`Route::Explicit`]) adds the control's count, its own duplicate handed
    /// to its own import as the dma-buf's fd is handed to the block's, and one over the linear
    /// image or copied adds none; the consumer's drop of the block and the buffer while the
    /// texture lives closes none; and once the texture is gone too and the import's release ran,
    /// none name the dma-buf. Over 200 iterations of the import, the texture read by a blit and
    /// their drops, the process's open fds are as many after the 100th as after the 200th.
    #[test]
    fn a_dma_buf_import_holds_one_fd_of_its_own_while_it_or_a_texture_over_it_lives() {
        each_device(|name, _, device| {
            use std::os::fd::AsRawFd;
            let shape = SHAPES[0];
            let test = "dma_buf_modifier fds";
            let core = device.core();
            if !(core.exports.foreign && core.exports.modifiers) {
                skipped(name, "no foreign queue family or modifier extension");
                return;
            }
            let answer = (device.minimum_linear_texture_alignment(shape.pixel_format))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let pitch = shape.row().next_multiple_of(answer);
            let len = (pitch * u64::from(shape.height)).next_multiple_of(4096);
            let first = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, first, 1)).expect("a grant");
            let queue = device.new_command_queue(4).expect("a queue");
            for (refused, arm) in ARMS {
                let routed = route(&device, shape, refused);
                refusing(&device, refused);
                // The control: the fds the driver keeps of an import, with no duplicate of ours.
                sparing_no_fd(&device, true);
                let control = import_counted(name, &device, len);
                sparing_no_fd(&device, false);
                let Some(control) = control else {
                    refusing(&device, false);
                    return;
                };
                assert!(
                    !holds_duplicate(&control.block),
                    "{name}: {arm}: the control's block holds no duplicate"
                );
                assert_eq!(
                    control.before.len(),
                    1,
                    "{name}: {arm}: the control's dma-buf fd"
                );
                let kept = open_fds(control.of).1.len();
                drop(control.block);
                wait_until(&device, "the control's release", || {
                    control.released.load(Ordering::SeqCst)
                });
                wait_until(&device, "the control's fds closed", || {
                    open_fds(control.of).1.is_empty()
                });
                drop(control.file);
                let texture_kept = match routed {
                    Route::Explicit => kept,
                    Route::Linear | Route::Copy => 0,
                };
                let mut counts = Vec::new();
                for iteration in 1..=200 {
                    let Some(Counted {
                        block,
                        file,
                        released,
                        of,
                        before,
                    }) = import_counted(name, &device, len)
                    else {
                        refusing(&device, false);
                        return;
                    };
                    let what = format!("{name}: {arm}: iteration {iteration}");
                    assert_eq!(
                        before.len(),
                        1,
                        "{what}: the dma-buf's fd before the import"
                    );
                    let (_, imported) = open_fds(of);
                    let duplicate = {
                        let (_, held) = block.held().expect("a live block");
                        let (import, _) = held.beneath().expect("the import beneath it");
                        (import.dma_buf.as_ref()).map(AsRawFd::as_raw_fd)
                    };
                    let duplicate = duplicate.expect("the block's duplicate");
                    assert!(
                        imported.contains(&duplicate) && !before.contains(&duplicate),
                        "{what}: the block's duplicate {duplicate} names the dma-buf, a number no \
                         fd held before the import ({before:?}, then {imported:?})"
                    );
                    assert_eq!(
                        imported.len(),
                        kept + 1,
                        "{what}: the driver's {kept} and the block's duplicate ({imported:?})"
                    );
                    let buffer = (device.new_buffer(block.id, 0, len, None)).expect("a buffer");
                    let texture = (buffer.new_texture(&shape.descriptor(), Some(first), 0, pitch))
                        .unwrap_or_else(|error| {
                            panic!("{name}: a texture over the dma-buf: {error}")
                        });
                    let got = read(name, &device, &queue, &texture, shape);
                    assert!(
                        got == texels(shape, 0, pitch, 0),
                        "{what}: the blit read the CPU's texels"
                    );
                    let (_, textured) = open_fds(of);
                    let taken = form(&texture);
                    assert_eq!(
                        textured.len(),
                        imported.len() + texture_kept,
                        "{what}: route {routed:?}, {taken}: the texture's fds ({textured:?})"
                    );
                    drop((buffer, block));
                    let (_, held) = open_fds(of);
                    assert_eq!(
                        held, textured,
                        "{what}: the fds while the texture alone holds the import"
                    );
                    drop(texture);
                    wait_until(&device, "the release", || released.load(Ordering::SeqCst));
                    wait_until(&device, "the dma-buf's fds closed", || {
                        open_fds(of).1.is_empty()
                    });
                    drop(file);
                    if iteration == 1 {
                        println!(
                            "{test}: {what}: route {routed:?}, {taken}: the driver keeps {kept} \
                             fds of an import (the control's); fds naming the dma-buf: {} \
                             before the import, {} after it, {} with the texture, {} with the \
                             texture alone, 0 after",
                            before.len(),
                            imported.len(),
                            textured.len(),
                            held.len()
                        );
                    }
                    if iteration == 100 || iteration == 200 {
                        counts.push(open_fds(of).0);
                    }
                }
                refusing(&device, false);
                println!(
                    "{test}: {name}: {arm}: route {routed:?}, open fds after iterations 100 and \
                     200: {counts:?}"
                );
                assert_eq!(
                    counts[0], counts[1],
                    "{name}: {arm}: the open fds flat from 100 to 200"
                );
            }
        });
    }
}
