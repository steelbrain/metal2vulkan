//! Exported surfaces of the consumer's DRM format modifiers (`SurfaceSpec::modifiers`), under a
//! device cfg on a Unix host, on every device of the cfg's kind; the device's own list for the
//! plane's format stands in for a compositor's, `DRM_FORMAT_MOD_LINEAR` left out where it lists
//! another (on lavapipe, which lists `DRM_FORMAT_MOD_LINEAR` alone, that one):
//!
//! - a dma-buf's `BGRA8Unorm` plane of 64 by 64, rendered and read, asked once for the listed
//!   modifiers of each count of memory planes, is in place as an image of one of them, the
//!   driver's choice, which the export names with each of its memory planes, printed (offset and
//!   row pitch as the driver laid them); its buffer is the bytes of a linear plane, read through
//!   a blit, and `Gap::TiledSurfaceBuffer` for any other modifier; a second
//!   device of the same physical device stands in for the other API and imports the dma-buf as an
//!   image of the export's modifier and memory planes: it reads what rt wrote by
//!   `Texture::replace_region`, and rt reads by `Texture::get_bytes` what it wrote, texel for texel
//!   both ways;
//! - modifiers the device does not list leave the surface the form it takes with none, the
//!   export's modifier `DRM_FORMAT_MOD_LINEAR`;
//! - modifiers with another handle than a dma-buf, or with two planes, are
//!   `Refusal::SurfaceModifiers`, on every device, whatever it exports;
//! - views of a plane made with no index, as the consumer's views over a surface plane: one in
//!   its own format at a granted index, which a draw samples texel for texel, one in its sRGB
//!   sibling where every modifier asked samples that format, and one at the index a view of
//!   another texture held, which a draw samples as the plane's; a view in each of three formats
//!   of the texel's size is made, or `Gap::TextureView` of `SurfacePixelFormat` where the image
//!   does not list it, never another answer;
//! - the other API may access a surface once the completed handler of rt's command buffer that
//!   wrote it runs, with no fence of the runtime's: the stand-in, started by the handler's word,
//!   reads rt's write exactly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod on_device {
    use crate::buffer::BufferObject;
    use crate::tests::command::on_device::{each_device, finished, PATIENCE};
    use crate::tests::devices_of_the_cfgs_kind;
    use crate::tests::draw::on_device::{
        descriptor, examples, pass, read, run, target, vertices, Buffers, CONSTEXPR, SIDE,
    };
    use crate::tests::labels::Label;
    use crate::tests::surface::on_device::{bytes_of, fill, shared};
    use crate::{
        BufferLayout, CommandQueue, Device, Error, ExportHandle, Gap, HostBytes, IndexClass,
        PixelFormat, PlaneLayout, PlaneSpec, PrimitiveType, Refusal, Region, RenderPipelineState,
        SurfaceForm, SurfaceSpec, Texture, TextureDescriptor, TexturePlace, TextureType,
        TextureUsage, TextureViewKind,
    };
    use ash::vk;
    use std::os::fd::{AsRawFd, IntoRawFd};

    /// `DRM_FORMAT_MOD_LINEAR`.
    const LINEAR: u64 = 0;

    /// The first texture index the views test grants.
    const FIRST: u32 = 4096;

    /// Whether the device exports a dma-buf with the foreign queue family and the modifier
    /// extension, which a surface of modifiers needs.
    pub(crate) fn offers(device: &Device) -> bool {
        let exports = &device.core().exports;
        exports.offers(ExportHandle::DmaBuf) && exports.foreign && exports.drm().is_some()
    }

    /// The device's modifiers for `format`, each with its memory planes and tiling features.
    pub(crate) fn listed(
        device: &Device,
        format: vk::Format,
    ) -> Vec<(u64, u32, vk::FormatFeatureFlags2)> {
        let raw = device.raw();
        let mut list = vk::DrmFormatModifierPropertiesList2EXT::default();
        let mut properties = vk::FormatProperties2::default().push_next(&mut list);
        // SAFETY: the physical device is the instance's, of Vulkan 1.3.
        unsafe {
            (raw.instance).get_physical_device_format_properties2(
                raw.physical_device,
                format,
                &mut properties,
            )
        };
        let count = list.drm_format_modifier_count as usize;
        let mut entries = vec![vk::DrmFormatModifierProperties2EXT::default(); count];
        let mut list = vk::DrmFormatModifierPropertiesList2EXT::default()
            .drm_format_modifier_properties(&mut entries);
        let mut properties = vk::FormatProperties2::default().push_next(&mut list);
        // SAFETY: as above; `entries` holds the count the device answered.
        unsafe {
            (raw.instance).get_physical_device_format_properties2(
                raw.physical_device,
                format,
                &mut properties,
            )
        };
        let written = list.drm_format_modifier_count as usize;
        entries.truncate(written);
        (entries.iter())
            .map(|e| {
                let features = e.drm_format_modifier_tiling_features;
                (
                    e.drm_format_modifier,
                    e.drm_format_modifier_plane_count,
                    features,
                )
            })
            .collect()
    }

    /// What the test asks of `listed`, as a compositor's list: every modifier but
    /// `DRM_FORMAT_MOD_LINEAR` where it lists another, else `DRM_FORMAT_MOD_LINEAR` alone.
    pub(crate) fn asked(listed: &[(u64, u32, vk::FormatFeatureFlags2)]) -> Vec<u64> {
        let tiled: Vec<u64> = (listed.iter().map(|&(m, ..)| m))
            .filter(|&m| m != LINEAR)
            .collect();
        match tiled.is_empty() {
            true => vec![LINEAR],
            false => tiled,
        }
    }

    /// A one-plane dma-buf spec's plane of `format`, `width` by `height` and `usage`, with no index.
    fn plane(format: PixelFormat, side: [u32; 2], usage: TextureUsage) -> PlaneSpec {
        let mut descriptor = TextureDescriptor::new(TextureType::Type2D, format, side[0], side[1]);
        descriptor.usage = usage;
        PlaneSpec {
            descriptor,
            index: None,
            rows_below: 0,
        }
    }

    /// Picture `seed`'s 4-byte texels, `width` by `height`, packed.
    fn picture(seed: u8, [width, height]: [u32; 2]) -> Vec<u8> {
        (0..height)
            .flat_map(|y| (0..width).map(move |x| (x, y)))
            .flat_map(|(x, y)| {
                [
                    (x * 7 + y * 3) as u8 ^ seed,
                    (y * 11 + 1) as u8,
                    (x * 5 + y * 13) as u8 ^ seed.rotate_left(3),
                    255,
                ]
            })
            .collect()
    }

    /// The whole of a 2D level of `side`.
    fn whole([width, height]: [u32; 2]) -> Region {
        Region {
            origin: [0; 3],
            size: [width, height, 1],
        }
    }

    /// Where `got` differs from `want`, both packed 4-byte texels `width` wide: how many texels
    /// differ, whether `got` is all zero, and the first that differs, at its place.
    fn differ(got: &[u8], want: &[u8], width: u32) -> Option<String> {
        let texels = |bytes: &[u8]| bytes.chunks(4).map(<[u8]>::to_vec).collect::<Vec<_>>();
        let (got_texels, want_texels) = (texels(got), texels(want));
        let wrong: Vec<usize> = (0..want_texels.len())
            .filter(|&at| got_texels.get(at) != Some(&want_texels[at]))
            .collect();
        let &at = wrong.first()?;
        let width = width as usize;
        Some(format!(
            "{} of {} texels differ, all zero {}; the first at ({}, {}): {:?}, not {:?}",
            wrong.len(),
            want_texels.len(),
            got.iter().all(|&b| b == 0),
            at % width,
            at / width,
            got_texels.get(at),
            want_texels[at],
        ))
    }

    /// The other API: a second device of the same physical device, its queue, and its image over
    /// the surface's dma-buf, of the export's modifier at its memory planes
    /// (`VkImageDrmFormatModifierExplicitCreateInfoEXT`), on an import dedicated to it.
    struct StandIn {
        device: Device,
        queue: CommandQueue,
        image: vk::Image,
        memory: vk::DeviceMemory,
        side: [u32; 2],
    }

    impl StandIn {
        /// The stand-in of `device`'s physical device, importing `fd` of `size` bytes and memory
        /// type `memory_type` as an image of `format` and `side`, of `modifier` at `planes`.
        fn new(
            name: &str,
            instance: &crate::Instance,
            device: &Device,
            (fd, size, memory_type): (std::os::fd::OwnedFd, u64, u32),
            (format, side): (vk::Format, [u32; 2]),
            (modifier, planes): (u64, &[PlaneLayout]),
        ) -> StandIn {
            let physical = (devices_of_the_cfgs_kind(instance).into_iter())
                .map(|(_, physical)| physical)
                .find(|physical| physical.raw() == device.raw().physical_device)
                .expect("the device's physical device");
            let other = Device::new(&physical, Default::default())
                .unwrap_or_else(|error| panic!("{name}: the second device: {error}"));
            let raw = other.raw();
            let ash = raw.device;
            let layouts: Vec<vk::SubresourceLayout> = (planes.iter())
                .map(|plane| vk::SubresourceLayout {
                    offset: plane.offset,
                    size: 0,
                    row_pitch: plane.row_pitch,
                    array_pitch: 0,
                    depth_pitch: 0,
                })
                .collect();
            let mut explicit = vk::ImageDrmFormatModifierExplicitCreateInfoEXT::default()
                .drm_format_modifier(modifier)
                .plane_layouts(&layouts);
            let dma_buf = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
            let mut external = vk::ExternalMemoryImageCreateInfo::default().handle_types(dma_buf);
            let info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D {
                    width: side[0],
                    height: side[1],
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
                .usage(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .push_next(&mut external)
                .push_next(&mut explicit);
            // SAFETY: the device lists the modifier for the format, its extensions enabled.
            let image = unsafe { ash.create_image(&info, None) }
                .unwrap_or_else(|error| panic!("{name}: the stand-in's image: {error}"));
            // SAFETY: the image is live.
            let needs = unsafe { ash.get_image_memory_requirements(image) };
            let fds = ash::khr::external_memory_fd::Device::new(raw.instance, ash);
            let mut properties = vk::MemoryFdPropertiesKHR::default();
            // SAFETY: the fd is a dma-buf the device exported.
            unsafe { fds.get_memory_fd_properties(dma_buf, fd.as_raw_fd(), &mut properties) }
                .unwrap_or_else(|error| panic!("{name}: the dma-buf's memory types: {error}"));
            let types = properties.memory_type_bits & needs.memory_type_bits;
            let index = match types & (1 << memory_type) {
                0 => types.trailing_zeros(),
                _ => memory_type,
            };
            assert!(
                index < 32,
                "{name}: the import takes a type the image lists"
            );
            let mut import = vk::ImportMemoryFdInfoKHR::default()
                .handle_type(dma_buf)
                .fd(fd.into_raw_fd());
            let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(size.max(needs.size))
                .memory_type_index(index)
                .push_next(&mut import)
                .push_next(&mut dedicated);
            // SAFETY: an import of the fd, dedicated to the image; a successful import owns it.
            let memory = unsafe { ash.allocate_memory(&info, None) }
                .unwrap_or_else(|error| panic!("{name}: the stand-in's import: {error}"));
            // SAFETY: the memory is the image's dedicated import.
            unsafe { ash.bind_image_memory(image, memory, 0) }
                .unwrap_or_else(|error| panic!("{name}: the stand-in's binding: {error}"));
            let queue = other.new_command_queue(4).expect("a queue");
            StandIn {
                device: other,
                queue,
                image,
                memory,
                side,
            }
        }

        /// A barrier of the whole image between the foreign queue family and the stand-in's, in
        /// the general layout: its acquire, or where `release`, its release.
        fn hand(&self, release: bool) -> vk::ImageMemoryBarrier2<'static> {
            let own = self.device.raw().queue_family_index;
            let foreign = vk::QUEUE_FAMILY_FOREIGN_EXT;
            let all = vk::PipelineStageFlags2::ALL_COMMANDS;
            let (from, to) = match release {
                true => (own, foreign),
                false => (foreign, own),
            };
            let barrier = vk::ImageMemoryBarrier2::default()
                .src_queue_family_index(from)
                .dst_queue_family_index(to)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .image(self.image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            match release {
                true => barrier
                    .src_stage_mask(all)
                    .src_access_mask(vk::AccessFlags2::MEMORY_WRITE),
                false => barrier.dst_stage_mask(all).dst_access_mask(
                    vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                ),
            }
        }

        /// Acquires the image, copies it into `bytes` (`into`) or `bytes` into it, packed, and
        /// releases it.
        fn copy(&self, name: &str, bytes: &crate::Buffer, into: bool) {
            let (buffer, offset) = bytes.device_range();
            let region = [vk::BufferImageCopy {
                buffer_offset: offset,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                image_offset: vk::Offset3D::default(),
                image_extent: vk::Extent3D {
                    width: self.side[0],
                    height: self.side[1],
                    depth: 1,
                },
            }];
            let (acquire, release) = ([self.hand(false)], [self.hand(true)]);
            let image = self.image;
            let command_buffer = self.queue.command_buffer().expect("a command buffer");
            (command_buffer.record_for_test(&[bytes], |raw, command| {
                let general = vk::ImageLayout::GENERAL;
                // SAFETY: the command buffer is recording; the image outlives the wait.
                unsafe {
                    raw.cmd_pipeline_barrier2(
                        command,
                        &vk::DependencyInfo::default().image_memory_barriers(&acquire),
                    );
                    match into {
                        true => {
                            raw.cmd_copy_image_to_buffer(command, image, general, buffer, &region)
                        }
                        false => {
                            raw.cmd_copy_buffer_to_image(command, buffer, image, general, &region)
                        }
                    }
                    raw.cmd_pipeline_barrier2(
                        command,
                        &vk::DependencyInfo::default().image_memory_barriers(&release),
                    );
                }
            }))
            .unwrap_or_else(|error| panic!("{name}: the stand-in's copy: {error}"));
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
        }
    }

    impl Drop for StandIn {
        fn drop(&mut self) {
            let ash = self.device.raw().device;
            // SAFETY: every command buffer that used the image has completed.
            unsafe {
                ash.destroy_image(self.image, None);
                ash.free_memory(self.memory, None);
            }
        }
    }

    /// A dma-buf's rendered and read `BGRA8Unorm` plane, of the modifiers the device lists, is in
    /// place as an image of one of them, which the export names with each of its memory planes;
    /// its texels cross both ways between rt and a stand-in that imports it as an image of that
    /// modifier, and its buffer is a linear plane's bytes or `Gap::TiledSurfaceBuffer`. The
    /// modifiers of each count of memory planes among those asked are asked alone, so a device
    /// that lists modifiers of two and three memory planes (a DCC modifier's metadata planes
    /// beside its colour, on RADV) crosses texels through one of each, whatever order its driver
    /// chooses in.
    #[test]
    fn every_device_makes_a_dma_buf_plane_of_a_modifier_it_lists_in_place() {
        each_device(Label::SurfaceModifierPlane, |name, instance, device| {
            if !offers(&device) {
                println!("surface-modifier-plane: {name}: no dma-buf with the modifier extension");
                return;
            }
            let listed = listed(&device, vk::Format::B8G8R8A8_UNORM);
            let planes_of = |modifier: u64| {
                (listed.iter().find(|&&(m, ..)| m == modifier)).map(|&(_, count, _)| count)
            };
            let asked = asked(&listed);
            let mut counts: Vec<u32> = asked.iter().filter_map(|&m| planes_of(m)).collect();
            counts.sort_unstable();
            counts.dedup();
            for count in counts {
                let alone: Vec<u64> = (asked.iter().copied())
                    .filter(|&m| planes_of(m) == Some(count))
                    .collect();
                crossed(name, instance, &device, &listed, &alone);
            }
        });
    }

    /// The other API may access a surface once the completed handler of rt's command buffer that
    /// wrote it runs, with no fence of the runtime's: the stand-in's read, started by the
    /// handler's word alone, reads rt's write exactly.
    #[test]
    fn every_device_hands_a_surface_over_by_the_time_its_writers_completed_handler_runs() {
        each_device(Label::SurfaceModifierHandOver, |name, instance, device| {
            if !offers(&device) {
                println!("surface-modifier-hand-over: {name}: no dma-buf of a modifier");
                return;
            }
            let format = vk::Format::B8G8R8A8_UNORM;
            let side = [64, 64];
            let usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
            let asked = asked(&listed(&device, format));
            let planes = [plane(PixelFormat::BGRA8Unorm, side, usage)];
            let mut spec = SurfaceSpec::new(ExportHandle::DmaBuf, &planes);
            spec.modifiers = &asked;
            let (surface, export) = (device.new_exported_surface(&spec))
                .unwrap_or_else(|error| panic!("{name}: the surface: {error}"));
            (surface.wait_until_ready())
                .unwrap_or_else(|error| panic!("{name}: the ready wait: {error}"));
            let modifier = export.modifier.expect("a dma-buf's modifier");
            let laid = export.planes.clone();
            let handle = (export.export.handle, export.export.size);
            let stand_in = StandIn::new(
                name,
                instance,
                &device,
                (handle.0, handle.1, export.export.memory_type),
                (format, side),
                (modifier, &laid),
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let row = u64::from(side[0]) * 4;
            let len = row * u64::from(side[1]);
            let (_source_block, source) = shared(&device, len);
            let (_out_block, out) = shared(&stand_in.device, len);
            let len = len as usize;
            let written = picture(5, side);
            fill(&source, |bytes| bytes[..len].copy_from_slice(&written));
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
            let packed = BufferLayout {
                offset: 0,
                bytes_per_row: row,
                bytes_per_image: 0,
            };
            (encoder.copy_from_buffer(
                &source,
                packed,
                [side[0], side[1], 1],
                &surface.planes()[0],
                TexturePlace::default(),
            ))
            .unwrap_or_else(|error| panic!("{name}: rt's write: {error}"));
            encoder.end_encoding();
            let (done, completed) = std::sync::mpsc::channel::<()>();
            (command_buffer.add_completed_handler(move |_| {
                let _ = done.send(());
            }))
            .expect("a completed handler");
            command_buffer.commit().expect("a commit");
            (completed.recv_timeout(PATIENCE)).expect("rt's completed handler");
            stand_in.copy(name, &out, true);
            assert_eq!(command_buffer.error(), None, "{name}: rt's write");
            assert_eq!(
                differ(&bytes_of(&out)[..len], &written, side[0]),
                None,
                "{name}: the other API reads rt's write once rt's completed handler ran"
            );
            println!(
                "surface-modifier-hand-over: {name}: the stand-in, started from rt's completed \
                 handler, read picture 5 exactly"
            );
        });
    }

    /// [`every_device_makes_a_dma_buf_plane_of_a_modifier_it_lists_in_place`] of `asked`, of the
    /// device's `listed` modifiers.
    fn crossed(
        name: &str,
        instance: &crate::Instance,
        device: &Device,
        listed: &[(u64, u32, vk::FormatFeatureFlags2)],
        asked: &[u64],
    ) {
        let format = vk::Format::B8G8R8A8_UNORM;
        let side = [64, 64];
        let usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
        let planes = [plane(PixelFormat::BGRA8Unorm, side, usage)];
        let mut spec = SurfaceSpec::new(ExportHandle::DmaBuf, &planes);
        spec.modifiers = asked;
        let (surface, export) = (device.new_exported_surface(&spec))
            .unwrap_or_else(|error| panic!("{name}: the surface: {error}"));
        assert_eq!(export.form, SurfaceForm::InPlace, "{name}: in place");
        let modifier = export.modifier.expect("a dma-buf's modifier");
        assert!(asked.contains(&modifier), "{name}: {modifier:#x} was asked");
        let count = (listed.iter().find(|&&(m, ..)| m == modifier))
            .map(|&(_, count, _)| count)
            .expect("a modifier the device lists");
        assert_eq!(export.planes.len(), count as usize, "{name}: memory planes");
        let laid: Vec<String> = (export.planes.iter().enumerate())
            .map(|(i, p)| format!("plane {i} offset {} row_pitch {}", p.offset, p.row_pitch))
            .collect();
        println!(
            "surface-modifier-plane: {name}: asked {} modifiers; the driver chose \
             {modifier:#018x}, {count} memory planes: {}; size {}, memory type {}",
            asked.len(),
            laid.join(", "),
            export.export.size,
            export.export.memory_type,
        );
        (surface.wait_until_ready())
            .unwrap_or_else(|error| panic!("{name}: the ready wait: {error}"));
        let row = u64::from(side[0]) * 4;
        let len = row * u64::from(side[1]);
        let texture = &surface.planes()[0];
        // rt writes a picture, which the upload of the next submission copies in; a command
        // buffer that reads the plane back is that submission, and its part releases the
        // plane to the other API at its end. A command buffer with no commands takes no
        // submission, so its completion says nothing of the upload.
        let first = picture(1, side);
        (texture.replace_region(whole(side), 0, 0, HostBytes::from(&first[..]), row, 0))
            .unwrap_or_else(|error| panic!("{name}: the replace: {error}"));
        let queue = device.new_command_queue(4).expect("a queue");
        let (_own_block, own) = shared(device, len);
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
        let packed = BufferLayout {
            offset: 0,
            bytes_per_row: row,
            bytes_per_image: 0,
        };
        (encoder.copy_from_texture_to_buffer(
            texture,
            TexturePlace::default(),
            [side[0], side[1], 1],
            &own,
            packed,
        ))
        .unwrap_or_else(|error| panic!("{name}: rt's read of its write: {error}"));
        encoder.end_encoding();
        command_buffer.commit().expect("a commit");
        finished(name, &command_buffer);
        assert_eq!(
            differ(&bytes_of(&own)[..len as usize], &first, side[0]),
            None,
            "{name}: rt reads back what it wrote"
        );
        // The buffer: a linear plane's bytes, at the export's layout; no buffer otherwise.
        let first_plane = export.planes[0];
        match (modifier, surface.buffer()) {
            (LINEAR, Ok(buffer)) => {
                let (_block, out) = shared(device, buffer.length());
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
                (encoder.copy_from_buffer_to_buffer(&buffer, 0, &out, 0, buffer.length()))
                    .unwrap_or_else(|error| panic!("{name}: the buffer's copy: {error}"));
                encoder.end_encoding();
                command_buffer.commit().expect("a commit");
                finished(name, &command_buffer);
                let bytes = bytes_of(&out);
                let rows: Vec<u8> = (0..u64::from(side[1]))
                    .flat_map(|y| {
                        let at = (first_plane.offset + y * first_plane.row_pitch) as usize;
                        bytes[at..at + row as usize].to_vec()
                    })
                    .collect();
                assert!(rows == first, "{name}: the buffer holds the plane's rows");
            }
            (LINEAR, Err(error)) => panic!("{name}: a linear plane's buffer: {error}"),
            (_, Err(Error::Unsupported(Gap::TiledSurfaceBuffer { modifier: m }))) => {
                assert_eq!(m, modifier, "{name}: the gap names the modifier");
            }
            (_, answer) => {
                let answer = answer.map(|_| ());
                panic!("{name}: a tiled plane's buffer: {answer:?}")
            }
        }
        let planes = export.planes.clone();
        let handle = (export.export.handle, export.export.size);
        let stand_in = StandIn::new(
            name,
            instance,
            device,
            (handle.0, handle.1, export.export.memory_type),
            (format, side),
            (modifier, &planes),
        );
        // The other API reads rt's picture.
        let (_block, bytes) = shared(&stand_in.device, len);
        stand_in.copy(name, &bytes, true);
        let read_back = &bytes_of(&bytes)[..len as usize];
        assert_eq!(
            differ(read_back, &first, side[0]),
            None,
            "{name}: the stand-in reads rt's texels through {modifier:#018x}"
        );
        // rt reads the other API's picture.
        let second = picture(2, side);
        fill(&bytes, |b| b[..len as usize].copy_from_slice(&second));
        stand_in.copy(name, &bytes, false);
        let mut out = vec![0; len as usize];
        (texture.get_bytes(&mut out, row, 0, whole(side), 0, 0))
            .unwrap_or_else(|error| panic!("{name}: the read: {error}"));
        assert_eq!(
            differ(&out, &second, side[0]),
            None,
            "{name}: rt reads the stand-in's texels through {modifier:#018x}"
        );
        println!(
            "surface-modifier-plane: {name}: texels crossed both ways through \
             {modifier:#018x}"
        );
        drop(stand_in);
        drop(surface);
    }

    /// Modifiers the device does not list leave a dma-buf's plane the form it takes with none,
    /// and the export names `DRM_FORMAT_MOD_LINEAR`.
    #[test]
    fn modifiers_the_device_does_not_list_leave_a_surface_the_form_it_takes_with_none() {
        each_device(Label::SurfaceModifierUnheld, |name, _, device| {
            if !offers(&device) {
                println!("surface-modifier-unheld: {name}: no dma-buf with the modifier extension");
                return;
            }
            let listed = listed(&device, vk::Format::B8G8R8A8_UNORM);
            // `DRM_FORMAT_MOD_INVALID`, and a modifier of a vendor code no one has.
            let unlisted: Vec<u64> = [0x00ff_ffff_ffff_ffff, 0xfe00_0000_0000_0001]
                .into_iter()
                .filter(|&m| !listed.iter().any(|&(l, ..)| l == m))
                .collect();
            let usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
            let planes = [plane(PixelFormat::BGRA8Unorm, [64, 64], usage)];
            let mut spec = SurfaceSpec::new(ExportHandle::DmaBuf, &planes);
            let (_plain, plain) = (device.new_exported_surface(&spec))
                .unwrap_or_else(|error| panic!("{name}: the surface without modifiers: {error}"));
            spec.modifiers = &unlisted;
            let (_unheld, unheld) = (device.new_exported_surface(&spec))
                .unwrap_or_else(|error| panic!("{name}: the surface: {error}"));
            assert_eq!(
                unheld.form, plain.form,
                "{name}: the form without modifiers"
            );
            assert_eq!(unheld.modifier, Some(LINEAR), "{name}: the linear modifier");
            assert_eq!(plain.modifier, Some(LINEAR), "{name}: the linear modifier");
            assert_eq!(
                unheld.planes, plain.planes,
                "{name}: the layout without modifiers"
            );
            println!(
                "surface-modifier-unheld: {name}: {} unlisted modifiers: form {:?}",
                unlisted.len(),
                unheld.form
            );
        });
    }

    /// Modifiers with a handle other than a dma-buf, or with two planes, are
    /// `Refusal::SurfaceModifiers`, whatever the device exports.
    #[test]
    fn modifiers_of_another_handle_or_of_two_planes_are_refused() {
        each_device(Label::SurfaceModifierRefused, |name, _, device| {
            let usage = TextureUsage::SHADER_READ;
            let one = [plane(PixelFormat::R8Unorm, [64, 64], usage)];
            let two = [one[0], plane(PixelFormat::RG8Unorm, [32, 32], usage)];
            let modifiers = [LINEAR];
            for (handle, planes) in [
                (ExportHandle::OpaqueFd, &one[..]),
                (ExportHandle::DmaBuf, &two),
            ] {
                let mut spec = SurfaceSpec::new(handle, planes);
                spec.modifiers = &modifiers;
                let answer = device.new_exported_surface(&spec).map(|_| ());
                let count = planes.len();
                assert!(
                    matches!(
                        answer,
                        Err(Error::Refused(Refusal::SurfaceModifiers { planes, handle: h }))
                            if planes == count && h == handle
                    ),
                    "{name}: {handle:?} of {count} planes: {answer:?}"
                );
            }
            println!("surface-modifier-refused: {name}: both refused");
        });
    }

    /// What a draw sampling `view` writes into an `RGBA8Unorm` target of its size, packed.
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

    /// A dma-buf plane of the device's modifiers made with no index takes views as a surface
    /// plane in place does: in its own format at a granted index, which a draw samples; in its
    /// sRGB sibling where every modifier asked samples it; at an index another texture's view
    /// held; and in another format of its texel's size, made or `Gap::TextureView` of
    /// `SurfacePixelFormat`.
    #[test]
    fn every_device_views_a_modifier_plane_made_with_no_index() {
        let Some(library) = examples() else {
            return;
        };
        let sd = descriptor(&library, "sampled_fragment", PixelFormat::RGBA8Unorm);
        each_device(Label::SurfaceModifierViews, |name, _, device| {
            if !offers(&device) {
                println!("surface-modifier-views: {name}: no dma-buf with the modifier extension");
                return;
            }
            (device.grant_indices(IndexClass::Texture, FIRST, 8))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            (device.grant_indices(IndexClass::Sampler, 1, 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let state = (device.new_render_pipeline_state(&sd, |_| Ok(vec![CONSTEXPR])))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let listed = listed(&device, vk::Format::B8G8R8A8_UNORM);
            let asked = asked(&listed);
            let side = [SIDE, SIDE];
            let usage = TextureUsage::RENDER_TARGET
                | TextureUsage::SHADER_READ
                | TextureUsage::PIXEL_FORMAT_VIEW;
            let planes = [plane(PixelFormat::BGRA8Unorm, side, usage)];
            let mut spec = SurfaceSpec::new(ExportHandle::DmaBuf, &planes);
            spec.modifiers = &asked;
            let (surface, export) = (device.new_exported_surface(&spec))
                .unwrap_or_else(|error| panic!("{name}: the surface: {error}"));
            assert_eq!(export.form, SurfaceForm::InPlace, "{name}: in place");
            let texture = &surface.planes()[0];
            let row = u64::from(SIDE) * 4;
            let texels = picture(3, side);
            (texture.replace_region(whole(side), 0, 0, HostBytes::from(&texels[..]), row, 0))
                .unwrap_or_else(|error| panic!("{name}: the replace: {error}"));
            // A BGRA texel sampled into an RGBA target.
            let swapped: Vec<u8> = (texels.chunks(4))
                .flat_map(|t| [t[2], t[1], t[0], t[3]])
                .collect();
            let view = |format: PixelFormat, index: u32| {
                texture.new_texture_view(format, TextureType::Type2D, 0..1, 0..1, Some(index))
            };
            let own = (view(PixelFormat::BGRA8Unorm, FIRST))
                .unwrap_or_else(|error| panic!("{name}: the own-format view: {error}"));
            let drawn = sampled(name, &device, &queue, &state, &own);
            assert!(
                drawn == swapped,
                "{name}: a draw samples the plane through its view"
            );
            // Its sRGB sibling, where every modifier asked samples `B8G8R8A8_SRGB`.
            let srgb = listed_by(&device, vk::Format::B8G8R8A8_SRGB, &asked);
            match (srgb, view(PixelFormat::BGRA8UnormSRGB, FIRST + 1)) {
                (_, Ok(_)) => {}
                (true, Err(error)) => panic!("{name}: the sRGB view: {error}"),
                (false, Err(error)) => {
                    println!("surface-modifier-views: {name}: the sRGB view: {error}")
                }
            }
            // A view at an index another texture's view held: the consumer's retarget.
            let mut other =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::BGRA8Unorm, SIDE, SIDE);
            other.usage = TextureUsage::SHADER_READ;
            let other = (device.new_texture_for_views(&other))
                .unwrap_or_else(|error| panic!("{name}: a texture for views: {error}"));
            let held = (other.new_texture_view(
                PixelFormat::BGRA8Unorm,
                TextureType::Type2D,
                0..1,
                0..1,
                Some(FIRST + 2),
            ))
            .unwrap_or_else(|error| panic!("{name}: the other texture's view: {error}"));
            let retargeted = (view(PixelFormat::BGRA8Unorm, FIRST + 2))
                .unwrap_or_else(|error| panic!("{name}: the retargeted view: {error}"));
            drop(held);
            let drawn = sampled(name, &device, &queue, &state, &retargeted);
            assert!(
                drawn == swapped,
                "{name}: a draw samples the plane at the old index"
            );
            // Views of the texel's size: made where the image lists the format, else the gap.
            let mut made = Vec::new();
            for (at, format) in [
                PixelFormat::RGBA8Unorm,
                PixelFormat::R32Uint,
                PixelFormat::RG16Unorm,
            ]
            .into_iter()
            .enumerate()
            {
                match view(format, FIRST + 3 + at as u32) {
                    Ok(_) => made.push(format!("{format:?} made")),
                    Err(Error::Unsupported(Gap::TextureView {
                        kind: TextureViewKind::SurfacePixelFormat,
                    })) => made.push(format!("{format:?} the gap")),
                    Err(error) => panic!("{name}: a {format:?} view: {error}"),
                }
            }
            println!(
                "surface-modifier-views: {name}: modifier {:#018x}: {}",
                export.modifier.unwrap_or(LINEAR),
                made.join(", ")
            );
            drop(surface);
        });
    }

    /// Whether every modifier of `asked` that the device lists for `format` samples it.
    fn listed_by(device: &Device, format: vk::Format, asked: &[u64]) -> bool {
        let listed = listed(device, format);
        asked.iter().all(|&m| {
            listed.iter().any(|&(l, _, features)| {
                l == m && features.contains(vk::FormatFeatureFlags2::SAMPLED_IMAGE)
            })
        })
    }
}
