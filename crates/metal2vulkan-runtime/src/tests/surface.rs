//! Exported surfaces, under a device cfg, on every device of the cfg's kind: for each handle the
//! device exports and each picture (1080p 8-bit: R8 and RG8 at half size; 4K 16-bit: R16 and
//! RG16 at half size), the product's VA-API row (a dma-buf at 256-byte pitches and starts, each
//! plane holding the coded picture's rows: 8 and 4 rows below the 1080p planes, none below the
//! 4K ones), its NVIDIA row (an opaque handle at a pitch multiple of 4, each plane directly below
//! the one before) and a copy-form row (an opaque handle at a pitch multiple of 4096, which no
//! driver's fixed pitch of these pictures meets). Each surface's layout is checked against the
//! rule (plane 0 at 0, one pitch, exact starts); its ready wait waits once, for the submission of
//! its making, which releases it to the other API once; a second device of the same physical
//! device imports the handle and writes three pictures, each read by rt through its plane
//! textures by a blit into a Shared buffer whose bytes the host compares (a consumer's CPU read of
//! a decoded picture), each read's submission acquiring the surface at its head and releasing it
//! at its end; the second device reads the third and hands it back with nothing written, and rt
//! reads it again, each read from zeroed bytes and none a copy in place (the reference round: a
//! decoder's reference picture); rt copies a picture into the planes and the second device reads
//! it through the handle (the encode round); rt clears each plane in a render pass and reads it,
//! and the second device reads it (the render round). Then the buffer round: the surface's
//! buffer, made at its first call with nothing recorded and counted in the surface gauges (none
//! in the copy form, whose buffer is its block's), reads two pictures the second device wrote,
//! and a negative control of the layout (the same bytes read one byte off) finds them wrong; a
//! picture blitted into the buffer is read through the planes and through the handle. Every
//! hand-over is the submission's own: no release call exists. On the 1080p picture, where
//! `llvm-as` assembles the examples'
//! library, a kernel writes a picture through the buffer and the encoder's next kernel reads
//! plane 0 through a view: its texels exact, and in place one barrier more than a control whose
//! first kernel writes a buffer of its own, the ordering a resource outside the surface's unit
//! would not take. The memory type the export names, with its flags, the make's wall time per
//! surface, and whether the device's buffers import a dma-buf are printed. A luma plane of
//! `PixelFormatView` usage takes a swizzled `R8Uint` view, through which rt's writes read back
//! exactly through the plane's own texture.
//! A luma plane of `ShaderWrite` and `PixelFormatView` usage takes an `R8Uint` view that a
//! kernel writes, and the surface's buffer holds each texel it wrote at the plane's offset and
//! pitch. A dma-buf surface takes the copy form for the missing modifier extension
//! (`SurfaceCopy::NoModifier`) on a device that enabled no `VK_EXT_image_drm_format_modifier`,
//! and on no other.
//!
//! The second device stands in for the other API, as in the export tests: a device of another
//! instance cannot run under the validation layer.
//!
//! On every host, with no device: no plane's image in place is optimal (`InPlaceTiling`).

use crate::surface::InPlaceTiling;
use ash::vk;

/// No path places an optimal image in memory another API writes in place: a plane's image in
/// place takes its tiling from `InPlaceTiling` alone, and no value of it is
/// `VK_IMAGE_TILING_OPTIMAL`, whose texel layout Vulkan leaves to the implementation (section
/// 12.11 takes only linear images as host-accessible aliases). Each handle's tiling is one of
/// them: the dma-buf's the DRM format modifier tiling (of `DRM_FORMAT_MOD_LINEAR`, or of the
/// consumer's modifiers), every other handle's linear.
#[test]
fn no_plane_in_place_takes_the_optimal_tiling() {
    for tiling in InPlaceTiling::ALL {
        assert!(tiling.vk() != vk::ImageTiling::OPTIMAL, "{tiling:?}");
    }
    for handle in crate::ExportHandle::ALL {
        let tiling = InPlaceTiling::of(handle);
        let expected = match handle {
            crate::ExportHandle::DmaBuf => vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT,
            _ => vk::ImageTiling::LINEAR,
        };
        assert!(tiling.vk() == expected, "{handle:?}: {tiling:?}");
    }
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod on_device {
    use crate::buffer::BufferObject;
    use crate::submit::{GROUP_RUN, IN_FLIGHT};
    use crate::tests::command::on_device::{
        behind_busy, each_device, finished, within, BODY_RUN, PATIENCE,
    };
    use crate::tests::devices_of_the_cfgs_kind;
    use crate::tests::labels::Label;
    use crate::tests::layouts::{no_external_preinitialized, transfers, Recording, Transfer};
    use crate::texture::TextureObject;
    use crate::{
        BufferLayout, ClearColor, CommandBuffer, CommandBufferStatus, CommandQueue,
        ComputePipelineDescriptor, ComputePipelineState, Device, DispatchType, Error, ExportHandle,
        FunctionDescriptor, Gap, IndexClass, Library, LoadAction, MemoryClass, PixelFormat,
        PlaneLayout, PlaneSpec, RenderPassDescriptor, StageSource, Surface, SurfaceCopy,
        SurfaceExport, SurfaceForm, SurfaceSpec, TextureDescriptor, TexturePlace, TextureSwizzle,
        TextureSwizzleChannels, TextureType, TextureUsage, TextureViewKind,
    };
    use ash::vk;
    use metal2vulkan_devtools::{fixtures_dir, llvm_assemble, AssembleError};
    use std::time::{Duration, Instant};

    /// A plane of a picture: its format, size and texel bytes.
    #[derive(Clone, Copy)]
    struct Plane {
        format: PixelFormat,
        width: u32,
        height: u32,
        texel: u64,
    }

    impl Plane {
        fn row(&self) -> u64 {
            u64::from(self.width) * self.texel
        }
    }

    const PICTURES: [(&str, [Plane; 2]); 2] = [
        (
            "1080p 8-bit",
            [
                Plane {
                    format: PixelFormat::R8Unorm,
                    width: 1920,
                    height: 1080,
                    texel: 1,
                },
                Plane {
                    format: PixelFormat::RG8Unorm,
                    width: 960,
                    height: 540,
                    texel: 2,
                },
            ],
        ),
        (
            "4K 16-bit",
            [
                Plane {
                    format: PixelFormat::R16Unorm,
                    width: 3840,
                    height: 2160,
                    texel: 2,
                },
                Plane {
                    format: PixelFormat::RG16Unorm,
                    width: 1920,
                    height: 1080,
                    texel: 4,
                },
            ],
        ),
    ];

    /// A row of the test: its name, handle and multiples, and whether each plane holds the coded
    /// picture's rows (the luma's height rounded up to 16, the chroma half that), as a VA-API
    /// decoder writes them, or only the picture's.
    struct Row {
        name: &'static str,
        handle: ExportHandle,
        pitch_multiple: u64,
        start_multiple: u64,
        coded: bool,
    }

    impl Row {
        /// Each plane's rows below it, of picture `planes`.
        fn rows_below(&self, planes: &[Plane; 2]) -> [u32; 2] {
            if !self.coded {
                return [0, 0];
            }
            let rows = planes[0].height.next_multiple_of(16);
            [rows - planes[0].height, rows / 2 - planes[1].height]
        }
    }

    /// The opaque handle of this host.
    pub(crate) const OPAQUE: ExportHandle = match cfg!(windows) {
        true => ExportHandle::OpaqueWin32,
        false => ExportHandle::OpaqueFd,
    };

    const ROWS: [Row; 3] = [
        Row {
            name: "VA-API",
            handle: ExportHandle::DmaBuf,
            pitch_multiple: 256,
            start_multiple: 256,
            coded: true,
        },
        Row {
            name: "NVIDIA",
            handle: OPAQUE,
            pitch_multiple: 4,
            start_multiple: 1,
            coded: false,
        },
        Row {
            name: "copy-form",
            handle: OPAQUE,
            pitch_multiple: 4096,
            start_multiple: 1,
            coded: false,
        },
    ];

    /// The byte at row `y`, byte `b` of plane `i` of picture `seed`.
    fn byte(seed: u32, i: usize, y: u32, b: u64) -> u8 {
        (seed as u64 * 37 + i as u64 * 101 + u64::from(y) * 7 + b * 3) as u8
    }

    /// Writes picture `seed` into `out` at the surface's layout.
    fn lay_picture(seed: u32, planes: &[Plane; 2], layout: &[PlaneLayout], out: &mut [u8]) {
        for (i, (plane, layout)) in planes.iter().zip(layout).enumerate() {
            for y in 0..plane.height {
                let at = (layout.offset + u64::from(y) * layout.row_pitch) as usize;
                for b in 0..plane.row() {
                    out[at + b as usize] = byte(seed, i, y, b);
                }
            }
        }
    }

    /// The first byte of `bytes`, laid as `offsets` and `pitch` say, that is not picture `seed`'s.
    fn wrong(
        seed: u32,
        planes: &[Plane; 2],
        (offsets, pitch): ([u64; 2], [u64; 2]),
        bytes: &[u8],
    ) -> Option<(usize, u32, u64)> {
        for (i, plane) in planes.iter().enumerate() {
            for y in 0..plane.height {
                let at = (offsets[i] + u64::from(y) * pitch[i]) as usize;
                for b in 0..plane.row() {
                    if bytes[at + b as usize] != byte(seed, i, y, b) {
                        return Some((i, y, b));
                    }
                }
            }
        }
        None
    }

    /// A Shared buffer of `len` bytes on `device`, and its bytes.
    pub(crate) fn shared(device: &Device, len: u64) -> (crate::Block, crate::Buffer) {
        let block = device
            .take_block(MemoryClass::Shared, len)
            .expect("a block");
        let buffer = device.new_buffer(block.id, 0, len, None).expect("a buffer");
        (block, buffer)
    }

    /// `buffer`'s bytes.
    pub(crate) fn bytes_of(buffer: &crate::Buffer) -> &[u8] {
        let contents = buffer.contents().expect("Shared");
        // SAFETY: the buffer's bytes, which no pending command reaches.
        unsafe { std::slice::from_raw_parts(contents.as_ptr(), buffer.length() as usize) }
    }

    /// Runs `f` on `buffer`'s bytes to write them.
    pub(crate) fn fill(buffer: &crate::Buffer, f: impl FnOnce(&mut [u8])) {
        let contents = buffer.contents().expect("Shared");
        // SAFETY: the buffer's bytes, which no pending command reaches and nothing else borrows.
        f(unsafe { std::slice::from_raw_parts_mut(contents.as_ptr(), buffer.length() as usize) })
    }

    /// The other API's buffer over the surface's memory.
    pub(crate) struct Imported {
        pub(crate) buffer: vk::Buffer,
        memory: vk::DeviceMemory,
        pub(crate) len: u64,
    }

    /// The surface's handle imported into `other` as a buffer of the export's size, bound to an
    /// allocation dedicated to it.
    pub(crate) fn import(other: &Device, handle: ExportHandle, export: SurfaceExport) -> Imported {
        let raw = other.raw();
        let ash = raw.device;
        let len = export.export.size;
        let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle.vk());
        let info = vk::BufferCreateInfo::default()
            .size(len)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut external);
        // SAFETY: the device's buffers import the handle, as they export it.
        let buffer = unsafe { ash.create_buffer(&info, None) }.expect("the import's buffer");
        // SAFETY: the buffer is live.
        let needs = unsafe { ash.get_buffer_memory_requirements(buffer) };
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
        #[cfg(unix)]
        let memory = {
            use std::os::fd::{AsRawFd, IntoRawFd};
            let types = match handle {
                ExportHandle::DmaBuf => {
                    let fds = ash::khr::external_memory_fd::Device::new(raw.instance, ash);
                    let mut properties = vk::MemoryFdPropertiesKHR::default();
                    // SAFETY: the fd is a dma-buf the device exported.
                    unsafe {
                        fds.get_memory_fd_properties(
                            handle.vk(),
                            export.export.handle.as_raw_fd(),
                            &mut properties,
                        )
                    }
                    .expect("the dma-buf's memory types");
                    properties.memory_type_bits
                }
                _ => 1 << export.export.memory_type,
            };
            let types = types & needs.memory_type_bits;
            let index = match types & (1 << export.export.memory_type) {
                0 => types.trailing_zeros(),
                _ => export.export.memory_type,
            };
            assert!(index < 32, "the import takes a type the buffer lists");
            let fd = export.export.handle.into_raw_fd();
            let mut import = vk::ImportMemoryFdInfoKHR::default()
                .handle_type(handle.vk())
                .fd(fd);
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(len.max(needs.size))
                .memory_type_index(index)
                .push_next(&mut import)
                .push_next(&mut dedicated);
            // SAFETY: an import of the fd, dedicated to the buffer; a successful import owns it.
            unsafe { ash.allocate_memory(&info, None) }.expect("the import")
        };
        #[cfg(windows)]
        let memory = {
            use std::os::windows::io::AsRawHandle;
            let mut import = vk::ImportMemoryWin32HandleInfoKHR::default()
                .handle_type(handle.vk())
                .handle(export.export.handle.as_raw_handle() as vk::HANDLE);
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(len.max(needs.size))
                .memory_type_index(export.export.memory_type)
                .push_next(&mut import)
                .push_next(&mut dedicated);
            // SAFETY: an import of the NT handle, dedicated to the buffer.
            unsafe { ash.allocate_memory(&info, None) }.expect("the import")
        };
        // SAFETY: the memory is the buffer's dedicated allocation.
        unsafe { ash.bind_buffer_memory(buffer, memory, 0) }.expect("the import's binding");
        Imported {
            buffer,
            memory,
            len,
        }
    }

    /// A barrier of the whole import from queue family `from` to `to`.
    pub(crate) fn transfer(
        buffer: vk::Buffer,
        from: u32,
        to: u32,
        release: bool,
    ) -> vk::BufferMemoryBarrier2<'static> {
        let all = vk::PipelineStageFlags2::ALL_COMMANDS;
        let barrier = vk::BufferMemoryBarrier2::default()
            .src_queue_family_index(from)
            .dst_queue_family_index(to)
            .buffer(buffer)
            .offset(0)
            .size(vk::WHOLE_SIZE);
        match release {
            true => barrier
                .src_stage_mask(all)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE),
            false => barrier
                .dst_stage_mask(all)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE),
        }
    }

    /// The other API's side: its device, queue and import.
    pub(crate) struct Other {
        pub(crate) device: Device,
        pub(crate) queue: CommandQueue,
        pub(crate) import: Imported,
        pub(crate) external: u32,
    }

    impl Other {
        /// Writes `bytes`'s whole length into the import, then releases it.
        pub(crate) fn write(&self, name: &str, bytes: &crate::Buffer) {
            let (from, offset) = bytes.device_range();
            let family = self.device.raw().queue_family_index;
            let (import, len, external) = (self.import.buffer, self.import.len, self.external);
            let command_buffer = self.queue.command_buffer().expect("a command buffer");
            command_buffer
                .record_for_test(&[bytes], |raw, command| {
                    let copy = [vk::BufferCopy {
                        src_offset: offset,
                        dst_offset: 0,
                        size: len,
                    }];
                    let release = [transfer(import, family, external, true)];
                    // SAFETY: the command buffer is recording; the import outlives the wait.
                    unsafe {
                        raw.cmd_copy_buffer(command, from, import, &copy);
                        raw.cmd_pipeline_barrier2(
                            command,
                            &vk::DependencyInfo::default().buffer_memory_barriers(&release),
                        );
                    }
                })
                .expect("the write");
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
        }

        /// Acquires the import and reads its whole length into `bytes`; where `hand_back`, then
        /// releases it, nothing written, as a decoder hands back a reference picture it read.
        fn read(&self, name: &str, bytes: &crate::Buffer, hand_back: bool) {
            let (to, offset) = bytes.device_range();
            let family = self.device.raw().queue_family_index;
            let (import, len, external) = (self.import.buffer, self.import.len, self.external);
            let command_buffer = self.queue.command_buffer().expect("a command buffer");
            command_buffer
                .record_for_test(&[bytes], |raw, command| {
                    let acquire = [transfer(import, external, family, false)];
                    let copy = [vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: offset,
                        size: len,
                    }];
                    let release = [transfer(import, family, external, true)];
                    // SAFETY: the command buffer is recording; the import outlives the wait.
                    unsafe {
                        raw.cmd_pipeline_barrier2(
                            command,
                            &vk::DependencyInfo::default().buffer_memory_barriers(&acquire),
                        );
                        raw.cmd_copy_buffer(command, import, to, &copy);
                        if hand_back {
                            raw.cmd_pipeline_barrier2(
                                command,
                                &vk::DependencyInfo::default().buffer_memory_barriers(&release),
                            );
                        }
                    }
                })
                .expect("the read");
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
        }
    }

    impl Drop for Other {
        fn drop(&mut self) {
            let ash = self.device.raw().device;
            // SAFETY: every command buffer that used the import has completed.
            unsafe {
                ash.destroy_buffer(self.import.buffer, None);
                ash.free_memory(self.import.memory, None);
            }
        }
    }

    /// The tightly packed bytes of each plane's texels, as rt's blit reads them: each plane's
    /// offset in a buffer and its pitch.
    fn packed(planes: &[Plane; 2]) -> ([u64; 2], [u64; 2], u64) {
        let sizes = planes.map(|p| p.row() * u64::from(p.height));
        ([0, sizes[0]], planes.map(|p| p.row()), sizes[0] + sizes[1])
    }

    /// rt reads each plane through its texture into `out`, packed.
    fn rt_read(
        name: &str,
        queue: &CommandQueue,
        surface: &Surface,
        planes: &[Plane; 2],
        out: &crate::Buffer,
    ) {
        let command_buffer = queue.command_buffer().expect("a command buffer");
        encode_read(name, &command_buffer, surface, planes, out);
        command_buffer.commit().expect("a commit");
        finished(name, &command_buffer);
        assert_eq!(command_buffer.error(), None, "{name}");
    }

    /// Encodes in `command_buffer` the blits that read each plane through its texture into
    /// `out`, packed.
    fn encode_read(
        name: &str,
        command_buffer: &CommandBuffer,
        surface: &Surface,
        planes: &[Plane; 2],
        out: &crate::Buffer,
    ) {
        let (offsets, pitches, _) = packed(planes);
        let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
        for (i, (texture, plane)) in surface.planes().iter().zip(planes).enumerate() {
            let layout = BufferLayout {
                offset: offsets[i],
                bytes_per_row: pitches[i],
                bytes_per_image: 0,
            };
            (encoder.copy_from_texture_to_buffer(
                texture,
                TexturePlace::default(),
                [plane.width, plane.height, 1],
                out,
                layout,
            ))
            .unwrap_or_else(|error| panic!("{name}: the read: {error}"));
        }
        encoder.end_encoding();
    }

    /// Checks the surface's layout against the rule.
    fn check_layout(name: &str, row: &Row, planes: &[Plane; 2], export: &SurfaceExport) {
        let [p0, p1] = [export.planes[0], export.planes[1]];
        assert_eq!(p0.offset, 0, "{name}: plane 0 at offset 0");
        assert_eq!(p0.row_pitch, p1.row_pitch, "{name}: one pitch");
        let pitch = p0.row_pitch;
        assert!(
            pitch.is_multiple_of(row.pitch_multiple),
            "{name}: pitch {pitch}"
        );
        assert!(
            pitch >= planes[0].row().max(planes[1].row()),
            "{name}: pitch {pitch}"
        );
        let rows_below = row.rows_below(planes);
        let below = pitch * u64::from(planes[0].height + rows_below[0]);
        let start = below.next_multiple_of(row.start_multiple.max(planes[1].texel));
        assert_eq!(p1.offset, start, "{name}: plane 1's exact start");
        let end = p1.offset + pitch * u64::from(planes[1].height + rows_below[1]);
        assert!(
            export.export.size >= end,
            "{name}: the size holds the planes"
        );
    }

    /// For each handle the device exports and each picture, each row's surface: its layout, three
    /// pictures written by the other device and read by rt, the reference round, the encode round
    /// and the render round, each byte compared; the form and the make's wall time printed.
    #[test]
    fn every_device_carries_each_form_of_surface() {
        each_device(Label::Surface, |name, instance, device| {
            let counters = device.counters();
            let freed = || {
                let gauges = counters.gauges();
                gauges.surface_imports == 0
                    && gauges.exports == 0
                    && gauges.export_bytes == 0
                    && gauges.surface_buffers == 0
            };
            let physical = (devices_of_the_cfgs_kind(instance).into_iter())
                .map(|(_, physical)| physical)
                .find(|physical| physical.raw() == device.raw().physical_device)
                .expect("the device's physical device");
            let queue = device.new_command_queue(4).expect("a queue");
            let raw = device.raw();
            // SAFETY: the physical device is the instance's.
            let kinds = unsafe {
                (raw.instance).get_physical_device_memory_properties(raw.physical_device)
            };
            let mut in_place_pitch = [None; 2];
            #[cfg(unix)]
            println!(
                "surface: {name}: dma-buf buffer import offered: {}",
                device.core().imports.dma_buf.is_some()
            );
            let kernels = kernels(name, &device);
            // The compute rounds' two textures, each round's displacing the last's.
            let first = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, first, 2)).expect("a grant");
            for row in &ROWS {
                let handle = row.handle;
                let foreign = device
                    .extensions()
                    .iter()
                    .any(|n| n.as_c_str() == ash::ext::queue_family_foreign::NAME);
                if !device.core().exports.offers(handle) || (handle.foreign() && !foreign) {
                    println!("surface: {name}: {} {handle:?} not exported", row.name);
                    continue;
                }
                for (at, (picture, planes)) in PICTURES.iter().enumerate() {
                    let label = format!("{name}: {} {handle:?} {picture}", row.name);
                    let specs = [0, 1].map(|i| {
                        let p = planes[i];
                        let mut descriptor = TextureDescriptor::new(
                            TextureType::Type2D,
                            p.format,
                            p.width,
                            p.height,
                        );
                        // Read by shaders through views alone: no index of its own.
                        descriptor.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
                        PlaneSpec {
                            descriptor,
                            index: None,
                            rows_below: row.rows_below(planes)[i],
                        }
                    });
                    let spec = SurfaceSpec {
                        handle,
                        pitch_multiple: row.pitch_multiple,
                        start_multiple: row.start_multiple,
                        planes: &specs,
                        modifiers: &[],
                    };
                    // The block-maker thread frees the export after the surface drops. Let
                    // it finish before sampling the gauges so the previous surface's bytes
                    // cannot disappear between the two reads around new_exported_surface.
                    within("the previous surface's free", freed);
                    let (before, gauges) = (counters.metrics(), counters.gauges());
                    let began = Instant::now();
                    let (surface, export) = (device.new_exported_surface(&spec))
                        .unwrap_or_else(|error| panic!("{label}: {error}"));
                    let made = began.elapsed();
                    let form = export.form;
                    let after = counters.metrics();
                    // The export's bytes: the opaque handle's allocation in place and the copy
                    // form's exported block; a dma-buf's in place are its planes' imports.
                    let exported = match (form, handle) {
                        (SurfaceForm::InPlace, ExportHandle::DmaBuf) => 0,
                        _ => export.export.size,
                    };
                    assert_eq!(
                        counters.gauges().export_bytes,
                        gauges.export_bytes + exported,
                        "{label}: the surface's export bytes counted"
                    );
                    // The make submits nothing and waits for nothing.
                    assert_eq!(
                        (after.submissions, after.surface_waits),
                        (before.submissions, before.surface_waits),
                        "{label}: the make's submissions and waits"
                    );
                    // The other API's first write waits for the surface's making.
                    let began = Instant::now();
                    (surface.wait_until_ready())
                        .unwrap_or_else(|error| panic!("{label}: the ready wait: {error}"));
                    let readied = began.elapsed();
                    let ready = counters.metrics();
                    let waited = ready.surface_waits - after.surface_waits;
                    let wait_nanos = ready.surface_wait_nanos - after.surface_wait_nanos;
                    let behind = ready.surface_wait_submissions - after.surface_wait_submissions;
                    match form {
                        SurfaceForm::InPlace => assert_eq!(
                            after.surfaces_in_place,
                            before.surfaces_in_place + 1,
                            "{label}"
                        ),
                        SurfaceForm::Copy(_) => {
                            assert_eq!(after.surfaces_copied, before.surfaces_copied + 1, "{label}")
                        }
                    }
                    // In either form the ready wait waits once, for the submission of the
                    // making, which it has go: nothing else submits here, so the making is still
                    // pending at its flush, and its submission, made after the wait began, is
                    // counted, however fast the device completes it. The making releases the
                    // surface's memory once and acquires nothing.
                    assert_eq!(waited, 1, "{label}: the ready wait counted");
                    assert!(behind >= 1, "{label}: {behind} submissions waited for");
                    assert!(
                        ready.submissions > after.submissions,
                        "{label}: the making's submission made by the ready wait"
                    );
                    assert!(
                        wait_nanos <= readied.as_nanos() as u64,
                        "{label}: the wait's {wait_nanos} ns within the call's {readied:?}"
                    );
                    assert!(
                        ready.surface_wait_max_nanos >= wait_nanos,
                        "{label}: the longest wait"
                    );
                    assert_eq!(
                        (
                            ready.external_acquires - after.external_acquires,
                            ready.external_releases - after.external_releases
                        ),
                        (0, 1),
                        "{label}: the making's one release"
                    );
                    let index = export.export.memory_type;
                    let flags =
                        flag_names(kinds.memory_types_as_slice()[index as usize].property_flags);
                    println!(
                        "surface: {label}: form {form:?}, pitch {}, plane 1 at {}, size {}, memory type {index} ({flags}), made in {:.3} ms, ready {:.3} ms later, its wait {:.3} ms for {behind} submissions",
                        export.planes[0].row_pitch,
                        export.planes[1].offset,
                        export.export.size,
                        made.as_secs_f64() * 1e3,
                        readied.as_secs_f64() * 1e3,
                        wait_nanos as f64 / 1e6
                    );
                    check_layout(&label, row, planes, &export);
                    if row.name == "NVIDIA" && form == SurfaceForm::InPlace {
                        in_place_pitch[at] = Some(export.planes[0].row_pitch);
                    }
                    if row.name == "copy-form" {
                        match in_place_pitch[at] {
                            Some(pitch) if !pitch.is_multiple_of(row.pitch_multiple) => {
                                assert!(
                                    matches!(form, SurfaceForm::Copy(SurfaceCopy::Pitch { plane: 0 })),
                                    "{label}: the driver's pitch {pitch} meets no 4096 multiple: {form:?}"
                                );
                            }
                            _ => {}
                        }
                    }
                    let layout = export.planes.clone();
                    let total = export.export.size;
                    let other = Device::new(&physical, Default::default())
                        .unwrap_or_else(|error| panic!("{label}: the second device: {error}"));
                    let other_queue = other.new_command_queue(4).expect("a queue");
                    let imported = import(&other, handle, export);
                    let other = Other {
                        device: other,
                        queue: other_queue,
                        import: imported,
                        external: handle.family(),
                    };
                    let (_theirs_block, theirs) = shared(&other.device, total);
                    let (_mine_block, mine) = shared(&device, packed(planes).2);
                    let (offsets, pitches, _) = packed(planes);
                    let at_layout = (
                        [layout[0].offset, layout[1].offset],
                        [layout[0].row_pitch; 2],
                    );

                    // Three pictures, each written by the other API and read by rt, each read's
                    // submission acquiring and releasing the surface.
                    let pictures = counters.metrics();
                    for seed in 1..=3 {
                        fill(&theirs, |out| lay_picture(seed, planes, &layout, out));
                        other.write(&label, &theirs);
                        (surface.external_writes_done())
                            .unwrap_or_else(|error| panic!("{label}: the mark: {error}"));
                        rt_read(&label, &queue, &surface, planes, &mine);
                        assert_eq!(
                            wrong(seed, planes, (offsets, pitches), bytes_of(&mine)),
                            None,
                            "{label}: picture {seed} read by rt"
                        );
                    }
                    let read = counters.metrics();
                    assert_eq!(
                        (
                            read.external_acquires - pictures.external_acquires,
                            read.external_releases - pictures.external_releases
                        ),
                        (3, 3),
                        "{label}"
                    );

                    // The reference round: picture 3, which rt read and its submission released,
                    // is read by the other API (a decoder reading its reference picture) and
                    // handed back with nothing written; rt reads it once more, its submission
                    // acquiring it again. Each read starts from zeroed bytes; in place the round
                    // copies nothing.
                    let held = counters.metrics();
                    fill(&theirs, |out| out.fill(0));
                    other.read(&label, &theirs, true);
                    assert_eq!(
                        wrong(3, planes, at_layout, bytes_of(&theirs)),
                        None,
                        "{label}: the reference picture read through the handle"
                    );
                    (surface.external_writes_done())
                        .unwrap_or_else(|error| panic!("{label}: the mark: {error}"));
                    fill(&mine, |out| out.fill(0));
                    rt_read(&label, &queue, &surface, planes, &mine);
                    assert_eq!(
                        wrong(3, planes, (offsets, pitches), bytes_of(&mine)),
                        None,
                        "{label}: picture 3 read by rt again"
                    );
                    let handed = counters.metrics();
                    assert_eq!(
                        (
                            handed.external_releases - held.external_releases,
                            handed.external_acquires - held.external_acquires
                        ),
                        (1, 1),
                        "{label}: the reference round's release and acquire"
                    );
                    if form == SurfaceForm::InPlace {
                        assert_eq!(
                            handed.over_copies, held.over_copies,
                            "{label}: the reference round in place copies nothing"
                        );
                    }

                    // The encode round: rt copies a picture into the planes, its submission
                    // acquiring and releasing them, and the other API reads it.
                    let (_source_block, source) = shared(&device, packed(planes).2);
                    fill(&source, |out| {
                        for (i, plane) in planes.iter().enumerate() {
                            for y in 0..plane.height {
                                for b in 0..plane.row() {
                                    let at = offsets[i] + u64::from(y) * pitches[i] + b;
                                    out[at as usize] = byte(9, i, y, b);
                                }
                            }
                        }
                    });
                    let encode = counters.metrics();
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
                    for (i, (texture, plane)) in surface.planes().iter().zip(planes).enumerate() {
                        let source_layout = BufferLayout {
                            offset: offsets[i],
                            bytes_per_row: pitches[i],
                            bytes_per_image: 0,
                        };
                        (encoder.copy_from_buffer(
                            &source,
                            source_layout,
                            [plane.width, plane.height, 1],
                            texture,
                            TexturePlace::default(),
                        ))
                        .unwrap_or_else(|error| panic!("{label}: the encode copy: {error}"));
                    }
                    encoder.end_encoding();
                    command_buffer.commit().expect("a commit");
                    finished(&label, &command_buffer);
                    assert_eq!(command_buffer.error(), None, "{label}");
                    let encoded = counters.metrics();
                    assert_eq!(
                        (
                            encoded.external_acquires - encode.external_acquires,
                            encoded.external_releases - encode.external_releases
                        ),
                        (1, 1),
                        "{label}: the encode's submission acquires and releases the surface"
                    );
                    other.read(&label, &theirs, false);
                    assert_eq!(
                        wrong(9, planes, at_layout, bytes_of(&theirs)),
                        None,
                        "{label}: the encode round read through the handle"
                    );

                    // The render round: rt clears each plane in a render pass and reads it, and
                    // the other API reads it after the read's submission released it.
                    let value = |plane: &Plane, i: usize| match plane.texel
                        / u64::from(plane_channels(plane))
                    {
                        1 => [51.0 / 255.0, 204.0 / 255.0][i % 2],
                        _ => [13107.0 / 65535.0, 52428.0 / 65535.0][i % 2],
                    };
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    for (i, (texture, plane)) in surface.planes().iter().zip(planes).enumerate() {
                        let mut pass = RenderPassDescriptor::default();
                        let c = &mut pass.color_attachments[0];
                        c.texture = Some(texture.clone());
                        c.load_action = LoadAction::Clear;
                        let v = value(plane, i);
                        c.clear_color = ClearColor {
                            red: v,
                            green: v,
                            blue: 0.0,
                            alpha: 1.0,
                        };
                        let encoder = (command_buffer.render_command_encoder(&pass))
                            .unwrap_or_else(|error| panic!("{label}: the pass: {error}"));
                        encoder.end_encoding();
                    }
                    command_buffer.commit().expect("a commit");
                    finished(&label, &command_buffer);
                    assert_eq!(command_buffer.error(), None, "{label}");
                    let cleared = |i: usize, plane: &Plane| -> Vec<u8> {
                        let v = value(plane, i);
                        let channel: Vec<u8> = match plane.texel / u64::from(plane_channels(plane))
                        {
                            1 => vec![(v * 255.0).round() as u8],
                            _ => ((v * 65535.0).round() as u16).to_le_bytes().to_vec(),
                        };
                        channel.repeat(plane_channels(plane) as usize)
                    };
                    rt_read(&label, &queue, &surface, planes, &mine);
                    let ours = bytes_of(&mine);
                    for (i, plane) in planes.iter().enumerate() {
                        let texel = cleared(i, plane);
                        let size = (plane.row() * u64::from(plane.height)) as usize;
                        let span = &ours[offsets[i] as usize..offsets[i] as usize + size];
                        assert!(
                            span.chunks(texel.len()).all(|t| t == texel.as_slice()),
                            "{label}: plane {i} rendered, read by rt"
                        );
                    }
                    other.read(&label, &theirs, false);
                    let read = bytes_of(&theirs);
                    for (i, plane) in planes.iter().enumerate() {
                        let texel = cleared(i, plane);
                        for y in 0..plane.height {
                            let at =
                                (layout[i].offset + u64::from(y) * layout[i].row_pitch) as usize;
                            let span = &read[at..at + plane.row() as usize];
                            assert!(
                                span.chunks(texel.len()).all(|t| t == texel.as_slice()),
                                "{label}: plane {i} row {y} rendered, read through the handle"
                            );
                        }
                    }
                    let in_place = form == SurfaceForm::InPlace;
                    let round = Round {
                        label: &label,
                        device: &device,
                        queue: &queue,
                        surface: &surface,
                        in_place,
                        planes,
                        layout: &layout,
                    };
                    let buffer = buffer_round(&round, &other);
                    if let (0, Some(kernels)) = (at, &kernels) {
                        compute_round(&round, &buffer, kernels, first);
                    }
                    drop(buffer);
                    println!(
                        "surface: {label}: three pictures, the encode round, the render round and the buffer round exact"
                    );
                    drop(other);
                    drop(surface);
                }
            }
            drop(queue);
            within("the surfaces' frees", freed);
        });
    }

    /// The other API writes a picture into the surface after rt's read of the one before, with no
    /// release call of the consumer's between them, as a decoder writes its next picture into the
    /// target rt read: for each row and the 1080p picture, the other device writes picture 1,
    /// `external_writes_done` is called and rt reads it; then the other device writes picture 2
    /// and rt reads it the same way. Each read is its picture's exactly, the validation layer
    /// reports nothing on the sequence, and each read's submission both acquired and released
    /// the surface's memory (`Metrics::external_acquires`, `Metrics::external_releases`): every
    /// acquire after the first has the release of the submission before it to match.
    #[test]
    fn every_device_reads_a_picture_written_after_its_read_with_no_release_call() {
        each_device(Label::SurfaceNextPicture, |name, instance, device| {
            let counters = device.counters();
            let physical = (devices_of_the_cfgs_kind(instance).into_iter())
                .map(|(_, physical)| physical)
                .find(|physical| physical.raw() == device.raw().physical_device)
                .expect("the device's physical device");
            let queue = device.new_command_queue(4).expect("a queue");
            let planes = &PICTURES[0].1;
            for row in &ROWS {
                let handle = row.handle;
                let foreign = device
                    .extensions()
                    .iter()
                    .any(|n| n.as_c_str() == ash::ext::queue_family_foreign::NAME);
                if !device.core().exports.offers(handle) || (handle.foreign() && !foreign) {
                    println!("surface-next: {name}: {} {handle:?} not exported", row.name);
                    continue;
                }
                let label = format!("{name}: {} {handle:?}", row.name);
                let specs = [0, 1].map(|i| {
                    let p = planes[i];
                    let mut descriptor =
                        TextureDescriptor::new(TextureType::Type2D, p.format, p.width, p.height);
                    descriptor.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
                    PlaneSpec {
                        descriptor,
                        index: None,
                        rows_below: row.rows_below(planes)[i],
                    }
                });
                let spec = SurfaceSpec {
                    handle,
                    pitch_multiple: row.pitch_multiple,
                    start_multiple: row.start_multiple,
                    planes: &specs,
                    modifiers: &[],
                };
                let (surface, export) = (device.new_exported_surface(&spec))
                    .unwrap_or_else(|error| panic!("{label}: {error}"));
                let form = export.form;
                (surface.wait_until_ready())
                    .unwrap_or_else(|error| panic!("{label}: the ready wait: {error}"));
                let layout = export.planes.clone();
                let total = export.export.size;
                let other = Device::new(&physical, Default::default())
                    .unwrap_or_else(|error| panic!("{label}: the second device: {error}"));
                let other_queue = other.new_command_queue(4).expect("a queue");
                let imported = import(&other, handle, export);
                let other = Other {
                    device: other,
                    queue: other_queue,
                    import: imported,
                    external: handle.family(),
                };
                let (_theirs_block, theirs) = shared(&other.device, total);
                let (_mine_block, mine) = shared(&device, packed(planes).2);
                let (offsets, pitches, _) = packed(planes);
                let mut handed = Vec::new();
                for seed in 1..=2 {
                    fill(&theirs, |out| lay_picture(seed, planes, &layout, out));
                    other.write(&label, &theirs);
                    (surface.external_writes_done())
                        .unwrap_or_else(|error| panic!("{label}: the call: {error}"));
                    let before = counters.metrics();
                    fill(&mine, |out| out.fill(0));
                    rt_read(&label, &queue, &surface, planes, &mine);
                    let after = counters.metrics();
                    assert_eq!(
                        wrong(seed, planes, (offsets, pitches), bytes_of(&mine)),
                        None,
                        "{label}: picture {seed} read by rt"
                    );
                    handed.push([
                        after.external_acquires - before.external_acquires,
                        after.external_releases - before.external_releases,
                    ]);
                }
                println!(
                    "surface-next: {label}: form {form:?}; pictures 1 and 2 read exact, the second \
                     written after rt's read of the first with no release call; each read's \
                     submission's acquires and releases {handed:?}"
                );
                assert_eq!(
                    handed,
                    [[1, 1], [1, 1]],
                    "{label}: each read's submission acquires and releases the surface's memory"
                );
                drop(other);
                drop(surface);
            }
        });
    }

    /// The hand-overs of a picture loop, as counts: for each row the device exports, on the 1080p
    /// picture, after one warm-up picture of each kind, 8 decode pictures (the other device writes
    /// one, `external_writes_done`, rt reads it through the planes by a blit) and 8 encode
    /// pictures (rt writes one into the planes by a blit, the other device reads it through the
    /// handle), each read exact. Printed for each kind: each picture's barriers, runtime command
    /// buffers, submissions, acquires and releases (`Metrics`), counted around rt's calls alone;
    /// and the same counts of the surface's make and its ready wait, which submits its making.
    #[test]
    fn every_device_counts_a_picture_loop_s_hand_overs() {
        each_device(Label::SurfaceLoop, |name, instance, device| {
            let counters = device.counters();
            let physical = (devices_of_the_cfgs_kind(instance).into_iter())
                .map(|(_, physical)| physical)
                .find(|physical| physical.raw() == device.raw().physical_device)
                .expect("the device's physical device");
            let queue = device.new_command_queue(4).expect("a queue");
            let planes = &PICTURES[0].1;
            let counted = |m: &crate::Metrics| {
                [
                    m.barriers,
                    m.runtime_command_buffers,
                    m.submissions,
                    m.external_acquires,
                    m.external_releases,
                ]
            };
            let since = |before: [u64; 5]| {
                let after = counted(&counters.metrics());
                std::array::from_fn::<u64, 5, _>(|at| after[at] - before[at])
            };
            for row in &ROWS {
                let handle = row.handle;
                let foreign = device
                    .extensions()
                    .iter()
                    .any(|n| n.as_c_str() == ash::ext::queue_family_foreign::NAME);
                if !device.core().exports.offers(handle) || (handle.foreign() && !foreign) {
                    println!("surface-loop: {name}: {} {handle:?} not exported", row.name);
                    continue;
                }
                let label = format!("{name}: {} {handle:?}", row.name);
                let specs = [0, 1].map(|i| {
                    let p = planes[i];
                    let mut descriptor =
                        TextureDescriptor::new(TextureType::Type2D, p.format, p.width, p.height);
                    descriptor.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
                    PlaneSpec {
                        descriptor,
                        index: None,
                        rows_below: row.rows_below(planes)[i],
                    }
                });
                let spec = SurfaceSpec {
                    handle,
                    pitch_multiple: row.pitch_multiple,
                    start_multiple: row.start_multiple,
                    planes: &specs,
                    modifiers: &[],
                };
                let before = counted(&counters.metrics());
                let (surface, export) = (device.new_exported_surface(&spec))
                    .unwrap_or_else(|error| panic!("{label}: {error}"));
                let form = export.form;
                (surface.wait_until_ready())
                    .unwrap_or_else(|error| panic!("{label}: the ready wait: {error}"));
                let making = since(before);
                let layout = export.planes.clone();
                let total = export.export.size;
                let other = Device::new(&physical, Default::default())
                    .unwrap_or_else(|error| panic!("{label}: the second device: {error}"));
                let other_queue = other.new_command_queue(4).expect("a queue");
                let imported = import(&other, handle, export);
                let other = Other {
                    device: other,
                    queue: other_queue,
                    import: imported,
                    external: handle.family(),
                };
                let (_theirs_block, theirs) = shared(&other.device, total);
                let (_mine_block, mine) = shared(&device, packed(planes).2);
                let (_source_block, source) = shared(&device, packed(planes).2);
                let (offsets, pitches, _) = packed(planes);
                let at_layout = (
                    [layout[0].offset, layout[1].offset],
                    [layout[0].row_pitch; 2],
                );

                let mut decode = Vec::new();
                for seed in 1..=9 {
                    fill(&theirs, |out| lay_picture(seed, planes, &layout, out));
                    other.write(&label, &theirs);
                    fill(&mine, |out| out.fill(0));
                    let before = counted(&counters.metrics());
                    (surface.external_writes_done())
                        .unwrap_or_else(|error| panic!("{label}: the call: {error}"));
                    rt_read(&label, &queue, &surface, planes, &mine);
                    let picture = since(before);
                    assert_eq!(
                        wrong(seed, planes, (offsets, pitches), bytes_of(&mine)),
                        None,
                        "{label}: decode picture {seed} read by rt"
                    );
                    if seed > 1 {
                        decode.push(picture);
                    }
                }

                let mut encode = Vec::new();
                for seed in 10..=18 {
                    fill(&source, |out| {
                        for (i, plane) in planes.iter().enumerate() {
                            for y in 0..plane.height {
                                for b in 0..plane.row() {
                                    let at = offsets[i] + u64::from(y) * pitches[i] + b;
                                    out[at as usize] = byte(seed, i, y, b);
                                }
                            }
                        }
                    });
                    let before = counted(&counters.metrics());
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
                    for (i, (texture, plane)) in surface.planes().iter().zip(planes).enumerate() {
                        let source_layout = BufferLayout {
                            offset: offsets[i],
                            bytes_per_row: pitches[i],
                            bytes_per_image: 0,
                        };
                        (encoder.copy_from_buffer(
                            &source,
                            source_layout,
                            [plane.width, plane.height, 1],
                            texture,
                            TexturePlace::default(),
                        ))
                        .unwrap_or_else(|error| panic!("{label}: the encode copy: {error}"));
                    }
                    encoder.end_encoding();
                    command_buffer.commit().expect("a commit");
                    finished(&label, &command_buffer);
                    assert_eq!(command_buffer.error(), None, "{label}");
                    let picture = since(before);
                    other.read(&label, &theirs, false);
                    assert_eq!(
                        wrong(seed, planes, at_layout, bytes_of(&theirs)),
                        None,
                        "{label}: encode picture {seed} read through the handle"
                    );
                    if seed > 10 {
                        encode.push(picture);
                    }
                }
                println!(
                    "surface-loop: {label}: form {form:?}; [barriers, runtime command buffers, \
                     submissions, acquires, releases]: making {making:?}; per picture: decode \
                     {decode:?}; encode {encode:?}"
                );
                drop(other);
                drop(surface);
            }
        });
    }

    /// A copy-form surface's block handed over in each part of a group sent member by member
    /// (`crate::handed`). On the copy-form row (an opaque handle at a pitch multiple of 4096, which
    /// no device's pitch for the 1080p picture's planes meets) the other device writes picture 1
    /// and the consumer calls `external_writes_done`. Then, on one queue behind as many busy
    /// submissions as a queue keeps in flight, a copy between two buffers that uses no plane (A)
    /// and a read of both planes by a blit (B) join one group, sent member by member once a run of
    /// 1 s was seen (`QueueInner::ran`). The upload that leads the submission copies the block's
    /// bytes into the planes' images for B, so the submission's parts (`submit::parts`) are the
    /// uploads' own, ahead of the first member's, then one for each member: three
    /// `vkQueueSubmit2` calls and none more. The uploads' part reads the block and hands it over
    /// for that read, A's part uses none of it and takes no hand-over, and B's part hands it over
    /// for its read: an acquire at the head and a release at the end of the uploads' part and of
    /// B's, two of each in all, as a part hands a block over at most once. B reads picture 1
    /// exactly, and the layer reports nothing. A device that takes another form for the row has
    /// nothing here to check, and says so.
    #[test]
    fn every_device_hands_a_copy_form_block_over_in_the_first_part_of_a_group_sent_apart() {
        each_device(Label::SurfaceApart, |name, instance, device| {
            let row = &ROWS[2];
            let handle = row.handle;
            let foreign = device
                .extensions()
                .iter()
                .any(|n| n.as_c_str() == ash::ext::queue_family_foreign::NAME);
            if !device.core().exports.offers(handle) || (handle.foreign() && !foreign) {
                println!(
                    "surface-apart: {name}: {} {handle:?} not exported",
                    row.name
                );
                return;
            }
            let label = format!("{name}: {} {handle:?}", row.name);
            let physical = (devices_of_the_cfgs_kind(instance).into_iter())
                .map(|(_, physical)| physical)
                .find(|physical| physical.raw() == device.raw().physical_device)
                .expect("the device's physical device");
            let planes = &PICTURES[0].1;
            let specs = [0, 1].map(|i| {
                let p = planes[i];
                let mut descriptor =
                    TextureDescriptor::new(TextureType::Type2D, p.format, p.width, p.height);
                descriptor.usage = TextureUsage::SHADER_READ;
                PlaneSpec {
                    descriptor,
                    index: None,
                    rows_below: row.rows_below(planes)[i],
                }
            });
            let spec = SurfaceSpec {
                handle,
                pitch_multiple: row.pitch_multiple,
                start_multiple: row.start_multiple,
                planes: &specs,
                modifiers: &[],
            };
            let (surface, export) = (device.new_exported_surface(&spec))
                .unwrap_or_else(|error| panic!("{label}: {error}"));
            let form = export.form;
            if !matches!(form, SurfaceForm::Copy(_)) {
                println!("surface-apart: {label}: form {form:?}, not the copy form");
                return;
            }
            (surface.wait_until_ready())
                .unwrap_or_else(|error| panic!("{label}: the ready wait: {error}"));
            let layout = export.planes.clone();
            let total = export.export.size;
            let other = Device::new(&physical, Default::default())
                .unwrap_or_else(|error| panic!("{label}: the second device: {error}"));
            let other_queue = other.new_command_queue(4).expect("a queue");
            let imported = import(&other, handle, export);
            let other = Other {
                device: other,
                queue: other_queue,
                import: imported,
                external: handle.family(),
            };
            let (_theirs_block, theirs) = shared(&other.device, total);
            fill(&theirs, |out| lay_picture(1, planes, &layout, out));
            other.write(&label, &theirs);
            (surface.external_writes_done())
                .unwrap_or_else(|error| panic!("{label}: the call: {error}"));
            let (offsets, pitches, len) = packed(planes);
            let (_mine_block, mine) = shared(&device, len);
            let (_from_block, from) = shared(&device, 256);
            let (_to_block, to) = shared(&device, 256);
            let counters = device.counters();
            let ahead = IN_FLIGHT as u64;
            let queue = device.new_command_queue(64).expect("a queue");
            behind_busy(&label, &device, &queue, |busy, submitted, _| {
                let before = counters.metrics();
                let a = queue.command_buffer().expect("a command buffer");
                let mut blit = a.blit_command_encoder().expect("an encoder");
                (blit.copy_from_buffer_to_buffer(&from, 0, &to, 0, 256)).expect("a copy");
                blit.end_encoding();
                a.commit().expect("a commit");
                let b = queue.command_buffer().expect("a command buffer");
                encode_read(&label, &b, &surface, planes, &mine);
                b.commit().expect("a commit");
                for command_buffer in [&a, &b] {
                    within(&label, || {
                        command_buffer.status() != CommandBufferStatus::Committed
                    });
                }
                let sent = || counters.metrics().submissions - submitted;
                assert_eq!(sent(), ahead, "{label}: held in one group");
                b.queue().ran(1_000_000_000);
                busy.open();
                for command_buffer in [&a, &b] {
                    finished(&label, command_buffer);
                    assert_eq!(command_buffer.error(), None, "{label}");
                }
                let metrics = counters.metrics();
                let handed = [
                    metrics.external_acquires - before.external_acquires,
                    metrics.external_releases - before.external_releases,
                ];
                let group = sent() - ahead;
                println!(
                    "surface-apart: {label}: form {form:?}; the group's vkQueueSubmit2 calls \
                     {group}; acquires, releases {handed:?}"
                );
                assert_eq!(
                    wrong(1, planes, (offsets, pitches), bytes_of(&mine)),
                    None,
                    "{label}: B read picture 1"
                );
                assert_eq!(
                    group, 3,
                    "{label}: one vkQueueSubmit2 for the uploads' part and one a member, and no \
                     more"
                );
                assert_eq!(
                    handed,
                    [2, 2],
                    "{label}: one acquire and one release in the uploads' part, for its copy that \
                     reads the block, and in B's, and none in A's"
                );
            });
            drop(queue);
            drop(other);
            drop(surface);
        });
    }

    /// No command names an exported surface's plane in place in the preinitialized layout
    /// (`crate::tests::layouts::no_external_preinitialized`): each plane's image is made with
    /// external memory info, undefined, its making moves it to the general layout, and every
    /// hand-over names the general layout (sections 12.10.1 and 12.11). For each row the device
    /// exports, on the 1080p picture: rt reads the planes after `external_writes_done`, then
    /// writes them by a blit.
    #[test]
    fn every_device_names_an_exported_plane_in_no_preinitialized_layout() {
        let _recording = Recording::start();
        each_device(Label::SurfaceLayouts, |name, _, device| {
            let vk_device = device.core().device.handle();
            let queue = device.new_command_queue(4).expect("a queue");
            let planes = &PICTURES[0].1;
            let (offsets, pitches, len) = packed(planes);
            let (_out_block, out) = shared(&device, len);
            let mut surfaces = Vec::new();
            let mut in_place = 0;
            for row in &ROWS {
                let handle = row.handle;
                let foreign = device
                    .extensions()
                    .iter()
                    .any(|n| n.as_c_str() == ash::ext::queue_family_foreign::NAME);
                let label = format!("{name}: {} {handle:?}", row.name);
                if !device.core().exports.offers(handle) || (handle.foreign() && !foreign) {
                    println!("surface-layouts: {label}: not exported");
                    continue;
                }
                let specs = [0, 1].map(|i| {
                    let p = planes[i];
                    let mut descriptor =
                        TextureDescriptor::new(TextureType::Type2D, p.format, p.width, p.height);
                    descriptor.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
                    PlaneSpec {
                        descriptor,
                        index: None,
                        rows_below: row.rows_below(planes)[i],
                    }
                });
                let spec = SurfaceSpec {
                    handle,
                    pitch_multiple: row.pitch_multiple,
                    start_multiple: row.start_multiple,
                    planes: &specs,
                    modifiers: &[],
                };
                let (surface, export) = (device.new_exported_surface(&spec))
                    .unwrap_or_else(|error| panic!("{label}: {error}"));
                (surface.wait_until_ready())
                    .unwrap_or_else(|error| panic!("{label}: the ready wait: {error}"));
                (surface.external_writes_done())
                    .unwrap_or_else(|error| panic!("{label}: the call: {error}"));
                rt_read(&label, &queue, &surface, planes, &out);
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
                for (i, (texture, plane)) in surface.planes().iter().zip(planes).enumerate() {
                    let layout = BufferLayout {
                        offset: offsets[i],
                        bytes_per_row: pitches[i],
                        bytes_per_image: 0,
                    };
                    (encoder.copy_from_buffer(
                        &out,
                        layout,
                        [plane.width, plane.height, 1],
                        texture,
                        TexturePlace::default(),
                    ))
                    .unwrap_or_else(|error| panic!("{label}: the write: {error}"));
                }
                encoder.end_encoding();
                command_buffer.commit().expect("a commit");
                finished(&label, &command_buffer);
                assert_eq!(command_buffer.error(), None, "{label}");
                if export.form == SurfaceForm::InPlace {
                    in_place += surface.planes().len();
                }
                println!("surface-layouts: {label}: form {:?}", export.form);
                // Held to the check: a handle of a dropped plane's image may name another's.
                surfaces.push(surface);
            }
            let named = no_external_preinitialized(name, vk_device);
            assert_eq!(
                named, in_place,
                "{name}: planes in place, each made with external memory info, that commands named"
            );
            println!(
                "surface-layouts: {name}: {named} planes in place named by commands, none \
                 preinitialized"
            );
            drop(surfaces);
        });
    }

    /// A dma-buf surface's form on a device that exports dma-bufs: on a device whose creation
    /// enabled no `VK_EXT_image_drm_format_modifier`, the copy form for that cause
    /// ([`SurfaceCopy::NoModifier`]), counted as a surface copied; on a device that enabled it,
    /// never that cause. The VA-API row's 1080p surface, made and readied; the device's answer
    /// and the form printed. CI's lavapipe leg through devtools' `no_feedback_loop_icd`, which
    /// hides the extension, is the venue of the copy form; its step prints this line.
    #[test]
    fn a_dma_buf_surface_takes_the_no_modifier_copy_only_without_the_modifier_extension() {
        each_device(Label::SurfaceNoModifier, |name, _, device| {
            let core = device.core();
            let (exports, modifiers) = (&core.exports, core.exports.modifiers);
            let row = &ROWS[0];
            assert_eq!(row.handle, ExportHandle::DmaBuf, "the VA-API row's handle");
            if !exports.offers(row.handle) || !exports.foreign {
                println!("surface-no-modifier: {name}: no dma-buf export");
                return;
            }
            let planes = &PICTURES[0].1;
            let specs = [0, 1].map(|i| {
                let p = planes[i];
                let mut descriptor =
                    TextureDescriptor::new(TextureType::Type2D, p.format, p.width, p.height);
                descriptor.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
                PlaneSpec {
                    descriptor,
                    index: None,
                    rows_below: row.rows_below(planes)[i],
                }
            });
            let spec = SurfaceSpec {
                handle: row.handle,
                pitch_multiple: row.pitch_multiple,
                start_multiple: row.start_multiple,
                planes: &specs,
                modifiers: &[],
            };
            let counters = device.counters();
            let before = counters.metrics().surfaces_copied;
            let (surface, export) = (device.new_exported_surface(&spec))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            (surface.wait_until_ready())
                .unwrap_or_else(|error| panic!("{name}: the ready wait: {error}"));
            let form = export.form;
            let no_modifier = SurfaceForm::Copy(SurfaceCopy::NoModifier);
            if modifiers {
                assert_ne!(
                    form, no_modifier,
                    "{name}: the modifier extension is enabled"
                );
            } else {
                assert_eq!(form, no_modifier, "{name}: no modifier extension enabled");
                assert_eq!(
                    counters.metrics().surfaces_copied,
                    before + 1,
                    "{name}: the surface counted as copied"
                );
            }
            println!(
                "surface-no-modifier: {name}: VK_EXT_image_drm_format_modifier enabled \
                 {modifiers}; a dma-buf surface's form {form:?}"
            );
            drop(surface);
        });
    }

    /// An exported surface in place, of a row the device exports, and its ownership transfers
    /// (`crate::tests::layouts::transfers`): its making's, then each part's.
    struct HandedOver {
        label: String,
        /// Its planes' images.
        planes: Vec<vk::Image>,
        /// Its buffer's `VkBuffer`.
        buffer: vk::Buffer,
        /// The submission's that made it.
        making: Vec<Transfer>,
        /// Of a part that uses only its planes (rt reads them by a blit), then of a part that
        /// uses only its buffer (rt copies it into another buffer), each after its buffer's make.
        parts: [(&'static str, Vec<Transfer>); 2],
    }

    /// For each row the device exports in place, on the 1080p picture: the surface's transfers
    /// ([`HandedOver`]), and the surfaces, held to the check: a handle of a dropped surface's
    /// image or buffer may name another's.
    fn hand_overs(name: &str, device: &Device) -> (Vec<HandedOver>, Vec<Surface>) {
        let vk_device = device.core().device.handle();
        let queue = device.new_command_queue(4).expect("a queue");
        let planes = &PICTURES[0].1;
        let (_out_block, out) = shared(device, packed(planes).2);
        let since = |at: usize| transfers(vk_device).split_off(at);
        let (mut rows, mut surfaces) = (Vec::new(), Vec::new());
        for row in &ROWS {
            let handle = row.handle;
            let foreign = device
                .extensions()
                .iter()
                .any(|n| n.as_c_str() == ash::ext::queue_family_foreign::NAME);
            let label = format!("{name}: {} {handle:?}", row.name);
            if !device.core().exports.offers(handle) || (handle.foreign() && !foreign) {
                println!("surface-hand-overs: {label}: not exported");
                continue;
            }
            let specs = [0, 1].map(|i| {
                let p = planes[i];
                let mut descriptor =
                    TextureDescriptor::new(TextureType::Type2D, p.format, p.width, p.height);
                descriptor.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
                PlaneSpec {
                    descriptor,
                    index: None,
                    rows_below: row.rows_below(planes)[i],
                }
            });
            let spec = SurfaceSpec {
                handle,
                pitch_multiple: row.pitch_multiple,
                start_multiple: row.start_multiple,
                planes: &specs,
                modifiers: &[],
            };
            let at = transfers(vk_device).len();
            let (surface, export) = (device.new_exported_surface(&spec))
                .unwrap_or_else(|error| panic!("{label}: {error}"));
            (surface.wait_until_ready())
                .unwrap_or_else(|error| panic!("{label}: the ready wait: {error}"));
            if export.form != SurfaceForm::InPlace {
                println!("surface-hand-overs: {label}: form {:?}", export.form);
                surfaces.push(surface);
                continue;
            }
            let making = since(at);
            let buffer =
                (surface.buffer()).unwrap_or_else(|error| panic!("{label}: the buffer: {error}"));
            let at = transfers(vk_device).len();
            rt_read(&label, &queue, &surface, planes, &out);
            let read = since(at);
            let at = transfers(vk_device).len();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
            (encoder.copy_from_buffer_to_buffer(&buffer, 0, &out, 0, out.length()))
                .unwrap_or_else(|error| panic!("{label}: the buffer's read: {error}"));
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            finished(&label, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{label}");
            let copied = since(at);
            println!("surface-hand-overs: {label}: form InPlace");
            rows.push(HandedOver {
                label,
                planes: surface.planes().iter().map(|plane| plane.image()).collect(),
                buffer: buffer.device_range().0,
                making,
                parts: [("planes' part", read), ("buffer's part", copied)],
            });
            surfaces.push(surface);
        }
        (rows, surfaces)
    }

    /// A part that uses only an exported surface's planes in place, and a part that uses only
    /// its buffer, each hand over both, the planes and the buffer, in its one acquire at its head
    /// and in its one release at its end: they alias one memory, and "the contents of any other
    /// resource aliasing the transferred memory are undefined after a release or acquire
    /// operation" (Vulkan 1.4, section 7.7.6).
    #[test]
    fn every_device_hands_an_exported_surface_s_planes_and_buffer_over_together() {
        let _recording = Recording::start();
        each_device(Label::SurfaceTogether, |name, _, device| {
            let (rows, surfaces) = hand_overs(name, &device);
            for row in &rows {
                for (part, handed) in &row.parts {
                    for acquire in [true, false] {
                        let what = match acquire {
                            true => "acquire",
                            false => "release",
                        };
                        let of: Vec<&Transfer> =
                            handed.iter().filter(|t| t.acquire == acquire).collect();
                        assert_eq!(of.len(), 1, "{}: the {part}'s {what}s", row.label);
                        let images: Vec<vk::Image> = of[0].images.iter().map(|e| e.0).collect();
                        let missing = (row.planes.iter())
                            .filter(|plane| !images.contains(plane))
                            .count();
                        assert_eq!(
                            missing, 0,
                            "{}: planes the {part}'s {what} does not name",
                            row.label
                        );
                        assert!(
                            of[0].buffers.contains(&row.buffer),
                            "{}: the {part}'s {what} names the surface's buffer",
                            row.label
                        );
                    }
                }
                println!(
                    "surface-hand-overs: {}: each part names {} planes and the buffer",
                    row.label,
                    row.planes.len()
                );
            }
            drop(surfaces);
        });
    }

    /// A member that joins an exported surface's resources in place while a segment records is
    /// handed over by that segment's part where the segment keeps another member after it joined:
    /// the surface's buffer, made between two blits that read its plane, is named by the part's
    /// one acquire and its one release beside the plane, though the plane was kept before the
    /// buffer was made (`crate::handed::HandedList`).
    #[test]
    fn every_device_hands_over_a_buffer_made_between_two_reads_of_its_plane() {
        let _recording = Recording::start();
        each_device(Label::SurfaceJoin, |name, _, device| {
            let vk_device = device.core().device.handle();
            let queue = device.new_command_queue(4).expect("a queue");
            let (width, height) = (256, 64);
            let (_out_block, out) = shared(&device, u64::from(width * height));
            let mut ran = 0;
            for handle in ExportHandle::ALL {
                let exports = &device.core().exports;
                if !exports.offers(handle) || (handle.foreign() && !exports.foreign) {
                    continue;
                }
                let label = format!("{name}: {handle:?}");
                let mut descriptor = TextureDescriptor::new(
                    TextureType::Type2D,
                    PixelFormat::R8Unorm,
                    width,
                    height,
                );
                descriptor.usage = TextureUsage::SHADER_READ;
                let planes = [PlaneSpec {
                    descriptor,
                    index: None,
                    rows_below: 0,
                }];
                let spec = SurfaceSpec {
                    handle,
                    pitch_multiple: 1,
                    start_multiple: 1,
                    planes: &planes,
                    modifiers: &[],
                };
                let (surface, export) = (device.new_exported_surface(&spec))
                    .unwrap_or_else(|error| panic!("{label}: {error}"));
                (surface.wait_until_ready())
                    .unwrap_or_else(|error| panic!("{label}: the ready wait: {error}"));
                if export.form != SurfaceForm::InPlace {
                    println!("surface-join: {label}: form {:?}", export.form);
                    continue;
                }
                let plane = &surface.planes()[0];
                let at = transfers(vk_device).len();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
                let read = |encoder: &mut crate::BlitCommandEncoder| {
                    let layout = BufferLayout {
                        offset: 0,
                        bytes_per_row: u64::from(width),
                        bytes_per_image: 0,
                    };
                    (encoder.copy_from_texture_to_buffer(
                        plane,
                        TexturePlace::default(),
                        [width, height, 1],
                        &out,
                        layout,
                    ))
                    .unwrap_or_else(|error| panic!("{label}: the read: {error}"));
                };
                read(&mut encoder);
                let buffer = (surface.buffer())
                    .unwrap_or_else(|error| panic!("{label}: the buffer: {error}"));
                read(&mut encoder);
                encoder.end_encoding();
                command_buffer.commit().expect("a commit");
                finished(&label, &command_buffer);
                assert_eq!(command_buffer.error(), None, "{label}");
                let handed = transfers(vk_device).split_off(at);
                let named = |acquire: bool| -> (usize, bool, bool) {
                    let of: Vec<&Transfer> =
                        handed.iter().filter(|t| t.acquire == acquire).collect();
                    let first = of.first();
                    (
                        of.len(),
                        first.is_some_and(|t| t.images.iter().any(|e| e.0 == plane.image())),
                        first.is_some_and(|t| t.buffers.contains(&buffer.device_range().0)),
                    )
                };
                let (acquires, releases) = (named(true), named(false));
                println!(
                    "surface-join: {label}: the part's acquires and releases, each as its count \
                     and whether the first names the plane and the buffer: {acquires:?} \
                     {releases:?}"
                );
                assert_eq!(
                    (acquires, releases),
                    ((1, true, true), (1, true, true)),
                    "{label}: the part hands the plane and the buffer made after its first read \
                     over once each way"
                );
                ran += 1;
                drop(buffer);
                drop(surface);
            }
            println!("surface-join: {name}: {ran} handles in place");
        });
    }

    /// The counts of what a bind of `plane`, an exported surface's plane texture, could take on
    /// its encoder call for its segment's hand-over (`crate::handed`): the strong count of its
    /// image (in place) or of the block of the buffer it lies over (the copy form), the strong
    /// count of the surface's set of aliases (`crate::handed::Aliases`), and the takes of that set
    /// whole under its lock.
    fn bind_counts(plane: &crate::Texture) -> [usize; 3] {
        let image = plane.held_image();
        let (held, aliases) = match image.aliases() {
            Some(aliases) => (std::sync::Arc::strong_count(&image) - 1, aliases.clone()),
            None => {
                let buffer = (plane.over_buffer()).expect("a copy-form plane over its block");
                let block = buffer.held().0;
                let aliases = (block.aliases.clone()).expect("the copy form's block in a set");
                (std::sync::Arc::strong_count(block), aliases)
            }
        };
        let takes = aliases.takes.load(std::sync::atomic::Ordering::Relaxed);
        let set = std::sync::Arc::strong_count(&aliases) - 1;
        [held, set, usize::try_from(takes).expect("a count")]
    }

    /// A render pass into `target` that binds `plane` at two fragment slots and draws nothing.
    fn bind_only(
        label: &str,
        command_buffer: &CommandBuffer,
        target: &crate::Texture,
        plane: &crate::Texture,
    ) {
        let mut pass = RenderPassDescriptor::default();
        let c = &mut pass.color_attachments[0];
        c.texture = Some(target.clone());
        c.load_action = LoadAction::Clear;
        let mut encoder = (command_buffer.render_command_encoder(&pass))
            .unwrap_or_else(|error| panic!("{label}: the pass: {error}"));
        for slot in [0, 1] {
            (encoder.set_fragment_texture(Some(plane), slot))
                .unwrap_or_else(|error| panic!("{label}: the bind: {error}"));
        }
        encoder.end_encoding();
    }

    /// The hand-overs since `at` of `device`, as each acquire and release names `image` and
    /// `buffer`: for each, whether it names each.
    fn named_since(
        device: vk::Device,
        at: usize,
        image: Option<vk::Image>,
        buffer: Option<vk::Buffer>,
    ) -> [Vec<(bool, bool)>; 2] {
        let handed = transfers(device).split_off(at);
        let of = |acquire: bool| -> Vec<(bool, bool)> {
            (handed.iter().filter(|t| t.acquire == acquire))
                .map(|t| {
                    (
                        image.is_some_and(|image| t.images.iter().any(|e| e.0 == image)),
                        buffer.is_some_and(|buffer| t.buffers.contains(&buffer)),
                    )
                })
                .collect()
        };
        [of(true), of(false)]
    }

    /// A bind of an exported surface's plane, in place (each handle the device exports) or in the
    /// copy form (a texture over the surface's exported block, in a set of aliases of its own),
    /// takes on the encoder call no count of the plane's image or block, none of the surface's set
    /// of aliases and none of its lock, and lists nothing in any segment's hand-over: a command
    /// buffer of three segments (after a signal, one that takes the hand-overs of the one before;
    /// after commands, one that takes none) each binding the plane and drawing nothing, read
    /// before its commit. Its commit lists them: each part's acquire and release name the plane
    /// (the copy form: the block's buffer), bound and never drawn with. The set is read at the
    /// commit, so in place a member made between the bind and the commit (the surface's buffer) is
    /// handed over with the plane, and a member dropped in that window (the buffer, with the
    /// surface) is not listed, while the plane, bound through a view dropped there too, stays held
    /// by the command buffer and is. Each commit takes the set anew, never keeping it from one to
    /// the next: the commit after the buffer's hands it over with the plane, and the commit after
    /// the surface and its buffer are gone hands over the plane alone, bound through its view. A
    /// command buffer dropped before its commit, and one whose
    /// commit fails after its commands ended (the device quiesced), hand nothing over, the next
    /// command buffer of the queue starts with no note and lists nothing of theirs, the failed
    /// commit's notes are gone, and the counts are back at their values before the binds.
    #[test]
    fn every_device_binds_a_shared_plane_with_no_count_or_lock_until_its_commit() {
        let _recording = Recording::start();
        each_device(Label::SurfaceBindNotes, |name, _, device| {
            let vk_device = device.core().device.handle();
            let queue = device.new_command_queue(4).expect("a queue");
            // The indices of the textures shaders may read: the planes, a view and an ordinary
            // texture, each its own.
            let first = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, first, 16)).expect("a grant");
            let next = std::cell::Cell::new(first);
            let index = || {
                let at = next.get();
                assert!(at < first + 16, "{name}: an index of the grant");
                next.set(at + 1);
                Some(at)
            };
            let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 4, 4);
            d.usage = TextureUsage::RENDER_TARGET;
            let target = (device.new_texture_for_views(&d)).expect("a render target");
            d.usage = TextureUsage::SHADER_READ;
            let ordinary = (device.new_texture(&d, index())).expect("a texture");
            let (signalled, waited) = (
                device.new_event().expect("an event"),
                device.new_event().expect("an event"),
            );
            let mut descriptor =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::R8Unorm, 256, 64);
            descriptor.usage = TextureUsage::SHADER_READ;
            let make = |handle: ExportHandle, pitch_multiple: u64| {
                let planes = [PlaneSpec {
                    descriptor,
                    index: index(),
                    rows_below: 0,
                }];
                let spec = SurfaceSpec {
                    handle,
                    pitch_multiple,
                    start_multiple: 1,
                    planes: &planes,
                    modifiers: &[],
                };
                let (surface, export) = (device.new_exported_surface(&spec))
                    .unwrap_or_else(|error| panic!("{name}: {handle:?}: {error}"));
                (surface.wait_until_ready())
                    .unwrap_or_else(|error| panic!("{name}: {handle:?}: the ready wait: {error}"));
                (surface, export.form == SurfaceForm::InPlace)
            };
            let exports = &device.core().exports;
            let offered: Vec<ExportHandle> = (ExportHandle::ALL.into_iter())
                .filter(|&handle| exports.offers(handle) && (!handle.foreign() || exports.foreign))
                .collect();
            let Some(&first) = offered.first() else {
                println!("surface-bind-notes: {name}: no handle exported");
                return;
            };
            // Each handle in place, then the copy form: the first opaque handle at a pitch
            // multiple of 4096, which no driver's pitch of this plane meets.
            let mut rows: Vec<(String, Surface, bool)> = Vec::new();
            for &handle in &offered {
                match make(handle, 1) {
                    (surface, true) => rows.push((format!("{name}: {handle:?}"), surface, true)),
                    _ => println!("surface-bind-notes: {name}: {handle:?}: not in place"),
                }
            }
            if let Some(&handle) = offered.iter().find(|handle| !handle.foreign()) {
                match make(handle, 4096) {
                    (surface, false) => {
                        rows.push((format!("{name}: {handle:?} copied"), surface, false));
                    }
                    _ => println!("surface-bind-notes: {name}: {handle:?} at 4096: in place"),
                }
            }
            let mut value = 0;
            for (label, surface, in_place) in rows {
                let label = label.as_str();
                let plane = &surface.planes()[0];
                let image = in_place.then(|| plane.image());
                let block = (plane.over_buffer()).map(|buffer| buffer.held().0.memory.range(0).0);
                // A command buffer through the queue first. The surface's making holds its plane's
                // image or block until its upload retires (`Upload::handing`), which the
                // completion thread does in the round after the making's value is reached, which
                // may follow the surface's ready wait (that wait returns at the value). That
                // upload retires before this command buffer does, as the completion thread
                // retires in progress order (`Done::submitted`), so its count is gone before the
                // read below.
                let settle = queue.command_buffer().expect("a command buffer");
                bind_only(label, &settle, &target, &ordinary);
                settle.commit().expect("a commit");
                finished(label, &settle);
                // Three segments, each binding the plane and drawing nothing.
                let before = bind_counts(plane);
                let at = transfers(vk_device).len();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                bind_only(label, &command_buffer, &target, plane);
                value += 1;
                (command_buffer.encode_signal_event(&signalled, value)).expect("a signal");
                (command_buffer.encode_wait_for_event(&waited, 0)).expect("a wait");
                bind_only(label, &command_buffer, &target, plane);
                (command_buffer.encode_wait_for_event(&waited, 0)).expect("a wait");
                bind_only(label, &command_buffer, &target, plane);
                let listed = command_buffer.handed_for_test();
                let notes = command_buffer.notes_for_test();
                let bound = bind_counts(plane);
                println!(
                    "surface-bind-notes: {label}: before the commit, the segments list \
                     {listed:?}, {notes} notes; the plane's memory, its set and the set's lock \
                     takes counted {before:?} before the binds and {bound:?} after"
                );
                assert_eq!(notes, 3, "{label}: one note a segment, of its two binds");
                assert_eq!(
                    listed,
                    [0, 0, 0],
                    "{label}: no segment lists a hand-over before the commit"
                );
                assert_eq!(
                    bound, before,
                    "{label}: the binds take no count of the plane's memory or its set, and no lock"
                );
                command_buffer.commit().expect("a commit");
                finished(label, &command_buffer);
                assert_eq!(command_buffer.error(), None, "{label}");
                let [acquires, releases] = named_since(vk_device, at, image, block);
                println!(
                    "surface-bind-notes: {label}: each acquire and release as whether it names \
                     the plane and the block: {acquires:?}, {releases:?}"
                );
                let names = |&(plane, block): &(bool, bool)| match in_place {
                    true => plane,
                    false => block,
                };
                assert!(
                    !acquires.is_empty() && acquires.len() == releases.len(),
                    "{label}: the parts acquire and release the plane bound and never drawn with"
                );
                assert!(
                    (acquires.iter().chain(&releases)).all(names),
                    "{label}: each acquire and release names the plane (the copy form: its block)"
                );
                if !in_place {
                    continue;
                }
                // A member made between the bind and the commit is handed over with the plane.
                let at = transfers(vk_device).len();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                bind_only(label, &command_buffer, &target, plane);
                let buffer = (surface.buffer())
                    .unwrap_or_else(|error| panic!("{label}: the buffer: {error}"));
                let made = Some(buffer.device_range().0);
                command_buffer.commit().expect("a commit");
                finished(label, &command_buffer);
                assert_eq!(command_buffer.error(), None, "{label}");
                let [acquires, releases] = named_since(vk_device, at, image, made);
                println!(
                    "surface-bind-notes: {label}: the buffer made after the bind: {acquires:?}, \
                     {releases:?}"
                );
                assert_eq!(
                    (acquires, releases),
                    (vec![(true, true)], vec![(true, true)]),
                    "{label}: the part hands over the plane and the buffer made after its bind"
                );
                // The next commit takes the set anew: the buffer, made before it, goes with the
                // plane.
                let at = transfers(vk_device).len();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                bind_only(label, &command_buffer, &target, plane);
                command_buffer.commit().expect("a commit");
                finished(label, &command_buffer);
                assert_eq!(command_buffer.error(), None, "{label}");
                let [acquires, releases] = named_since(vk_device, at, image, made);
                println!(
                    "surface-bind-notes: {label}: the next commit, the buffer made before it: \
                     {acquires:?}, {releases:?}"
                );
                assert_eq!(
                    (acquires, releases),
                    (vec![(true, true)], vec![(true, true)]),
                    "{label}: the next commit hands over the plane and the buffer"
                );
                // A member dropped between the bind and the commit is not listed: the surface and
                // its buffer, dropped after a bind of a view of its plane, which the command buffer
                // keeps and hands over.
                let at = transfers(vk_device).len();
                let view = (plane.new_texture_view(
                    PixelFormat::R8Unorm,
                    TextureType::Type2D,
                    0..1,
                    0..1,
                    index(),
                ))
                .unwrap_or_else(|error| panic!("{label}: a view: {error}"));
                let command_buffer = queue.command_buffer().expect("a command buffer");
                bind_only(label, &command_buffer, &target, &view);
                drop((buffer, surface));
                command_buffer.commit().expect("a commit");
                finished(label, &command_buffer);
                assert_eq!(command_buffer.error(), None, "{label}");
                let shown_since = |at: usize| -> Vec<(bool, bool, usize)> {
                    (transfers(vk_device).split_off(at).iter())
                        .map(|t| {
                            let plane = t.images.iter().any(|e| Some(e.0) == image);
                            (t.acquire, plane, t.buffers.len())
                        })
                        .collect()
                };
                let shown = shown_since(at);
                println!(
                    "surface-bind-notes: {label}: the surface dropped after the bind: each \
                     hand-over as whether it acquires, whether it names the plane and the \
                     buffers it names: {shown:?}"
                );
                assert_eq!(
                    shown,
                    [(true, true, 0), (false, true, 0)],
                    "{label}: the plane is handed over, the buffer dropped before the commit not"
                );
                // The commit after takes the set anew, the buffer gone from it, though the commits
                // before took it with the buffer in it.
                let at = transfers(vk_device).len();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                bind_only(label, &command_buffer, &target, &view);
                command_buffer.commit().expect("a commit");
                finished(label, &command_buffer);
                assert_eq!(command_buffer.error(), None, "{label}");
                let shown = shown_since(at);
                println!(
                    "surface-bind-notes: {label}: the commit after the surface's drop: {shown:?}"
                );
                assert_eq!(
                    shown,
                    [(true, true, 0), (false, true, 0)],
                    "{label}: the commit after the drop hands over the plane alone"
                );
                drop(view);
            }
            // A command buffer dropped before its commit, and one whose commit fails after its
            // commands ended, hand nothing over; the next command buffer lists nothing of theirs.
            let (surface, _) = make(first, 1);
            let label = format!("{name}: {first:?}");
            let label = label.as_str();
            let plane = &surface.planes()[0];
            // A command buffer through the queue first: the surface's making holds its plane until
            // its upload retires, which is before this one does.
            let settle = queue.command_buffer().expect("a command buffer");
            bind_only(label, &settle, &target, &ordinary);
            settle.commit().expect("a commit");
            finished(label, &settle);
            let before = bind_counts(plane);
            let at = transfers(vk_device).len();
            let dropped = queue.command_buffer().expect("a command buffer");
            bind_only(label, &dropped, &target, plane);
            assert_eq!(dropped.notes_for_test(), 1, "{label}: the bind's note");
            drop(dropped);
            let after_drop = bind_counts(plane);
            let next = queue.command_buffer().expect("a command buffer");
            assert_eq!(
                next.notes_for_test(),
                0,
                "{label}: the next command buffer's notes"
            );
            bind_only(label, &next, &target, &ordinary);
            next.commit().expect("a commit");
            finished(label, &next);
            assert_eq!(next.error(), None, "{label}");
            let failed = queue.command_buffer().expect("a command buffer");
            bind_only(label, &failed, &target, plane);
            assert!(device.quiesce(PATIENCE), "{label}: the device quiesced");
            let commit = failed.commit();
            assert!(
                matches!(commit, Err(Error::Quiesced)),
                "{label}: a commit once the device quiesced: {commit:?}"
            );
            assert_eq!(
                failed.notes_for_test(),
                0,
                "{label}: the failed commit's notes"
            );
            drop(failed);
            let after_failed = bind_counts(plane);
            let handed = transfers(vk_device).split_off(at);
            println!(
                "surface-bind-notes: {label}: a command buffer dropped before its commit, then \
                 one whose commit failed after its commands ended: {} hand-overs; the counts \
                 {before:?} before, {after_drop:?} after the drop and {after_failed:?} after the \
                 failed one's drop",
                handed.len()
            );
            assert!(handed.is_empty(), "{label}: nothing handed over");
            assert_eq!(
                [
                    after_drop[0],
                    after_drop[1],
                    after_failed[0],
                    after_failed[1]
                ],
                [before[0], before[1], before[0], before[1]],
                "{label}: the counts after each drop"
            );
        });
    }

    /// A submission's hand-overs of memory another API shares (its making's release, each part's
    /// acquire and release) record in one recorder of their own, each still a command buffer of
    /// its own with its own pair of timestamps: from the commit of command buffers that bind an
    /// exported surface's plane in place, each in a render pass that draws nothing, to the end of
    /// the completion round that retired them, the device's recorders' pools are reset once for
    /// each of the command buffers, once for each of the runtime's other command buffers (its
    /// uploads) and once for each submission's hand-overs; the recorders taken in that time are
    /// printed beside them (an upload begun before the commit, the make's, took its recorder
    /// before it).
    /// A command buffer's own pool is reset before its wait returns (`command::retire`); the
    /// pools of the uploads, which go in its submission, and of the hand-overs, whose recorder
    /// the last upload carries, are reset as that round ends, once its handlers and listeners
    /// returned (`complete::Recycle`), which may be after the wait returned: the test waits for
    /// them within [`PATIENCE`]. Four rows: the first after the surface's make, which carries
    /// the making's release; a later one of one command buffer; two committed while the submit
    /// thread is paused, which join one submission; and two committed so with their queue's
    /// expected run past half `GROUP_RUN`, which go in two (`submit::joins`). Each row sets its
    /// queue's expected run as it commits, [`BODY_RUN`] but in the last, in place of the runs the
    /// host measured, which rise at once to a slow one: a loaded lavapipe ran the pair past 8 ms
    /// and parted it. The submissions are counted from the device's metrics (`submissions`), the
    /// hand-overs too (`external_acquires`, `external_releases`), an acquire and a release in
    /// each submission and the making's release, and the uploads from `runtime_command_buffers`
    /// less the hand-overs.
    #[test]
    fn every_device_records_a_submission_s_hand_overs_in_one_recorder() {
        each_device(Label::SurfaceHandRecorder, |name, _, device| {
            let core = device.core();
            let queue = device.new_command_queue(4).expect("a queue");
            let first = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, first, 1)).expect("a grant");
            let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 4, 4);
            d.usage = TextureUsage::RENDER_TARGET;
            let target = (device.new_texture_for_views(&d)).expect("a render target");
            let mut descriptor =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::R8Unorm, 256, 64);
            descriptor.usage = TextureUsage::SHADER_READ;
            let exports = &core.exports;
            let offered = (ExportHandle::ALL.into_iter())
                .find(|&handle| exports.offers(handle) && (!handle.foreign() || exports.foreign));
            let Some(handle) = offered else {
                println!("surface-hand-recorder: {name}: no handle exported");
                return;
            };
            let planes = [PlaneSpec {
                descriptor,
                index: Some(first),
                rows_below: 0,
            }];
            let spec = SurfaceSpec {
                handle,
                pitch_multiple: 1,
                start_multiple: 1,
                planes: &planes,
                modifiers: &[],
            };
            // Not waited for: its making goes in the first submission after it.
            let (surface, export) = (device.new_exported_surface(&spec))
                .unwrap_or_else(|error| panic!("{name}: {handle:?}: {error}"));
            if export.form != SurfaceForm::InPlace {
                println!("surface-hand-recorder: {name}: {handle:?}: not in place");
                return;
            }
            let plane = &surface.planes()[0];
            let counts = || {
                let metrics = core.counters.metrics();
                [
                    core.recorders.taken(),
                    core.recorders.resets(),
                    metrics.external_acquires + metrics.external_releases,
                    metrics.runtime_command_buffers,
                    metrics.submissions,
                ]
            };
            // A row: its command buffers, the expected run its queue takes as they commit, the
            // submissions they go in, and the making's releases among its hand-overs.
            let submit = |what: &str, members: usize, run: u64, parts: u64, making: u64| {
                let label = format!("{name}: {handle:?}: {what}");
                let before = counts();
                if members > 1 {
                    core.work.pause();
                }
                let command_buffers: Vec<CommandBuffer> = (0..members)
                    .map(|_| {
                        let command_buffer = queue.command_buffer().expect("a command buffer");
                        // Whether a commit joins the group held before it follows from it
                        // (`submit::joins`).
                        command_buffer.queue().set_run_for_test(run);
                        bind_only(&label, &command_buffer, &target, plane);
                        command_buffer.commit().expect("a commit");
                        command_buffer
                    })
                    .collect();
                if members > 1 {
                    core.work.resume();
                }
                for command_buffer in &command_buffers {
                    finished(&label, command_buffer);
                    assert_eq!(command_buffer.error(), None, "{label}");
                }
                let now = counts();
                let [hands, own, sent] = [2, 3, 4].map(|at| now[at] - before[at]);
                let uploads = own - hands;
                assert_eq!(sent, parts, "{label}: the submissions");
                assert_eq!(
                    hands,
                    2 * parts + making,
                    "{label}: an acquire and a release in each submission, and the making's release"
                );
                let expected = members as u64 + uploads + parts;
                // The uploads' and the hand-overs' pools are reset as the round that retired the
                // command buffers ends, which may follow their waits.
                within(&format!("{label}: the round's pool resets"), || {
                    core.recorders.resets() - before[1] >= expected
                });
                let now = counts();
                let [taken, resets] = [0, 1].map(|at| now[at] - before[at]);
                println!(
                    "surface-hand-recorder: {label}: {members} command buffers in {sent} \
                     submissions, {hands} hand-overs and {uploads} other command buffers of the \
                     runtime's: {taken} recorders taken and {resets} pools reset"
                );
                (label, resets, expected)
            };
            let submitted = [
                submit("the first submission, with the making", 1, BODY_RUN, 1, 1),
                submit("a later submission", 1, BODY_RUN, 1, 0),
                submit("two command buffers in one submission", 2, BODY_RUN, 1, 0),
                submit(
                    "two command buffers parted by their expected run",
                    2,
                    GROUP_RUN / 2 + 1,
                    2,
                    0,
                ),
            ];
            for (label, resets, expected) in submitted {
                assert_eq!(
                    resets, expected,
                    "{label}: one pool reset for each command buffer, each upload and each \
                     submission's hand-overs"
                );
            }
            drop((surface, target, queue));
        });
    }

    /// A group's hand-overs record in one recorder where it goes member by member, a part whose
    /// call fails among them: three command buffers that each bind an exported surface's plane in
    /// place, in a render pass that draws nothing, held behind busy work and sent member by
    /// member, a part each (`submit::parts`), each its own `vkQueueSubmit2` that acquires the
    /// plane at its head and releases it at its end. The first part's call goes; the second's
    /// fails out of memory, and so does its retry, so the parts from it go with the runtime's work
    /// alone, their hand-overs among it (`submit::withdraw`): five calls in all, the first member
    /// complete and the other two `OutOfMemory`. From the members' making to their completion,
    /// the device's recorders are taken once for each member, once for each of the runtime's
    /// other command buffers and once for all six hand-overs, across the three calls they go in.
    /// That one recorder's pool is reset once the submission's value is reached, which its last
    /// part signals after all of its commands and every earlier one's
    /// (`complete::Done::submitted`); the layer would report a reset of a pool whose command
    /// buffer is still pending (VUID-vkResetCommandPool-commandPool-00040), and it reports
    /// nothing.
    #[test]
    fn every_device_records_a_group_s_hand_overs_in_one_recorder_through_a_failed_part() {
        use crate::CommandBufferError;
        use std::sync::atomic::Ordering::Relaxed;
        each_device(Label::SurfaceHandRecorderApart, |name, _, device| {
            let core = device.core();
            let queue = device.new_command_queue(64).expect("a queue");
            let first = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, first, 1)).expect("a grant");
            let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 4, 4);
            d.usage = TextureUsage::RENDER_TARGET;
            let target = (device.new_texture_for_views(&d)).expect("a render target");
            let mut descriptor =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::R8Unorm, 256, 64);
            descriptor.usage = TextureUsage::SHADER_READ;
            let exports = &core.exports;
            let offered = (ExportHandle::ALL.into_iter())
                .find(|&handle| exports.offers(handle) && (!handle.foreign() || exports.foreign));
            let Some(handle) = offered else {
                println!("surface-hand-recorder-apart: {name}: no handle exported");
                return;
            };
            let planes = [PlaneSpec {
                descriptor,
                index: Some(first),
                rows_below: 0,
            }];
            let spec = SurfaceSpec {
                handle,
                pitch_multiple: 1,
                start_multiple: 1,
                planes: &planes,
                modifiers: &[],
            };
            let (surface, export) = (device.new_exported_surface(&spec))
                .unwrap_or_else(|error| panic!("{name}: {handle:?}: {error}"));
            if export.form != SurfaceForm::InPlace {
                println!("surface-hand-recorder-apart: {name}: {handle:?}: not in place");
                return;
            }
            let label = format!("{name}: {handle:?}");
            let plane = &surface.planes()[0];
            // The making's release, and the target's first move, go in a submission of their own.
            let made = queue.command_buffer().expect("a command buffer");
            bind_only(&label, &made, &target, plane);
            made.commit().expect("a commit");
            finished(&label, &made);
            let counts = || {
                let metrics = core.counters.metrics();
                [
                    core.recorders.taken(),
                    metrics.external_acquires + metrics.external_releases,
                    metrics.runtime_command_buffers,
                    metrics.submissions,
                ]
            };
            let mut members: Vec<CommandBuffer> = Vec::new();
            let (mut before, mut after) = ([0; 4], [0; 4]);
            behind_busy(&label, &device, &queue, |busy, _, _| {
                before = counts();
                members = (0..3)
                    .map(|_| {
                        let command_buffer = queue.command_buffer().expect("a command buffer");
                        bind_only(&label, &command_buffer, &target, plane);
                        command_buffer
                    })
                    .collect();
                for member in &members {
                    member.commit().expect("a commit");
                }
                for member in &members {
                    within(&label, || member.status() != CommandBufferStatus::Committed);
                }
                // A long run seen before the group goes: it goes member by member.
                members[0].queue().ran(1_000_000_000);
                core.pass_submits.store(1, Relaxed);
                core.fail_submits.store(2, Relaxed);
                busy.open();
                for member in &members {
                    finished(&label, member);
                }
                after = counts();
            });
            let [taken, hands, own, calls] = [0, 1, 2, 3].map(|at| after[at] - before[at]);
            let uploads = own - hands;
            let errors: Vec<_> = members.iter().map(CommandBuffer::error).collect();
            println!(
                "surface-hand-recorder-apart: {label}: {} members in {calls} calls, {hands} \
                 hand-overs and {uploads} other command buffers of the runtime's: {taken} \
                 recorders taken; errors {errors:?}",
                members.len()
            );
            let out = Some(CommandBufferError::OutOfMemory);
            assert_eq!(errors, [None, out, out], "{label}: the members' errors");
            assert_eq!(calls, 5, "{label}: the calls");
            assert_eq!(
                hands, 6,
                "{label}: an acquire and a release in each member's part"
            );
            assert_eq!(
                taken,
                members.len() as u64 + uploads + 1,
                "{label}: one recorder for each member, each upload and all of the group's \
                 hand-overs"
            );
            assert_eq!(device.loss(), None, "{label}: the device lives");
            drop((members, made, surface, target, queue));
        });
    }

    /// Every hand-over of an exported surface's plane in place names the general layout as its
    /// old and its new layout, the making's release included: a release's layouts are its
    /// acquire's (Vulkan 1.4, section 7.7.6), and every acquire names the general layout, so the
    /// making moves each plane out of the undefined layout in a barrier of its own, ahead of its
    /// release.
    #[test]
    fn every_device_hands_an_exported_plane_over_in_the_general_layout() {
        let _recording = Recording::start();
        each_device(Label::SurfaceGeneral, |name, _, device| {
            let (rows, surfaces) = hand_overs(name, &device);
            let general = vk::ImageLayout::GENERAL;
            for row in &rows {
                let released: Vec<vk::Image> = (row.making.iter())
                    .filter(|t| !t.acquire)
                    .flat_map(|t| t.images.iter().map(|e| e.0))
                    .collect();
                let unreleased = (row.planes.iter())
                    .filter(|plane| !released.contains(plane))
                    .count();
                assert_eq!(
                    unreleased, 0,
                    "{}: planes the making does not release",
                    row.label
                );
                let parts = row.parts.iter().map(|(part, handed)| (*part, handed));
                for (part, handed) in [("making", &row.making)].into_iter().chain(parts) {
                    for transfer in handed {
                        for &(image, old, new) in &transfer.images {
                            if !row.planes.contains(&image) {
                                continue;
                            }
                            assert!(
                                old == general && new == general,
                                "{}: the {part}'s {} of a plane names layouts {} and {}",
                                row.label,
                                match transfer.acquire {
                                    true => "acquire",
                                    false => "release",
                                },
                                old.as_raw(),
                                new.as_raw()
                            );
                        }
                    }
                }
                println!(
                    "surface-hand-overs: {}: every hand-over of its {} planes is general to \
                     general",
                    row.label,
                    row.planes.len()
                );
            }
            drop(surfaces);
        });
    }

    /// A surface of a row and a picture, as the buffer round and the compute round take it.
    #[derive(Clone, Copy)]
    struct Round<'a> {
        label: &'a str,
        device: &'a Device,
        queue: &'a CommandQueue,
        surface: &'a Surface,
        /// The surface took the form in place.
        in_place: bool,
        planes: &'a [Plane; 2],
        layout: &'a [PlaneLayout],
    }

    /// The buffer round on the surface, which the other API holds released: its buffer reads two
    /// pictures the other API wrote, one off its layout is wrong, and a picture blitted into it
    /// is read through the planes and through the handle. The buffer.
    fn buffer_round(round: &Round<'_>, other: &Other) -> crate::Buffer {
        let Round {
            label,
            device,
            queue,
            surface,
            in_place,
            planes,
            layout,
        } = *round;
        let counters = device.counters();
        let at_layout = (
            [layout[0].offset, layout[1].offset],
            [layout[0].row_pitch; 2],
        );
        let (_theirs_block, theirs) = shared(&other.device, other.import.len);
        let (_mine_block, mine) = shared(device, packed(planes).2);
        let (offsets, pitches, _) = packed(planes);

        // Picture 4, written before the buffer's make, which records nothing: the read's
        // submission acquires the buffer with the planes.
        fill(&theirs, |out| lay_picture(4, planes, layout, out));
        other.write(label, &theirs);
        (surface.external_writes_done())
            .unwrap_or_else(|error| panic!("{label}: the mark: {error}"));
        let (gauges, metrics) = (counters.gauges(), counters.metrics());
        let buffer =
            (surface.buffer()).unwrap_or_else(|error| panic!("{label}: the buffer: {error}"));
        // In place the export's size; in the copy form the block's length, which holds the planes.
        let total = buffer.length();
        let end = layout[1].offset + layout[1].row_pitch * u64::from(planes[1].height);
        assert!(
            total <= other.import.len && total >= end,
            "{label}: the buffer's length {total}"
        );
        if in_place {
            assert_eq!(
                total, other.import.len,
                "{label}: the buffer spans the export"
            );
        }
        let (_whole_block, whole) = shared(device, total);
        let read_whole = |buffer: &crate::Buffer| {
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
            (encoder.copy_from_buffer_to_buffer(buffer, 0, &whole, 0, total))
                .unwrap_or_else(|error| panic!("{label}: the buffer's read: {error}"));
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            finished(label, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{label}");
        };
        let made = counters.gauges();
        assert_eq!(
            made.surface_buffers,
            gauges.surface_buffers + u64::from(in_place),
            "{label}: the buffer in place counted"
        );
        #[cfg(unix)]
        assert_eq!(
            made.surface_imports,
            gauges.surface_imports
                + u64::from(in_place && surface.handle() == Some(ExportHandle::DmaBuf)),
            "{label}: a dma-buf's buffer's import counted"
        );
        let made_metrics = counters.metrics();
        assert_eq!(
            (made_metrics.external_acquires, made_metrics.barriers),
            (metrics.external_acquires, metrics.barriers),
            "{label}: the buffer's make records nothing"
        );
        assert!(
            buffer.contents().is_none(),
            "{label}: the buffer is Private"
        );
        let again =
            (surface.buffer()).unwrap_or_else(|error| panic!("{label}: the buffer: {error}"));
        assert_eq!(again.id(), buffer.id(), "{label}: one buffer");
        assert_eq!(
            counters.gauges().surface_buffers,
            made.surface_buffers,
            "{label}: made once"
        );
        drop(again);
        read_whole(&buffer);
        assert_eq!(
            wrong(4, planes, at_layout, bytes_of(&whole)),
            None,
            "{label}: picture 4 read through the buffer"
        );
        // The negative control of the layout: the same bytes one byte off are wrong.
        let off = ([at_layout.0[0] + 1, at_layout.0[1]], at_layout.1);
        assert!(
            wrong(4, planes, off, bytes_of(&whole)).is_some(),
            "{label}: the check finds a wrong offset"
        );

        // Picture 5, acquired with the planes.
        fill(&theirs, |out| lay_picture(5, planes, layout, out));
        other.write(label, &theirs);
        (surface.external_writes_done())
            .unwrap_or_else(|error| panic!("{label}: the mark: {error}"));
        read_whole(&buffer);
        assert_eq!(
            wrong(5, planes, at_layout, bytes_of(&whole)),
            None,
            "{label}: picture 5 read through the buffer"
        );

        // Picture 6, blitted into the buffer, read through the planes in the same encoder, and
        // read through the handle once the submission released it.
        fill(&whole, |out| lay_picture(6, planes, layout, out));
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
        (encoder.copy_from_buffer_to_buffer(&whole, 0, &buffer, 0, total))
            .unwrap_or_else(|error| panic!("{label}: the buffer's write: {error}"));
        for (i, (texture, plane)) in surface.planes().iter().zip(planes).enumerate() {
            let at = BufferLayout {
                offset: offsets[i],
                bytes_per_row: pitches[i],
                bytes_per_image: 0,
            };
            (encoder.copy_from_texture_to_buffer(
                texture,
                TexturePlace::default(),
                [plane.width, plane.height, 1],
                &mine,
                at,
            ))
            .unwrap_or_else(|error| panic!("{label}: the planes' read: {error}"));
        }
        encoder.end_encoding();
        command_buffer.commit().expect("a commit");
        finished(label, &command_buffer);
        assert_eq!(command_buffer.error(), None, "{label}");
        assert_eq!(
            wrong(6, planes, (offsets, pitches), bytes_of(&mine)),
            None,
            "{label}: picture 6 written through the buffer, read through the planes"
        );
        other.read(label, &theirs, false);
        assert_eq!(
            wrong(6, planes, at_layout, bytes_of(&theirs)),
            None,
            "{label}: picture 6 written through the buffer, read through the handle"
        );
        println!("surface: {label}: the buffer round exact (in place: {in_place})");
        buffer
    }

    /// The examples' kernels: `add` (`o = a + b`) and `invert_texels`, or None where `llvm-as` is
    /// missing.
    fn kernels(
        name: &str,
        device: &Device,
    ) -> Option<(ComputePipelineState, ComputePipelineState)> {
        let ll = fixtures_dir().join("examples/runtime_examples.ll");
        let library = match llvm_assemble(&ll) {
            Ok(bitcode) => Library::from_air(&bitcode).expect("the library"),
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: the surface's compute round: {why}");
                return None;
            }
            Err(error) => panic!("{}: {error:?}", ll.display()),
        };
        let function = library.function("invert_texels").expect("the function");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        let invert = (device
            .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers))
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        Some((crate::tests::compute::on_device::add(device), invert))
    }

    /// The compute round on the 1080p picture: `add` writes picture 7 through the surface's
    /// buffer, and the encoder's next dispatch reads plane 0 through a view (`invert_texels`, into
    /// a texture of its own; the two at `first` and the next index, granted): every texel the inverse of picture 7's luma, and the planes read
    /// picture 7. In place, the pair takes one barrier more than a control whose `add` writes a
    /// buffer of its own, the ordering of the buffer's write before the plane's read.
    fn compute_round(
        round: &Round<'_>,
        buffer: &crate::Buffer,
        (add, invert): &(ComputePipelineState, ComputePipelineState),
        first: u32,
    ) {
        let Round {
            label,
            device,
            queue,
            surface,
            in_place,
            planes,
            layout,
        } = *round;
        let counters = device.counters();
        // The other API wrote nothing since rt's last submission released the surface.
        (surface.external_writes_done())
            .unwrap_or_else(|error| panic!("{label}: the mark: {error}"));
        let total = buffer.length();
        let words = u32::try_from(total / 4).expect("words");
        let (_zeros_block, zeros) = shared(device, total);
        let (_pattern_block, pattern) = shared(device, total);
        let (_elsewhere_block, elsewhere) = shared(device, total);
        fill(&zeros, |out| out.fill(0));
        fill(&pattern, |out| {
            out.fill(0);
            lay_picture(7, planes, layout, out);
        });
        let [width, height] = [planes[0].width, planes[0].height];
        let view = (surface.planes()[0].new_texture_view(
            planes[0].format,
            TextureType::Type2D,
            0..1,
            0..1,
            Some(first),
        ))
        .unwrap_or_else(|error| panic!("{label}: the plane's view: {error}"));
        let mut d =
            TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, width, height);
        d.usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
        let out = (device.new_texture(&d, Some(first + 1)))
            .unwrap_or_else(|error| panic!("{label}: the output: {error}"));
        let pair = |target: &crate::Buffer| -> u64 {
            let before = counters.metrics().barriers;
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            let done = |result: Result<(), crate::Error>| {
                result.unwrap_or_else(|error| panic!("{label}: {error}"))
            };
            done(encoder.set_compute_pipeline_state(add));
            done(encoder.set_buffer(Some(&zeros), 0, 0));
            done(encoder.set_buffer(Some(&pattern), 0, 1));
            done(encoder.set_buffer(Some(target), 0, 2));
            done(encoder.dispatch_threads([words, 1, 1], [64, 1, 1]));
            done(encoder.set_compute_pipeline_state(invert));
            done(encoder.set_texture(Some(&view), 0));
            done(encoder.set_texture(Some(&out), 1));
            done(encoder.dispatch_threads([width, height, 1], [8, 8, 1]));
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            finished(label, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{label}");
            counters.metrics().barriers - before
        };
        // The first control takes the textures' and the acquire's uploads; the second is the one
        // compared, after the ordered pair's texels are read.
        pair(&elsewhere);
        let ordered = pair(buffer);
        let (_texels_block, texels) = shared(device, u64::from(width) * u64::from(height) * 4);
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
        let at = BufferLayout {
            offset: 0,
            bytes_per_row: u64::from(width) * 4,
            bytes_per_image: 0,
        };
        (encoder.copy_from_texture_to_buffer(
            &out,
            TexturePlace::default(),
            [width, height, 1],
            &texels,
            at,
        ))
        .unwrap_or_else(|error| panic!("{label}: the output's read: {error}"));
        encoder.end_encoding();
        command_buffer.commit().expect("a commit");
        finished(label, &command_buffer);
        assert_eq!(command_buffer.error(), None, "{label}");
        let bytes = bytes_of(&texels);
        for y in 0..height {
            for x in 0..width {
                let at = ((y * width + x) * 4) as usize;
                let expected = [255 - byte(7, 0, y, u64::from(x)), 255, 255, 255];
                assert_eq!(
                    bytes[at..at + 4],
                    expected,
                    "{label}: texel ({x}, {y}) of the plane a kernel read after a kernel wrote the buffer"
                );
            }
        }
        let (_mine_block, mine) = shared(device, packed(planes).2);
        rt_read(label, queue, surface, planes, &mine);
        let (offsets, pitches, _) = packed(planes);
        assert_eq!(
            wrong(7, planes, (offsets, pitches), bytes_of(&mine)),
            None,
            "{label}: picture 7 written by a kernel through the buffer, read through the planes"
        );
        let control = pair(&elsewhere);
        if in_place {
            assert_eq!(
                ordered,
                control + 1,
                "{label}: one barrier orders the buffer's write before the plane's read"
            );
        }
        println!(
            "surface: {label}: the compute round exact, barriers {ordered} against the control's {control}"
        );
        drop((view, out));
    }

    /// The gauges a surface's memory and planes count in, which its free brings back: exports and
    /// their bytes, surface imports and their bytes, surface buffers, textures.
    fn surface_gauges(device: &Device) -> [u64; 6] {
        let gauges = device.counters().gauges();
        [
            gauges.exports,
            gauges.export_bytes,
            gauges.surface_imports,
            gauges.surface_import_bytes,
            gauges.surface_buffers,
            gauges.textures,
        ]
    }

    /// The submissions, and the held releases that started a send ([`crate::Metrics`]).
    fn sends(device: &Device) -> [u64; 2] {
        let metrics = device.counters().metrics();
        [metrics.submissions, metrics.held_release_starts]
    }

    /// A surface let go of while its making is not yet submitted is freed with no later call and
    /// no submission: the upload that owes the making holds nothing (`Work::create`). For each
    /// row the device exports, on the 1080p picture: 32 surfaces, each marked
    /// (`external_writes_done`) and never used, dropped together, their gauges back with no
    /// submission; a surface a command buffer read, dropped once that command buffer completed,
    /// freed with no submission added; one marked again after such a read and dropped, freed
    /// with no submission; then 200 rounds of make, mark, a read on every other round and drop,
    /// each freed before the next, the gauges the same at rounds 100 and 200.
    #[test]
    fn every_device_frees_a_surface_at_its_drop_with_its_making_unsent() {
        each_device(Label::SurfaceDrop, |name, _, device| {
            let counters = device.counters();
            let queue = device.new_command_queue(4).expect("a queue");
            let (picture, planes) = &PICTURES[0];
            let (_out_block, out) = shared(&device, packed(planes).2);
            for row in &ROWS {
                let handle = row.handle;
                let foreign = device
                    .extensions()
                    .iter()
                    .any(|n| n.as_c_str() == ash::ext::queue_family_foreign::NAME);
                let label = format!("{name}: {} {handle:?} {picture}", row.name);
                if !device.core().exports.offers(handle) || (handle.foreign() && !foreign) {
                    println!("surface-drop: {label}: not exported");
                    continue;
                }
                let specs = [0, 1].map(|i| {
                    let p = planes[i];
                    let mut descriptor =
                        TextureDescriptor::new(TextureType::Type2D, p.format, p.width, p.height);
                    descriptor.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
                    PlaneSpec {
                        descriptor,
                        index: None,
                        rows_below: row.rows_below(planes)[i],
                    }
                });
                let spec = SurfaceSpec {
                    handle,
                    pitch_multiple: row.pitch_multiple,
                    start_multiple: row.start_multiple,
                    planes: &specs,
                    modifiers: &[],
                };
                let mut form = None;
                let mut acquired = || {
                    let (surface, export) = (device.new_exported_surface(&spec))
                        .unwrap_or_else(|error| panic!("{label}: {error}"));
                    form = Some(export.form);
                    (surface.external_writes_done())
                        .unwrap_or_else(|error| panic!("{label}: the mark: {error}"));
                    surface
                };
                let base = surface_gauges(&device);
                let freed = |what: &str| {
                    within(&format!("{label}: the free of {what}"), || {
                        surface_gauges(&device) == base
                    })
                };
                let since = |before: [u64; 2]| {
                    let now = sends(&device);
                    [now[0] - before[0], now[1] - before[1]]
                };

                // 32 surfaces acquired and never used, dropped together.
                let surfaces: Vec<Surface> = (0..32).map(|_| acquired()).collect();
                assert_eq!(
                    surface_gauges(&device)[5],
                    base[5] + 64,
                    "{label}: the planes' textures counted"
                );
                let before = sends(&device);
                drop(surfaces);
                freed("32 surfaces never used");
                let burst = since(before);
                assert_eq!(
                    burst,
                    [0, 0],
                    "{label}: no submission and no held release for the 32 drops"
                );

                // A surface a read's submission made and used: the drop sends nothing.
                let surface = acquired();
                rt_read(&label, &queue, &surface, planes, &out);
                let before = sends(&device);
                drop(surface);
                freed("a surface read");
                let used = since(before);
                assert_eq!(
                    used,
                    [0, 0],
                    "{label}: the drop of a surface read sends nothing"
                );

                // Marked again after a read: the mark records nothing, and the drop sends nothing.
                let surface = acquired();
                rt_read(&label, &queue, &surface, planes, &out);
                (surface.external_writes_done())
                    .unwrap_or_else(|error| panic!("{label}: the second mark: {error}"));
                let before = sends(&device);
                drop(surface);
                freed("a surface marked again after its read");
                let again = since(before);
                assert_eq!(again, [0, 0], "{label}: the drop sends nothing");

                // 200 rounds, each freed before the next.
                let mut at = Vec::new();
                for round in 1..=200 {
                    let surface = acquired();
                    if round % 2 == 1 {
                        rt_read(&label, &queue, &surface, planes, &out);
                    }
                    drop(surface);
                    freed(&format!("round {round}"));
                    if round == 100 || round == 200 {
                        at.push((surface_gauges(&device), counters.gauges().blocks));
                    }
                }
                assert_eq!(
                    at[0].0, at[1].0,
                    "{label}: the gauges at rounds 100 and 200"
                );
                let metrics = counters.metrics();
                println!(
                    "surface-drop: {label}: form {form:?}; submissions and held releases that \
                     started one: 32 drops of surfaces never used {burst:?}, a read surface's \
                     drop {used:?}, a drop after a second mark {again:?}; 200 rounds: \
                     exports, their bytes, surface imports, theirs, surface buffers, textures \
                     {:?} at round 100 and {:?} at 200, blocks {} and {}; the device's held releases {} of {} bytes, \
                     {} starts",
                    at[0].0,
                    at[1].0,
                    at[0].1,
                    at[1].1,
                    metrics.held_releases,
                    metrics.held_release_bytes,
                    metrics.held_release_starts,
                );
            }
        });
    }

    /// The order the contract states: the other API is handed none of the surface's memory before
    /// its ready point. For each row the device exports, on the 1080p picture: at the make, the
    /// ready point is not yet set and each plane in place still owes its move out of the undefined
    /// layout; once the ready wait returns, the submission that carried the making has completed
    /// (the device's completed progress is at or past the ready point) and no plane owes its move.
    /// The copy form's ready point is its block's, and holds the same.
    #[test]
    fn every_device_completes_a_surface_s_making_before_its_ready_wait_returns() {
        each_device(Label::SurfaceReadyOrder, |name, _, device| {
            let core = device.core();
            let planes = &PICTURES[0].1;
            for row in &ROWS {
                let handle = row.handle;
                let foreign = device
                    .extensions()
                    .iter()
                    .any(|n| n.as_c_str() == ash::ext::queue_family_foreign::NAME);
                let label = format!("{name}: {} {handle:?}", row.name);
                if !device.core().exports.offers(handle) || (handle.foreign() && !foreign) {
                    println!("surface-order: {label}: not exported");
                    continue;
                }
                let specs = [0, 1].map(|i| {
                    let p = planes[i];
                    let mut descriptor =
                        TextureDescriptor::new(TextureType::Type2D, p.format, p.width, p.height);
                    descriptor.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
                    PlaneSpec {
                        descriptor,
                        index: None,
                        rows_below: row.rows_below(planes)[i],
                    }
                });
                let spec = SurfaceSpec {
                    handle,
                    pitch_multiple: row.pitch_multiple,
                    start_multiple: row.start_multiple,
                    planes: &specs,
                    modifiers: &[],
                };
                let (surface, export) = (device.new_exported_surface(&spec))
                    .unwrap_or_else(|error| panic!("{label}: {error}"));
                let in_place = export.form == SurfaceForm::InPlace;
                let images: Vec<_> = (surface.planes().iter())
                    .map(|texture| texture.held_image())
                    .collect();
                let owed = |images: &[std::sync::Arc<crate::texture::Image>]| -> Vec<bool> {
                    images.iter().map(|image| image.owes_home()).collect()
                };
                assert_eq!(
                    surface.ready_for_test(),
                    Some(0),
                    "{label}: the making not yet submitted at the make"
                );
                if in_place {
                    assert_eq!(
                        owed(&images),
                        [true, true],
                        "{label}: each plane owes its move at the make"
                    );
                }
                (surface.wait_until_ready())
                    .unwrap_or_else(|error| panic!("{label}: the ready wait: {error}"));
                // The progress semaphore's own value: the completion thread may not have seen it.
                // SAFETY: the progress semaphore is the device's, live while the device is.
                let reached =
                    unsafe { (core.device).get_semaphore_counter_value(core.done.progress) };
                let completed = reached.expect("the progress semaphore's value");
                let ready = surface.ready_for_test().expect("a ready point");
                println!(
                    "surface-order: {label}: form {:?}; the making at progress {ready}, the \
                     progress semaphore at {completed} as the wait returned",
                    export.form
                );
                assert!(
                    ready > 0 && completed >= ready,
                    "{label}: the making's submission ({ready}) completed before the wait \
                     returned ({completed})"
                );
                if in_place {
                    assert_eq!(
                        owed(&images),
                        [false, false],
                        "{label}: no plane owes its move once ready"
                    );
                }
            }
        });
    }

    /// A plane's texture viewed in another format of its own list, through a swizzle: for each
    /// row the device exports, on the 1080p picture, a surface whose luma's texture has
    /// `ShaderRead` and `PixelFormatView` usage, reached through its views alone, then a swizzled
    /// `R8Uint` view of the luma (red in every colour channel, alpha one). The view is made, in
    /// `R8Uint`; only in place may a device answer `Gap::TextureView` of `SurfacePixelFormat`
    /// instead, where its linear image samples no other format of the luma's list or its export
    /// does not take that list. Where the view is made, bytes rt writes into the luma through it
    /// read back exactly through the luma's own texture. Printed: the form and the view's answer.
    #[test]
    fn every_device_views_a_surface_plane_in_another_format_through_a_swizzle() {
        each_device(Label::SurfaceViews, |name, _, device| {
            let queue = device.new_command_queue(1).expect("a queue");
            let (picture, planes) = &PICTURES[0];
            let luma = planes[0];
            let len = luma.row() * u64::from(luma.height);
            let (_from_block, from) = shared(&device, len);
            let (_out_block, out) = shared(&device, len);
            fill(&from, |bytes| {
                for (i, byte) in bytes.iter_mut().enumerate() {
                    *byte = (i * 37 + 11) as u8;
                }
            });
            let first = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, first, 1)).expect("a grant");
            let swizzle = TextureSwizzleChannels {
                red: TextureSwizzle::Red,
                green: TextureSwizzle::Red,
                blue: TextureSwizzle::Red,
                alpha: TextureSwizzle::One,
            };
            for row in &ROWS {
                let handle = row.handle;
                let foreign = device
                    .extensions()
                    .iter()
                    .any(|n| n.as_c_str() == ash::ext::queue_family_foreign::NAME);
                let label = format!("{name}: {} {handle:?} {picture}", row.name);
                if !device.core().exports.offers(handle) || (handle.foreign() && !foreign) {
                    println!("surface-views: {label}: not exported");
                    continue;
                }
                let specs = [0, 1].map(|i| {
                    let p = planes[i];
                    let mut descriptor =
                        TextureDescriptor::new(TextureType::Type2D, p.format, p.width, p.height);
                    descriptor.usage = match i {
                        0 => TextureUsage::SHADER_READ | TextureUsage::PIXEL_FORMAT_VIEW,
                        _ => TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ,
                    };
                    PlaneSpec {
                        descriptor,
                        index: None,
                        rows_below: row.rows_below(planes)[i],
                    }
                });
                let spec = SurfaceSpec {
                    handle,
                    pitch_multiple: row.pitch_multiple,
                    start_multiple: row.start_multiple,
                    planes: &specs,
                    modifiers: &[],
                };
                let (surface, export) = (device.new_exported_surface(&spec))
                    .unwrap_or_else(|error| panic!("{label}: {error}"));
                let form = export.form;
                let view = surface.planes()[0].new_texture_view_with_swizzle(
                    PixelFormat::R8Uint,
                    TextureType::Type2D,
                    0..1,
                    0..1,
                    swizzle,
                    Some(first),
                );
                let view = match view {
                    Ok(view) => view,
                    Err(Error::Unsupported(Gap::TextureView {
                        kind: TextureViewKind::SurfacePixelFormat,
                    })) if matches!(form, SurfaceForm::InPlace) => {
                        println!(
                            "surface-views: {label}: form {form:?}: the swizzled R8Uint view of \
                             the R8Unorm plane refused: SurfacePixelFormat"
                        );
                        continue;
                    }
                    Err(error) => {
                        panic!("{label}: form {form:?}: the swizzled R8Uint view: {error}")
                    }
                };
                assert_eq!(
                    view.descriptor().pixel_format,
                    PixelFormat::R8Uint,
                    "{label}"
                );
                fill(&out, |bytes| bytes.fill(0));
                let layout = BufferLayout {
                    offset: 0,
                    bytes_per_row: luma.row(),
                    bytes_per_image: 0,
                };
                let size = [luma.width, luma.height, 1];
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
                (encoder.copy_from_buffer(&from, layout, size, &view, TexturePlace::default()))
                    .unwrap_or_else(|error| panic!("{label}: the write through the view: {error}"));
                (encoder.copy_from_texture_to_buffer(
                    &surface.planes()[0],
                    TexturePlace::default(),
                    size,
                    &out,
                    layout,
                ))
                .unwrap_or_else(|error| panic!("{label}: the read through the plane: {error}"));
                encoder.end_encoding();
                command_buffer.commit().expect("a commit");
                finished(&label, &command_buffer);
                assert_eq!(command_buffer.error(), None, "{label}");
                assert!(
                    bytes_of(&out) == bytes_of(&from),
                    "{label}: the bytes written through the view, read through the plane"
                );
                println!(
                    "surface-views: {label}: form {form:?}: the swizzled R8Uint view of the \
                     R8Unorm plane made; {len} bytes written through it read back exactly through \
                     the plane"
                );
                drop((view, surface));
            }
        });
    }

    /// A surface plane written by a kernel through a `ShaderWrite` `R8Uint` view: for each row the
    /// device exports, on the 1080p picture, a surface whose luma's texture has `ShaderRead`,
    /// `ShaderWrite`, `RenderTarget` and `PixelFormatView` usage, reached through its views alone,
    /// then an `R8Uint` view of the luma, which `fpv_rgbx_write_uint` (the owned fixture
    /// `fpv_rgbx_textures`) writes, texel by texel, from a buffer of values. The luma's bytes read
    /// back exactly through the surface's buffer, at the offset and pitch the export states, in
    /// place or through the copy form's copy (where the image in place lacks the storage usage,
    /// `SurfaceCopy::Usage`). Only in place may a device answer otherwise: `Gap::TextureView` of
    /// `SurfacePixelFormat` at the view, where its image does not list `R8Uint`. Printed: the form
    /// and the answer.
    #[test]
    fn every_device_writes_a_surface_plane_through_a_shader_write_uint_view() {
        let ll = fixtures_dir().join("engine/fpv_rgbx_textures.ll");
        let library = match llvm_assemble(&ll) {
            Ok(bitcode) => Library::from_air(&bitcode).expect("the library"),
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: the plane's storage write: {why}");
                return;
            }
            Err(error) => panic!("{}: {error:?}", ll.display()),
        };
        each_device(Label::SurfaceStorage, |name, _, device| {
            let queue = device.new_command_queue(1).expect("a queue");
            let function = library.function("fpv_rgbx_write_uint").expect("the kernel");
            let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                FunctionDescriptor::new(function),
            ));
            let write = (device
                .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers))
            .unwrap_or_else(|error| panic!("{name}: the kernel: {error}"));
            let (picture, planes) = &PICTURES[0];
            let luma = planes[0];
            let texels = u64::from(luma.width) * u64::from(luma.height);
            // Texel `i`'s value, below 256 so that `R8Uint` holds it exactly.
            let value = |i: u64| (i * 37 + 11) as u8;
            let (_values_block, values) = shared(&device, texels * 16);
            fill(&values, |bytes| {
                for (i, texel) in bytes.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                    texel.fill(0);
                    texel[0] = value(i as u64);
                }
            });
            let (_width_block, width) = shared(&device, 4);
            fill(&width, |bytes| {
                bytes.copy_from_slice(&luma.width.to_le_bytes())
            });
            let first = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, first, 1)).expect("a grant");
            for row in &ROWS {
                let handle = row.handle;
                let foreign = device
                    .extensions()
                    .iter()
                    .any(|n| n.as_c_str() == ash::ext::queue_family_foreign::NAME);
                let label = format!("{name}: {} {handle:?} {picture}", row.name);
                if !device.core().exports.offers(handle) || (handle.foreign() && !foreign) {
                    println!("surface-storage: {label}: not exported");
                    continue;
                }
                let specs = [0, 1].map(|i| {
                    let p = planes[i];
                    let mut descriptor =
                        TextureDescriptor::new(TextureType::Type2D, p.format, p.width, p.height);
                    descriptor.usage = match i {
                        0 => {
                            TextureUsage::SHADER_READ
                                | TextureUsage::SHADER_WRITE
                                | TextureUsage::RENDER_TARGET
                                | TextureUsage::PIXEL_FORMAT_VIEW
                        }
                        _ => TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ,
                    };
                    PlaneSpec {
                        descriptor,
                        index: None,
                        rows_below: row.rows_below(planes)[i],
                    }
                });
                let spec = SurfaceSpec {
                    handle,
                    pitch_multiple: row.pitch_multiple,
                    start_multiple: row.start_multiple,
                    planes: &specs,
                    modifiers: &[],
                };
                let (surface, export) = (device.new_exported_surface(&spec))
                    .unwrap_or_else(|error| panic!("{label}: {error}"));
                let form = export.form;
                let view = surface.planes()[0].new_texture_view(
                    PixelFormat::R8Uint,
                    TextureType::Type2D,
                    0..1,
                    0..1,
                    Some(first),
                );
                let view = match view {
                    Ok(view) => view,
                    Err(Error::Unsupported(Gap::TextureView {
                        kind: TextureViewKind::SurfacePixelFormat,
                    })) if matches!(form, SurfaceForm::InPlace) => {
                        println!(
                            "surface-storage: {label}: form {form:?}: the R8Uint view of the \
                             R8Unorm plane refused: SurfacePixelFormat"
                        );
                        continue;
                    }
                    Err(error) => panic!("{label}: form {form:?}: the R8Uint view: {error}"),
                };
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                let done = |result: Result<(), crate::Error>| {
                    result.unwrap_or_else(|error| panic!("{label}: {error}"))
                };
                done(encoder.set_compute_pipeline_state(&write));
                done(encoder.set_texture(Some(&view), 0));
                done(encoder.set_buffer(Some(&values), 0, 0));
                done(encoder.set_buffer(Some(&width), 0, 1));
                done(
                    encoder
                        .dispatch_threadgroups([luma.width / 16, luma.height / 8, 1], [16, 8, 1]),
                );
                encoder.end_encoding();
                command_buffer.commit().expect("a commit");
                finished(&label, &command_buffer);
                assert_eq!(command_buffer.error(), None, "{label}");
                let buffer = (surface.buffer())
                    .unwrap_or_else(|error| panic!("{label}: the buffer: {error}"));
                let total = buffer.length();
                let (_whole_block, whole) = shared(&device, total);
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
                (encoder.copy_from_buffer_to_buffer(&buffer, 0, &whole, 0, total))
                    .unwrap_or_else(|error| panic!("{label}: the buffer's read: {error}"));
                encoder.end_encoding();
                command_buffer.commit().expect("a commit");
                finished(&label, &command_buffer);
                assert_eq!(command_buffer.error(), None, "{label}");
                let laid = export.planes[0];
                let bytes = bytes_of(&whole);
                let wrong = (0..luma.height).find_map(|y| {
                    let at = (laid.offset + u64::from(y) * laid.row_pitch) as usize;
                    (0..luma.width).find_map(|x| {
                        let i = u64::from(y) * u64::from(luma.width) + u64::from(x);
                        let read = bytes[at + x as usize];
                        (read != value(i)).then_some((x, y, read, value(i)))
                    })
                });
                assert_eq!(
                    wrong, None,
                    "{label}: form {form:?}: the first texel the kernel wrote through the view \
                     that the surface's buffer does not hold (x, y, read, written)"
                );
                println!(
                    "surface-storage: {label}: form {form:?}: a kernel wrote the R8Unorm luma's \
                     {texels} texels through its ShaderWrite R8Uint view; the surface's buffer \
                     holds each exactly at offset {} pitch {}",
                    laid.offset, laid.row_pitch
                );
                drop((view, buffer, surface));
            }
        });
    }

    /// The handles and multiples the busy-queue timing makes a surface of, where the device
    /// exports the handle: the product's VA-API row and its NVIDIA row.
    #[cfg(unix)]
    const BUSY_ROWS: [(ExportHandle, u64, u64); 2] = [
        (ExportHandle::DmaBuf, 256, 256),
        (ExportHandle::OpaqueFd, 4, 1),
    ];
    #[cfg(windows)]
    const BUSY_ROWS: [(ExportHandle, u64, u64); 1] = [(ExportHandle::OpaqueWin32, 4, 1)];

    /// A surface make behind a busy queue: for each row the device exports, fills of a 256 MiB
    /// Private buffer committed back to back until about 100 ms of the GPU's work is ahead, then
    /// a 1080p NV12 surface made at once, which waits for nothing, and its ready wait. Printed:
    /// the make's time, when the surface was ready, the ready wait's time and the submissions it
    /// waited for, and when the last fill completed, each from the make's start.
    #[test]
    fn every_device_times_a_surface_make_behind_a_busy_queue() {
        each_device(Label::SurfaceBusy, |name, _, device| {
            let len = 256 << 20;
            let block = (device.take_block(MemoryClass::Private, len)).expect("a block");
            let buffer = (device.new_buffer(block.id, 0, len, None)).expect("a buffer");
            let queue = device.new_command_queue(64).expect("a queue");
            let fill = |value: u8| {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
                (encoder.fill_buffer(&buffer, 0..len, value)).expect("a fill");
                encoder.end_encoding();
                command_buffer.commit().expect("a commit");
                command_buffer
            };
            let began = Instant::now();
            let one = fill(0);
            finished(name, &one);
            let each = began.elapsed().max(Duration::from_micros(100));
            let count = (Duration::from_millis(100).as_secs_f64() / each.as_secs_f64()).ceil();
            let count = (count as usize).clamp(1, 60);
            let specs = [
                (PixelFormat::R8Unorm, 1920, 1080),
                (PixelFormat::RG8Unorm, 960, 540),
            ]
            .map(|(format, width, height)| {
                let mut descriptor =
                    TextureDescriptor::new(TextureType::Type2D, format, width, height);
                descriptor.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
                PlaneSpec {
                    descriptor,
                    index: None,
                    rows_below: 0,
                }
            });
            let counters = device.counters();
            for (handle, pitch_multiple, start_multiple) in BUSY_ROWS {
                let label = format!("{name}: {handle:?} x{pitch_multiple}");
                if !device.core().exports.offers(handle) {
                    println!("surface-busy: {label}: not exported");
                    continue;
                }
                let fills: Vec<_> = (0..count).map(|at| fill(at as u8)).collect();
                let spec = SurfaceSpec {
                    handle,
                    pitch_multiple,
                    start_multiple,
                    planes: &specs,
                    modifiers: &[],
                };
                let before = counters.metrics();
                let began = Instant::now();
                let (surface, export) = (device.new_exported_surface(&spec))
                    .unwrap_or_else(|error| panic!("{label}: {error}"));
                let made = began.elapsed();
                let after = counters.metrics();
                assert_eq!(
                    after.surface_waits, before.surface_waits,
                    "{label}: the make waits for nothing"
                );
                (surface.wait_until_ready())
                    .unwrap_or_else(|error| panic!("{label}: the ready wait: {error}"));
                let readied = began.elapsed();
                let ready = counters.metrics();
                let last = fills.last().expect("a fill");
                finished(&label, last);
                let drained = began.elapsed();
                println!(
                    "surface-busy: {label}: {count} fills ahead ({:.3} ms each alone), form {:?}: \
                     the make {:.3} ms, {} surface waits in it; ready {:.3} ms after the make \
                     began, {} surface waits of {:.3} ms for {} submissions; the last fill done \
                     {:.3} ms after the make began",
                    each.as_secs_f64() * 1e3,
                    export.form,
                    made.as_secs_f64() * 1e3,
                    after.surface_waits - before.surface_waits,
                    readied.as_secs_f64() * 1e3,
                    ready.surface_waits - after.surface_waits,
                    (ready.surface_wait_nanos - after.surface_wait_nanos) as f64 / 1e6,
                    ready.surface_wait_submissions - after.surface_wait_submissions,
                    drained.as_secs_f64() * 1e3,
                );
                for command_buffer in &fills {
                    finished(&label, command_buffer);
                    assert_eq!(command_buffer.error(), None, "{label}");
                }
                drop(surface);
            }
        });
    }

    /// The in-place make split by step ([`crate::surface::steps`]), with no validation layer, on a
    /// fresh device for each row the device exports and each 4K picture (P010: R16 at 3840x2160
    /// and RG16 at 1920x1080; NV12: R8 and RG8 alike), on an idle queue and behind a busy one
    /// (fills of a 256 MiB Private buffer committed before each make until about 100 ms of the
    /// GPU's work is ahead, as the busy-queue timing commits them): the first make, then the median
    /// and the longest of the next ten, with the make's waits for the work lock in all
    /// ([`crate::submit::waits`]), each make followed by its ready wait, and behind a busy queue
    /// by the last fill's completion. It writes no zero: the memory's bytes are undefined.
    /// Printed only.
    #[test]
    fn every_device_splits_a_4k_surface_make_by_step() {
        let instance = crate::tests::validation::bare(&[]);
        let p010 = [
            (PixelFormat::R16Unorm, 3840, 2160),
            (PixelFormat::RG16Unorm, 1920, 1080),
        ];
        let nv12 = [
            (PixelFormat::R8Unorm, 3840, 2160),
            (PixelFormat::RG8Unorm, 1920, 1080),
        ];
        let ms = |nanos: u64| nanos as f64 / 1e6;
        for (name, physical) in &devices_of_the_cfgs_kind(&instance) {
            for (handle, pitch_multiple, start_multiple) in BUSY_ROWS {
                for (busy, (picture, planes)) in [false, true]
                    .into_iter()
                    .flat_map(|busy| [(busy, ("P010 4K", p010)), (busy, ("NV12 4K", nv12))])
                {
                    let queue = match busy {
                        true => "busy",
                        false => "idle",
                    };
                    let label = format!("{name}: {handle:?} x{pitch_multiple} {picture} {queue}");
                    let device = Device::new(physical, Default::default())
                        .unwrap_or_else(|error| panic!("{label}: {error}"));
                    if !device.core().exports.offers(handle) {
                        println!("surface-steps: {label}: not exported");
                        break;
                    }
                    let specs = planes.map(|(format, width, height)| {
                        let mut descriptor =
                            TextureDescriptor::new(TextureType::Type2D, format, width, height);
                        descriptor.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
                        PlaneSpec {
                            descriptor,
                            index: None,
                            rows_below: 0,
                        }
                    });
                    let spec = SurfaceSpec {
                        handle,
                        pitch_multiple,
                        start_multiple,
                        planes: &specs,
                        modifiers: &[],
                    };
                    // Behind a busy queue: the fills, and how many make 100 ms of the GPU's work.
                    let len = 256 << 20;
                    let filled = busy.then(|| {
                        let block =
                            (device.take_block(MemoryClass::Private, len)).expect("a block");
                        let buffer = (device.new_buffer(block.id, 0, len, None)).expect("a buffer");
                        let queue = device.new_command_queue(64).expect("a queue");
                        (block, buffer, queue)
                    });
                    let fill = |value: u8| {
                        let (_, buffer, queue) = filled.as_ref()?;
                        let command_buffer = queue.command_buffer().expect("a command buffer");
                        let mut encoder =
                            command_buffer.blit_command_encoder().expect("an encoder");
                        (encoder.fill_buffer(buffer, 0..len, value)).expect("a fill");
                        encoder.end_encoding();
                        command_buffer.commit().expect("a commit");
                        Some(command_buffer)
                    };
                    let count = match fill(0) {
                        Some(one) => {
                            let began = Instant::now();
                            let two = fill(1).expect("a fill");
                            finished(&label, &one);
                            finished(&label, &two);
                            let each = began.elapsed().max(Duration::from_micros(100));
                            let count =
                                Duration::from_millis(100).as_secs_f64() / each.as_secs_f64();
                            (count.ceil() as usize).clamp(1, 60)
                        }
                        None => 0,
                    };
                    let mut makes: Vec<Vec<(&str, u64)>> = Vec::new();
                    let mut kept = Vec::new();
                    let mut form = None;
                    for _ in 0..11 {
                        let fills: Vec<_> = (0..count).filter_map(|at| fill(at as u8)).collect();
                        let began = crate::host_time();
                        let (surface, export) = (device.new_exported_surface(&spec))
                            .unwrap_or_else(|error| panic!("{label}: {error}"));
                        let made = crate::host_time() - began;
                        let mut steps = crate::surface::steps::taken();
                        steps.push(("make", made));
                        steps.push(("lock waits", crate::submit::waits::take()));
                        let began = crate::host_time();
                        (surface.wait_until_ready())
                            .unwrap_or_else(|error| panic!("{label}: the ready wait: {error}"));
                        steps.push(("ready wait", crate::host_time() - began));
                        for command_buffer in &fills {
                            finished(&label, command_buffer);
                            assert_eq!(command_buffer.error(), None, "{label}");
                        }
                        form = Some(export.form);
                        makes.push(steps);
                        kept.push((surface, export));
                    }
                    // Each step's nanoseconds in each make, its planes' steps summed.
                    let mut names: Vec<&str> = Vec::new();
                    for &(step, _) in makes.iter().flatten() {
                        if !names.contains(&step) {
                            names.push(step);
                        }
                    }
                    let of = |make: &[(&str, u64)], step: &str| -> u64 {
                        (make.iter())
                            .filter(|(n, _)| *n == step)
                            .map(|(_, t)| t)
                            .sum()
                    };
                    let columns: Vec<String> = (names.iter())
                        .map(|&step| {
                            let first = of(&makes[0], step);
                            let mut next: Vec<u64> =
                                makes[1..].iter().map(|make| of(make, step)).collect();
                            next.sort_unstable();
                            let median = (next[4] + next[5]) / 2;
                            let max = next[9];
                            format!("{step} {:.3}/{:.3}/{:.3}", ms(first), ms(median), ms(max))
                        })
                        .collect();
                    println!(
                        "surface-steps: {label}: form {form:?}, {count} fills ahead; ms \
                         first/median/max of the next ten: {}",
                        columns.join(", ")
                    );
                    drop(kept);
                    drop(filled);
                }
            }
        }
    }

    /// The channels of a plane's format.
    fn plane_channels(plane: &Plane) -> u32 {
        match plane.format {
            PixelFormat::RG8Unorm | PixelFormat::RG16Unorm => 2,
            _ => 1,
        }
    }

    /// A memory type's flags by name, and the bits of any other.
    fn flag_names(flags: vk::MemoryPropertyFlags) -> String {
        use vk::MemoryPropertyFlags as M;
        let named = [
            (M::DEVICE_LOCAL, "DEVICE_LOCAL"),
            (M::HOST_VISIBLE, "HOST_VISIBLE"),
            (M::HOST_COHERENT, "HOST_COHERENT"),
            (M::HOST_CACHED, "HOST_CACHED"),
            (M::LAZILY_ALLOCATED, "LAZILY_ALLOCATED"),
            (M::PROTECTED, "PROTECTED"),
        ];
        let mut names: Vec<String> = (named.iter())
            .filter(|(flag, _)| flags.contains(*flag))
            .map(|(_, name)| (*name).to_owned())
            .collect();
        let rest = (named.iter()).fold(flags.as_raw(), |rest, (flag, _)| rest & !flag.as_raw());
        if rest != 0 {
            names.push(format!("{rest:#x}"));
        }
        match names.is_empty() {
            true => "none".to_owned(),
            false => names.join(" | "),
        }
    }
}

/// Each copy-form reason the layout's verdicts give, by construction from synthetic answers: the
/// ones no lab device produces (`Tiling`, `Dedicated`, `MemoryType`) among them.
mod verdicts {
    use crate::surface::{
        held_usage, linear_alone, opaque_pitch, opaque_starts, tiling_verdict, type_of,
        usage_verdict, view_list, InPlaceTiling, PlaneShape, TilingFeatures,
    };
    use crate::SurfaceCopy;
    use ash::vk::{
        ExternalMemoryFeatureFlags as F, Format, FormatFeatureFlags2 as FF, ImageTiling as Tiling,
        ImageUsageFlags as U,
    };

    const IN_PLACE: U = U::from_raw(
        U::SAMPLED.as_raw()
            | U::COLOR_ATTACHMENT.as_raw()
            | U::TRANSFER_SRC.as_raw()
            | U::TRANSFER_DST.as_raw(),
    );

    const SHAPE: PlaneShape = PlaneShape {
        row_pitch: 2048,
        offset: 0,
        size: 2048 * 1080,
        alignment: 256,
        requires: false,
    };

    /// A plane's view list holds the formats its image samples in its own tiling, as a view's
    /// format features are its format's in that tiling (section 12.6.1). The RTX 3090's, the RTX
    /// 2080's and the RTX 5080 Laptop GPU's answers (NVIDIA 620.70.06 and 615.71.09, row 5's
    /// queries m3-max-81308, 81309 and 81318): `R8_UINT`, `R8_SINT` and the rest of the 8-bit
    /// list sample in the `LINEAR` tiling, and list no DRM format modifier at all, where
    /// `R8_UNORM` lists `DRM_FORMAT_MOD_LINEAR` with the same word. So an opaque handle's luma
    /// lists them, and a dma-buf's luma, a modifier image, lists none: its list of `R8_UNORM`
    /// alone is no list.
    #[test]
    fn a_plane_s_view_list_takes_the_formats_its_own_tiling_samples() {
        type Fmt = ash::vk::Format;
        let sampled = NVIDIA_LINEAR;
        let formats = [
            Fmt::R8_UNORM,
            Fmt::R8_SRGB,
            Fmt::R8_SNORM,
            Fmt::R8_UINT,
            Fmt::R8_SINT,
        ];
        let features = |format: Fmt| TilingFeatures {
            linear: sampled,
            modifier: match format {
                Fmt::R8_UNORM => sampled,
                _ => FF::empty(),
            },
        };
        // The raw values, as this crate's `ash` has no `Debug` of a format.
        let raw = |list: &[Fmt]| -> Vec<i32> { list.iter().map(|f| f.as_raw()).collect() };
        assert_eq!(
            raw(&view_list(&formats, InPlaceTiling::Linear, features)),
            raw(&formats),
            "an opaque handle's LINEAR image"
        );
        assert_eq!(
            raw(&view_list(&formats, InPlaceTiling::DrmModifier, features)),
            Vec::<i32>::new(),
            "a dma-buf's modifier image"
        );
        // A device whose modifier holds the formats lists them for a dma-buf too.
        let both = |_: Fmt| TilingFeatures {
            linear: sampled,
            modifier: sampled,
        };
        assert_eq!(
            raw(&view_list(&formats, InPlaceTiling::DrmModifier, both)),
            raw(&formats),
            "a modifier image whose modifier samples every format"
        );
    }

    #[test]
    fn a_tiling_without_a_usage_or_the_handle_takes_the_copy_form() {
        let both = F::EXPORTABLE | F::IMPORTABLE;
        let tiling = Err(SurfaceCopy::Tiling { plane: 1 });
        assert_eq!(
            tiling_verdict(1, IN_PLACE & !U::COLOR_ATTACHMENT, both),
            tiling
        );
        assert_eq!(tiling_verdict(1, IN_PLACE, F::EXPORTABLE), tiling);
        assert_eq!(tiling_verdict(1, IN_PLACE, F::IMPORTABLE), tiling);
        assert_eq!(
            tiling_verdict(1, IN_PLACE, both | F::DEDICATED_ONLY),
            Err(SurfaceCopy::Dedicated { plane: 1 })
        );
        assert_eq!(tiling_verdict(1, IN_PLACE | U::STORAGE, both), Ok(()));
    }

    /// A plane whose texture asks a usage its image in place does not hold takes the copy form,
    /// whose texture over the block's buffer is an optimal image of that usage: here
    /// `ShaderWrite`'s storage, on a `LINEAR` tiling without `STORAGE_IMAGE` where the optimal
    /// tiling has it. The same tiling holds a plane that asks no storage in place, and a tiling
    /// with the feature holds both.
    #[test]
    fn a_plane_whose_tiling_lacks_an_asked_usage_takes_the_copy_form() {
        let optimal = (NVIDIA_LINEAR & !FF::LINEAR_COLOR_ATTACHMENT_NV) | FF::COLOR_ATTACHMENT;
        let wanted = IN_PLACE | U::STORAGE;
        let unstored = NVIDIA_LINEAR & !FF::STORAGE_IMAGE;
        let held = held_usage(R8, wanted, unstored, optimal, Tiling::LINEAR, true);
        assert!(
            !held.contains(U::STORAGE),
            "storage held without the feature"
        );
        let written = U::SAMPLED | U::STORAGE;
        assert_eq!(
            usage_verdict(0, written, held),
            Err(SurfaceCopy::Usage { plane: 0 })
        );
        assert_eq!(usage_verdict(0, U::SAMPLED, held), Ok(()));
        let stored = held_usage(R8, wanted, NVIDIA_LINEAR, optimal, Tiling::LINEAR, true);
        assert_eq!(usage_verdict(0, written, stored), Ok(()));
    }

    /// The RTX 3090's and the RTX 5080 Laptop GPU's linear tiling features (NVIDIA 620.70.06,
    /// `VkFormatProperties3`) of `R8_UNORM`, and of the other 8-bit, 16-bit and 10-bit plane
    /// formats, whose `DRM_FORMAT_MOD_LINEAR` modifier has the same word: it has
    /// `LINEAR_COLOR_ATTACHMENT_NV`, not `COLOR_ATTACHMENT`, where their optimal tiling's 32-bit
    /// word differs in `COLOR_ATTACHMENT` alone. The test's optimal word is this one with the
    /// colour attachment feature for the linear bit.
    const NVIDIA_LINEAR: FF = FF::from_raw(0x0800_4041_8001_dd03);

    /// The plane format whose features [`NVIDIA_LINEAR`] is.
    const R8: Format = Format::R8_UNORM;

    /// A plane's storage needs its own tiling's storage atomic only in a format a texture atomic
    /// reaches, `R32_UINT` or `R32_SINT`: with a tiling that lacks only the atomic its optimal
    /// tiling has, as AMDVLK v-2025.Q2.1 answers `R32_SFLOAT` on the Radeon 780M, an `R32_SFLOAT`
    /// plane holds the storage usage, and an `R32_UINT` or `R32_SINT` plane does not.
    #[test]
    fn a_plane_needs_the_atomic_only_in_a_format_a_texture_atomic_reaches() {
        let optimal = (NVIDIA_LINEAR & !FF::LINEAR_COLOR_ATTACHMENT_NV)
            | FF::COLOR_ATTACHMENT
            | FF::STORAGE_IMAGE_ATOMIC;
        let unatomic = optimal & !FF::STORAGE_IMAGE_ATOMIC;
        let wanted = IN_PLACE | U::STORAGE;
        let held = |format| held_usage(format, wanted, unatomic, optimal, Tiling::LINEAR, true);
        assert_eq!(
            held(Format::R32_SFLOAT).as_raw(),
            wanted.as_raw(),
            "R32_SFLOAT"
        );
        for (format, name) in [
            (Format::R32_UINT, "R32_UINT"),
            (Format::R32_SINT, "R32_SINT"),
        ] {
            assert_eq!(
                held(format).as_raw(),
                (wanted & !U::STORAGE).as_raw(),
                "{name}"
            );
            let atomic = held_usage(format, wanted, optimal, optimal, Tiling::LINEAR, true);
            assert_eq!(atomic.as_raw(), wanted.as_raw(), "{name}, with the atomic");
        }
    }

    /// A plane renders through `LINEAR_COLOR_ATTACHMENT_NV` only as a `LINEAR` image on a device
    /// that enabled `linearColorAttachment`, and is then marked: NVIDIA's opaque handle's planes
    /// lie in place with the feature and take the copy form without it, and its dma-buf planes,
    /// modifier images, take the copy form either way. A tiling with the colour attachment feature
    /// itself holds the plane unmarked in both tilings, and one that lacks a feature the optimal
    /// image has for a usage (blending, the linear filter) does not hold that usage.
    #[test]
    fn a_plane_renders_through_the_linear_bit_only_as_a_linear_image_with_the_feature() {
        let optimal = (NVIDIA_LINEAR & !FF::LINEAR_COLOR_ATTACHMENT_NV) | FF::COLOR_ATTACHMENT;
        let wanted = IN_PLACE | U::STORAGE;
        let both = F::EXPORTABLE | F::IMPORTABLE;
        let (linear, modifier) = (Tiling::LINEAR, Tiling::DRM_FORMAT_MODIFIER_EXT);
        let held = held_usage(R8, wanted, NVIDIA_LINEAR, optimal, linear, true);
        assert_eq!(held.as_raw(), wanted.as_raw(), "LINEAR, with the feature");
        assert_eq!(tiling_verdict(0, held, both), Ok(()));
        assert!(linear_alone(held, NVIDIA_LINEAR), "marked");
        for (tiling, enabled, what) in [
            (linear, false, "LINEAR, without the feature"),
            (modifier, true, "the modifier, with the feature"),
            (modifier, false, "the modifier, without the feature"),
        ] {
            let held = held_usage(R8, wanted, NVIDIA_LINEAR, optimal, tiling, enabled);
            let unrendered = wanted & !U::COLOR_ATTACHMENT;
            assert_eq!(held.as_raw(), unrendered.as_raw(), "{what}");
            assert_eq!(
                tiling_verdict(0, held, both),
                Err(SurfaceCopy::Tiling { plane: 0 }),
                "{what}"
            );
        }
        for tiling in [linear, modifier] {
            for enabled in [false, true] {
                let held = held_usage(R8, wanted, optimal, optimal, tiling, enabled);
                assert_eq!(held.as_raw(), wanted.as_raw(), "the plain bit");
                assert!(!linear_alone(held, optimal), "the plain bit, unmarked");
            }
        }
        let unblended = NVIDIA_LINEAR & !FF::COLOR_ATTACHMENT_BLEND;
        assert_eq!(
            held_usage(R8, wanted, unblended, optimal, linear, true).as_raw(),
            (wanted & !U::COLOR_ATTACHMENT).as_raw(),
            "no blending"
        );
        let unfiltered = optimal & !FF::SAMPLED_IMAGE_FILTER_LINEAR;
        assert_eq!(
            held_usage(R8, wanted, unfiltered, optimal, linear, true).as_raw(),
            (wanted & !U::SAMPLED).as_raw(),
            "no linear filter"
        );
    }

    #[test]
    fn an_opaque_layout_takes_the_copy_form_where_its_images_do_not_hold_it() {
        let required = PlaneShape {
            requires: true,
            ..SHAPE
        };
        assert_eq!(
            opaque_pitch(&[SHAPE, required], 4),
            Err(SurfaceCopy::Dedicated { plane: 1 })
        );
        let other = PlaneShape {
            row_pitch: 1920,
            ..SHAPE
        };
        assert_eq!(
            opaque_pitch(&[SHAPE, other], 4),
            Err(SurfaceCopy::Pitch { plane: 1 })
        );
        assert_eq!(
            opaque_pitch(&[SHAPE, SHAPE], 4096),
            Err(SurfaceCopy::Pitch { plane: 0 })
        );
        assert_eq!(opaque_pitch(&[SHAPE, SHAPE], 256), Ok(2048));

        let below = 2048 * 1080;
        assert_eq!(opaque_starts(&[SHAPE, SHAPE], &[0, below]), Ok(()));
        let offset = PlaneShape {
            offset: 64,
            ..SHAPE
        };
        assert_eq!(
            opaque_starts(&[SHAPE, offset], &[0, below]),
            Err(SurfaceCopy::Start { plane: 1 })
        );
        let aligned = PlaneShape {
            alignment: 1 << 16,
            ..SHAPE
        };
        assert_eq!(
            opaque_starts(&[SHAPE, aligned], &[0, below]),
            Err(SurfaceCopy::Start { plane: 1 })
        );
        let padded = PlaneShape {
            size: below + 256,
            ..SHAPE
        };
        assert_eq!(
            opaque_starts(&[padded, SHAPE], &[0, below]),
            Err(SurfaceCopy::Start { plane: 1 })
        );
    }

    #[test]
    fn planes_of_no_common_memory_type_take_the_copy_form() {
        assert_eq!(type_of(&[0b0011, 0b1100], 0, 0b1111), None);
        assert_eq!(type_of(&[0b0111, 0b0110], 2, 0b0001), Some(2));
        assert_eq!(type_of(&[0b0110, 0b1110], 0, 0b0100), Some(2));
        assert_eq!(type_of(&[0b1010, 0b1110], 0, 0b0001), Some(1));
    }
}
