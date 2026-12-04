//! A picture's Direct3D 11 textures as a surface ([`Device::import_d3d11_surface`]), a Windows
//! host's: the planes another API decodes or draws into, shared by their NT handles, each
//! imported as an optimal image of its own and read by rt's shaders in place.
//!
//! The import makes no submission and waits for nothing. A plane's image is made undefined, a
//! placeholder: Direct3D 11 made the memory, and Vulkan implies the general layout for it outside
//! Vulkan (section 12.5.2, below), so no upload moves it and every acquire, the first included,
//! takes it from the general layout. Each `vkQueueSubmit2` that uses a plane takes it from
//! `VK_QUEUE_FAMILY_EXTERNAL` at its start and gives it back at its end, before its signals
//! (`crate::submit::parts`).

use crate::counters::Gauge;
use crate::device::{Core, Device};
use crate::error::{Error, Gap, Limit, Refusal};
use crate::hazard::HeapId;
use crate::import::ImportHandle;
use crate::memory;
use crate::surface::{Surface, MAX_PLANES};
use crate::texture::{plane_within, Backing, SurfaceImage, Texture, TextureDescriptor};
use crate::PixelFormat;
use ash::vk;
use metal2vulkan::metal::format as formats;
use std::os::windows::io::{AsRawHandle, BorrowedHandle};
use std::sync::Arc;

/// No Metal counterpart: one plane of a picture another API made as Direct3D 11 textures
/// ([`Device::import_d3d11_surface`]): the shared texture's handle and its own format, and the
/// texture rt makes over it. Metal's counterpart of the whole is an IOSurface's plane under a
/// texture (`newTextureWithDescriptor:iosurface:plane:`).
#[derive(Clone, Copy, Debug)]
pub struct D3d11Plane<'a> {
    /// The shared texture's NT handle (`IDXGIResource1::CreateSharedHandle`), as Vulkan imports
    /// a Direct3D 11 texture (`VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT`). The consumer
    /// keeps it and closes it: an import takes no ownership of an NT handle.
    pub handle: BorrowedHandle<'a>,
    /// The Direct3D 11 texture's own format: `R8Unorm` or `R16Unorm` for a luma plane,
    /// `R16Uint` or `R32Uint` for a chroma plane, which the texture views as two channels. Its
    /// texel has the bytes of the descriptor's, in Metal's same view class.
    pub image_format: PixelFormat,
    /// The Direct3D 11 texture's `BindFlags` (`D3D11_TEXTURE2D_DESC`), as it was made: the image
    /// takes the usage they give and no other ([`Device::import_d3d11_surface`]).
    pub bind_flags: u32,
    /// The texture rt makes over the plane, as [`PlaneSpec::descriptor`](crate::PlaneSpec):
    /// 2D, of one level, sample and slice, its width and height the Direct3D 11 texture's, its
    /// pixel format the view's (`R8Unorm`, `RG8Unorm`, `R16Unorm`, `RG16Unorm`).
    pub descriptor: TextureDescriptor,
    /// The texture's index, as a [`PlaneSpec`](crate::PlaneSpec)'s: with none, the plane is
    /// reached through its views alone.
    pub index: Option<u32>,
}

/// The image usage a Direct3D 11 texture made with `bind_flags` gives: copied from and into, as
/// Direct3D 11 copies a texture of default usage with no bind flag (`CopyResource`); sampled for
/// `D3D11_BIND_SHADER_RESOURCE`, rendered for `D3D11_BIND_RENDER_TARGET` and storage for
/// `D3D11_BIND_UNORDERED_ACCESS`. Vulkan states no rule for an image over memory Direct3D made
/// with other parameters: its rules for an import tie the image to the exporter's
/// (`VUID-VkMemoryDedicatedAllocateInfo-image-01876` for a Vulkan export), and its memory
/// aliasing promises a consistent reading to images of the same creation parameters.
pub(crate) fn bound_usage(bind_flags: u32) -> vk::ImageUsageFlags {
    const BOUND: [(u32, vk::ImageUsageFlags); 3] = [
        (0x8, vk::ImageUsageFlags::SAMPLED),
        (0x20, vk::ImageUsageFlags::COLOR_ATTACHMENT),
        (0x80, vk::ImageUsageFlags::STORAGE),
    ];
    (BOUND.iter())
        .filter(|&&(bind, _)| bind_flags & bind != 0)
        .fold(
            vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST,
            |usage, &(_, bit)| usage | bit,
        )
}

/// The handle type every plane imports as.
const HANDLE: vk::ExternalMemoryHandleTypeFlags = vk::ExternalMemoryHandleTypeFlags::D3D11_TEXTURE;

impl Device {
    /// No Metal counterpart of the call: a picture's planes, Direct3D 11 textures another API
    /// made (a video decoder's, or a draw's), as a surface whose planes are textures rt's shaders
    /// read and write in place, as Metal reads an IOSurface's plane through a texture over it
    /// (`newTextureWithDescriptor:iosurface:plane:`). Each plane is its own texture and its own
    /// handle: an optimal image of the plane's [`image_format`](D3d11Plane::image_format), on a
    /// dedicated import of the handle (`VkImportMemoryWin32HandleInfoKHR`,
    /// `VkMemoryDedicatedAllocateInfo`) into the first device-local type that the handle's
    /// properties (`vkGetMemoryWin32HandlePropertiesKHR`) and the image's requirements both list,
    /// else the first both list. The plane's texture is in the descriptor's format, a view of the
    /// image's. Each import counts in [`Gauges::surface_imports`](crate::Gauges::surface_imports)
    /// while its texture lives.
    ///
    /// **The image is the texture Direct3D 11 made.** Its usage is what the texture's
    /// [`bind_flags`](D3d11Plane::bind_flags) give, and nothing more, on every device: copied from
    /// and into, as Direct3D 11 copies any texture of default usage; sampled for
    /// `D3D11_BIND_SHADER_RESOURCE`, rendered for `D3D11_BIND_RENDER_TARGET` and storage for
    /// `D3D11_BIND_UNORDERED_ACCESS`; each where the descriptor's format holds it and the import
    /// query (`vkGetPhysicalDeviceImageFormatProperties2`) offers it, the handle importable and
    /// among the image's compatible handle types. Vulkan's import of memory
    /// another API made states no rule for an image of other usage or flags than the texture's;
    /// its rules for an import of Vulkan's own export ask the same image
    /// (`VUID-VkMemoryDedicatedAllocateInfo-image-01876`). So the image never takes the attachment
    /// feedback loop's usage, which the description has no counterpart for: a draw that reads a
    /// plane as an attachment of its own pass reads it through a copy into the plane's shadow, on
    /// a device with the loop as on one without it, a copy Metal does not make
    /// ([`Metrics::attachment_read_copies`](crate::Metrics::attachment_read_copies)).
    ///
    /// **Views of another format.** The image is mutable where it lists more than its own
    /// format, and lists at most two more, the two places it asks beyond the texture Direct3D 11
    /// made: the descriptor's format where it differs from the texture's (a chroma plane of
    /// `R16Uint` under an `RG8Unorm` texture), and the descriptor's sRGB sibling, which a guest
    /// may view the plane through (`R8Unorm_sRGB` of an 8-bit luma), where the device holds it as
    /// a view of the texture and the import query takes the list with the image's usage. A
    /// 10-bit luma (`R16Unorm`) lists none and is not mutable. A view of any other format
    /// ([`Texture::new_texture_view`](crate::Texture::new_texture_view)) is [`Gap::TextureView`]
    /// of [`TextureViewKind::SurfacePixelFormat`](crate::TextureViewKind::SurfacePixelFormat).
    ///
    /// **Layout.** The call makes no submission and waits for nothing, and no upload moves a
    /// plane. Each plane's image is made in the undefined layout
    /// (`VUID-VkImageCreateInfo-pNext-01443`). Vulkan 1.4, section 12.5.2 (Image Layout Rules
    /// with External Memory): "When images created with external memory handle types listed in
    /// the external image implied layouts table are accessed outside of Vulkan, they must be in
    /// the layout specified in the table, and can be assumed to be in that layout when they are
    /// accessed in Vulkan after external access", and its Table 17 gives
    /// `VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT` the layout `VK_IMAGE_LAYOUT_GENERAL`.
    /// Section 12.10.1 (External Resource Sharing) says of an image bound to memory another
    /// API owns: "Such an image is not usable until it acquires ownership of its memory from the
    /// existing owner. Therefore, the layout specified as part of this transition will be the
    /// true initial layout of the image. The undefined layout specified when creating it is a
    /// placeholder to simplify valid usage requirements." Direct3D 11 made the texture, so it is
    /// that owner, and every acquire of a plane, the first included, names the general layout
    /// as its old layout, whether or not the consumer called [`Surface::external_writes_done`]
    /// before the commit: a move from the undefined layout would not preserve what Direct3D 11
    /// wrote (section 12.5.1). The Khronos validation layer does not track this import's layout:
    /// on the UHD 630 its 1.4.363.0 reported neither a first acquire from the general layout nor
    /// one from the undefined layout, so its silence is no evidence of either.
    ///
    /// **Ownership.** Each `vkQueueSubmit2` whose command buffers or uploads use a plane acquires
    /// it from `VK_QUEUE_FAMILY_EXTERNAL` in a command buffer of rt's own ahead of everything in
    /// it, from and to the general layout (`VUID-VkImageMemoryBarrier-srcQueueFamilyIndex-12332`),
    /// and releases it to that family in another after everything in it, in the general layout
    /// (`...-dstQueueFamilyIndex-12331`), which takes that call's last signals, its progress value
    /// among them, so it adds no submit info and a command buffer that uses a plane is seen
    /// complete only once the plane's release has run: Direct3D 11 owns the planes' memory
    /// between rt's submissions, each counted in
    /// [`Metrics::d3d11_plane_submissions`](crate::Metrics::d3d11_plane_submissions). A group of
    /// command buffers rt sends member by member, one `vkQueueSubmit2` a member, hands each
    /// member's planes over in that member's call
    /// ([`Metrics::d3d11_plane_parts`](crate::Metrics::d3d11_plane_parts)); uploads the host
    /// waits for that go ahead of a group's command buffers hand their planes over in a part of
    /// their own at the head of the group's first call. The acquire follows
    /// a global barrier from and to every stage, so an earlier submission's release on rt's one
    /// queue happens before it (Vulkan 1.4, section 7.7.6).
    /// [`Surface::external_writes_done`] records nothing for such a surface and changes nothing.
    /// No keyed mutex is used, by rt or on
    /// the textures: each is made with
    /// `D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE`, not
    /// `D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX`, whose mutex the device that makes the texture and
    /// each device that opens it must acquire before rendering to it; the consumer orders the two
    /// APIs' work by its waits.
    ///
    /// **The consumer's precondition.** Direct3D 11's work that accesses a plane has completed
    /// before the consumer commits the command buffers that use it, and rt's command buffers that
    /// use a plane have completed before Direct3D 11 accesses it again. A plane nothing wrote has
    /// undefined contents, as a Metal texture nothing wrote does.
    ///
    /// The surface has no buffer: [`Surface::buffer`] is [`Gap::D3d11SurfaceBuffer`], as its
    /// planes lie in memories of their own.
    ///
    /// Err: [`Refusal::SurfacePlanes`] for no plane or more than four; what
    /// [`Buffer::new_texture`](crate::Buffer::new_texture) refuses of a plane's descriptor, and of
    /// it with the image's format; [`Refusal::TextureViewFormat`] where the image's format and
    /// the descriptor's differ in their texel's bytes or Metal's view class; [`Limit::NoImport`]
    /// of [`ImportHandle::D3d11Texture`] where the device does not enable
    /// `VK_KHR_external_memory_win32` or its optimal images of the plane's formats and usage do
    /// not import the handle (`vkGetPhysicalDeviceImageFormatProperties2`: the handle not
    /// importable, or not among the image's compatible handle types); [`Gap::SurfaceUsage`]
    /// for a usage the descriptor asks that the texture's bind flags do not give or the import
    /// does not offer (`ShaderWrite` on a texture made without `D3D11_BIND_UNORDERED_ACCESS`);
    /// [`Limit::TextureSize`] where a plane's extent is past the `maxExtent` the image format
    /// query answers of its image with the Direct3D 11 handle type
    /// (`VkPhysicalDeviceExternalImageFormatInfo`), which can be less than the query's without
    /// it; [`Limit::ImportType`]
    /// where the handle's properties and the image's requirements share no memory type;
    /// [`Limit::MemoryAllocations`]; [`Error::Vulkan`] where the handle's properties, the image,
    /// its import or its binding fail; what the texture's index takes; [`Error::Quiesced`].
    pub fn import_d3d11_surface(&self, planes: &[D3d11Plane<'_>]) -> Result<Surface, Error> {
        let core = self.core();
        if core.closed() {
            return Err(Error::Quiesced);
        }
        if planes.is_empty() || planes.len() > MAX_PLANES {
            return Err(Error::Refused(Refusal::SurfacePlanes {
                planes: planes.len(),
                pitch_multiple: 1,
                start_multiple: 1,
            }));
        }
        let handle = ImportHandle::D3d11Texture;
        if core.exports.win32().is_none() {
            return Err(Error::Limit(Limit::NoImport { handle }));
        }
        // Every plane's usage and list, before any plane is made.
        let forms = (planes.iter())
            .map(|plane| self.d3d11_plane_form(core, plane))
            .collect::<Result<Vec<_>, Error>>()?;
        let unit = HeapId::unit(core);
        // A plane's error drops the textures made before it, which frees their images.
        let textures = (planes.iter().zip(forms))
            .map(|(plane, (usage, list))| {
                self.d3d11_plane_texture(plane, usage, list, Arc::clone(&unit))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        Ok(Surface::imported(self.clone(), textures))
    }

    /// One plane's image usage and the formats it lists, which the plane's bind flags and
    /// descriptor give ([`Device::import_d3d11_surface`]), its extent within what the import
    /// query answers of that image.
    pub(crate) fn d3d11_plane_form(
        &self,
        core: &Arc<Core>,
        plane: &D3d11Plane<'_>,
    ) -> Result<(vk::ImageUsageFlags, Vec<vk::Format>), Error> {
        let handle = ImportHandle::D3d11Texture;
        let d = &plane.descriptor;
        let plan = self.plane_plan(d)?;
        let mut own = *d;
        own.pixel_format = plane.image_format;
        let image_plan = self.plane_plan(&own)?;
        let same_class = (plane.image_format == d.pixel_format)
            || formats::views_with_usage(plane.image_format, d.pixel_format);
        if image_plan.texel != plan.texel || !same_class {
            return Err(Error::Refused(Refusal::TextureViewFormat {
                texture: plane.image_format,
                view: d.pixel_format,
            }));
        }
        let (format, view) = (image_plan.format, plan.format);
        // The image's own format and the descriptor's, where they differ: the list the usage is
        // decided with.
        let pair: Vec<vk::Format> = match format == view {
            true => Vec::new(),
            false => vec![format, view],
        };
        // With the descriptor's sRGB sibling, which a guest may view the plane through, where the
        // device holds it as a view of the plane's texture (`R8Unorm_sRGB` of an 8-bit luma).
        let sibling = (formats::srgb_sibling(d.pixel_format))
            .and_then(|sibling| {
                let mut viewed = *d;
                viewed.pixel_format = sibling;
                self.plane_plan(&viewed).ok()
            })
            .map(|sibling| sibling.format)
            .filter(|sibling| plan.view_formats.contains(sibling));
        let siblings = sibling.map(|sibling| {
            let mut siblings = vec![format];
            for listed in [view, sibling] {
                if !siblings.contains(&listed) {
                    siblings.push(listed);
                }
            }
            siblings
        });
        let (instance, physical) = (core.instance.vk(), core.physical);
        let mut view_features = vk::FormatProperties2::default();
        // SAFETY: `physical` is `instance`'s.
        unsafe {
            instance.get_physical_device_format_properties2(physical, view, &mut view_features)
        };
        let held = view_features.format_properties.optimal_tiling_features;
        let holds = |bit: vk::ImageUsageFlags| {
            let feature = match bit {
                vk::ImageUsageFlags::SAMPLED => vk::FormatFeatureFlags::SAMPLED_IMAGE,
                vk::ImageUsageFlags::COLOR_ATTACHMENT => vk::FormatFeatureFlags::COLOR_ATTACHMENT,
                vk::ImageUsageFlags::TRANSFER_SRC => vk::FormatFeatureFlags::TRANSFER_SRC,
                vk::ImageUsageFlags::TRANSFER_DST => vk::FormatFeatureFlags::TRANSFER_DST,
                vk::ImageUsageFlags::STORAGE => vk::FormatFeatureFlags::STORAGE_IMAGE,
                _ => return false,
            };
            held.contains(feature)
        };
        let imports = |usage: vk::ImageUsageFlags, list: &[vk::Format]| {
            (import_query(core, format, usage, list)).is_ok_and(|(external, _)| takes(&external))
        };
        // The usage the texture's bind flags give, no other.
        let wanted = bound_usage(plane.bind_flags);
        let usage = (0..32)
            .map(|bit| vk::ImageUsageFlags::from_raw(1u32 << bit))
            .filter(|&bit| wanted.contains(bit) && holds(bit) && imports(bit, &pair))
            .fold(vk::ImageUsageFlags::empty(), |all, bit| all | bit);
        if usage.is_empty() || !imports(usage, &pair) {
            return Err(Error::Limit(Limit::NoImport { handle }));
        }
        // No feedback usage, which Direct3D 11's description has no counterpart for: a draw
        // reads the plane as an attachment of its own pass through its shadow
        // (`Device::surface_texture`).
        let missing = plan.usage & !usage;
        if !missing.is_empty() {
            return Err(Error::Unsupported(Gap::SurfaceUsage {
                pixel_format: d.pixel_format,
                missing: missing.as_raw(),
            }));
        }
        // The sRGB sibling where the import takes it with the usage; else the pair, and a view of
        // a format the pair does not list is refused at the view
        // (`TextureViewKind::SurfacePixelFormat`).
        let list = match siblings {
            Some(siblings) if imports(usage, &siblings) => siblings,
            _ => pair,
        };
        // The plane's extent within what the query answers of its image with the handle, which
        // can be less than the plain query's that `plane_plan` checked
        // (`VUID-VkImageCreateInfo-extent-02252`: its limit is the query's with the image's
        // external memory handle type).
        let (_, made) = (import_query(core, format, usage, &list))
            .map_err(|_| Error::Limit(Limit::NoImport { handle }))?;
        plane_within(d, &made)?;
        Ok((usage, list))
    }

    /// One plane's texture under its descriptor, at its index: an optimal image of the plane's
    /// `image_format` and `usage`, mutable over `list` where it is not empty, imported from the
    /// plane's handle and bound, in the general layout. It takes `unit`'s id in the hazard sets
    /// (the surface's). [`Device::import_d3d11_surface`] calls it with what
    /// `d3d11_plane_form` gives; a test calls it with other values.
    ///
    /// Err: what [`Device::plane_plan`] refuses of the descriptor with the image's format;
    /// [`Limit::NoImport`] where the device does not enable `VK_KHR_external_memory_win32`;
    /// [`Limit::ImportType`]; [`Limit::MemoryAllocations`]; [`Error::Vulkan`]; what
    /// [`Device::surface_texture`] refuses.
    pub(crate) fn d3d11_plane_texture(
        &self,
        plane: &D3d11Plane<'_>,
        usage: vk::ImageUsageFlags,
        list: Vec<vk::Format>,
        unit: Arc<HeapId>,
    ) -> Result<Texture, Error> {
        let handle = ImportHandle::D3d11Texture;
        let core = self.core();
        let Some(win32) = core.exports.win32() else {
            return Err(Error::Limit(Limit::NoImport { handle }));
        };
        let d = &plane.descriptor;
        let mut own = *d;
        own.pixel_format = plane.image_format;
        let format = self.plane_plan(&own)?.format;
        let device = &core.device;
        let mut external = vk::ExternalMemoryImageCreateInfo::default().handle_types(HANDLE);
        let mut listed = vk::ImageFormatListCreateInfo::default().view_formats(&list);
        let mut info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: d.width,
                height: d.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            // An external image is made undefined (`VUID-VkImageCreateInfo-pNext-01443`), a
            // placeholder: each acquire takes it from the general layout, Direct3D 11's
            // (sections 12.5.2 and 12.10.1, `Image::handed`).
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut external);
        if !list.is_empty() {
            info = info
                .flags(vk::ImageCreateFlags::MUTABLE_FORMAT)
                .push_next(&mut listed);
        }
        // SAFETY: the query accepted such an image for the handle; the extension is enabled.
        let image =
            unsafe { device.create_image(&info, None) }.map_err(Error::vulkan("vkCreateImage"))?;
        let destroy = || {
            // SAFETY: nothing uses the image, bound to nothing that outlives it.
            unsafe { device.destroy_image(image, None) };
        };
        // SAFETY: the image is the device's.
        let needs = unsafe { device.get_image_memory_requirements(image) };
        let raw = plane.handle.as_raw_handle() as vk::HANDLE;
        let mut properties = vk::MemoryWin32HandlePropertiesKHR::default();
        // SAFETY: the extension is enabled; the handle is the consumer's live NT handle of a
        // Direct3D 11 texture, borrowed for the call.
        let types =
            unsafe { win32.get_memory_win32_handle_properties(HANDLE, raw, &mut properties) };
        if let Err(result) = types {
            destroy();
            return Err(Error::vulkan("vkGetMemoryWin32HandlePropertiesKHR")(result));
        }
        let bits = properties.memory_type_bits & needs.memory_type_bits;
        let index = match (bits, bits & core.device_local) {
            (0, _) => {
                destroy();
                return Err(Error::Limit(Limit::ImportType {
                    handle,
                    offered: properties.memory_type_bits,
                    listed: needs.memory_type_bits,
                }));
            }
            (bits, 0) => bits.trailing_zeros(),
            (_, local) => local.trailing_zeros(),
        };
        let mut import = vk::ImportMemoryWin32HandleInfoKHR::default()
            .handle_type(HANDLE)
            .handle(raw);
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
        // The size of a Direct3D 11 texture's import is the system's (`allocationSize is
        // ignored`); the requirement's is named.
        let allocate = vk::MemoryAllocateInfo::default()
            .allocation_size(needs.size)
            .memory_type_index(index)
            .push_next(&mut import)
            .push_next(&mut dedicated);
        // SAFETY: an import of the handle, dedicated to the image, of a type both list.
        let memory = match unsafe {
            memory::allocate(
                device,
                &core.counters,
                core.max_allocations,
                &allocate,
                None,
            )
        } {
            Ok(memory) => memory,
            Err(error) => {
                destroy();
                return Err(error);
            }
        };
        core.counters.surface_imported(needs.size);
        // SAFETY: the memory is the image's dedicated import, of a type its requirements list.
        if let Err(result) = unsafe { device.bind_image_memory(image, memory, 0) } {
            destroy();
            // SAFETY: the image bound to nothing is destroyed.
            unsafe { device.free_memory(memory, None) };
            core.counters.fall(Gauge::Blocks);
            core.counters.surface_import_freed(needs.size);
            return Err(Error::vulkan("vkBindImageMemory")(result));
        }
        let made = SurfaceImage {
            image,
            backing: Backing::Import(memory, needs.size),
            bytes: needs.size,
            usage,
            format,
            view_formats: list,
            block: None,
            d3d11: true,
            family: vk::QUEUE_FAMILY_EXTERNAL,
            linear_attachment: false,
            laid: None,
        };
        self.surface_texture(d, plane.index, made, unit, None)
    }
}

/// Whether an image whose import query answers `external` imports a Direct3D 11 texture's handle:
/// the handle is importable, and among the handle types the image may be made with
/// (`compatibleHandleTypes`, which `VUID-VkImageCreateInfo-pNext-00990` asks of the handle types
/// the image is made with).
fn takes(external: &vk::ExternalMemoryProperties) -> bool {
    (external.external_memory_features).contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
        && (external.compatible_handle_types).contains(HANDLE)
}

/// What `vkGetPhysicalDeviceImageFormatProperties2` answers of an optimal 2D image of `format`
/// and `usage` imported from a Direct3D 11 texture, mutable and listing `list` where it is not
/// empty: the handle's external memory properties (its features and the compatible handle types)
/// and the image's properties with the handle (its `maxExtent` the limit of such an image's
/// extent, `VUID-VkImageCreateInfo-extent-02252`), or the query's error.
pub(crate) fn import_query(
    core: &Core,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
    list: &[vk::Format],
) -> Result<(vk::ExternalMemoryProperties, vk::ImageFormatProperties), vk::Result> {
    let (instance, physical) = (core.instance.vk(), core.physical);
    let mut external = vk::PhysicalDeviceExternalImageFormatInfo::default().handle_type(HANDLE);
    let mut listed = vk::ImageFormatListCreateInfo::default().view_formats(list);
    let mut info = vk::PhysicalDeviceImageFormatInfo2::default()
        .format(format)
        .ty(vk::ImageType::TYPE_2D)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .push_next(&mut external);
    if !list.is_empty() {
        info = info
            .flags(vk::ImageCreateFlags::MUTABLE_FORMAT)
            .push_next(&mut listed);
    }
    let mut external_out = vk::ExternalImageFormatProperties::default();
    let mut out = vk::ImageFormatProperties2::default().push_next(&mut external_out);
    // SAFETY: `physical` is `instance`'s, and the handle's extension is enabled (the caller holds
    // the device's `VK_KHR_external_memory_win32`).
    unsafe { instance.get_physical_device_image_format_properties2(physical, &info, &mut out) }?;
    let properties = out.image_format_properties;
    Ok((external_out.external_memory_properties, properties))
}
