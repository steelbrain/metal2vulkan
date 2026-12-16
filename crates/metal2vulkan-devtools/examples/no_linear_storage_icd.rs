//! A Vulkan driver for the loader, for tests alone: the driver whose library `M2V_SHIM_DRIVER`
//! names (lavapipe's, in CI), but for the linear tiling of the planes of the converted two-plane
//! YCbCr formats, `R8_UNORM`, `R8G8_UNORM`, `R16_UNORM` and `R16G16_UNORM`, which
//! `vkGetPhysicalDeviceFormatProperties`, `vkGetPhysicalDeviceFormatProperties2` and its KHR alias
//! answer without the storage image feature and, in `VkFormatProperties3`, without its reads and
//! writes without a format. Every other entry point is the driver's own, and every object the
//! driver's, so a device made through it is the driver's device whose linear images of those
//! formats hold no storage: the venue of a converted texture of render-target usage made with
//! planes the store cannot write (the runtime README's known gaps of textures,
//! `YCbCrPlanesGap::LinearStorage`), where the driver's own device writes its planes in place.
//!
//! It changes only what the device answers: the runtime, which reads the features, makes no
//! linear image of those formats with the storage usage through it. Their optimal tiling keeps
//! every feature.
//!
//! The loader takes it through a manifest whose `library_path` names this library
//! (`VK_DRIVER_FILES`). Linux alone, as CI's lavapipe image is; elsewhere the library is empty.
//! The driver's loading and the loader's entry points are `icd_shim`'s, which it shares with
//! `no_feedback_loop_icd`, `no_unified_layouts_icd` and `cached_types_incoherent_icd`.

#[cfg(target_os = "linux")]
mod icd_shim;

#[cfg(target_os = "linux")]
mod shim {
    use ash::vk;
    use std::ffi::CStr;
    use std::sync::OnceLock;

    /// The driver's `vkGetPhysicalDeviceFormatProperties`, which its wrapper calls.
    static FORMAT: OnceLock<vk::PFN_vkGetPhysicalDeviceFormatProperties> = OnceLock::new();

    /// The driver's `vkGetPhysicalDeviceFormatProperties2`, or its KHR alias, which their wrapper
    /// calls.
    static FORMAT2: OnceLock<vk::PFN_vkGetPhysicalDeviceFormatProperties2> = OnceLock::new();

    /// The converted formats' plane formats, whose linear tiling the shim answers without storage.
    const PLANES: [vk::Format; 4] = [
        vk::Format::R8_UNORM,
        vk::Format::R8G8_UNORM,
        vk::Format::R16_UNORM,
        vk::Format::R16G16_UNORM,
    ];

    /// The features of [`PLANES`]' linear tiling the shim takes away.
    const TAKEN: vk::FormatFeatureFlags2 = vk::FormatFeatureFlags2::from_raw(
        vk::FormatFeatureFlags2::STORAGE_IMAGE.as_raw()
            | vk::FormatFeatureFlags2::STORAGE_READ_WITHOUT_FORMAT.as_raw()
            | vk::FormatFeatureFlags2::STORAGE_WRITE_WITHOUT_FORMAT.as_raw(),
    );

    /// `properties` of `format` without the storage image feature in its linear tiling, where
    /// `format` is one of [`PLANES`].
    fn linear_storage_taken(format: vk::Format, properties: &mut vk::FormatProperties) {
        if PLANES.contains(&format) {
            properties.linear_tiling_features &= !vk::FormatFeatureFlags::STORAGE_IMAGE;
        }
    }

    /// `vkGetPhysicalDeviceFormatProperties` of the driver, through [`linear_storage_taken`].
    unsafe extern "system" fn format_properties(
        physical: vk::PhysicalDevice,
        format: vk::Format,
        properties: *mut vk::FormatProperties,
    ) {
        let query = *FORMAT.get().expect("asked for through the shim");
        // SAFETY: the loader's arguments.
        unsafe { query(physical, format, properties) };
        // SAFETY: the loader's structure, which the driver filled.
        linear_storage_taken(format, unsafe { &mut *properties });
    }

    /// `vkGetPhysicalDeviceFormatProperties2` of the driver, its format properties through
    /// [`linear_storage_taken`] and a `VkFormatProperties3` in its chain without [`TAKEN`] in its
    /// linear tiling's features, the rest of its chain the driver's.
    unsafe extern "system" fn format_properties2(
        physical: vk::PhysicalDevice,
        format: vk::Format,
        properties: *mut vk::FormatProperties2<'_>,
    ) {
        let query = *FORMAT2.get().expect("asked for through the shim");
        // SAFETY: the loader's arguments.
        unsafe { query(physical, format, properties) };
        // SAFETY: the loader's structure, which the driver filled.
        let properties = unsafe { &mut *properties };
        linear_storage_taken(format, &mut properties.format_properties);
        if !PLANES.contains(&format) {
            return;
        }
        let mut next = properties.p_next.cast::<vk::BaseOutStructure<'_>>();
        while !next.is_null() {
            // SAFETY: each link of the loader's chain is a Vulkan output structure, which starts
            // with its type and its next link.
            let (s_type, after) = unsafe { ((*next).s_type, (*next).p_next) };
            if s_type == vk::StructureType::FORMAT_PROPERTIES_3 {
                // SAFETY: a link of that type is a `VkFormatProperties3`, which nothing else
                // borrows.
                let three = unsafe { &mut *next.cast::<vk::FormatProperties3<'_>>() };
                three.linear_tiling_features &= !TAKEN;
            }
            next = after;
        }
    }

    /// The wrapper where `name` is one of the format properties queries, after taking the
    /// driver's from `real`; else `real` itself.
    pub(crate) fn wrapped(
        name: &CStr,
        real: unsafe extern "system" fn(),
    ) -> unsafe extern "system" fn() {
        type Untyped = unsafe extern "system" fn();
        type Format = vk::PFN_vkGetPhysicalDeviceFormatProperties;
        type Format2 = vk::PFN_vkGetPhysicalDeviceFormatProperties2;
        match name.to_bytes() {
            b"vkGetPhysicalDeviceFormatProperties" => {
                // SAFETY: the driver's entry point of that name is of that type.
                FORMAT.get_or_init(|| unsafe { std::mem::transmute::<Untyped, Format>(real) });
                // SAFETY: the wrapper is of that type.
                unsafe { std::mem::transmute::<Format, Untyped>(format_properties) }
            }
            b"vkGetPhysicalDeviceFormatProperties2"
            | b"vkGetPhysicalDeviceFormatProperties2KHR" => {
                // SAFETY: the driver's entry point of either name is of that type, the KHR one
                // an alias of the other.
                FORMAT2.get_or_init(|| unsafe { std::mem::transmute::<Untyped, Format2>(real) });
                // SAFETY: the wrapper is of that type.
                unsafe { std::mem::transmute::<Format2, Untyped>(format_properties2) }
            }
            _ => real,
        }
    }
}
