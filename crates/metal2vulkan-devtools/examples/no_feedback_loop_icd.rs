//! A Vulkan driver for the loader, for tests alone: the driver whose library `M2V_SHIM_DRIVER`
//! names (lavapipe's, in CI), but for `VK_EXT_attachment_feedback_loop_layout` and
//! `VK_EXT_image_drm_format_modifier`, which its devices' extension lists leave out. Every other
//! entry point is the driver's own, and every object the driver's, so a device made through it is
//! the driver's device without the attachment feedback loop and without format modifiers: the
//! venue of the runtime's forms for such a device (CI's lavapipe leg without the loop), every pass
//! through render pass objects and a dma-buf surface in the copy form for the missing modifier
//! (`SurfaceCopy::NoModifier`).
//!
//! The loader takes it through a manifest whose `library_path` names this library
//! (`VK_DRIVER_FILES`). Linux alone, as CI's lavapipe image is; elsewhere the library is empty. The
//! driver's loading and the loader's entry points are `icd_shim`'s, which it shares with
//! `cached_types_incoherent_icd`.

#[cfg(target_os = "linux")]
mod icd_shim;

#[cfg(target_os = "linux")]
mod shim {
    use ash::vk;
    use std::ffi::{c_char, CStr};
    use std::sync::OnceLock;

    /// The device extensions the shim's devices do not list.
    const HIDDEN: [&CStr; 2] = [
        ash::ext::attachment_feedback_loop_layout::NAME,
        ash::ext::image_drm_format_modifier::NAME,
    ];

    /// The driver's `vkEnumerateDeviceExtensionProperties`, which the wrapper calls.
    static ENUMERATE: OnceLock<vk::PFN_vkEnumerateDeviceExtensionProperties> = OnceLock::new();

    /// `vkEnumerateDeviceExtensionProperties` of the driver, less each of [`HIDDEN`].
    unsafe extern "system" fn enumerate_device_extension_properties(
        physical: vk::PhysicalDevice,
        layer: *const c_char,
        count: *mut u32,
        properties: *mut vk::ExtensionProperties,
    ) -> vk::Result {
        let enumerate = *ENUMERATE.get().expect("asked for through the shim");
        let mut listed = 0;
        // SAFETY: the loader's arguments, and a count to fill.
        let result = unsafe { enumerate(physical, layer, &mut listed, std::ptr::null_mut()) };
        if result != vk::Result::SUCCESS {
            return result;
        }
        let mut all = vec![vk::ExtensionProperties::default(); listed as usize];
        // SAFETY: as above, with room for `listed` properties.
        let result = unsafe { enumerate(physical, layer, &mut listed, all.as_mut_ptr()) };
        if result != vk::Result::SUCCESS && result != vk::Result::INCOMPLETE {
            return result;
        }
        all.truncate(listed as usize);
        all.retain(|e| !HIDDEN.iter().any(|&h| e.extension_name_as_c_str() == Ok(h)));
        // SAFETY: the loader's count, which it reads and writes.
        let room = unsafe { &mut *count };
        if properties.is_null() {
            *room = all.len() as u32;
            return vk::Result::SUCCESS;
        }
        let written = (*room as usize).min(all.len());
        // SAFETY: the loader's array holds `*count` properties.
        unsafe { std::ptr::copy_nonoverlapping(all.as_ptr(), properties, written) };
        *room = written as u32;
        match written < all.len() {
            true => vk::Result::INCOMPLETE,
            false => vk::Result::SUCCESS,
        }
    }

    /// The wrapper where `name` is the enumeration, after taking the driver's from `real`; else
    /// `real` itself.
    pub(crate) fn wrapped(
        name: &CStr,
        real: unsafe extern "system" fn(),
    ) -> unsafe extern "system" fn() {
        if name != c"vkEnumerateDeviceExtensionProperties" {
            return real;
        }
        // SAFETY: the driver's entry point of that name is of that type.
        let enumerate = unsafe {
            std::mem::transmute::<
                unsafe extern "system" fn(),
                vk::PFN_vkEnumerateDeviceExtensionProperties,
            >(real)
        };
        ENUMERATE.get_or_init(|| enumerate);
        // SAFETY: the wrapper is of that type.
        unsafe {
            std::mem::transmute::<
                vk::PFN_vkEnumerateDeviceExtensionProperties,
                unsafe extern "system" fn(),
            >(enumerate_device_extension_properties)
        }
    }
}
