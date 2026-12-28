//! What the device tests' extension-hiding driver shims share (`no_feedback_loop_icd`,
//! `no_unified_layouts_icd` and `gtx_10_icd`): the driver's `vkEnumerateDeviceExtensionProperties`
//! less each extension the including example's `shim::hidden` holds of and less those
//! `M2V_SHIM_HIDE` names, by commas, where it is set, so one shim is also the venue of a device
//! that lacks more. The example's `shim::wrapped` is this module's [`wrapped`], or calls it.

use ash::vk;
use std::ffi::{c_char, CStr};
use std::sync::OnceLock;

/// The driver's `vkEnumerateDeviceExtensionProperties`, which the wrapper calls.
static ENUMERATE: OnceLock<vk::PFN_vkEnumerateDeviceExtensionProperties> = OnceLock::new();

/// `vkEnumerateDeviceExtensionProperties` of the driver, less each the example's `shim::hidden`
/// holds of and `M2V_SHIM_HIDE`'s.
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
    let also = std::env::var("M2V_SHIM_HIDE").unwrap_or_default();
    all.retain(|e| {
        let name = e.extension_name_as_c_str();
        !name.is_ok_and(|name| {
            crate::shim::hidden(name) || also.split(',').any(|h| h.as_bytes() == name.to_bytes())
        })
    });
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
