//! A Vulkan driver for the loader, for tests alone: the driver whose library `M2V_SHIM_DRIVER`
//! names (lavapipe's, in CI), but for `VK_KHR_unified_image_layouts`, which its devices' extension
//! lists leave out. Every other entry point is the driver's own, and every object the driver's, so
//! a device made through it is the driver's device without unified image layouts: the venue of the
//! runtime's form for such a device (CI's lavapipe leg without unified layouts), each image in its
//! use's own layout with the moves between them, where the driver's own devices keep every image in
//! the general layout. With `M2V_SHIM_HIDE=VK_EXT_attachment_feedback_loop_layout` it is the venue
//! of a device without the attachment feedback loop either (a leg of its own).
//!
//! The loader takes it through a manifest whose `library_path` names this library
//! (`VK_DRIVER_FILES`). Linux alone, as CI's lavapipe image is; elsewhere the library is empty. The
//! driver's loading and the loader's entry points are `icd_shim`'s, which it shares with
//! `no_feedback_loop_icd` and `cached_types_incoherent_icd`, and its enumeration less the hidden
//! extension is `icd_shim/hide.rs`'s, which it shares with `no_feedback_loop_icd`.

#[cfg(target_os = "linux")]
mod icd_shim;

#[cfg(target_os = "linux")]
#[path = "icd_shim/hide.rs"]
mod hide;

#[cfg(target_os = "linux")]
mod shim {
    use std::ffi::CStr;

    /// The device extension the shim's devices do not list.
    const HIDDEN: [&CStr; 1] = [c"VK_KHR_unified_image_layouts"];

    /// Whether the shim's devices do not list the extension `name`.
    pub(crate) fn hidden(name: &CStr) -> bool {
        HIDDEN.contains(&name)
    }

    pub(crate) use crate::hide::wrapped;
}
