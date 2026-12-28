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
//! `cached_types_incoherent_icd` and `no_unified_layouts_icd`, and its enumeration less the hidden
//! extensions is `icd_shim/hide.rs`'s, which it shares with `no_unified_layouts_icd`.

#[cfg(target_os = "linux")]
mod icd_shim;

#[cfg(target_os = "linux")]
#[path = "icd_shim/hide.rs"]
mod hide;

#[cfg(target_os = "linux")]
mod shim {
    use std::ffi::CStr;

    /// The device extensions the shim's devices do not list.
    const HIDDEN: [&CStr; 2] = [
        ash::ext::attachment_feedback_loop_layout::NAME,
        ash::ext::image_drm_format_modifier::NAME,
    ];

    /// Whether the shim's devices do not list the extension `name`.
    pub(crate) fn hidden(name: &CStr) -> bool {
        HIDDEN.contains(&name)
    }

    pub(crate) use crate::hide::wrapped;
}
