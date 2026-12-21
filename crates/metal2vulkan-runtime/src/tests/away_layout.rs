//! Whether a render target's first barrier in a pass may move it from
//! `VK_IMAGE_LAYOUT_UNDEFINED` (`crate::render_encoder`): only where every aspect it has loads
//! with `CLEAR` or `DONT_CARE` over its whole extent and it is neither 3D nor YCbCr; a depth and
//! stencil image needs both aspects' loads so.

use crate::render_encoder::subresource_overwritten_on_away;
use ash::vk;

#[test]
fn uses_undefined_only_when_every_present_aspect_discards_full_2d_extent() {
    let color = vk::ImageAspectFlags::COLOR;
    let depth = vk::ImageAspectFlags::DEPTH;
    let stencil = vk::ImageAspectFlags::STENCIL;
    let ds = depth | stencil;
    let clear = vk::AttachmentLoadOp::CLEAR;
    let dont_care = vk::AttachmentLoadOp::DONT_CARE;
    let load = vk::AttachmentLoadOp::LOAD;

    // Color Clear and DontCare over full extent allow UNDEFINED; Load or partial/3D/YCbCr do not.
    assert!(subresource_overwritten_on_away(
        false, false, true, color, clear, None, None
    ));
    assert!(subresource_overwritten_on_away(
        false, false, true, color, dont_care, None, None
    ));
    assert!(!subresource_overwritten_on_away(
        false, false, true, color, load, None, None
    ));
    assert!(!subresource_overwritten_on_away(
        true, false, true, color, clear, None, None
    ));
    assert!(!subresource_overwritten_on_away(
        false, true, true, color, clear, None, None
    ));
    assert!(!subresource_overwritten_on_away(
        false, false, false, color, clear, None, None
    ));

    // Depth-only and stencil-only Clear/DontCare allow UNDEFINED; Load preserves contents.
    assert!(subresource_overwritten_on_away(
        false,
        false,
        true,
        depth,
        clear,
        Some(clear),
        None
    ));
    assert!(subresource_overwritten_on_away(
        false,
        false,
        true,
        stencil,
        dont_care,
        None,
        Some(dont_care)
    ));
    assert!(!subresource_overwritten_on_away(
        false,
        false,
        true,
        depth,
        load,
        Some(load),
        None
    ));

    // Combined D24S8/D32S8 requires BOTH depth and stencil to be CLEAR or DONT_CARE.
    assert!(subresource_overwritten_on_away(
        false,
        false,
        true,
        ds,
        clear,
        Some(clear),
        Some(dont_care)
    ));
    assert!(!subresource_overwritten_on_away(
        false,
        false,
        true,
        ds,
        clear,
        Some(clear),
        None
    ));
    assert!(!subresource_overwritten_on_away(
        false,
        false,
        true,
        ds,
        clear,
        Some(clear),
        Some(load)
    ));
    assert!(!subresource_overwritten_on_away(
        false,
        false,
        true,
        ds,
        clear,
        None,
        Some(clear)
    ));
}
