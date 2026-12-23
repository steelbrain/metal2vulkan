//! The formats into which Vulkan's logic operation may store another code than Metal's.

use super::*;

/// Vulkan's `logicOp`, which operates on a channel's stored codes and stores its result as it is,
/// may store another code than Metal's operation into the 10-bit unorm formats, whose codes Metal
/// widens, and the signed normalized ones, whose lowest code Metal reads and stores as the code
/// above it; into every other format the two take the same codes.
#[test]
fn vulkan_s_operation_differs_on_10_bit_and_signed_codes_alone() {
    for pf in [
        PixelFormat::RGB10A2Unorm,
        PixelFormat::BGR10A2Unorm,
        PixelFormat::R8Snorm,
        PixelFormat::RG8Snorm,
        PixelFormat::RGBA8Snorm,
        PixelFormat::R16Snorm,
        PixelFormat::RG16Snorm,
        PixelFormat::RGBA16Snorm,
    ] {
        assert!(vulkan_differs(pf), "{pf:?}");
    }
    for pf in [
        PixelFormat::RGBA8Unorm,
        PixelFormat::R8Unorm,
        PixelFormat::RGBA16Unorm,
        PixelFormat::RGBA8Uint,
        PixelFormat::RGBA8Sint,
        PixelFormat::R32Sint,
        PixelFormat::RGB10A2Uint,
        PixelFormat::B5G6R5Unorm,
        PixelFormat::RGBA8UnormSRGB,
        PixelFormat::RGBA16Float,
    ] {
        assert!(!vulkan_differs(pf), "{pf:?}");
    }
}
