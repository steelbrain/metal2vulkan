//! How the formats whose blocks a kernel of the runtime's unpacks are decoded, for the tests of
//! these kernels (`super::astc_unpack`) and of the textures they fill (`super::unpacked_textures`,
//! `super::unpacked_shapes`).

use crate::PixelFormat;
use metal2vulkan::bind::{AstcDecode, EtcDecode};
use metal2vulkan::metal::format::srgb_raw_twin;
use metal2vulkan::pipeline::OwnKernel;

/// How a format's blocks are decoded.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Coded {
    Astc(AstcDecode),
    Etc(EtcDecode),
}

impl Coded {
    /// That of every format a kernel unpacks.
    pub(crate) fn of(format: PixelFormat) -> Option<Coded> {
        match AstcDecode::of(format) {
            Some(decode) => (!decode.hdr).then_some(Coded::Astc(decode)),
            None => EtcDecode::of(format).map(Coded::Etc),
        }
    }

    pub(crate) fn kernel(self) -> OwnKernel {
        match self {
            Coded::Astc(_) => OwnKernel::AstcUnpack,
            Coded::Etc(decode) => OwnKernel::EtcUnpack(decode),
        }
    }

    /// The texels of a block, across and down.
    pub(crate) fn block_extent(self) -> [u32; 2] {
        match self {
            Coded::Astc(decode) => decode.block_extent(),
            Coded::Etc(_) => [4, 4],
        }
    }

    /// The bytes of a block.
    pub(crate) fn block_bytes(self) -> u32 {
        match self {
            Coded::Astc(_) => AstcDecode::BLOCK_BYTES,
            Coded::Etc(decode) => decode.block_bytes(),
        }
    }

    /// The bytes of a texel the kernel writes.
    pub(crate) fn texel_bytes(self) -> u32 {
        match self {
            Coded::Astc(_) => 4,
            Coded::Etc(decode) => decode.unpacked_bytes(),
        }
    }

    pub(crate) fn unpacked(self, blocks: &[u8], size: [u32; 3]) -> Vec<u8> {
        match self {
            Coded::Astc(decode) => decode.unpacked(blocks, size),
            Coded::Etc(decode) => decode.unpacked(blocks, size),
        }
    }
}

/// The plain format whose texels are those `format`'s blocks unpack to.
pub(crate) fn codes(format: PixelFormat) -> PixelFormat {
    match format {
        PixelFormat::EACR11Unorm => PixelFormat::R16Unorm,
        PixelFormat::EACR11Snorm => PixelFormat::R16Snorm,
        PixelFormat::EACRG11Unorm => PixelFormat::RG16Unorm,
        PixelFormat::EACRG11Snorm => PixelFormat::RG16Snorm,
        _ => match (Coded::of(format), srgb_raw_twin(format)) {
            (Some(Coded::Astc(AstcDecode { srgb: true, .. })), _) | (_, Some(_)) => {
                PixelFormat::RGBA8UnormSRGB
            }
            _ => PixelFormat::RGBA8Unorm,
        },
    }
}
