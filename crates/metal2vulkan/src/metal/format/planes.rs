//! A two-plane YCbCr texture held as its planes: what a consumer states of the surface beside the
//! texture's descriptor, and the formats each plane's image takes.
//!
//! Metal makes a texture of a two-plane YCbCr format only over an IOSurface
//! (`newTextureWithDescriptor:iosurface:plane:`), and its texels read both of the surface's
//! planes, converted by the surface's range and matrix or, for the `RGB*_2P` formats, as the codes
//! themselves ([`ycbcr_format`]). Held as its planes, the texture is two images in the surface's
//! own bytes, one a plane: [`plane_formats`] names their formats, each code a texel of the plane's
//! format, and a function lowered for the texture reads its texels from them as Metal does.

use super::{ycbcr_format, ChromaSubsampling, YCbCrReads};
use crate::metal::PixelFormat;
use crate::pipeline::lower_inputs::{PlaneStore, StorageImageChoice, StorageImageClass};
use crate::pipeline::sym::SampledType;
use crate::vk;

/// The range of a YCbCr surface's codes, which the surface's pixel format names (CoreVideo's
/// OSType), not the texture's.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum YCbCrRange {
    /// Video range: luma codes 16 to 235 of 8 bits (64 to 940 of 10) span black to white
    /// (`420v`, `x420`).
    Video,
    /// Full range: luma codes 0 to 255 of 8 bits (0 to 1023 of 10) (`420f`, `xf20`).
    Full,
}

/// The YCbCr matrix of a surface's conversion: its `IOSurfaceYCbCrMatrix` as Metal reads it when
/// it makes the texture (none reads as BT.601).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum YCbCrMatrix {
    /// ITU-R BT.601 (`ITU_R_601_4`, or no matrix).
    Bt601,
    /// ITU-R BT.709 (`ITU_R_709_2`).
    Bt709,
    /// ITU-R BT.2020 (`ITU_R_2020`).
    Bt2020,
}

/// The formats of the images a texture of `pf` is held in, its luma plane's and then its chroma
/// plane's, each code a texel, a Cb and then a Cr code a chroma texel, one chroma texel for each 2
/// x 2 luma texels of a 4:2:0 format, for each 2 x 1 of a 4:2:2 one and for each luma texel of a
/// 4:4:4 one (`ChromaSubsampling::halved`). `R16Unorm` and `RG16Unorm`, each code in the high 10
/// bits of a 16-bit word, hold `YCBCR10_420_2P`, `YCBCR10_422_2P`, `YCBCR10_444_2P` and
/// `RGB10_420_2P`; `R8Unorm` and `RG8Unorm`, a byte a code, `YCBCR8_420_2P`, `YCBCR8_422_2P`,
/// `YCBCR8_444_2P`, `RGB8_420_2P` and `RGB8_444_2P`. An `_sRGB` twin of a `YCBCR` one is held as
/// its base format is, its texels read through the sRGB curve by a function lowered under
/// `LoweringInputs::two_plane_srgb`. `None` for every other format, the code formats of the
/// other layouts (`RGB8_422_2P`, `RGB10_422_2P`, `RGB10_444_2P`) and the packed ones among them.
pub fn plane_formats(pf: PixelFormat) -> Option<[PixelFormat; 2]> {
    let f = ycbcr_format(pf)?;
    let held = match f.reads {
        YCbCrReads::Converted | YCbCrReads::Srgb => true,
        YCbCrReads::Codes => matches!(
            (f.bits, f.subsampling),
            (8 | 10, ChromaSubsampling::Chroma420) | (8, ChromaSubsampling::Chroma444)
        ),
        _ => false,
    };
    match f.bits {
        10 if held && !f.packed => Some([PixelFormat::R16Unorm, PixelFormat::RG16Unorm]),
        8 if held && !f.packed => Some([PixelFormat::R8Unorm, PixelFormat::RG8Unorm]),
        _ => None,
    }
}

/// The storage choice of a slot a function writes a texture of `pf` through, held as its planes
/// ([`plane_formats`]) over a surface of `range` and `matrix` (`LoweringInputs::storage_images`):
/// `RGB8_444_2P`, `YCBCR8_444_2P` and its `_sRGB` twin, whose texels a kernel's write stores into both planes (an
/// Apple M3 Max, macOS 27.0.1). `None` for a 4:2:0 format, whose texels the write leaves as they
/// are there, for a 4:2:2 or 10-bit 4:4:4 one, whose write is not built, and for every other
/// format.
pub fn plane_store_choice(
    pf: PixelFormat,
    (range, matrix): (YCbCrRange, YCbCrMatrix),
) -> Option<StorageImageChoice> {
    let f = ycbcr_format(pf)?;
    let store = match (f.bits, f.packed, f.subsampling, f.reads) {
        (8, false, ChromaSubsampling::Chroma444, YCbCrReads::Codes) => PlaneStore::Codes,
        (8, false, ChromaSubsampling::Chroma444, YCbCrReads::Converted) => {
            PlaneStore::Converted(range, matrix)
        }
        (8, false, ChromaSubsampling::Chroma444, YCbCrReads::Srgb) => {
            PlaneStore::Encoded(range, matrix)
        }
        _ => return None,
    };
    let mut choice =
        StorageImageChoice::new(vk::Format::UNDEFINED, StorageImageClass::Planes(store));
    choice.numeric = Some(SampledType::Float);
    Some(choice)
}
