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
/// x 2 luma texels of a 4:2:0 format and for each luma texel of a 4:4:4 one
/// (`ChromaSubsampling::halved`). `YCBCR10_420_2P` and `RGB10_420_2P` use `R16Unorm` and
/// `RG16Unorm`, each code in the high 10 bits of a 16-bit word. `R8Unorm` and `RG8Unorm` hold
/// a byte per code for
/// `YCBCR8_420_2P`, `RGB8_420_2P`, `RGB8_444_2P` and `YCBCR8_444_2P`. An `_sRGB` twin
/// (`YCBCR8_420_2P_sRGB`, `YCBCR8_444_2P_sRGB`, `YCBCR10_420_2P_sRGB`) is held as its base format
/// is, its texels read through the sRGB curve by a function lowered under
/// `LoweringInputs::two_plane_srgb`. `None` for every other format.
pub fn plane_formats(pf: PixelFormat) -> Option<[PixelFormat; 2]> {
    let f = ycbcr_format(pf)?;
    match (f.bits, f.packed, f.subsampling, f.reads) {
        (
            10,
            false,
            ChromaSubsampling::Chroma420,
            YCbCrReads::Codes | YCbCrReads::Converted | YCbCrReads::Srgb,
        ) => Some([PixelFormat::R16Unorm, PixelFormat::RG16Unorm]),
        (
            8,
            false,
            ChromaSubsampling::Chroma420 | ChromaSubsampling::Chroma444,
            YCbCrReads::Codes | YCbCrReads::Converted | YCbCrReads::Srgb,
        ) => Some([PixelFormat::R8Unorm, PixelFormat::RG8Unorm]),
        _ => None,
    }
}

/// The storage choice of a slot a function writes a texture of `pf` through, held as its planes
/// ([`plane_formats`]) over a surface of `range` and `matrix` (`LoweringInputs::storage_images`):
/// `RGB8_444_2P`, `YCBCR8_444_2P` and its `_sRGB` twin, whose texels a kernel's write stores into both planes (an
/// Apple M3 Max, macOS 27.0.1). `None` for a 4:2:0 format, whose texels the write leaves as they
/// are there, and for every other format.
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
