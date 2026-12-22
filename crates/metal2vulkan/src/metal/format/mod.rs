//! Pixel-format mapping: `MTLPixelFormat` → Vulkan image formats, storage-image choices, and
//! texture view types.
//!
//! Each Metal pixel format has a fixed, ordered list of **candidate** representations, chosen from
//! its bit layout alone (never from a device name). [`vk_format`] returns the first candidate that
//! is valid for every requested [`FormatUsage`] and that the profile's format tables support, and
//! otherwise a typed refusal naming what each candidate lacks. Every candidate is exact for the
//! usages it admits, except [`FormatEmulation::DepthWidened`], which the mapping reports so the
//! caller can decide.
//!
//! The Metal packed formats are named from the least significant bit (`B5G6R5Unorm` holds blue in
//! bits 0–4); Vulkan packed formats are named from the most significant bit. The table below pairs
//! them by layout (`B5G6R5Unorm` ↔ `R5G6B5_UNORM_PACK16`).
//!
//! A candidate whose Vulkan format enum value a core version or an extension defines (`A8_UNORM`,
//! the ASTC HDR and PVRTC blocks) is usable only where the profile exposes the value
//! ([`vk::Format::exposure`]): `Device::from_queries` keeps only exposed formats in the profile's
//! tables, and a refusal names the version or extension that would expose it.

use std::collections::BTreeSet;
use std::sync::OnceLock;

use crate::bind::neutral::numeric_type;
use crate::device::enables::format_exposure_gap;
use crate::device::requirements::{FormatUsage, VkFeature};
use crate::device::DeviceProfile;
use crate::error::{Capability, DescriptorError, Error, Feature, Unsupported};
use crate::metal::{PixelFormat, TextureSwizzleChannels, TextureType, TextureUsage};
use crate::pipeline::lower_inputs::{
    AliasView, ChannelWrite, StorageImageChoice, StorageImageClass,
};
use crate::pipeline::sym::SampledType;
use crate::vk;

pub(crate) mod extended_srgb;
mod footprint;
mod packed_codes;
pub(crate) mod padded_srgb;
mod planes;
mod texel_words;
mod word;
pub use footprint::{footprint, Footprint};
pub(crate) use packed_codes::packed_codes;
pub use planes::{plane_formats, YCbCrMatrix, YCbCrRange};
pub use texel_words::{
    required_storage_texel_buffer, texel_buffer_form, texel_buffer_read_write, texel_buffer_words,
    texel_words, word_format, FieldKind, TexelBufferForm, TexelField, TexelWords, WordLayout,
    WORD_FORMATS,
};
pub(crate) use texel_words::{texel_buffer_word_codes, WordCodes};
pub use word::{WordAttachment, WordField};

/// How a Metal pixel format is represented on a device, for a set of usages.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FormatMapping {
    /// The format of the Vulkan image (and of its views).
    pub format: vk::Format,
    /// The view's component mapping that presents Metal's channels (identity unless
    /// [`FormatEmulation::SwizzledView`] or [`FormatEmulation::AlphaInRed`]). Texture swizzles
    /// the guest requests compose on top.
    pub components: vk::ComponentMapping,
    /// The aspects the Metal format has (a sampled view selects one of them).
    pub aspects: vk::ImageAspectFlags,
    pub emulation: FormatEmulation,
}

impl FormatMapping {
    /// A direct mapping: the image is `format` itself, viewed with the identity component
    /// mapping, with the aspects `aspects` ([`FormatEmulation::Direct`]). For an image the
    /// consumer makes in a format it chose rather than a Metal pixel format's, such as a stand-in
    /// attachment or a scratch image.
    pub fn direct(format: vk::Format, aspects: vk::ImageAspectFlags) -> FormatMapping {
        FormatMapping {
            format,
            components: vk::ComponentMapping::IDENTITY,
            aspects,
            emulation: FormatEmulation::Direct,
        }
    }
}

/// How a candidate differs from a direct one-to-one Vulkan format.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FormatEmulation {
    /// The Vulkan format has exactly the Metal format's layout and numeric format.
    Direct,
    /// The bytes are read through a Vulkan format with the same bit layout but a different channel
    /// order, and [`FormatMapping::components`] moves the channels back. Exact for sampling, except
    /// that Vulkan leaves an opaque-black border read through a non-identity mapping undefined
    /// unless the device swizzles borders
    /// ([`check_border_swizzle`](crate::metal::sampler::check_border_swizzle)); admitted only for
    /// sampled-image usages, because texel buffers, storage images, and attachments ignore the
    /// component mapping.
    SwizzledView,
    /// `A8Unorm`'s byte held in `R8_UNORM`, on a device without `A8_UNORM` for the usages (it is
    /// core only from Vulkan 1.4, else `VK_KHR_maintenance5`): sampled through
    /// [`FormatMapping::components`] `(Zero, Zero, Zero, R)` as [`FormatEmulation::SwizzledView`]
    /// is (exact, and at the border as that is); a storage image whose shader reads the byte as
    /// alpha and writes a texel's alpha into it (`StorageImageClass::AlphaInRed`); and a color
    /// attachment the fragment function writes its alpha to (`LoweringInputs::rotated_colors`,
    /// whose rotation puts Metal's alpha in the image's red), whose write mask's alpha bit, clear
    /// color's alpha and blend (Metal's alpha factors and operation, each factor that reads an
    /// alpha reading the red it lands in, `pipeline::rotated_blend::alpha_in_red_blend`) the
    /// consumer and link move to red. Metal stores, reads, masks, clears, blends and resolves
    /// `A8Unorm` exactly so (probe `a8`, an M3 Max under macOS 27.0.1: kernel and render writes
    /// store the alpha, every read is `(0, 0, 0, a)`, only the alpha bit of a write mask writes,
    /// each alpha factor reads alphas, and a 4-sample resolve is `R8Unorm`'s). An output to such
    /// an attachment holds Metal's alpha in the image's alpha lane too, which alpha to coverage
    /// reads, and a fetch of one reads its red as Metal's alpha, `(0, 0, 0, r)`
    /// (`LoweringInputs::alpha_in_red_colors`; probe `a8`'s uses: Metal's coverage through an
    /// `A8Unorm` attachment 0 is `RGBA8Unorm`'s of the same alpha, and its fetch `(0, 0, 0, a)`).
    /// A texture buffer's bytes take an `R8_UNORM` view wherever `A8_UNORM` does not serve its use
    /// (`texel_buffer_alpha_in_red`), and an argument buffer holds a storage texture of it as its
    /// `R8_UNORM` image, whose texels a heap read or write converts where the handle carries
    /// `A8Unorm`'s class (`bind::heap`; probe `a8`'s argument buffers: a member reads `(0, 0, 0,
    /// a)` and a write stores its alpha). Admitted for the image usages.
    AlphaInRed,
    /// A stencil-only format held in a combined depth/stencil format; only the stencil aspect is
    /// used. Exact.
    StencilInCombined,
    /// A depth-only format held in a combined depth/stencil format of the same depth format; only
    /// the depth aspect is used. Exact.
    DepthInCombined,
    /// 24-bit normalized depth held as 32-bit float depth. Every 24-bit value is representable,
    /// but the stored values and depth-test results near equality can differ from Metal: this is
    /// **not exact**, and the caller decides whether to accept it.
    DepthWidened,
    /// One of Apple's extended-range formats ([`ExtendedRange`]), which Vulkan has no format for:
    /// the texels' bytes held in an unsigned integer format of the same layout, which a function
    /// reads and writes through its slot's [`ExtendedRange`] variant
    /// (`LoweringInputs::extended_range`), decoding and encoding Metal's values in the shader.
    /// Exact for a sampled image a function fetches from, for a storage image, and for a color
    /// attachment a fragment function writes encoded texels to
    /// (`LoweringInputs::extended_range_colors`); admitted for those usages only (no filter, blend,
    /// or texel buffer).
    ExtendedRange,
    /// Both `BGR10_XR` formats in `A2B10G10R10_UNORM_PACK32` with alpha read as one, and
    /// `BGRA10_XR` in `R16G16B16A16_UNORM`. Each stores Metal blue in the low field, so the
    /// sampled view exchanges red and blue. `RGB10A8_2P_XR10` uses `A2R10G10B10_UNORM_PACK32`
    /// for its color plane with no exchange. The sampled view reads each channel's field
    /// over its maximum; under the identity domains a function's `float` sample, gather and read
    /// of a sampled image maps that to Metal's value where the texture's word names `BGR10_XR`,
    /// `BGRA10_XR` or `RGB10A8_2P_XR10` (`lower::texture::extended_unorm`), a sample being the
    /// device's filter of the codes, which the map keeps (it is increasing and affine). A
    /// `BGR10_XR_sRGB` texture's is mapped, and its colours taken through the signed sRGB transfer,
    /// only in a function lowered for it (`LoweringInputs::xr_srgb_slots`,
    /// `LoweringInputs::xr_srgb_handles`).
    /// Copies and blits move the bytes unchanged. A fragment function writes an attachment as the
    /// codes Metal stores over their maximum, red and blue exchanged for single-plane XR
    /// (`LoweringInputs::extended_unorm_colors`). A pass clears as codes and can resolve
    /// linear formats by averaging those codes.
    /// On the sRGB image the fragment function blends in linear light, decoding the
    /// destination when needed. Factors that require a constant or a second source are refused.
    /// A device whose format query lacks the usage is refused the texture.
    ExtendedRangeUnorm,
    /// Apple's two-plane YCbCr formats this crate holds ([`ycbcr`]), which Metal makes only over
    /// an IOSurface's two planes and reads as RGB: held as texels of exactly Metal's values,
    /// which the consumer computes from the planes' bytes (Metal's conversion,
    /// `bind::ycbcr_convert`): `R16G16B16A16_SFLOAT` of a converted format's (a grid of `1/2048`),
    /// `R32G32B32A32_SFLOAT` of an `_sRGB` twin's (a grid of `1/8192`), and
    /// `A2B10G10R10_UNORM_PACK32` of the codes. Exact for a sampled image a function reads or
    /// fetches from; a linear sample is the device's filter of the texels, noted, off their grid
    /// (`metal::texel_format::PackedTexels::YCbCr2048` and `YCbCr8192`). Admitted for sampling
    /// only: Metal drops a function's writes to a 4:2:0 or 4:2:2 format ([`writes_dropped`]),
    /// stores a 4:4:4 one's into both planes (refused here, `storage_choice`), and renders into
    /// such a texture by an inverse conversion, for which a pipeline into one of [`ycbcr_renders`]
    /// is made through [`FormatEmulation::YCbCrRendered`] (a packed one's too,
    /// [`ycbcr_pass_refused`]; the others are not modelled).
    YCbCr,
    /// `ARGB8Unorm`'s bytes (alpha, then red, green and blue) held in `R8G8B8A8_UNORM`, whose red,
    /// green, blue and alpha are Metal's alpha, red, green and blue ([`to_rotated_image`]);
    /// [`FormatMapping::components`] rotates them back for sampling. Exact for sampling as
    /// [`FormatEmulation::SwizzledView`] is (Metal's border texel is the border color in the
    /// image's channels, read through the rotation), for a storage image the shader rotates
    /// (`StorageImageClass::RotateArgb`), and for a color attachment a fragment function writes
    /// rotated (`LoweringInputs::rotated_colors`), whose clear color and write mask the consumer
    /// rotates too; Metal stores, clears, masks, resolves and blends the format as `RGBA8Unorm`
    /// with its channels rotated. Admitted for those usages, and for blending
    /// through the factors `pipeline::rotated_blend` finds Metal's blend in; a blend no such
    /// factor gives is refused (`pipeline::color_writes::rotated_blend_in_shader`).
    RotatedView,
    /// A render pass's color attachment of a two-plane YCbCr format Metal renders into
    /// ([`ycbcr_renders`]): `R16G16B16A16_SFLOAT` of the values the pass leaves in each texel (the
    /// fragment function's output, the clear color or the texel the pass loads, each the device's
    /// rounding of its `float` to a `half`), under any write mask (a masked channel keeps the
    /// texel's value, as Metal's tile keeps it). Metal's tile holds an `RGB8_444_2P` pass's values
    /// as `half`s too (an Apple M3 Max under macOS 27.0.1: a pass cleared to 0.5 that blends a
    /// quarter of a `half`'s unit there, `2^-13`, one and one 256 times stores what 0.5 stores,
    /// where `2^-10` adds up), and a `YCBCR8_420_2P` or `YCBCR8_444_2P` pass's as the nearest-even
    /// `half` of each `float` written there (fitted to the conformance cases
    /// `ycbcr-converted-targets-420f-601-float` and `-444f-601-float`, whose colours are finer
    /// than a `half` holds); the other formats' tiles are not measured. `metal2vulkan-runtime`
    /// renders a texture held as its planes through such an image of its own and stores it into
    /// the texture's two planes at the pass's end: an `RGB8_444_2P` or `RGB8_420_2P` texture by
    /// its draws ([`YCbCrDraw`](crate::pipeline::YCbCrDraw)), a `YCBCR8_420_2P`, `YCBCR8_444_2P`
    /// or `YCBCR10_420_2P` texture by its store kernel
    /// ([`OwnKernel::YCbCrStore`](crate::pipeline::OwnKernel::YCbCrStore)). It holds no other
    /// format as its planes ([`plane_formats`]), so it makes no texture of the others. Admitted for
    /// a color attachment and its blend, which Vulkan requires of the format on every device.
    YCbCrRendered,
    /// A pipeline's color attachment of a packed 10-bit two-plane YCbCr format whose pass is
    /// refused ([`ycbcr_pass_refused`]): `R32G32B32A32_SFLOAT`, which no pass renders into.
    /// Metal makes such a pipeline, and its pass into such a texture fails (measured as
    /// [`ycbcr_pass_refused`] states), so the pipeline is made and the runtime refuses the pass
    /// at its start. Admitted for a color attachment only (no blend: the pipeline refuses one).
    YCbCrPassRefused,
    /// One of Apple's RGBX formats ([`x_channel`]): the bytes of its RGBA twin, whose fourth
    /// field (Metal's X) Metal reads as alpha 1 and its GPU writes as the green field's bits,
    /// held in the twin's Vulkan format. [`FormatMapping::components`] reads alpha as one for
    /// sampling (exact at the border too: Metal's border texels read alpha 1 there), and a storage
    /// image's slot converts its texels in the shader (`StorageImageChoice::x_channel`). Admitted
    /// for sampling and for storage images.
    XChannel,
    /// One of Apple's bfloat formats ([`ExtendedRange::R16Bfloat`], `RG16Bfloat`, `RGBA16Bfloat`):
    /// each channel's 16-bit code held raw in the unsigned integer format of its words, which a
    /// function reads and writes through its slot's [`ExtendedRange`] variant
    /// (`LoweringInputs::extended_range`), converting Metal's values in the shader. Exact for a
    /// sampled image a function fetches from and for a storage image; admitted for those usages
    /// and for a color attachment, whose render pass clears the raw codes as Metal's does and
    /// keeps the codes its draws do not write, where Metal's pass takes them
    /// through `half` (the runtime's `extended-range-bits-kept`). Metal filters no bfloat texel (a
    /// linear sample reads the nearest texel) and blends none (its validation asserts), so a filter
    /// and a blend are not admitted.
    Bfloat,
    /// A compressed format the device has no format for, today an ASTC (LDR, `_sRGB` or `_HDR`),
    /// a PVRTC, an ETC2 or an EAC one (or its `_sRGB` form): the texture's blocks
    /// are held for copies alone, and its sampled views present a decoded twin, an image of Metal's
    /// decode of them ([`AstcDecode`](crate::bind::AstcDecode),
    /// [`PvrtcDecode`](crate::bind::PvrtcDecode), [`EtcDecode`](crate::bind::EtcDecode)), which
    /// the consumer decodes after each write. The candidate's format is the twin's view of compact
    /// texels, `R8G8B8A8_UNORM` (an `_sRGB` form's `R8G8B8A8_SRGB`), whose texels are 8-bit codes
    /// of Metal's values (a PVRTC, ETC2 or EAC format's own codes, an sRGB one's decoded by
    /// the device through that view, `texel_format::srgb_coded`), an ASTC HDR format's
    /// half-precision values, Metal's exactly (`R16G16B16A16_SFLOAT`), or an EAC 11-bit
    /// format's 16-bit normalized codes nearest Metal's values (`R16_UNORM`, `R16_SNORM` and their
    /// two-channel forms); for an ASTC or an EAC 11-bit format the consumer may hold Metal's values
    /// exactly as `float`s instead ([`AstcTexels`](crate::bind::AstcTexels),
    /// [`EtcTexels`](crate::bind::EtcTexels)), whose views it presents for the candidate's.
    /// Admitted for sampling only: Metal's functions do not write a compressed texture, and no
    /// pass renders into one.
    Decoded,
    /// A 4:2:2 format (`GBGR422`, `BGRG422`), whose Vulkan formats reconstruct chroma by the
    /// implementation's rules behind a sampler Y′CbCr conversion: its bytes held in `R8G8_UNORM` at
    /// the texture's full width, a texel's two bytes (its luma and one of its pair's chroma) in
    /// each, which copies move unchanged. A function lowered for such a texture
    /// (`LoweringInputs::chroma_pairs` at a slot, `LoweringInputs::chroma_handles` through a
    /// handle) decodes them in its read, sample and gather of a `float` 2D sampled image as Metal
    /// does (`lower::texture::chroma`), so the device's own reading of the view is never a result.
    /// Admitted for sampling only: Metal's render pipelines refuse the format as a colour
    /// attachment and its textures refuse a view, and a function's write of one is not built.
    ChromaPairs,
    /// A format whose texture Metal makes and whose host copies and blits move its texels' bytes,
    /// but whose reads, writes and renders this crate does not model ([`copies_only`]): each
    /// texel's bytes held in the unsigned integer format of their size (`R16_UINT` or
    /// `R32_UINT`), which copies move unchanged. Admitted for no usage, so a function's read,
    /// write or render of such a texture, a view of it and a texel buffer of it stay refused
    /// `NotImplemented(Format)`, and its image is made for copies alone.
    CopiesOnly,
}

impl FormatEmulation {
    /// Whether a candidate with this emulation is valid for `usage` (independent of the device).
    fn admits(self, usage: FormatUsage) -> bool {
        use FormatUsage as U;
        match self {
            FormatEmulation::Direct => true,
            FormatEmulation::SwizzledView => matches!(
                usage,
                U::SampledImage | U::SampledImageFilterLinear | U::SampledImageFilterMinmax
            ),
            FormatEmulation::AlphaInRed => matches!(
                usage,
                U::SampledImage
                    | U::SampledImageFilterLinear
                    | U::SampledImageFilterMinmax
                    | U::StorageImage
                    | U::ColorAttachment
                    | U::ColorAttachmentBlend
            ),
            FormatEmulation::RotatedView => matches!(
                usage,
                U::SampledImage
                    | U::SampledImageFilterLinear
                    | U::SampledImageFilterMinmax
                    | U::ColorAttachment
                    | U::ColorAttachmentBlend
            ),
            FormatEmulation::ExtendedRange => {
                matches!(
                    usage,
                    U::SampledImage | U::StorageImage | U::ColorAttachment
                )
            }
            FormatEmulation::ExtendedRangeUnorm => matches!(
                usage,
                U::SampledImage
                    | U::SampledImageFilterLinear
                    | U::SampledImageFilterMinmax
                    | U::ColorAttachment
                    | U::ColorAttachmentBlend
            ),
            FormatEmulation::YCbCr => {
                matches!(usage, U::SampledImage | U::SampledImageFilterLinear)
            }
            FormatEmulation::YCbCrRendered => {
                matches!(usage, U::ColorAttachment | U::ColorAttachmentBlend)
            }
            FormatEmulation::YCbCrPassRefused => usage == U::ColorAttachment,
            FormatEmulation::XChannel => matches!(
                usage,
                U::SampledImage
                    | U::SampledImageFilterLinear
                    | U::SampledImageFilterMinmax
                    | U::StorageImage
            ),
            FormatEmulation::Bfloat => {
                matches!(
                    usage,
                    U::SampledImage | U::StorageImage | U::ColorAttachment
                )
            }
            FormatEmulation::Decoded => matches!(
                usage,
                U::SampledImage | U::SampledImageFilterLinear | U::SampledImageFilterMinmax
            ),
            FormatEmulation::ChromaPairs => {
                matches!(usage, U::SampledImage | U::SampledImageFilterLinear)
            }
            FormatEmulation::CopiesOnly => false,
            FormatEmulation::StencilInCombined
            | FormatEmulation::DepthInCombined
            | FormatEmulation::DepthWidened => matches!(
                usage,
                U::SampledImage
                    | U::SampledImageFilterLinear
                    | U::SampledImageFilterMinmax
                    | U::DepthStencilAttachment
            ),
        }
    }
}

/// One of Apple's extended-range pixel formats, as a texture slot bound in it reads and writes
/// its raw texels. A texture of `BGR10_XR`, `BGR10_XR_sRGB` or `BGRA10_XR` is held as the UNORM codes
/// of its bits ([`FormatEmulation::ExtendedRangeUnorm`]). Their forms here are a texture buffer's
/// words (`texel_words`). Metal's answers, measured on an Apple M3 Max (macOS
/// 26.7) and an Apple M4 (macOS 27.0.1) alike, every code and channel:
///
/// - **Codes.** A channel's 10-bit code `c` is the value `(c - 384) / 510` correctly rounded to
///   `f32`, `[-0.752941, 1.252941]`; an `_sRGB` format's color channel is that value through the
///   sRGB transfer, on a grid of `2^-13` (`lower::arith::extended_range`'s table), and its alpha
///   is linear. Alpha reads clamped to `[0, 1]`.
/// - **Writes.** A value is the code of its exact product with 510 rounded to nearest even, plus
///   384, clamped to the codes (alpha to `[384, 894]`); a NaN is 384. An `_sRGB` color channel's
///   magnitude is rounded to `2^-13` (nearest even) and encoded by Metal's own thresholds
///   (`lower::arith::extended_range`'s table), symmetrically about 384.
/// - **Bytes.** `BGR10_XR`: one little-endian word, blue in bits 0-9, green 10-19, red 20-29;
///   bits 30-31 are not read and are written as ones; alpha reads 1. `BGRA10_XR`: four 16-bit
///   fields, blue, green, red, alpha from the lowest, each code in a field's top 10 bits; the low
///   6 bits are not read and are written as zeros.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ExtendedRange {
    /// The words of `BGR10_XR` or `BGR10_XR_sRGB` (`srgb`) in a texture buffer or an
    /// `R32_UINT` storage view of the image's UNORM codes ([`of_codes`](Self::of_codes)).
    Bgr10 {
        /// The `_sRGB` twin.
        srgb: bool,
    },
    /// `BGRA10_XR_sRGB` where `srgb`, held as `R16G16B16A16_UINT`; `BGRA10_XR` (not `srgb`) as a
    /// texture buffer's words, a color attachment's raw texels and a storage slot's texels through
    /// an `R16G16B16A16_UINT` view of its codes' image ([`of_codes`](Self::of_codes)) alone.
    Bgra10 {
        /// The `_sRGB` twin.
        srgb: bool,
    },
    /// `RGB10A8_2P_XR10`, or `RGB10A8_2P_XR10_sRGB` where `srgb`: two planes on Metal, the
    /// color word as `BGR10_XR`'s and an alpha byte, held side by side in one `R32G32_UINT`
    /// image (the word in the first component, the byte in the second). The image's texels are
    /// not Metal's bytes, so CPU copies, blits and views of such a texture are refused.
    Planes {
        /// The `_sRGB` twin.
        srgb: bool,
    },
    /// `R10Unorm_X6` (576), a 10-bit unsigned normalized red code in the top 10 bits of a
    /// little-endian 16-bit word, held as `R16_UINT`. Metal makes a texture of it in memory of
    /// its own as readily as over an IOSurface's plane or a buffer. Measured on an Apple M4
    /// under macOS 27.0.1 and an Apple M3
    /// Max under macOS 26.7: a read is `c / 1023` correctly rounded (its `half` to nearest even),
    /// the low 6 bits unread; a kernel write stores the code of the exact product of the value,
    /// clamped to `[0, 1]` (a NaN 0), with 1023, rounded to nearest, the low 6 bits zero; a render
    /// pass's store rounds the output to `half` toward zero first; a clear goes through `float` and
    /// then `half`, each to nearest even.
    R10X6,
    /// `RG10Unorm_X12` (578): two such words, red then green, held as `R16G16_UINT`.
    Rg10X12,
    /// `R10Unorm_X6_sRGB` (577): `R10Unorm_X6`'s word, held as `R16_UINT`, its code sRGB-encoded
    /// through Metal's own tables (an Apple M4 and an Apple M3 Max, byte-identical): a read is the
    /// decode step `s / 8192` of the code (its `half` rounded with ties away from zero); a write
    /// rounds the value, clamped to `[0, 1]` (a NaN 0), to `2^-13` (nearest even) and stores the
    /// largest code whose first encode index is at most that.
    R10X6Srgb,
    /// `RG10Unorm_X12_sRGB` (579): `RG10Unorm_X12`'s two words, held as `R16G16_UINT`. Its reads
    /// are `RG10Unorm_X12`'s, `c / 1023`; a write stores, for the code `m` `RG10Unorm_X12` writes,
    /// Metal's code of `m` (a measured table of 1024 codes up to 137).
    Rg10X12Srgb,
    /// `RGB10A2Unorm_sRGB` (586): `RGB10A2Unorm`'s little-endian word, red in bits 0-9, green
    /// 10-19, blue 20-29 and alpha 30-31, held as `R32_UINT`. Measured on an Apple M3 Max under
    /// macOS 27.0.1, which makes it in every storage mode and usage: each color channel's code
    /// converts as `R10Unorm_X6_sRGB`'s (its tables, every code read and 16,385 values written;
    /// a `half` read with ties away from zero), and alpha's 2-bit code `a` reads `a / 3`
    /// correctly rounded and a write stores the exact product of the value, clamped to `[0, 1]`
    /// (a NaN 0), with 3, rounded to nearest. A render pass's store rounds a `float` output to
    /// `half` toward zero first, a clear goes through `half` (nearest even), and Metal's pass that
    /// loads it and draws elsewhere writes each color code back as `R10Unorm_X6_sRGB`'s, alpha
    /// kept, where the device's pass keeps the codes (the runtime's `extended-range-bits-kept`).
    Rgb10A2Srgb,
    /// `R16Bfloat` (26): a bfloat code (the top 16 bits of an IEEE `float`) in a little-endian
    /// 16-bit word, held as `R16_UINT` ([`FormatEmulation::Bfloat`]). Measured on an Apple M4
    /// under macOS 27.0.1, every code of each bfloat format: a read (`read` and `read_write`, a
    /// nearest or linear sample, a gather) is the `float` of the code's bits shifted up 16, any NaN
    /// code the quiet NaN `0x7fc00000`, a channel the format lacks 0 and alpha 1; a `half` read or
    /// gather rounds that `float` to nearest even, a `half` sample toward zero (saturating at
    /// `65504`). A sample under either filter reads the texel at `floor` of the unsnapped
    /// coordinate; a gather reads the linear footprint's taps. A texture swizzle applies to the
    /// decoded texel, border texels included. A kernel write stores the value's top 16 bits (toward
    /// zero), a NaN `0x7fc0`, a `half` value widened first. A render pass's clear stores the color
    /// through `float` and then `half`, each rounded to nearest even, then the bfloat code nearest
    /// that, ties to even, a NaN `0x7fc0`. Copies and the CPU's accesses keep the bytes.
    R16Bfloat,
    /// `RG16Bfloat` (66): two such words, red then green, held as `R16G16_UINT`.
    Rg16Bfloat,
    /// `RGBA16Bfloat` (116): four such words, red, green, blue and alpha, held as
    /// `R16G16B16A16_UINT`.
    Rgba16Bfloat,
}

impl ExtendedRange {
    /// A linear one- or two-channel plane with ten significant bits in a 16-bit word.
    pub fn linear_padded_plane(self) -> bool {
        matches!(self, Self::R10X6 | Self::Rg10X12)
    }

    /// The integer lanes of a linear padded plane clear. Metal rounds the clear
    /// through float and half before placing each ten-bit code above six zero bits.
    pub fn padded_plane_clear(self, rgba: [f64; 4]) -> Option<[u32; 4]> {
        let lane = |i: usize| word::half_unorm_code(rgba[i] as f32, 10) << 6;
        match self {
            Self::R10X6 => Some([lane(0), 0, 0, 0]),
            Self::Rg10X12 => Some([lane(0), lane(1), 0, 0]),
            _ => None,
        }
    }

    /// The extended-range format `pf` is, if it is one held raw in one image: `None` for
    /// both `BGR10_XR` formats, `BGRA10_XR` and `RGB10A8_2P_XR10`, held as UNORM codes
    /// ([`FormatEmulation::ExtendedRangeUnorm`]).
    pub fn of(pf: PixelFormat) -> Option<ExtendedRange> {
        match pf {
            PixelFormat::BGRA10XRSRGB => Some(ExtendedRange::Bgra10 { srgb: true }),
            PixelFormat::RGB10A82PXR10SRGB => Some(ExtendedRange::Planes { srgb: true }),
            PixelFormat::R10UnormX6 => Some(ExtendedRange::R10X6),
            PixelFormat::RG10UnormX12 => Some(ExtendedRange::Rg10X12),
            PixelFormat::R10UnormX6SRGB => Some(ExtendedRange::R10X6Srgb),
            PixelFormat::RG10UnormX12SRGB => Some(ExtendedRange::Rg10X12Srgb),
            PixelFormat::RGB10A2UnormSRGB => Some(ExtendedRange::Rgb10A2Srgb),
            PixelFormat::R16Bfloat => Some(ExtendedRange::R16Bfloat),
            PixelFormat::RG16Bfloat => Some(ExtendedRange::Rg16Bfloat),
            PixelFormat::RGBA16Bfloat => Some(ExtendedRange::Rgba16Bfloat),
            _ => None,
        }
    }

    /// The raw form of a single-plane XR image held as UNORM codes. Texture buffers
    /// use the same words. A storage slot reads and writes these bytes through the form's
    /// [`raw_format`](Self::raw_format) view (`LoweringInputs::extended_range`).
    /// `RGB10A8_2P_XR10` has a separate alpha plane and no such view.
    pub fn of_codes(pf: PixelFormat) -> Option<ExtendedRange> {
        match pf {
            PixelFormat::BGR10XR => Some(ExtendedRange::Bgr10 { srgb: false }),
            PixelFormat::BGR10XRSRGB => Some(ExtendedRange::Bgr10 { srgb: true }),
            PixelFormat::BGRA10XR => Some(ExtendedRange::Bgra10 { srgb: false }),
            _ => None,
        }
    }

    /// The unsigned integer format of the texels' bytes, which holds them.
    pub fn raw_format(self) -> vk::Format {
        match self {
            ExtendedRange::Bgr10 { .. } | ExtendedRange::Rgb10A2Srgb => vk::Format::R32_UINT,
            ExtendedRange::Bgra10 { .. } => vk::Format::R16G16B16A16_UINT,
            ExtendedRange::Planes { .. } => vk::Format::R32G32_UINT,
            ExtendedRange::R10X6 | ExtendedRange::R10X6Srgb => vk::Format::R16_UINT,
            ExtendedRange::Rg10X12 | ExtendedRange::Rg10X12Srgb => vk::Format::R16G16_UINT,
            ExtendedRange::R16Bfloat => vk::Format::R16_UINT,
            ExtendedRange::Rg16Bfloat => vk::Format::R16G16_UINT,
            ExtendedRange::Rgba16Bfloat => vk::Format::R16G16B16A16_UINT,
        }
    }

    /// Whether the color channels are sRGB-encoded, `BGR10_XR_sRGB`, `BGRA10_XR_sRGB` and
    /// `RGB10A8_2P_XR10_sRGB` (`lower::arith::extended_range`'s transfer by the device's `Pow`).
    /// The padded `_sRGB` twins are [`padded_srgb`](Self::padded_srgb).
    pub fn srgb(self) -> bool {
        match self {
            ExtendedRange::Bgr10 { srgb }
            | ExtendedRange::Bgra10 { srgb }
            | ExtendedRange::Planes { srgb } => srgb,
            ExtendedRange::R10X6
            | ExtendedRange::Rg10X12
            | ExtendedRange::R10X6Srgb
            | ExtendedRange::Rg10X12Srgb
            | ExtendedRange::Rgb10A2Srgb
            | ExtendedRange::R16Bfloat
            | ExtendedRange::Rg16Bfloat
            | ExtendedRange::Rgba16Bfloat => false,
        }
    }

    /// Whether the codes are bfloat ones ([`R16Bfloat`](Self::R16Bfloat), `RG16Bfloat`,
    /// `RGBA16Bfloat`), each the top 16 bits of an IEEE `float`.
    pub fn bfloat(self) -> bool {
        matches!(
            self,
            ExtendedRange::R16Bfloat | ExtendedRange::Rg16Bfloat | ExtendedRange::Rgba16Bfloat
        )
    }

    /// Whether the form is a padded `_sRGB` twin: `R10Unorm_X6_sRGB`, `RG10Unorm_X12_sRGB` and
    /// `RGB10A2Unorm_sRGB` (`lower::arith::extended_range`'s transfer by the device's `Pow`; the
    /// runtime's clear texels through Metal's tables, `metal::format::padded_srgb`).
    pub fn padded_srgb(self) -> bool {
        matches!(
            self,
            ExtendedRange::R10X6Srgb | ExtendedRange::Rg10X12Srgb | ExtendedRange::Rgb10A2Srgb
        )
    }

    /// Whether the codes are 10-bit unsigned normalized ones rather than Apple's extended-range
    /// `(c - 384) / 510`: the padded formats' (`R10Unorm_X6`, `RG10Unorm_X12` and their `_sRGB`
    /// twins), each in a 16-bit word's top 10 bits, and `RGB10A2Unorm_sRGB`'s packed fields
    /// ([`Rgb10A2Srgb`](Self::Rgb10A2Srgb), its alpha a 2-bit code).
    pub fn padded(self) -> bool {
        matches!(
            self,
            ExtendedRange::R10X6
                | ExtendedRange::Rg10X12
                | ExtendedRange::R10X6Srgb
                | ExtendedRange::Rg10X12Srgb
                | ExtendedRange::Rgb10A2Srgb
        )
    }

    /// Whether Metal's linear mip filter of the form's samples is built as a blend of two levels'
    /// samples (`lower::sampler::extended`), measured on an Apple M3 Max: `BGR10_XR_sRGB`'s and
    /// `BGRA10_XR_sRGB`'s, the padded forms' `R10Unorm_X6` and `RG10Unorm_X12`, and their `_sRGB`
    /// twins'. A bfloat form's linear mip filter reads the one level its nearest mip filter reads,
    /// and a two-plane form's and `RGB10A2Unorm_sRGB`'s (not measured) are refused.
    pub(crate) fn blends_levels(self) -> bool {
        matches!(
            self,
            ExtendedRange::Bgr10 { .. }
                | ExtendedRange::Bgra10 { .. }
                | ExtendedRange::R10X6
                | ExtendedRange::Rg10X12
                | ExtendedRange::R10X6Srgb
                | ExtendedRange::Rg10X12Srgb
        )
    }

    /// The forms an argument buffer's texture is read in (a heap element), in the order their heap
    /// class indices follow (`metal::texel_format::heap_extended_base`): a function decodes such a
    /// texture's raw texels, read through the heap's unsigned integer array. That array holds no
    /// raw `_sRGB` form or two-plane form. Both `BGR10_XR` formats and `BGRA10_XR` use the
    /// heap's sampled float class
    /// ([`FormatEmulation::ExtendedRangeUnorm`]).
    pub const HEAP_READ: [ExtendedRange; 5] = [
        ExtendedRange::R10X6,
        ExtendedRange::Rg10X12,
        ExtendedRange::R16Bfloat,
        ExtendedRange::Rg16Bfloat,
        ExtendedRange::Rgba16Bfloat,
    ];

    /// This form's index in [`HEAP_READ`](Self::HEAP_READ), if a heap reads it.
    pub fn heap_read(self) -> Option<u32> {
        Self::HEAP_READ
            .iter()
            .position(|&f| f == self)
            .and_then(|i| u32::try_from(i).ok())
    }

    /// Whether the image holds Metal's bytes of each texel, which CPU copies, blits and views
    /// then move unchanged: every form but [`Planes`](Self::Planes), whose two planes share one
    /// image's texels.
    pub fn holds_metal_bytes(self) -> bool {
        !matches!(self, ExtendedRange::Planes { .. })
    }

    /// The channels a color write mask selects among: red, green and blue, and alpha but for
    /// `BGR10_XR` and its twin, which have none.
    pub fn channels(self) -> crate::metal::ColorWriteMask {
        use crate::metal::ColorWriteMask as M;
        let rgb = M::RED.union(M::GREEN).union(M::BLUE);
        match self {
            ExtendedRange::Bgr10 { .. } => rgb,
            ExtendedRange::Bgra10 { .. }
            | ExtendedRange::Planes { .. }
            | ExtendedRange::Rgb10A2Srgb => rgb.union(M::ALPHA),
            ExtendedRange::R10X6 | ExtendedRange::R10X6Srgb => M::RED,
            ExtendedRange::Rg10X12 | ExtendedRange::Rg10X12Srgb => M::RED.union(M::GREEN),
            ExtendedRange::R16Bfloat => M::RED,
            ExtendedRange::Rg16Bfloat => M::RED.union(M::GREEN),
            ExtendedRange::Rgba16Bfloat => rgb.union(M::ALPHA),
        }
    }

    /// The components of [`raw_format`](Self::raw_format) a texel occupies: `BGR10_XR`'s one
    /// word, the two-plane formats' color word and alpha byte, `BGRA10_XR`'s four fields.
    pub fn raw_components(self) -> u32 {
        match self {
            ExtendedRange::Bgr10 { .. }
            | ExtendedRange::R10X6
            | ExtendedRange::R10X6Srgb
            | ExtendedRange::Rgb10A2Srgb => 1,
            ExtendedRange::Planes { .. } | ExtendedRange::Rg10X12 | ExtendedRange::Rg10X12Srgb => 2,
            ExtendedRange::Bgra10 { .. } => 4,
            ExtendedRange::R16Bfloat => 1,
            ExtendedRange::Rg16Bfloat => 2,
            ExtendedRange::Rgba16Bfloat => 4,
        }
    }

    /// The `float` value Metal reads from the code `code` (below 1024) of a color channel, or of
    /// alpha where `alpha`, of a `BGR10_XR`, `BGRA10_XR` or two-plane format or an `_sRGB` twin
    /// (an Apple M3 Max and an M4): `(code - 384) / 510` correctly rounded, an `_sRGB` color
    /// channel's step of Metal's table over 8192, the two-plane formats' alpha byte over 255
    /// correctly rounded. `None` for the padded and bfloat forms and a larger code. A shader's read
    /// of such a texel is the device's conversion, not this value
    /// ([`PrecisionNote::DevicePackConversion`](crate::pipeline::PrecisionNote::DevicePackConversion)
    /// bounds it against this one).
    pub fn read_value(self, code: u32, alpha: bool) -> Option<f32> {
        (!self.padded() && !self.bfloat() && code < 1024).then(|| self.code_value(code, alpha))
    }

    /// The code Metal's kernel write stores for the `float` value `v` of a color channel, or of
    /// alpha where `alpha`, of an extended-range or padded form (an Apple M3 Max and an M4): a
    /// NaN as 0; a color channel's `384 ± RoundHalfEven(min(|v|, 1.5) · 510)` of the exact
    /// product, clamped to `[0, 1023]`, an `_sRGB` twin's by Metal's own encode table; alpha's
    /// clamped to `[0, 1]`, `384 + RoundHalfEven(a · 510)`, the two-plane formats' byte
    /// `RoundHalfEven(a · 255)`; a padded form's the exact product of the value clamped to
    /// `[0, 1]` with 1023 rounded to nearest even, an `_sRGB` twin's by Metal's tables,
    /// `RGB10A2Unorm_sRGB`'s alpha the product with 3. `None` for the bfloat forms. A shader's
    /// write of such a texel is the device's conversion, not this code
    /// ([`PrecisionNote::DevicePackConversion`](crate::pipeline::PrecisionNote::DevicePackConversion)
    /// bounds it against this one).
    pub fn write_code(self, v: f32, alpha: bool) -> Option<u32> {
        (!self.bfloat()).then(|| self.code(v, alpha))
    }

    /// The value Metal reads from the code `code` of a color channel, or of alpha where `alpha`,
    /// of a `BGR10_XR`, `BGRA10_XR` or two-plane format or an `_sRGB` twin: `(code - 384) / 510`
    /// correctly rounded, an `_sRGB` color channel's table step, the two-plane formats' alpha byte
    /// over 255.
    fn code_value(self, code: u32, alpha: bool) -> f32 {
        let n = code as i32 - 384;
        match (self, alpha) {
            (ExtendedRange::Planes { .. }, true) => code as f32 / 255.0,
            (_, false) if self.srgb() => {
                let step = extended_srgb::SRGB_DECODE_STEPS[n.unsigned_abs() as usize];
                (f32::from(step) / 8192.0).copysign(n as f32)
            }
            _ => n as f32 / 510.0,
        }
    }

    /// The code Metal's write stores for the value `v` of a color channel, or of alpha where
    /// `alpha` (the kernel write rule): a NaN is 0; a color channel's code is `384 ±
    /// RoundHalfEven(min(|v|, 1.5) · 510)` of the exact product, clamped to `[0, 1023]`, or for an
    /// `_sRGB` form the offset of the largest first index at most `RoundEven(min(|v|, 2) · 8192)`
    /// (at most 384 below code 384); alpha is clamped to `[0, 1]` and stored as `384 +
    /// RoundHalfEven(a · 510)`, or as the two-plane formats' byte `RoundHalfEven(a · 255)`.
    fn code(self, v: f32, alpha: bool) -> u32 {
        let v = if v.is_nan() { 0.0 } else { v };
        // A padded format's code: the exact product of the value clamped to [0, 1] with 1023,
        // rounded to nearest even (its one tie, 0.5, stores 512); an `_sRGB`
        // twin's through Metal's tables. `RGB10A2Unorm_sRGB`'s alpha: the product with 3, never a
        // tie.
        if self.padded() {
            let v = f64::from(v.clamp(0.0, 1.0));
            let linear = (v * 1023.0).round_ties_even() as usize;
            return match self {
                ExtendedRange::Rgb10A2Srgb if alpha => (v * 3.0).round_ties_even() as u32,
                ExtendedRange::R10X6Srgb | ExtendedRange::Rgb10A2Srgb => {
                    // `v` times 2^13 is exact.
                    let i = (v * 8192.0).round_ties_even() as u16;
                    let first = &padded_srgb::R10X6_SRGB_ENCODE_FIRST;
                    first.partition_point(|&f| f <= i).saturating_sub(1) as u32
                }
                ExtendedRange::Rg10X12Srgb => {
                    u32::from(padded_srgb::RG10X12_SRGB_WRITE_CODES[linear])
                }
                _ => linear as u32,
            };
        }
        if alpha {
            let a = f64::from(v.clamp(0.0, 1.0));
            return match self {
                ExtendedRange::Planes { .. } => (a * 255.0).round_ties_even() as u32,
                _ => 384 + (a * 510.0).round_ties_even() as u32,
            };
        }
        let neg = v < 0.0;
        let m = f64::from(v.abs());
        if self.srgb() {
            // `|v|` below 2 times 2^13 is exact.
            let i = (m.min(2.0) * 8192.0).round_ties_even() as u32;
            let first = &extended_srgb::SRGB_ENCODE_FIRST;
            let n = first
                .partition_point(|&f| u32::from(f) <= i)
                .saturating_sub(1) as u32;
            return match neg {
                true => 384 - n.min(384),
                false => 384 + n,
            };
        }
        let k = (m.min(1.5) * 510.0).round_ties_even() as i64;
        let code = if neg { 384 - k } else { 384 + k };
        code.clamp(0, 1023) as u32
    }
}

/// The layout of a two-plane YCbCr format ([`ycbcr_format`]): Metal's texture over an IOSurface's
/// luma plane (plane 0, a code a texel) and its chroma plane (plane 1, a Cb and a Cr code for
/// each texel, each 2 x 1 texels or each 2 x 2 texels), which a function reads as RGB. The
/// facts are the ones the format's name states, which the names Metal prints for the raw values
/// carry (an Apple M4 under macOS 27.0.1).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct YCbCrFormat {
    /// The bits of each luma and chroma code: 8, 10 or 12.
    pub bits: u32,
    /// How many luma texels share a chroma pair.
    pub subsampling: ChromaSubsampling,
    /// Whether the codes are packed (`_PACKED`), rather than one to a byte (8 bits) or to a
    /// 16-bit word, in its high bits (10 and 12 bits).
    pub packed: bool,
    /// What a texel reads.
    pub reads: YCbCrReads,
}

/// How many luma texels of a two-plane YCbCr format share a chroma pair ([`YCbCrFormat`]).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ChromaSubsampling {
    /// 4:2:0: each 2 x 2 texels.
    Chroma420,
    /// 4:2:2: each 2 x 1 texels.
    Chroma422,
    /// 4:4:4: each texel.
    Chroma444,
}

impl ChromaSubsampling {
    /// Whether the chroma plane holds a pair for each two luma columns, and for each two rows.
    pub fn halved(self) -> [bool; 2] {
        match self {
            ChromaSubsampling::Chroma420 => [true, true],
            ChromaSubsampling::Chroma422 => [true, false],
            ChromaSubsampling::Chroma444 => [false, false],
        }
    }
}

/// What a texel of a two-plane YCbCr format reads ([`YCbCrFormat`]).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum YCbCrReads {
    /// The codes, unconverted: red Cr, green Y, blue Cb (`RGB*_2P`).
    Codes,
    /// RGB converted from the codes by the surface's range and matrix (`YCBCR*_2P`).
    Converted,
    /// The converted RGB through the sRGB curve (`_sRGB`).
    Srgb,
    /// The converted RGB through the PQ curve (`_PQ`).
    Pq,
    /// The converted RGB through the HLG curve (`_HLG`).
    Hlg,
    /// The converted RGB in the extended range (`_XR`).
    ExtendedRange,
}

/// The two-plane YCbCr formats: their table, [`ycbcr_table`], and the pattern
/// `two_plane_ycbcr!()` matching each, for this module's matches that name every format.
macro_rules! ycbcr_formats {
    ($($pf:ident: $bits:literal, $subsampling:ident, $packed:literal, $reads:ident;)*) => {
        macro_rules! two_plane_ycbcr {
            () => {
                $(PixelFormat::$pf)|*
            };
        }

        /// [`ycbcr_format`]'s table.
        fn ycbcr_table(pf: PixelFormat) -> Option<YCbCrFormat> {
            Some(match pf {
                $(PixelFormat::$pf => YCbCrFormat {
                    bits: $bits,
                    subsampling: ChromaSubsampling::$subsampling,
                    packed: $packed,
                    reads: YCbCrReads::$reads,
                },)*
                _ => return None,
            })
        }
    };
}

/// The layout of `pf` if it is one of the 69 two-plane YCbCr formats Metal makes a texture of
/// over an IOSurface's planes (every one over a surface of a matching
/// OSType, at plane 0 and plane 1; none from a descriptor alone), `None` for every other format.
/// Which ones this crate holds a texture of is [`ycbcr`]'s answer.
pub fn ycbcr_format(pf: PixelFormat) -> Option<YCbCrFormat> {
    ycbcr_table(pf)
}

ycbcr_formats! {
    YCBCR84202P: 8, Chroma420, false, Converted;
    YCBCR84222P: 8, Chroma422, false, Converted;
    YCBCR84442P: 8, Chroma444, false, Converted;
    YCBCR104202P: 10, Chroma420, false, Converted;
    YCBCR104222P: 10, Chroma422, false, Converted;
    YCBCR104442P: 10, Chroma444, false, Converted;
    YCBCR104202PPACKED: 10, Chroma420, true, Converted;
    YCBCR104222PPACKED: 10, Chroma422, true, Converted;
    YCBCR104442PPACKED: 10, Chroma444, true, Converted;
    YCBCR84202PSRGB: 8, Chroma420, false, Srgb;
    YCBCR84222PSRGB: 8, Chroma422, false, Srgb;
    YCBCR84442PSRGB: 8, Chroma444, false, Srgb;
    YCBCR104202PSRGB: 10, Chroma420, false, Srgb;
    YCBCR104222PSRGB: 10, Chroma422, false, Srgb;
    YCBCR104442PSRGB: 10, Chroma444, false, Srgb;
    YCBCR104202PPACKEDSRGB: 10, Chroma420, true, Srgb;
    YCBCR104222PPACKEDSRGB: 10, Chroma422, true, Srgb;
    YCBCR104442PPACKEDSRGB: 10, Chroma444, true, Srgb;
    RGB84202P: 8, Chroma420, false, Codes;
    RGB84222P: 8, Chroma422, false, Codes;
    RGB84442P: 8, Chroma444, false, Codes;
    RGB104202P: 10, Chroma420, false, Codes;
    RGB104222P: 10, Chroma422, false, Codes;
    RGB104442P: 10, Chroma444, false, Codes;
    RGB104202PPACKED: 10, Chroma420, true, Codes;
    RGB104222PPACKED: 10, Chroma422, true, Codes;
    RGB104442PPACKED: 10, Chroma444, true, Codes;
    YCBCR104202PPQ: 10, Chroma420, false, Pq;
    YCBCR104222PPQ: 10, Chroma422, false, Pq;
    YCBCR104442PPQ: 10, Chroma444, false, Pq;
    YCBCR104202PPACKEDPQ: 10, Chroma420, true, Pq;
    YCBCR104222PPACKEDPQ: 10, Chroma422, true, Pq;
    YCBCR104442PPACKEDPQ: 10, Chroma444, true, Pq;
    YCBCR124202P: 12, Chroma420, false, Converted;
    YCBCR124222P: 12, Chroma422, false, Converted;
    YCBCR124442P: 12, Chroma444, false, Converted;
    YCBCR124202PPQ: 12, Chroma420, false, Pq;
    YCBCR124222PPQ: 12, Chroma422, false, Pq;
    YCBCR124442PPQ: 12, Chroma444, false, Pq;
    YCBCR124202PPACKED: 12, Chroma420, true, Converted;
    YCBCR124222PPACKED: 12, Chroma422, true, Converted;
    YCBCR124442PPACKED: 12, Chroma444, true, Converted;
    YCBCR124202PPACKEDPQ: 12, Chroma420, true, Pq;
    YCBCR124222PPACKEDPQ: 12, Chroma422, true, Pq;
    YCBCR124442PPACKEDPQ: 12, Chroma444, true, Pq;
    YCBCR104202PXR: 10, Chroma420, false, ExtendedRange;
    YCBCR104222PXR: 10, Chroma422, false, ExtendedRange;
    YCBCR104442PXR: 10, Chroma444, false, ExtendedRange;
    YCBCR104202PPACKEDXR: 10, Chroma420, true, ExtendedRange;
    YCBCR104222PPACKEDXR: 10, Chroma422, true, ExtendedRange;
    YCBCR104442PPACKEDXR: 10, Chroma444, true, ExtendedRange;
    YCBCR124202PXR: 12, Chroma420, false, ExtendedRange;
    YCBCR124222PXR: 12, Chroma422, false, ExtendedRange;
    YCBCR124442PXR: 12, Chroma444, false, ExtendedRange;
    YCBCR124202PPACKEDXR: 12, Chroma420, true, ExtendedRange;
    YCBCR124222PPACKEDXR: 12, Chroma422, true, ExtendedRange;
    YCBCR124442PPACKEDXR: 12, Chroma444, true, ExtendedRange;
    YCBCR104202PHLG: 10, Chroma420, false, Hlg;
    YCBCR104222PHLG: 10, Chroma422, false, Hlg;
    YCBCR104442PHLG: 10, Chroma444, false, Hlg;
    YCBCR104202PPACKEDHLG: 10, Chroma420, true, Hlg;
    YCBCR104222PPACKEDHLG: 10, Chroma422, true, Hlg;
    YCBCR104442PPACKEDHLG: 10, Chroma444, true, Hlg;
    YCBCR124202PHLG: 12, Chroma420, false, Hlg;
    YCBCR124222PHLG: 12, Chroma422, false, Hlg;
    YCBCR124442PHLG: 12, Chroma444, false, Hlg;
    YCBCR124202PPACKEDHLG: 12, Chroma420, true, Hlg;
    YCBCR124222PPACKEDHLG: 12, Chroma422, true, Hlg;
    YCBCR124442PPACKEDHLG: 12, Chroma444, true, Hlg;
}

/// One candidate representation.
#[derive(Clone, Copy, Debug)]
struct Candidate {
    format: vk::Format,
    components: vk::ComponentMapping,
    emulation: FormatEmulation,
}

const fn direct(format: vk::Format) -> Candidate {
    Candidate {
        format,
        components: vk::ComponentMapping::IDENTITY,
        emulation: FormatEmulation::Direct,
    }
}

/// The same bit layout with red and blue exchanged, read back through the view's mapping.
const fn red_blue_twin(format: vk::Format) -> Candidate {
    use vk::ComponentSwizzle as S;
    Candidate {
        format,
        components: vk::ComponentMapping {
            r: S::B,
            g: S::IDENTITY,
            b: S::R,
            a: S::IDENTITY,
        },
        emulation: FormatEmulation::SwizzledView,
    }
}

const fn combined(format: vk::Format, emulation: FormatEmulation) -> Candidate {
    Candidate {
        format,
        components: vk::ComponentMapping::IDENTITY,
        emulation,
    }
}

/// What the translator knows about a Metal pixel format.
enum Repr {
    /// Ordered candidates with the format's aspects.
    Candidates(vk::ImageAspectFlags, Vec<Candidate>),
    /// Representable only through a mechanism this crate does not model.
    NotImplemented,
    /// Not a concrete format (`Invalid`, `Unspecialized`).
    NotAFormat,
}

fn color(candidates: Vec<Candidate>) -> Repr {
    Repr::Candidates(vk::ImageAspectFlags::COLOR, candidates)
}

fn one(format: vk::Format) -> Repr {
    color(vec![direct(format)])
}

/// The candidate table's entry for a two-plane YCbCr format ([`ycbcr_format`]) whose layout the
/// conversion reads (`bind::YCbCrCodes::of`): one read converted held as Metal's converted values,
/// all on the grid of 1/2048 in [0, 1], which half floats hold exactly; one read as 10-bit codes
/// held as the `RGB10A2Unorm` texels of its codes, one read as 8-bit codes as the `RGBA8Unorm` ones
/// ([`ycbcr`]). The others, whose reads are not yet modelled exactly, `NotImplemented`.
fn ycbcr_repr(pf: PixelFormat) -> Repr {
    use crate::bind::{YCbCrCodes, YCbCrOutput};
    let format = match ycbcr_format(pf)
        .and_then(YCbCrCodes::of)
        .map(|c| (c.output, c.bits))
    {
        Some((YCbCrOutput::Converted, _)) => vk::Format::R16G16B16A16_SFLOAT,
        Some((YCbCrOutput::Srgb, _)) => vk::Format::R32G32B32A32_SFLOAT,
        Some((YCbCrOutput::Codes, 8)) => vk::Format::R8G8B8A8_UNORM,
        Some((YCbCrOutput::Codes, _)) => vk::Format::A2B10G10R10_UNORM_PACK32,
        None => return Repr::NotImplemented,
    };
    let sampled = combined(format, FormatEmulation::YCbCr);
    // A pass renders a format whose store is matched in `half`s, which the consumer encodes; a
    // packed format's pipeline is made in 32-bit floats, and its pass refused.
    let attachment = match (ycbcr_renders(pf), ycbcr_pass_refused(pf)) {
        (true, _) => Some((
            vk::Format::R16G16B16A16_SFLOAT,
            FormatEmulation::YCbCrRendered,
        )),
        (false, true) => Some((
            vk::Format::R32G32B32A32_SFLOAT,
            FormatEmulation::YCbCrPassRefused,
        )),
        (false, false) => None,
    };
    match attachment {
        Some((format, emulation)) => color(vec![sampled, combined(format, emulation)]),
        None => color(vec![sampled]),
    }
}

/// The candidates of a compressed format whose block is `block`: the block, then the decoded twin
/// whose view is `twin` ([`FormatEmulation::Decoded`]).
fn decoded(block: vk::Format, twin: vk::Format) -> Repr {
    color(vec![
        direct(block),
        combined(twin, FormatEmulation::Decoded),
    ])
}

/// The pattern of the formats Metal names that this crate holds no texture of yet (`repr`'s
/// `NotImplemented`): every raw value from 0 to 1100 a texture descriptor's description names on
/// an Apple M4 under macOS 27.0.1 that no format above takes, nor [`copies_only`]. Every Vulkan
/// format of each is refused `NotImplemented(Format)`, so the runtime refuses a texture of one, a
/// view in one and a heap's size query for one where it plans the image, after the descriptor rules
/// Metal stops for every format. Their reads, writes and samples are measured one family at a time
/// before any is held.
macro_rules! formats_named_not_held {
    () => {
        PixelFormat::RGB8Unorm
            | PixelFormat::RGB8Snorm
            | PixelFormat::RGB8Uint
            | PixelFormat::RGB8Sint
            | PixelFormat::RGB16Unorm
            | PixelFormat::RGB16Snorm
            | PixelFormat::RGB16Uint
            | PixelFormat::RGB16Sint
            | PixelFormat::RGB16Float
            | PixelFormat::RGB16Bfloat
            | PixelFormat::RGB32Uint
            | PixelFormat::RGB32Sint
            | PixelFormat::RGB32Float
            | PixelFormat::R10UnormPACKED
            | PixelFormat::RG10UnormPACKED
            | PixelFormat::RGB10A82P
            | PixelFormat::RGB10A82PSRGB
            | PixelFormat::RGB10A82PPQ
            | PixelFormat::RGB10A82PHLG
            | PixelFormat::BGRA10UintPACKED
            | PixelFormat::BGRA10XRPACKED
            | PixelFormat::BGRA10XRPACKEDSRGB
            | PixelFormat::BGRA10UnormPACKED
            | PixelFormat::BGRA10UnormPACKEDSRGB
            | PixelFormat::BGRA10UnormPACKEDHLG
            | PixelFormat::BGRA10UnormPACKEDPQ
            | PixelFormat::BGRA10Uint
            | PixelFormat::BGRA10Unorm
            | PixelFormat::BGRA10UnormSRGB
            | PixelFormat::BGRA10UnormHLG
            | PixelFormat::BGRA10UnormPQ
            | PixelFormat::R10UintX6
            | PixelFormat::R10UintPACKED
            | PixelFormat::RG10UintX12
            | PixelFormat::RG10UintPACKED
            | PixelFormat::R12UintX4
            | PixelFormat::R12UintPACKED
            | PixelFormat::RG12UintX8
            | PixelFormat::RG12UintPACKED
            | PixelFormat::RGB10A8Uint2P
    };
}

/// The pattern of the formats this crate holds for copies alone ([`FormatEmulation::CopiesOnly`],
/// [`copies_only`]).
macro_rules! formats_held_for_copies {
    () => {
        PixelFormat::ARGB8UnormSRGB
            | PixelFormat::YCBCR84221P
            | PixelFormat::YCBCR104441P
            | PixelFormat::YCBCR84221PSRGB
            | PixelFormat::YCBCR104441PSRGB
            | PixelFormat::YCBCRA84441P
            | PixelFormat::YCBCR84221PREV
            | PixelFormat::YCBCR104441PPQ
            | PixelFormat::YCBCR104441PXR
            | PixelFormat::YCBCR104441PHLG
            | PixelFormat::RGB10A2UnormPQ
            | PixelFormat::RGB10A2UnormHLG
            | PixelFormat::BGR10A2UnormSRGB
            | PixelFormat::BGR10A2UnormPQ
            | PixelFormat::R12UnormX4
            | PixelFormat::R12UnormX4PQ
            | PixelFormat::R12UnormX4HLG
            | PixelFormat::RG12UnormX8
            | PixelFormat::R10UnormX6PQ
            | PixelFormat::R10UnormX6HLG
    };
}

/// Whether this crate holds a texture of `pf` for copies alone ([`FormatEmulation::CopiesOnly`]):
/// Apple's one-plane YCbCr formats (4:2:2 and 4:4:4, their `_sRGB`, reversed, PQ, HLG and
/// extended-range forms), the padded 10- and 12-bit display formats not held otherwise
/// (`R12Unorm_X4`, `RG12Unorm_X8` and the PQ and HLG forms of `R10Unorm_X6` and `R12Unorm_X4`),
/// the transfer-function twins of `RGB10A2Unorm` and `BGR10A2Unorm` (`_PQ`, `_HLG`, `_sRGB`), and
/// `ARGB8Unorm_sRGB`.
///
/// Measured on an Apple M3 Max under macOS 27.0.1, plain Metal (the `format-footprints-*`
/// conformance recordings): `newTextureWithDescriptor:` makes a texture of each in every texture
/// type its type rules take (no cube of a one-plane YCbCr format), in `Shared` and `Private`
/// storage, and `replaceRegion:` and
/// `getBytes:` move each texel's bytes unchanged, 2 or 4 a texel ([`footprint()`]'s element), a
/// fresh texture's reading zero; where Metal keeps the texture compressed (seven of the padded
/// formats, 16 by 16 under `ShaderRead`) both host copies leave their destinations as they were,
/// which the runtime does not follow (`docs/API.md`, accepted differences). What a function
/// reads from one, which transfer function or chroma reconstruction it applies, is unmeasured:
/// for `ARGB8Unorm_sRGB`, no Vulkan format applies the sRGB transfer to the three channels Metal's
/// does (every `_SRGB` format encodes the word's low three and leaves the fourth linear, and
/// Metal's alpha is the low byte here, which a view's swizzle cannot move: conversion runs before
/// it), so its reads need a decode of the codes in the shader; the others' reads are not measured
/// at all. So every use but a copy stays refused `NotImplemented(Format)`.
pub fn copies_only(pf: PixelFormat) -> bool {
    matches!(pf, formats_held_for_copies!())
}

/// [`copies_only`]'s candidate for `pf`: the unsigned integer format of its texel's bytes, the
/// element [`footprint()`] counts.
fn copies_only_repr(pf: PixelFormat) -> Repr {
    let bytes = match footprint(pf) {
        Some(Footprint::Tiled { bytes, .. } | Footprint::OnePlane { bytes, .. }) => bytes,
        _ => return Repr::NotImplemented,
    };
    let format = match bytes {
        2 => vk::Format::R16_UINT,
        4 => vk::Format::R32_UINT,
        _ => return Repr::NotImplemented,
    };
    color(vec![combined(format, FormatEmulation::CopiesOnly)])
}

/// The texel extent of one block of the compressed format `pf`, `None` for an uncompressed one.
///
/// Metal states this nowhere: `MTLPixelFormat` has no block-extent getter, and a program that
/// needs the number reads it off Apple's format tables. It is still a fact of the format and not
/// of any one use of it, so it lives here beside the rest of what a format is, and every caller
/// that has to round an extent up to whole blocks — a copy's region, a level's row pitch, the
/// blocks a `replaceRegion:` hands over — reads this rather than keeping a table of its own.
///
/// Every compressed format Metal names answers, the ones this crate holds no texture of
/// included: ASTC's 4x2 and 8x4 footprints, which no Vulkan ASTC block has, answer `[4, 2]` and
/// `[8, 4]`, because the extent is what decides the type rules Metal applies to a texture of the
/// format and those rules hold whether or not a device can sample it. An ASTC format's three
/// forms — `_LDR`, `_sRGB` and `_HDR` — share one footprint, since the profile changes how a
/// block decodes and not how many texels it covers.
///
/// A block's **bytes** are not here: they are a property of the Vulkan format this crate maps
/// `pf` to, which [`vk_format`] answers, and the two numbers are wanted in different places.
pub fn block_extent(pf: PixelFormat) -> Option<[u32; 2]> {
    use PixelFormat as P;
    Some(match pf {
        P::BC1RGBA
        | P::BC1RGBASRGB
        | P::BC2RGBA
        | P::BC2RGBASRGB
        | P::BC3RGBA
        | P::BC3RGBASRGB
        | P::BC4RUnorm
        | P::BC4RSnorm
        | P::BC5RGUnorm
        | P::BC5RGSnorm
        | P::BC6HRGBFloat
        | P::BC6HRGBUfloat
        | P::BC7RGBAUnorm
        | P::BC7RGBAUnormSRGB
        | P::EACR11Unorm
        | P::EACR11Snorm
        | P::EACRG11Unorm
        | P::EACRG11Snorm
        | P::EACRGBA8
        | P::EACRGBA8SRGB
        | P::ETC2RGB8
        | P::ETC2RGB8SRGB
        | P::ETC2RGB8A1
        | P::ETC2RGB8A1SRGB
        | P::PVRTCRGB4BPP
        | P::PVRTCRGB4BPPSRGB
        | P::PVRTCRGBA4BPP
        | P::PVRTCRGBA4BPPSRGB
        | P::ASTC4x4LDR
        | P::ASTC4x4SRGB
        | P::ASTC4x4HDR => [4, 4],
        P::PVRTCRGB2BPP | P::PVRTCRGB2BPPSRGB | P::PVRTCRGBA2BPP | P::PVRTCRGBA2BPPSRGB => [8, 4],
        P::ASTC5x4LDR | P::ASTC5x4SRGB | P::ASTC5x4HDR => [5, 4],
        P::ASTC5x5LDR | P::ASTC5x5SRGB | P::ASTC5x5HDR => [5, 5],
        P::ASTC6x5LDR | P::ASTC6x5SRGB | P::ASTC6x5HDR => [6, 5],
        P::ASTC6x6LDR | P::ASTC6x6SRGB | P::ASTC6x6HDR => [6, 6],
        P::ASTC8x5LDR | P::ASTC8x5SRGB | P::ASTC8x5HDR => [8, 5],
        P::ASTC8x6LDR | P::ASTC8x6SRGB | P::ASTC8x6HDR => [8, 6],
        P::ASTC8x8LDR | P::ASTC8x8SRGB | P::ASTC8x8HDR => [8, 8],
        P::ASTC10x5LDR | P::ASTC10x5SRGB | P::ASTC10x5HDR => [10, 5],
        P::ASTC10x6LDR | P::ASTC10x6SRGB | P::ASTC10x6HDR => [10, 6],
        P::ASTC10x8LDR | P::ASTC10x8SRGB | P::ASTC10x8HDR => [10, 8],
        P::ASTC10x10LDR | P::ASTC10x10SRGB | P::ASTC10x10HDR => [10, 10],
        P::ASTC12x10LDR | P::ASTC12x10SRGB | P::ASTC12x10HDR => [12, 10],
        P::ASTC12x12LDR | P::ASTC12x12SRGB | P::ASTC12x12HDR => [12, 12],
        P::ASTC4x2LDR | P::ASTC4x2SRGB | P::ASTC4x2HDR => [4, 2],
        P::ASTC8x4LDR | P::ASTC8x4SRGB | P::ASTC8x4HDR => [8, 4],
        _ => return None,
    })
}

/// Whether `pf`'s image holds Metal's channels rotated ([`FormatEmulation::RotatedView`],
/// `ARGB8Unorm`): a color attachment of it takes the function's output, its clear color and its
/// write mask through [`to_rotated_image`], and its border texel is read through the rotation.
pub fn rotated_channels(pf: PixelFormat) -> bool {
    match repr(pf) {
        Repr::Candidates(_, candidates) => candidates
            .first()
            .is_some_and(|c| c.emulation == FormatEmulation::RotatedView),
        Repr::NotImplemented | Repr::NotAFormat => false,
    }
}

/// Whether a texture of `pf` holds Metal's alpha in its image's red on `profile`
/// ([`FormatEmulation::AlphaInRed`]: `A8Unorm` on a device that holds no `A8_UNORM` image, for
/// sampling, storage or attachments): its image is [`alpha_in_red_format`]'s for every use, its
/// storage choice `StorageImageClass::AlphaInRed`, and a color attachment of it takes the
/// function's output, its clear color and its write mask through [`to_rotated_image`] as
/// [`rotated_channels`]' formats do (the rotation's red is Metal's alpha), and its blend in red
/// (`pipeline::rotated_blend::alpha_in_red_blend`).
pub fn alpha_in_red(pf: PixelFormat, profile: &DeviceProfile) -> bool {
    let held = |own: vk::Format| {
        [
            FormatUsage::SampledImage,
            FormatUsage::StorageImage,
            FormatUsage::ColorAttachment,
        ]
        .into_iter()
        .any(|usage| profile.supports_format(own, usage))
    };
    alpha_in_red_format(pf).is_some() && direct_format(pf).is_some_and(|own| !held(own))
}

/// The format of `pf`'s image where the device holds no image of its direct format and `pf`
/// holds Metal's alpha in red ([`FormatEmulation::AlphaInRed`]): `R8_UNORM` for `A8Unorm`,
/// `None` for every other format.
pub fn alpha_in_red_format(pf: PixelFormat) -> Option<vk::Format> {
    match repr(pf) {
        Repr::Candidates(_, candidates) => candidates
            .iter()
            .find(|c| c.emulation == FormatEmulation::AlphaInRed)
            .map(|c| c.format),
        Repr::NotImplemented | Repr::NotAFormat => None,
    }
}

/// The candidate of an RGBX format held in its RGBA twin `format`
/// ([`FormatEmulation::XChannel`]): sampled through a view that reads alpha as one.
fn x_channel_twin(format: vk::Format) -> Repr {
    use vk::ComponentSwizzle as S;
    color(vec![Candidate {
        format,
        components: vk::ComponentMapping {
            r: S::IDENTITY,
            g: S::IDENTITY,
            b: S::IDENTITY,
            a: S::ONE,
        },
        emulation: FormatEmulation::XChannel,
    }])
}

/// Whether `pf` is one of Apple's RGBX formats, held in its RGBA twin
/// ([`FormatEmulation::XChannel`]): `RGBX8Unorm`, its `_sRGB` twin, `RGBX8Snorm`, `RGBX8Uint`,
/// `RGBX8Sint`, `RGBX16Uint`, `RGBX16Sint`, `RGBX16Float`, `RGBX32Uint`, `RGBX32Sint` and
/// `RGBX32Float`. Measured on an Apple M4 under macOS 27.0.1 (our own probes, each format beside
/// its RGBA twin on the same bytes and values): a texel is the twin's bytes, and its red, green and
/// blue read, sample, gather and convert as the twin's; every read of the fourth field (Metal's X)
/// gives alpha 1 (`1.0`, or the integer 1): a function's read and sample, a gather of alpha, a read
/// out of bounds, a border texel of any border color, a texture buffer's read, a framebuffer fetch
/// and a blend's destination alpha. The GPU's stores write X as the bits of the green field they
/// store: a function's writes (the texels written alone; a texture buffer's too), and, through
/// `RGBX8Unorm`, `RGBX16Float` and `RGBX32Float`, the formats Metal renders into, a render pass's
/// tiles, a resolve, the samples of a multisample texture and the levels `generateMipmaps`
/// computes. A CPU copy and a blit move the bytes as they are, and a view of another format reads
/// and writes them as its own.
pub fn x_channel(pf: PixelFormat) -> bool {
    match repr(pf) {
        Repr::Candidates(_, candidates) => candidates
            .first()
            .is_some_and(|c| c.emulation == FormatEmulation::XChannel),
        Repr::NotImplemented | Repr::NotAFormat => false,
    }
}

/// Metal's channels `[red, green, blue, alpha]` as the image of a
/// [`FormatEmulation::RotatedView`] format holds them, in its red, green, blue and alpha: alpha,
/// red, green, blue.
pub fn to_rotated_image<T: Copy>(metal: [T; 4]) -> [T; 4] {
    [metal[3], metal[0], metal[1], metal[2]]
}

/// The candidate table's entry for `pf` ([`make_repr`]): the table is made once, for every format,
/// at the first ask. A draw asks it of its pass's and its textures' formats, a dozen times each,
/// and each entry made anew allocated its candidates.
fn repr(pf: PixelFormat) -> &'static Repr {
    static TABLE: OnceLock<Vec<Repr>> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let len = PixelFormat::ALL
            .iter()
            .map(|pf| pf.as_raw() as usize + 1)
            .max()
            .unwrap_or(0);
        let mut table: Vec<Repr> = (0..len).map(|_| Repr::NotAFormat).collect();
        for &pf in PixelFormat::ALL {
            table[pf.as_raw() as usize] = make_repr(pf);
        }
        table
    });
    &table[pf.as_raw() as usize]
}

/// The candidate table. Order is preference: the direct format first.
fn make_repr(pf: PixelFormat) -> Repr {
    use vk::ComponentSwizzle as S;
    use vk::Format as F;
    use FormatEmulation as E;
    use PixelFormat as P;
    let depth = vk::ImageAspectFlags::DEPTH;
    let stencil = vk::ImageAspectFlags::STENCIL;
    let depth_stencil = depth | stencil;
    match pf {
        P::Invalid | P::Unspecialized => Repr::NotAFormat,
        // Metal presents (0, 0, 0, a), as `VK_FORMAT_A8_UNORM` does (core 1.4 or
        // `VK_KHR_maintenance5`). Without it, the byte is `R8_UNORM`'s, its alpha in red.
        P::A8Unorm => color(vec![
            direct(F::A8_UNORM),
            Candidate {
                format: F::R8_UNORM,
                components: vk::ComponentMapping {
                    r: S::ZERO,
                    g: S::ZERO,
                    b: S::ZERO,
                    a: S::R,
                },
                emulation: E::AlphaInRed,
            },
        ]),
        P::R8Unorm => one(F::R8_UNORM),
        P::R8UnormSRGB => one(F::R8_SRGB),
        P::R8Snorm => one(F::R8_SNORM),
        P::R8Uint => one(F::R8_UINT),
        P::R8Sint => one(F::R8_SINT),
        P::R16Unorm => one(F::R16_UNORM),
        P::R16Snorm => one(F::R16_SNORM),
        P::R16Uint => one(F::R16_UINT),
        P::R16Sint => one(F::R16_SINT),
        P::R16Float => one(F::R16_SFLOAT),
        P::RG8Unorm => one(F::R8G8_UNORM),
        P::RG8UnormSRGB => one(F::R8G8_SRGB),
        P::RG8Snorm => one(F::R8G8_SNORM),
        P::RG8Uint => one(F::R8G8_UINT),
        P::RG8Sint => one(F::R8G8_SINT),
        P::B5G6R5Unorm => color(vec![
            direct(F::R5G6B5_UNORM_PACK16),
            red_blue_twin(F::B5G6R5_UNORM_PACK16),
        ]),
        P::A1BGR5Unorm => color(vec![
            direct(F::R5G5B5A1_UNORM_PACK16),
            red_blue_twin(F::B5G5R5A1_UNORM_PACK16),
        ]),
        P::ABGR4Unorm => color(vec![
            direct(F::R4G4B4A4_UNORM_PACK16),
            red_blue_twin(F::B4G4R4A4_UNORM_PACK16),
        ]),
        // Blue in bits 0-3, then green, red and alpha, by the packed naming the module docs
        // state and `ABGR4Unorm`'s own candidates hold: `A4R4G4B4_UNORM_PACK16`'s word, bit for
        // bit, and its red-blue twin (both core 1.3, or `VK_EXT_4444_formats`). `ABGR4Unorm`'s
        // core-1.0 words hold the same bits with the channels one place over, but only a
        // rotating view reads them back, and what Metal's opaque-black border reads through
        // this format's rotation is unmeasured (`ARGB8Unorm`'s was measured, and is not alpha),
        // so a device without the 4-bit words of Metal's own channel order is refused the
        // version or the extension that exposes them.
        P::BGRA4Unorm => color(vec![
            direct(F::A4R4G4B4_UNORM_PACK16),
            red_blue_twin(F::A4B4G4R4_UNORM_PACK16),
        ]),
        P::BGR5A1Unorm => one(F::A1R5G5B5_UNORM_PACK16),
        P::R32Uint => one(F::R32_UINT),
        P::R32Sint => one(F::R32_SINT),
        P::R32Float => one(F::R32_SFLOAT),
        P::RG16Unorm => one(F::R16G16_UNORM),
        P::RG16Snorm => one(F::R16G16_SNORM),
        P::RG16Uint => one(F::R16G16_UINT),
        P::RG16Sint => one(F::R16G16_SINT),
        P::RG16Float => one(F::R16G16_SFLOAT),
        P::RGBA8Unorm => color(vec![
            direct(F::R8G8B8A8_UNORM),
            red_blue_twin(F::B8G8R8A8_UNORM),
        ]),
        P::RGBA8UnormSRGB => color(vec![
            direct(F::R8G8B8A8_SRGB),
            red_blue_twin(F::B8G8R8A8_SRGB),
        ]),
        P::RGBA8Snorm => one(F::R8G8B8A8_SNORM),
        P::RGBA8Uint => one(F::R8G8B8A8_UINT),
        P::RGBA8Sint => one(F::R8G8B8A8_SINT),
        P::BGRA8Unorm => color(vec![
            direct(F::B8G8R8A8_UNORM),
            red_blue_twin(F::R8G8B8A8_UNORM),
        ]),
        P::BGRA8UnormSRGB => color(vec![
            direct(F::B8G8R8A8_SRGB),
            red_blue_twin(F::R8G8B8A8_SRGB),
        ]),
        // Alpha in byte 0, then red, green, and blue (measured): no Vulkan format has that order,
        // so its bytes are `R8G8B8A8_UNORM` read through a rotating view.
        P::ARGB8Unorm => color(vec![Candidate {
            format: F::R8G8B8A8_UNORM,
            components: vk::ComponentMapping {
                r: S::G,
                g: S::B,
                b: S::A,
                a: S::R,
            },
            emulation: FormatEmulation::RotatedView,
        }]),
        P::RGB10A2Unorm => color(vec![
            direct(F::A2B10G10R10_UNORM_PACK32),
            red_blue_twin(F::A2R10G10B10_UNORM_PACK32),
        ]),
        P::RGB10A2Uint => color(vec![
            direct(F::A2B10G10R10_UINT_PACK32),
            red_blue_twin(F::A2R10G10B10_UINT_PACK32),
        ]),
        P::RG11B10Float => one(F::B10G11R11_UFLOAT_PACK32),
        P::RGB9E5Float => one(F::E5B9G9R9_UFLOAT_PACK32),
        P::BGR10A2Unorm => color(vec![
            direct(F::A2R10G10B10_UNORM_PACK32),
            red_blue_twin(F::A2B10G10R10_UNORM_PACK32),
        ]),
        // Apple's extended-range formats: 10-bit codes `c` of the value `(c - 384) / 510`
        // (sRGB-encoded in the `_sRGB` twins), which no Vulkan format has.
        // `BGR10_XR`, `BGR10_XR_sRGB` and `BGRA10_XR` in the UNORM format of their bits, whose
        // fields a function maps to Metal's values ([`FormatEmulation::ExtendedRangeUnorm`]).
        // Both twins share their image, including a storage view of its raw words. Use
        // the low red field for Metal blue and leave the R32_UINT view's bytes in place.
        P::BGR10XR | P::BGR10XRSRGB => color(vec![Candidate {
            format: F::A2B10G10R10_UNORM_PACK32,
            components: vk::ComponentMapping {
                r: S::B,
                g: S::G,
                b: S::R,
                a: S::ONE,
            },
            emulation: E::ExtendedRangeUnorm,
        }]),
        P::BGRA10XR => color(vec![Candidate {
            format: F::R16G16B16A16_UNORM,
            components: vk::ComponentMapping {
                r: S::B,
                g: S::G,
                b: S::R,
                a: S::A,
            },
            emulation: E::ExtendedRangeUnorm,
        }]),
        P::BGRA10XRSRGB => color(vec![combined(F::R16G16B16A16_UINT, E::ExtendedRange)]),
        // `RGB10A8_2P_XR10`'s color plane in the UNORM format of its words, and its
        // alpha plane in an image of its own ([`second_plane`]); its `_sRGB` twin's two planes
        // side by side in one image, raw.
        P::RGB10A82PXR10 => color(vec![Candidate {
            format: F::A2R10G10B10_UNORM_PACK32,
            components: vk::ComponentMapping {
                r: S::IDENTITY,
                g: S::IDENTITY,
                b: S::IDENTITY,
                a: S::ONE,
            },
            emulation: E::ExtendedRangeUnorm,
        }]),
        P::RGB10A82PXR10SRGB => color(vec![combined(F::R32G32_UINT, E::ExtendedRange)]),
        // The padded 10-bit formats: each code in a 16-bit word's top bits, held raw in the
        // integer format of the words ([`ExtendedRange::R10X6`]).
        P::R10UnormX6 | P::R10UnormX6SRGB => color(vec![combined(F::R16_UINT, E::ExtendedRange)]),
        P::RG10UnormX12 | P::RG10UnormX12SRGB => {
            color(vec![combined(F::R16G16_UINT, E::ExtendedRange)])
        }
        // `RGB10A2Unorm`'s word, its color codes sRGB-encoded by Metal's own tables, which no
        // Vulkan format has: held raw ([`ExtendedRange::Rgb10A2Srgb`]).
        P::RGB10A2UnormSRGB => color(vec![combined(F::R32_UINT, E::ExtendedRange)]),
        // The bfloat formats: each code held raw in the integer format of its words.
        P::R16Bfloat => color(vec![combined(F::R16_UINT, E::Bfloat)]),
        P::RG16Bfloat => color(vec![combined(F::R16G16_UINT, E::Bfloat)]),
        P::RGBA16Bfloat => color(vec![combined(F::R16G16B16A16_UINT, E::Bfloat)]),
        P::RG32Uint => one(F::R32G32_UINT),
        P::RG32Sint => one(F::R32G32_SINT),
        P::RG32Float => one(F::R32G32_SFLOAT),
        P::RGBA16Unorm => one(F::R16G16B16A16_UNORM),
        P::RGBA16Snorm => one(F::R16G16B16A16_SNORM),
        P::RGBA16Uint => one(F::R16G16B16A16_UINT),
        P::RGBA16Sint => one(F::R16G16B16A16_SINT),
        P::RGBA16Float => one(F::R16G16B16A16_SFLOAT),
        P::RGBA32Uint => one(F::R32G32B32A32_UINT),
        P::RGBA32Sint => one(F::R32G32B32A32_SINT),
        P::RGBA32Float => one(F::R32G32B32A32_SFLOAT),
        // Apple's RGBX formats: the RGBA twin's bytes, the fourth field read as alpha 1.
        P::RGBX8Unorm => x_channel_twin(F::R8G8B8A8_UNORM),
        P::RGBX8UnormSRGB => x_channel_twin(F::R8G8B8A8_SRGB),
        P::RGBX8Snorm => x_channel_twin(F::R8G8B8A8_SNORM),
        P::RGBX8Uint => x_channel_twin(F::R8G8B8A8_UINT),
        P::RGBX8Sint => x_channel_twin(F::R8G8B8A8_SINT),
        P::RGBX16Uint => x_channel_twin(F::R16G16B16A16_UINT),
        P::RGBX16Sint => x_channel_twin(F::R16G16B16A16_SINT),
        P::RGBX16Float => x_channel_twin(F::R16G16B16A16_SFLOAT),
        P::RGBX32Uint => x_channel_twin(F::R32G32B32A32_UINT),
        P::RGBX32Sint => x_channel_twin(F::R32G32B32A32_SINT),
        P::RGBX32Float => x_channel_twin(F::R32G32B32A32_SFLOAT),
        P::BC1RGBA => one(F::BC1_RGBA_UNORM_BLOCK),
        P::BC1RGBASRGB => one(F::BC1_RGBA_SRGB_BLOCK),
        P::BC2RGBA => one(F::BC2_UNORM_BLOCK),
        P::BC2RGBASRGB => one(F::BC2_SRGB_BLOCK),
        P::BC3RGBA => one(F::BC3_UNORM_BLOCK),
        P::BC3RGBASRGB => one(F::BC3_SRGB_BLOCK),
        P::BC4RUnorm => one(F::BC4_UNORM_BLOCK),
        P::BC4RSnorm => one(F::BC4_SNORM_BLOCK),
        P::BC5RGUnorm => one(F::BC5_UNORM_BLOCK),
        P::BC5RGSnorm => one(F::BC5_SNORM_BLOCK),
        P::BC6HRGBFloat => one(F::BC6H_SFLOAT_BLOCK),
        P::BC6HRGBUfloat => one(F::BC6H_UFLOAT_BLOCK),
        P::BC7RGBAUnorm => one(F::BC7_UNORM_BLOCK),
        P::BC7RGBAUnormSRGB => one(F::BC7_SRGB_BLOCK),
        // PVRTC1 blocks behind `VK_IMG_format_pvrtc` (never promoted), else the decoded twin's
        // view of their codes (`FormatEmulation::Decoded`). Vulkan has only the RGBA formats;
        // reading Metal's RGB formats through them needs the alpha a decoder returns for RGB
        // data, which is not established (a swizzle to one would assume it), so those take the
        // twin alone.
        P::PVRTCRGBA2BPP => decoded(F::PVRTC1_2BPP_UNORM_BLOCK_IMG, F::R8G8B8A8_UNORM),
        P::PVRTCRGBA2BPPSRGB => decoded(F::PVRTC1_2BPP_SRGB_BLOCK_IMG, F::R8G8B8A8_SRGB),
        P::PVRTCRGBA4BPP => decoded(F::PVRTC1_4BPP_UNORM_BLOCK_IMG, F::R8G8B8A8_UNORM),
        P::PVRTCRGBA4BPPSRGB => decoded(F::PVRTC1_4BPP_SRGB_BLOCK_IMG, F::R8G8B8A8_SRGB),
        P::PVRTCRGB2BPP | P::PVRTCRGB4BPP => {
            color(vec![combined(F::R8G8B8A8_UNORM, FormatEmulation::Decoded)])
        }
        P::PVRTCRGB2BPPSRGB | P::PVRTCRGB4BPPSRGB => {
            color(vec![combined(F::R8G8B8A8_SRGB, FormatEmulation::Decoded)])
        }
        // ETC2 and EAC: the block, else the decoded twin's view (`FormatEmulation::Decoded`) of
        // its codes, or an 11-bit format's compact texels (`bind::EtcTexels`).
        P::EACR11Unorm => decoded(F::EAC_R11_UNORM_BLOCK, F::R16_UNORM),
        P::EACR11Snorm => decoded(F::EAC_R11_SNORM_BLOCK, F::R16_SNORM),
        P::EACRG11Unorm => decoded(F::EAC_R11G11_UNORM_BLOCK, F::R16G16_UNORM),
        P::EACRG11Snorm => decoded(F::EAC_R11G11_SNORM_BLOCK, F::R16G16_SNORM),
        P::EACRGBA8 => decoded(F::ETC2_R8G8B8A8_UNORM_BLOCK, F::R8G8B8A8_UNORM),
        P::EACRGBA8SRGB => decoded(F::ETC2_R8G8B8A8_SRGB_BLOCK, F::R8G8B8A8_SRGB),
        P::ETC2RGB8 => decoded(F::ETC2_R8G8B8_UNORM_BLOCK, F::R8G8B8A8_UNORM),
        P::ETC2RGB8SRGB => decoded(F::ETC2_R8G8B8_SRGB_BLOCK, F::R8G8B8A8_SRGB),
        P::ETC2RGB8A1 => decoded(F::ETC2_R8G8B8A1_UNORM_BLOCK, F::R8G8B8A8_UNORM),
        P::ETC2RGB8A1SRGB => decoded(F::ETC2_R8G8B8A1_SRGB_BLOCK, F::R8G8B8A8_SRGB),
        // ASTC LDR: the block, else the decoded twin's view (`FormatEmulation::Decoded`).
        P::ASTC4x4SRGB => decoded(F::ASTC_4X4_SRGB_BLOCK, F::R8G8B8A8_SRGB),
        P::ASTC5x4SRGB => decoded(F::ASTC_5X4_SRGB_BLOCK, F::R8G8B8A8_SRGB),
        P::ASTC5x5SRGB => decoded(F::ASTC_5X5_SRGB_BLOCK, F::R8G8B8A8_SRGB),
        P::ASTC6x5SRGB => decoded(F::ASTC_6X5_SRGB_BLOCK, F::R8G8B8A8_SRGB),
        P::ASTC6x6SRGB => decoded(F::ASTC_6X6_SRGB_BLOCK, F::R8G8B8A8_SRGB),
        P::ASTC8x5SRGB => decoded(F::ASTC_8X5_SRGB_BLOCK, F::R8G8B8A8_SRGB),
        P::ASTC8x6SRGB => decoded(F::ASTC_8X6_SRGB_BLOCK, F::R8G8B8A8_SRGB),
        P::ASTC8x8SRGB => decoded(F::ASTC_8X8_SRGB_BLOCK, F::R8G8B8A8_SRGB),
        P::ASTC10x5SRGB => decoded(F::ASTC_10X5_SRGB_BLOCK, F::R8G8B8A8_SRGB),
        P::ASTC10x6SRGB => decoded(F::ASTC_10X6_SRGB_BLOCK, F::R8G8B8A8_SRGB),
        P::ASTC10x8SRGB => decoded(F::ASTC_10X8_SRGB_BLOCK, F::R8G8B8A8_SRGB),
        P::ASTC10x10SRGB => decoded(F::ASTC_10X10_SRGB_BLOCK, F::R8G8B8A8_SRGB),
        P::ASTC12x10SRGB => decoded(F::ASTC_12X10_SRGB_BLOCK, F::R8G8B8A8_SRGB),
        P::ASTC12x12SRGB => decoded(F::ASTC_12X12_SRGB_BLOCK, F::R8G8B8A8_SRGB),
        P::ASTC4x4LDR => decoded(F::ASTC_4X4_UNORM_BLOCK, F::R8G8B8A8_UNORM),
        P::ASTC5x4LDR => decoded(F::ASTC_5X4_UNORM_BLOCK, F::R8G8B8A8_UNORM),
        P::ASTC5x5LDR => decoded(F::ASTC_5X5_UNORM_BLOCK, F::R8G8B8A8_UNORM),
        P::ASTC6x5LDR => decoded(F::ASTC_6X5_UNORM_BLOCK, F::R8G8B8A8_UNORM),
        P::ASTC6x6LDR => decoded(F::ASTC_6X6_UNORM_BLOCK, F::R8G8B8A8_UNORM),
        P::ASTC8x5LDR => decoded(F::ASTC_8X5_UNORM_BLOCK, F::R8G8B8A8_UNORM),
        P::ASTC8x6LDR => decoded(F::ASTC_8X6_UNORM_BLOCK, F::R8G8B8A8_UNORM),
        P::ASTC8x8LDR => decoded(F::ASTC_8X8_UNORM_BLOCK, F::R8G8B8A8_UNORM),
        P::ASTC10x5LDR => decoded(F::ASTC_10X5_UNORM_BLOCK, F::R8G8B8A8_UNORM),
        P::ASTC10x6LDR => decoded(F::ASTC_10X6_UNORM_BLOCK, F::R8G8B8A8_UNORM),
        P::ASTC10x8LDR => decoded(F::ASTC_10X8_UNORM_BLOCK, F::R8G8B8A8_UNORM),
        P::ASTC10x10LDR => decoded(F::ASTC_10X10_UNORM_BLOCK, F::R8G8B8A8_UNORM),
        P::ASTC12x10LDR => decoded(F::ASTC_12X10_UNORM_BLOCK, F::R8G8B8A8_UNORM),
        P::ASTC12x12LDR => decoded(F::ASTC_12X12_UNORM_BLOCK, F::R8G8B8A8_UNORM),
        // The ASTC HDR profile: the `SFLOAT` blocks (core 1.3 or
        // `VK_EXT_texture_compression_astc_hdr`), else the decoded twin's view
        // (`FormatEmulation::Decoded`) of Metal's half-precision values. Like every compressed
        // format the blocks are usable where the format properties say so;
        // `textureCompressionASTC_HDR` only guarantees that.
        P::ASTC4x4HDR => decoded(F::ASTC_4X4_SFLOAT_BLOCK, F::R16G16B16A16_SFLOAT),
        P::ASTC5x4HDR => decoded(F::ASTC_5X4_SFLOAT_BLOCK, F::R16G16B16A16_SFLOAT),
        P::ASTC5x5HDR => decoded(F::ASTC_5X5_SFLOAT_BLOCK, F::R16G16B16A16_SFLOAT),
        P::ASTC6x5HDR => decoded(F::ASTC_6X5_SFLOAT_BLOCK, F::R16G16B16A16_SFLOAT),
        P::ASTC6x6HDR => decoded(F::ASTC_6X6_SFLOAT_BLOCK, F::R16G16B16A16_SFLOAT),
        P::ASTC8x5HDR => decoded(F::ASTC_8X5_SFLOAT_BLOCK, F::R16G16B16A16_SFLOAT),
        P::ASTC8x6HDR => decoded(F::ASTC_8X6_SFLOAT_BLOCK, F::R16G16B16A16_SFLOAT),
        P::ASTC8x8HDR => decoded(F::ASTC_8X8_SFLOAT_BLOCK, F::R16G16B16A16_SFLOAT),
        P::ASTC10x5HDR => decoded(F::ASTC_10X5_SFLOAT_BLOCK, F::R16G16B16A16_SFLOAT),
        P::ASTC10x6HDR => decoded(F::ASTC_10X6_SFLOAT_BLOCK, F::R16G16B16A16_SFLOAT),
        P::ASTC10x8HDR => decoded(F::ASTC_10X8_SFLOAT_BLOCK, F::R16G16B16A16_SFLOAT),
        P::ASTC10x10HDR => decoded(F::ASTC_10X10_SFLOAT_BLOCK, F::R16G16B16A16_SFLOAT),
        P::ASTC12x10HDR => decoded(F::ASTC_12X10_SFLOAT_BLOCK, F::R16G16B16A16_SFLOAT),
        P::ASTC12x12HDR => decoded(F::ASTC_12X12_SFLOAT_BLOCK, F::R16G16B16A16_SFLOAT),
        // 4:2:2: `G8B8G8R8_422_UNORM`/`B8G8R8G8_422_UNORM` exist (core 1.1), but a view of them
        // needs a sampler Y′CbCr conversion (VUID-VkImageViewCreateInfo-format-06415), whose
        // chroma reconstruction is the implementation's. The bytes are held as `R8G8_UNORM`
        // texels, which a function decodes as Metal does (`FormatEmulation::ChromaPairs`).
        P::GBGR422 | P::BGRG422 => {
            color(vec![combined(F::R8G8_UNORM, FormatEmulation::ChromaPairs)])
        }
        two_plane_ycbcr!() => ycbcr_repr(pf),
        // Formats Metal makes no texture of from a descriptor alone; one over
        // an IOSurface plane is not modelled.
        P::RGBA16FloatXR | P::AnyDepth | P::AnyStencil => Repr::NotImplemented,
        // ASTC's 4x2 and 8x4 footprints, which Metal makes textures of: no Vulkan ASTC block has
        // them, so their blocks lie in a carrier on every device and a function reads the decoded
        // twin's view (`FormatEmulation::Decoded`) alone.
        P::ASTC4x2LDR | P::ASTC8x4LDR => {
            color(vec![combined(F::R8G8B8A8_UNORM, FormatEmulation::Decoded)])
        }
        P::ASTC4x2SRGB | P::ASTC8x4SRGB => {
            color(vec![combined(F::R8G8B8A8_SRGB, FormatEmulation::Decoded)])
        }
        P::ASTC4x2HDR | P::ASTC8x4HDR => color(vec![combined(
            F::R16G16B16A16_SFLOAT,
            FormatEmulation::Decoded,
        )]),
        formats_named_not_held!() => Repr::NotImplemented,
        formats_held_for_copies!() => copies_only_repr(pf),
        P::Depth16Unorm => Repr::Candidates(depth, vec![direct(F::D16_UNORM)]),
        P::Depth32Float => Repr::Candidates(
            depth,
            vec![
                direct(F::D32_SFLOAT),
                combined(F::D32_SFLOAT_S8_UINT, E::DepthInCombined),
            ],
        ),
        P::Stencil8 => Repr::Candidates(
            stencil,
            vec![
                direct(F::S8_UINT),
                combined(F::D32_SFLOAT_S8_UINT, E::StencilInCombined),
                combined(F::D24_UNORM_S8_UINT, E::StencilInCombined),
            ],
        ),
        P::Depth24UnormStencil8 => Repr::Candidates(
            depth_stencil,
            vec![
                direct(F::D24_UNORM_S8_UINT),
                combined(F::D32_SFLOAT_S8_UINT, E::DepthWidened),
            ],
        ),
        P::Depth32FloatStencil8 => {
            Repr::Candidates(depth_stencil, vec![direct(F::D32_SFLOAT_S8_UINT)])
        }
        // Stencil views of the combined formats: the same candidates as the texture they view,
        // so a view maps to its texture's format for the same usages.
        P::X32Stencil8 => Repr::Candidates(stencil, vec![direct(F::D32_SFLOAT_S8_UINT)]),
        P::X24Stencil8 => Repr::Candidates(
            stencil,
            vec![
                direct(F::D24_UNORM_S8_UINT),
                combined(F::D32_SFLOAT_S8_UINT, E::StencilInCombined),
            ],
        ),
    }
}

/// The Vulkan representation of `pf` valid for every usage in `usages` on `profile`.
///
/// Storage usages ask whether the image itself holds a storage-capable format; the shader-side
/// declaration and any alias view come from [`storage_image_choice`].
///
/// Errors: `InvalidDescriptor` for `Invalid`/`Unspecialized`, and
/// `InvalidDescriptor(PixelFormatUsage)` for an attachment usage the format's aspects do not
/// have (a color attachment of a depth or stencil format, a depth/stencil attachment of a color
/// format: Metal rejects both descriptors); `Unsupported{Format}` with `NotRepresentable` or
/// `NotImplemented` for formats without a candidate or when no candidate admits the usages;
/// otherwise `Unsupported{Format}` needing, per candidate, what the profile lacks: the version or
/// extension that exposes its format value where the profile does not, then the `(format, usage)`
/// pairs it does not support.
pub fn vk_format(
    pf: PixelFormat,
    usages: &BTreeSet<FormatUsage>,
    profile: &DeviceProfile,
) -> Result<FormatMapping, Error> {
    let (aspects, candidates) = candidates(pf)?;
    if let Some(&usage) = usages.iter().find(|&&u| !aspects_admit(aspects, u)) {
        return Err(Error::InvalidDescriptor(
            DescriptorError::PixelFormatUsage {
                format: pf.as_raw(),
                usage,
            },
        ));
    }
    let mut alternatives = Vec::new();
    for c in candidates.iter().filter(|c| {
        usages
            .iter()
            .all(|&u| c.emulation.admits(u) && planes_admit(pf, u))
    }) {
        // A format with a second plane that shaders sample, where the device's limits hold no
        // second-plane array.
        let sampled = usages.contains(&FormatUsage::SampledImage);
        let missing: Vec<Capability> = exposure_gap(c.format, profile)
            .into_iter()
            .chain(
                second_plane(pf)
                    .and_then(|_| sampled.then(|| profile.second_plane_limit()).flatten()),
            )
            .chain(
                usages
                    .iter()
                    .filter(|&&usage| !profile.supports_format(c.format, usage))
                    .map(|&usage| Capability::Format {
                        format: c.format,
                        usage,
                    }),
            )
            .chain(view_mapping_gap(c.components, profile))
            .collect();
        if missing.is_empty() {
            return Ok(FormatMapping {
                format: c.format,
                components: c.components,
                aspects,
                emulation: c.emulation,
            });
        }
        alternatives.push(missing);
    }
    if alternatives.is_empty() {
        // No candidate is valid for these usages on any device (e.g. an `A8Unorm` attachment).
        return Err(Unsupported::not_implemented(Feature::Format).into());
    }
    Err(Unsupported::needs_any_of(Feature::Format, alternatives).into())
}

/// Whether a texture of `pf` serves `usage` as far as its second plane goes ([`second_plane`]): a
/// format with one is sampled, rendered (its second plane a color attachment of its own,
/// [`second_plane_attachments`]) and copied; a storage image's write of its second plane is not
/// built, so that usage is not admitted. Every other format's usages are its candidates'.
fn planes_admit(pf: PixelFormat, usage: FormatUsage) -> bool {
    second_plane(pf).is_none() || usage != FormatUsage::StorageImage
}

/// What `profile` lacks to make an image view whose component mapping is `components`:
/// `imageViewFormatSwizzle`, where its portability subset withholds it and the mapping is not the
/// identity (`VUID-VkImageViewCreateInfo-imageViewFormatSwizzle-04465`). A swizzled candidate's
/// view and a Metal texture's swizzle composed onto it are such mappings.
pub(crate) fn view_mapping_gap(
    components: vk::ComponentMapping,
    profile: &DeviceProfile,
) -> Option<Capability> {
    let feature = VkFeature::ImageViewFormatSwizzle;
    (!crate::metal::sampler::is_identity(components)
        && profile.fields().enabled.portability_withholds(feature))
    .then_some(Capability::Feature(feature))
}

/// Whether a format with `aspects` can serve `usage`: color attachments need the color aspect,
/// depth/stencil attachments a depth or stencil aspect; every other usage is decided by the
/// candidates and the profile.
fn aspects_admit(aspects: vk::ImageAspectFlags, usage: FormatUsage) -> bool {
    let depth_stencil = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
    match usage {
        FormatUsage::ColorAttachment | FormatUsage::ColorAttachmentBlend => {
            aspects == vk::ImageAspectFlags::COLOR
        }
        FormatUsage::DepthStencilAttachment => {
            !aspects.is_empty() && depth_stencil.contains(aspects)
        }
        _ => true,
    }
}

/// The version or extension `profile` lacks to use `format`'s enum value.
fn exposure_gap(format: vk::Format, profile: &DeviceProfile) -> Option<Capability> {
    let f = profile.fields();
    format_exposure_gap(format, f.api_version, &f.enabled.extensions)
}

/// The candidates of `pf`, or the refusal for a format without one.
fn candidates(pf: PixelFormat) -> Result<(vk::ImageAspectFlags, &'static [Candidate]), Error> {
    match repr(pf) {
        Repr::Candidates(aspects, candidates) => Ok((*aspects, candidates)),
        Repr::NotImplemented => Err(Unsupported::not_implemented(Feature::Format).into()),
        Repr::NotAFormat => Err(Error::InvalidDescriptor(
            DescriptorError::PlaceholderEnumValue {
                ty: PixelFormat::METAL_NAME,
                value: pf.as_raw(),
            },
        )),
    }
}

/// The UNORM format of an 8-bit sRGB format (`R8Unorm_sRGB`, `RG8Unorm_sRGB`, `RGBA8Unorm_sRGB`,
/// `BGRA8Unorm_sRGB`, `RGBX8Unorm_sRGB`; a BC, PVRTC, ETC2 or EAC sRGB format's unorm form, the
/// same blocks): the same channels and bits, its texels the sRGB format's codes read as `c / 255`.
/// It is the format of an 8-bit sRGB texture's storage view, as Vulkan stores no sRGB format
/// through a storage image (`StorageImageClass::SrgbEncode`); the texture's image is of the sRGB
/// format itself, so a device that does not sample that format holds no sampled texture of it.
/// `None` for any other format.
pub fn srgb_raw_twin(pf: PixelFormat) -> Option<PixelFormat> {
    use PixelFormat as P;
    Some(match pf {
        P::R8UnormSRGB => P::R8Unorm,
        P::RG8UnormSRGB => P::RG8Unorm,
        P::RGBA8UnormSRGB => P::RGBA8Unorm,
        P::BGRA8UnormSRGB => P::BGRA8Unorm,
        P::RGBX8UnormSRGB => P::RGBX8Unorm,
        P::BC1RGBASRGB => P::BC1RGBA,
        P::BC2RGBASRGB => P::BC2RGBA,
        P::BC3RGBASRGB => P::BC3RGBA,
        P::BC7RGBAUnormSRGB => P::BC7RGBAUnorm,
        P::PVRTCRGB2BPPSRGB => P::PVRTCRGB2BPP,
        P::PVRTCRGB4BPPSRGB => P::PVRTCRGB4BPP,
        P::PVRTCRGBA2BPPSRGB => P::PVRTCRGBA2BPP,
        P::PVRTCRGBA4BPPSRGB => P::PVRTCRGBA4BPP,
        P::ETC2RGB8SRGB => P::ETC2RGB8,
        P::ETC2RGB8A1SRGB => P::ETC2RGB8A1,
        P::EACRGBA8SRGB => P::EACRGBA8,
        _ => return None,
    })
}

/// The other member of `pf`'s sRGB pair, the same bits read as linear values or as sRGB codes:
/// an 8-bit format and its sRGB form, a compressed format and its sRGB form, an extended-range
/// format and its sRGB form. Metal views a texture as it whatever the texture's usage (Apple's
/// `MTLTextureUsage.pixelFormatView`: "Don't set this option if your texture view only converts
/// between linear space and sRGB"). `None` for a format with no such pair.
pub fn srgb_sibling(pf: PixelFormat) -> Option<PixelFormat> {
    use PixelFormat as P;
    // The pairs `srgb_raw_twin` leaves out, linear first: ASTC's LDR and sRGB forms decode the
    // same blocks, and the extended-range formats are no twin of a unorm format.
    const PAIRS: [(PixelFormat, PixelFormat); 17] = [
        (P::ASTC4x4LDR, P::ASTC4x4SRGB),
        (P::ASTC5x4LDR, P::ASTC5x4SRGB),
        (P::ASTC5x5LDR, P::ASTC5x5SRGB),
        (P::ASTC6x5LDR, P::ASTC6x5SRGB),
        (P::ASTC6x6LDR, P::ASTC6x6SRGB),
        (P::ASTC8x5LDR, P::ASTC8x5SRGB),
        (P::ASTC8x6LDR, P::ASTC8x6SRGB),
        (P::ASTC8x8LDR, P::ASTC8x8SRGB),
        (P::ASTC10x5LDR, P::ASTC10x5SRGB),
        (P::ASTC10x6LDR, P::ASTC10x6SRGB),
        (P::ASTC10x8LDR, P::ASTC10x8SRGB),
        (P::ASTC10x10LDR, P::ASTC10x10SRGB),
        (P::ASTC12x10LDR, P::ASTC12x10SRGB),
        (P::ASTC12x12LDR, P::ASTC12x12SRGB),
        (P::BGR10XR, P::BGR10XRSRGB),
        (P::BGRA10XR, P::BGRA10XRSRGB),
        (P::RGB10A82PXR10, P::RGB10A82PXR10SRGB),
    ];
    if let Some(linear) = srgb_raw_twin(pf) {
        return Some(linear);
    }
    if let Some(&srgb) = (P::ALL.iter()).find(|&&srgb| srgb_raw_twin(srgb) == Some(pf)) {
        return Some(srgb);
    }
    PAIRS.iter().find_map(|&(linear, srgb)| match pf {
        _ if pf == linear => Some(srgb),
        _ if pf == srgb => Some(linear),
        _ => None,
    })
}

/// Whether Metal views a texture of `pf` as `view` with no usage asked: `pf` itself, its sRGB
/// sibling ([`srgb_sibling`]), or the stencil format of a combined depth and stencil format
/// (`Depth32Float_Stencil8` as `X32_Stencil8`, `Depth24Unorm_Stencil8` as `X24_Stencil8`).
pub fn views_without_usage(pf: PixelFormat, view: PixelFormat) -> bool {
    use PixelFormat as P;
    pf == view
        || srgb_sibling(pf) == Some(view)
        || matches!(
            (pf, view),
            (P::Depth32FloatStencil8, P::X32Stencil8) | (P::Depth24UnormStencil8, P::X24Stencil8)
        )
}

/// Whether Metal views a texture of `pf` made with `PixelFormatView` usage as `view`: as
/// [`views_without_usage`], or both uncompressed color formats whose images hold Metal's bytes
/// ([`byte_format`]) with the same bytes a texel (Apple's `makeTextureView(pixelFormat:)`: "All
/// 8-, 16-, 32-, 64-, and 128-bit color formats are compatible with other formats with the same
/// bit length").
pub fn views_with_usage(pf: PixelFormat, view: PixelFormat) -> bool {
    let color = |pf| {
        let block = byte_format(pf)?.block()?;
        let color = block.texels == 1 && block.color.is_some();
        (color && block.depth.is_none() && block.stencil.is_none()).then_some(block.size)
    };
    views_without_usage(pf, view) || color(pf).is_some_and(|size| color(view) == Some(size))
}

/// The bit width of each channel of integer format `f`, red to alpha (a channel `f` lacks takes
/// the first one's width; nothing is stored there): the ranges into which Metal saturates each
/// channel of an integer texel's write, as the format's signedness reads the word. `None` for a
/// format whose channels are not integers.
pub(crate) fn integer_channel_bits(f: vk::Format) -> Option<[u32; 4]> {
    use crate::vk::NumericFormat as N;
    let block = f.block()?;
    if !matches!(block.color, Some(N::Sint | N::Uint)) {
        return None;
    }
    match (f, block.component_bits) {
        (vk::Format::A2B10G10R10_UINT_PACK32 | vk::Format::A2B10G10R10_SINT_PACK32, _) => {
            Some([10, 10, 10, 2])
        }
        (_, Some(bits)) => Some([bits; 4]),
        _ => None,
    }
}

/// The word `PushField::TextureIntegerChannels` carries for a texture of pixel format `pf`: byte
/// `c` holds `32 - bits` for channel `c` (red to alpha) of an integer format whose channel is
/// narrower than 32 bits, else 0. A write saturates each lane to the range `bits` spans in the
/// image's signedness, so a word of 0 (a float, 32-bit integer or unbound texture's) leaves every
/// lane as it is.
pub fn integer_channels_word(pf: PixelFormat) -> u32 {
    direct_format(pf)
        .and_then(integer_channel_bits)
        .map_or(0, |bits| {
            bits.iter()
                .zip([0u32, 8, 16, 24])
                .fold(0, |word, (b, at)| word | (32 - (*b).min(32)) << at)
        })
}

/// The word `PushField::BicubicTexels` carries for a texture of pixel format `pf` sampled
/// through swizzle `swizzle` (the texture's own over its parent's, for a view): how Metal's
/// bicubic filter treats its texels. Its bits select the bilinear inner taps (32-bit float
/// channels), the clamp into `[0, 1]` or `[-1, 1]` (normalized channels) or neither (half and
/// small-float channels), and the border texels of the format's channels under `swizzle`.
///
/// `None` for a format of no measured family (compressed, YUV, stencil, integer and
/// extended-range formats), whose bicubic sample Metal does not establish, and for a format of
/// 8-bit sRGB codes, whose decode before the sum the identity domains do not establish: a
/// consumer refuses a bicubic sample of such a texture.
pub fn bicubic_texels_word(pf: PixelFormat, swizzle: TextureSwizzleChannels) -> Option<u32> {
    if crate::metal::texel_format::srgb_coded(pf) {
        return None;
    }
    crate::metal::bicubic::texels(pf).map(|t| t.with_border(pf, swizzle).0)
}

/// The word `PushField::BicubicTexels` carries for a slot bound to nothing, whose neutral texture
/// reads zero: every channel present, the sum unchanged, a four-channel format's border texels.
pub const BICUBIC_TEXELS_UNBOUND: u32 = crate::metal::bicubic::BicubicTexels::NEUTRAL.0;

/// The class of pixel format `pf` (`metal::texel_format::TexelFormat`'s word, as its `half`
/// conversion takes it).
pub fn bound_texel_format(pf: PixelFormat) -> u32 {
    crate::metal::texel_format::texel_format(pf).0
}

/// The direct Vulkan format of `pf` (its first candidate), independent of any device: `None` for
/// a format held only through its decoded twin's view ([`FormatEmulation::Decoded`], the PVRTC
/// RGB formats), whose blocks no Vulkan format holds.
pub fn direct_format(pf: PixelFormat) -> Option<vk::Format> {
    match repr(pf) {
        Repr::Candidates(_, c) => c
            .first()
            .filter(|c| c.emulation != FormatEmulation::Decoded)
            .map(|c| c.format),
        _ => None,
    }
}

/// The direct Vulkan format of `pf` where its image holds Metal's bytes of each texel, which CPU
/// copies, blits, views and textures over a buffer then move unchanged: [`direct_format`], but
/// `None` for the two-plane extended-range formats (`ExtendedRange::holds_metal_bytes`), whose
/// image holds both planes side by side.
pub fn byte_format(pf: PixelFormat) -> Option<vk::Format> {
    if ExtendedRange::of(pf).is_some_and(|f| !f.holds_metal_bytes()) || ycbcr(pf) {
        return None;
    }
    direct_format(pf)
}

/// Whether `pf` is a two-plane YCbCr format ([`ycbcr_format`]) this crate holds as the texels
/// Metal reads of its planes ([`FormatEmulation::YCbCr`]): `YCBCR8_420_2P`, `YCBCR10_420_2P`,
/// their `_sRGB` twins, `RGB8_420_2P` and `RGB10_420_2P`, and the 4:2:2 and 4:4:4 formats of
/// each (`bind::YCbCrCodes::of`), Metal's texture over an IOSurface's luma plane (plane 0, one code
/// a texel) and its chroma plane (plane 1, a Cb and a Cr code for each 2 x 2, 2 x 1 or single
/// texel), each code a byte (8 bits) or a 16-bit word's high bits (10 bits), which a function reads
/// as RGB. Measured on an Apple M4 under macOS 27.0.1 (our own probes over CoreVideo surfaces):
/// each texel reads `v / 2048` per channel for a format read converted, `v / 8192` for an `_sRGB`
/// twin, its codes `code / (2^b - 1)` (red Cr, green Y, blue Cb) for one read as codes, `v` the
/// conversion `bind::ycbcr_convert` states, alpha 1; a nearest sample and a gather read those
/// texels; a CPU copy or a blit between the texture and a buffer moves the luma plane's bytes (a
/// code's bytes a texel), and a blit between two such textures both planes'; a function's writes
/// store nothing. `byte_format` is `None`: the image holds the texels read, not the planes' bytes.
pub fn ycbcr(pf: PixelFormat) -> bool {
    matches!(
        repr(pf),
        Repr::Candidates(_, c) if c.first().is_some_and(|c| c.emulation == FormatEmulation::YCbCr)
    )
}

/// Whether `pf` is held as the UNORM codes of its bits
/// ([`FormatEmulation::ExtendedRangeUnorm`]): `BGR10_XR`, `BGR10_XR_sRGB`, `BGRA10_XR` and `RGB10A8_2P_XR10`'s
/// color plane, Apple's extended-range formats that [`ExtendedRange::of`] does not name, whose
/// storage elements and reads in another numeric class are refused as a raw-held form's are.
pub(crate) fn extended_unorm(pf: PixelFormat) -> bool {
    matches!(
        repr(pf),
        Repr::Candidates(_, c)
            if c.first().is_some_and(|c| c.emulation == FormatEmulation::ExtendedRangeUnorm)
    )
}

/// The second image a texture of `pf` holds, its second plane, and the component mapping of its
/// views: for `RGB10A8_2P_XR10`, whose texels Metal holds in two planes, a color word as
/// `BGR10_XR`'s (the texture's own image, [`FormatEmulation::ExtendedRangeUnorm`]) and an alpha
/// byte read as `byte / 255`, an `R8_UNORM` image read with its byte in every lane. A function
/// lowered for the texture reads the second plane through set 2's array
/// (`pipeline::SECOND_PLANE_SET`), at the texture's index, where the device's limits hold it
/// ([`DeviceProfile::second_planes`](crate::device::DeviceProfile::second_planes)); a pass
/// renders it as a color attachment of its own ([`second_plane_attachments`]); a copy, a blit,
/// `getBytes:` and `replaceRegion:` move the color words alone, as Metal's do. `None` for every
/// other format.
pub fn second_plane(pf: PixelFormat) -> Option<(vk::Format, vk::ComponentMapping)> {
    use vk::ComponentSwizzle as S;
    match pf {
        PixelFormat::RGB10A82PXR10 => Some((
            vk::Format::R8_UNORM,
            vk::ComponentMapping {
                r: S::R,
                g: S::R,
                b: S::R,
                a: S::R,
            },
        )),
        _ => None,
    }
}

/// How a channel of the image of `BGRA10_XR` (`sixteen`, its 16-bit fields) or `BGR10_XR`
/// ([`extended_unorm`]) takes a code `c` as a value the device converts: `(c * scale + offset) /
/// max`, its field's value (the code, or the code times 64 in a 16-bit field) a little up, over
/// the field's maximum (65535 or 1023). Vulkan's conversion of a value whose field is not an
/// integer may store either neighbour (`convertFloatToUint`), so the offset is chosen to store the
/// code under each conversion a device makes of it: a quarter in a 16-bit field, which rounding to
/// nearest and toward zero store as the code; 1/2000 of a code in a 10-bit field, which those two,
/// a conversion through 16 bits that drops the low six (lavapipe's, measured: a quarter stores the
/// next code above code 771 there) and `floor(x * 1024)` all store as the code, from `f32`
/// arithmetic.
pub(crate) fn extended_unorm_field(sixteen: bool) -> (f32, f32, f32) {
    match sixteen {
        true => (64.0, 65535.0, 0.25),
        false => (1.0, 1023.0, 0.0005),
    }
}

/// The clear value, in the image's channels, of a color attachment of `pf`, `BGR10_XR`,
/// `BGR10_XR_sRGB`, `BGRA10_XR` or `RGB10A8_2P_XR10`'s color plane (held as the UNORM codes of its bits), that Metal
/// clears to the color `rgba` (red first): each channel's value rounded to `float`, then to `half`
/// (nearest even), stored as the code a write of it stores ([`ExtendedRange::write_code`]; a NaN
/// is code 384), as its field's value (a little above the code, over the field's maximum);
/// single-plane XR exchanges red and blue. `BGR10_XR`'s alpha is 1, `RGB10A8_2P_XR10`'s 0. Metal clears
/// a plain private target of 16 by 16 in a pass with no draw from the `float` instead, which
/// stores another code at a tie between codes and at a NaN (an Apple M3 Max, macOS 27.0.1): this is
/// the route its smaller, `ShaderWrite` and drawn targets take. `None` for another format.
pub fn extended_unorm_clear(pf: PixelFormat, rgba: [f64; 4]) -> Option<[f32; 4]> {
    let sixteen = match pf {
        PixelFormat::BGRA10XR => true,
        PixelFormat::BGR10XR | PixelFormat::BGR10XRSRGB | PixelFormat::RGB10A82PXR10 => false,
        _ => return None,
    };
    let (scale, max, offset) = extended_unorm_field(sixteen);
    let codes = ExtendedRange::of_codes(pf).unwrap_or(ExtendedRange::Bgr10 { srgb: false });
    let fraction = |c: usize| {
        let half = crate::float16::f16_bits_to_f32(crate::float16::f32_to_f16_bits(rgba[c] as f32));
        let code = codes.write_code(half, c == 3).unwrap_or(384);
        (code as f32 * scale + offset) * (1.0 / max)
    };
    Some(match (sixteen, pf) {
        (true, _) => [fraction(2), fraction(1), fraction(0), fraction(3)],
        // The color plane's two top bits are zeros, as Metal writes them
        // (`lower::arith::extended_range::pack`); its alpha is the second plane's
        // ([`second_plane_clear`]).
        (false, PixelFormat::RGB10A82PXR10) => [fraction(0), fraction(1), fraction(2), 0.0],
        (false, _) => [fraction(2), fraction(1), fraction(0), 1.0],
    })
}

/// The clear value of the second plane ([`second_plane`]) of a color attachment of `pf` that
/// Metal clears to the color `rgba` (red first): `RGB10A8_2P_XR10`'s alpha byte, the alpha rounded
/// to `float`, then to `half` (nearest even), stored as the byte a write of it stores
/// ([`ExtendedRange::write_code`]: clamped to `[0, 1]`, a NaN 0, `RoundHalfEven(a * 255)`), over
/// 255, in every channel of its `R8_UNORM` image. `None` for a format without a second plane.
pub fn second_plane_clear(pf: PixelFormat, rgba: [f64; 4]) -> Option<[f32; 4]> {
    second_plane(pf)?;
    let half = crate::float16::f16_bits_to_f32(crate::float16::f32_to_f16_bits(rgba[3] as f32));
    let byte = (ExtendedRange::Planes { srgb: false })
        .write_code(half, true)
        .unwrap_or(0);
    Some([byte as f32 / 255.0; 4])
}

/// The clear value, in the image's channels, of a color attachment of `pf` that a pass renders
/// through its `R16G16B16A16_SFLOAT` image ([`ycbcr_renders`]) and Metal clears to the color
/// `rgba` (red first): each channel's value rounded to `float`, then to the nearest `half`, ties to
/// even, as Metal's tile holds it, a value past the largest finite `half` its infinity and a NaN a
/// NaN, as the `float` that holds that `half` exactly, so the device's conversion of it is exact.
/// `None` for another format.
pub fn ycbcr_clear(pf: PixelFormat, rgba: [f64; 4]) -> Option<[f32; 4]> {
    if !ycbcr_renders(pf) {
        return None;
    }
    let half = |c: f64| crate::float16::f16_bits_to_f32(crate::float16::f32_to_f16_bits(c as f32));
    Some(rgba.map(half))
}

/// Where the second planes ([`second_plane`]) of the color attachments of `formats` (by Metal
/// index, `None` for an absent one) render: each such attachment's index and its second plane's
/// Vulkan color attachment, in index order, the first past the last attachment of `formats`
/// and each next one after it. A render pipeline's attachments (link's `GraphicsState`) and a
/// render pass's take them alike from their formats alone, so that a pass renders through a
/// pipeline whose formats are its own.
pub fn second_plane_attachments(formats: &[Option<PixelFormat>]) -> Vec<(u32, u32)> {
    let used = formats
        .iter()
        .rposition(Option::is_some)
        .map_or(0, |i| i + 1) as u32;
    (formats.iter().enumerate())
        .filter(|(_, pf)| pf.is_some_and(|pf| second_plane(pf).is_some()))
        .enumerate()
        .map(|(k, (index, _))| (index as u32, used + k as u32))
        .collect()
}

/// Whether Metal completes a function's writes to a texture of `pf` and stores nothing: the
/// 4:2:2 formats, the YCbCr formats ([`ycbcr`]) whose chroma is subsampled, 4:2:0 and 4:2:2 (a
/// kernel's write leaves both planes' bytes as they were, and Metal's validation stops the
/// binding), and the packed ones, `YCBCR10_444_2P_PACKED` and its `_sRGB` twin among them (the
/// M3 Max under macOS 27.0.1, our probe `ycw` over `p444` and `pf44` surfaces: every byte of both
/// planes kept, the command buffer completed; an Apple M4 stores them). A heap's storage class
/// holds such a texture as its neutral (`bind::heap::fit`, an argument buffer's texture, whose
/// writes Metal drops alike: the M3 Max under macOS 27.0.1, `YCBCR8_420_2P`), which the writes
/// leave as Metal leaves the texture.
///
/// An unpacked 4:4:4 YCbCr format's writes are not dropped: Metal stores each texel's codes into
/// both planes, and a slot that writes one is refused (`storage_choice`).
pub fn writes_dropped(pf: PixelFormat) -> bool {
    matches!(pf, PixelFormat::GBGR422 | PixelFormat::BGRG422)
        || (ycbcr(pf)
            && ycbcr_format(pf)
                .is_some_and(|f| f.subsampling != ChromaSubsampling::Chroma444 || f.packed))
}

/// Whether a render pass stores its color attachment of a two-plane YCbCr texture of `pf`
/// ([`ycbcr`]) into the texture's planes as Metal stores it: the formats of unpacked 8- and
/// 10-bit codes read converted, `YCBCR8_420_2P`, `YCBCR8_422_2P`, `YCBCR8_444_2P`,
/// `YCBCR10_420_2P`, `YCBCR10_422_2P` and `YCBCR10_444_2P`, or read as codes, `RGB8_420_2P` to
/// `RGB10_444_2P`. Metal re-encodes every texel of the attachment, drawn or not, into both planes
/// at the pass's store, by an inverse conversion (an Apple M4 under macOS 27.0.1:
/// every byte of the 8-bit formats' clears and full-screen draws over `420v`, `420f`, `422v` and
/// `444v` surfaces, no matrix and BT.709; the consumer's run of the same probe on an Apple M3 Max
/// under macOS 26.7: the M4's bytes in every case; the same M4: every byte of the 10-bit formats'
/// draws and clears over `x420`, `xf20`, `x422`, `xf22`, `x444` and `xf44`; an Apple M3 Max under
/// macOS 27.0.1: every byte of the code formats' draws), and the 4:4:4 `_sRGB` twins,
/// `YCBCR8_444_2P_sRGB` and `YCBCR10_444_2P_sRGB`, each texel's channels through the sRGB curve
/// first (an Apple M3 Max under macOS 27.0.1: clears over `444v` and `x444`, no matrix).
/// Such an attachment renders into `R16G16B16A16_SFLOAT` ([`FormatEmulation::YCbCrRendered`]),
/// whose texels hold each red, green and blue written there as the `half` nearest to it, ties to
/// even, as Metal's tile holds it: a fragment function's output (`write_conversion`), the
/// runtime's load of the planes ([`YCbCrDraw`](crate::pipeline::YCbCrDraw)) and a clear's colour
/// ([`ycbcr_clear`]), each rounded before the device's conversion, which is then exact; but a
/// blend's result, which the device's fixed-function blending rounds into the `half` by its own
/// rounding. Its store into the planes is built for five formats. `RGB8_444_2P` and
/// `RGB8_420_2P`: each channel the device's conversion of its `half`, clamped to `[0, 1]`, to
/// its code, and an `RGB8_420_2P` chroma code the mean of the codes of its 2 x 2 group's
/// channels, each clamped first, their sum rounded half up, as Metal stores it (an Apple M3 Max
/// under macOS 27.0.1: the conformance cases `ycbcr-plane-targets-420-sweep` and `-clamp`)
/// ([`PrecisionNote::DeviceColorConversion`](crate::pipeline::PrecisionNote::DeviceColorConversion),
/// [`YCbCrDraw`](crate::pipeline::YCbCrDraw)). `YCBCR8_420_2P`, `YCBCR8_444_2P` and
/// `YCBCR10_420_2P` under each range and matrix: each texel's codes by Metal's own rule, worked
/// in integers ([`OwnKernel::YCbCrStore`](crate::pipeline::OwnKernel::YCbCrStore); an Apple M3
/// Max under macOS 27.0.1: the conformance family `ycbcr-converted-targets`), each written as its
/// plane's normalized value, which the device rounds to the code
/// ([`PrecisionNote::DeviceColorConversion`](crate::pipeline::PrecisionNote::DeviceColorConversion)),
/// over the box a loaded
/// pass's draws cover where Metal stores the 32 x 32 tiles they touch (`docs/API.md`'s accepted
/// differences). A pipeline takes any write mask and any blend into such an attachment but an
/// `_sRGB` twin's: Metal's blend into one and its load of one are not measured (whether its
/// tile holds the texels' linear values or their encoding), so a pipeline that blends into one is
/// refused at the attachment and a pass that loads one at its start (`NotImplemented(Format)`).
/// Not the 4:2:0 and 4:2:2 `_sRGB` twins, nor the packed formats, whose stores no rule matches
/// yet (a packed one's pass is refused, [`ycbcr_pass_refused`]).
pub fn ycbcr_renders(pf: PixelFormat) -> bool {
    // Every such layout is held ([`ycbcr`]), whose representation asks this.
    ycbcr_format(pf).is_some_and(|f| {
        !f.packed
            && matches!(f.bits, 8 | 10)
            && match f.reads {
                YCbCrReads::Converted | YCbCrReads::Codes => true,
                YCbCrReads::Srgb => f.subsampling == ChromaSubsampling::Chroma444,
                _ => false,
            }
    })
}

/// Whether `pf` is a packed 10-bit two-plane YCbCr format this crate holds ([`ycbcr`]), whose
/// pipeline a color attachment of is made ([`FormatEmulation::YCbCrPassRefused`]) and whose
/// render pass the runtime refuses at its start, `NotImplemented(Format)`: `YCBCR10_420_2P_PACKED`,
/// `YCBCR10_422_2P_PACKED`, `YCBCR10_444_2P_PACKED` and their `_sRGB` twins (the code twins
/// `RGB10_*_2P_PACKED` join once a texture of them is held). Metal makes the pipeline and fails
/// the pass (an Apple M4 under macOS 27.0.1, a clear and a draw of each over its packed surface, 16
/// x 8, plain; the consumer's runs of the same probe on an Apple M3 Max under macOS 26.7): the
/// command buffer ends in an error, `Hang` in most runs and `InnocentVictim` in the rest, which
/// code varying from run to run on an idle GPU; the pass changes 39 or 40 bytes of two rows of the
/// luma plane and none of the chroma plane, their values varying between runs of a case; a second
/// such failure in a process has Metal ignore the queue's later command buffers. No rule gives
/// those bytes or that code, so no exact form exists: the runtime's refusal is its gap.
pub fn ycbcr_pass_refused(pf: PixelFormat) -> bool {
    // Held: read converted or through the sRGB curve (`bind::YCbCrCodes::of`).
    ycbcr_format(pf)
        .is_some_and(|f| f.packed && f.bits == 10 && crate::bind::YCbCrCodes::of(f).is_some())
}

/// Metal's `imageblockSampleLength` of the color attachments of `formats`, by color index: each
/// set format's texel in index order, at its component's alignment (a packed format's at its
/// packed word), the total not rounded. An unset or `Invalid` format takes no room, and every set
/// one counts whether a function reaches it or not. Measured on an M3 Max and an M4:
/// `[R8Unorm, R32Float]` is 8, `[R32Float, R8Unorm]` 5, and eight `RGBA32Float` 128, for render and
/// tile pipeline states alike. `None` when a format has no direct Vulkan format or no whole-byte
/// component or packed word.
pub fn imageblock_sample_length(formats: &[Option<PixelFormat>]) -> Option<u32> {
    let mut end = 0u32;
    for (offset, size) in color_record(formats)?.into_iter().flatten() {
        end = end.max(offset.checked_add(size)?);
    }
    Some(end)
}

/// Where each color attachment of `formats` lies in Metal's per-sample record of a pixel's colors,
/// by color index: its texel's byte offset and size, packed as [`imageblock_sample_length`]
/// counts them (each set format's texel in index order at its component's alignment, a packed
/// format's at its packed word); `None` at an unset or `Invalid` format, which takes no room. A
/// render pipeline state writes its fragment function's colors into this record by its own
/// formats, and a render pass loads and stores each attachment from it by the pass's: measured
/// on an M4 (a state of `[R8Unorm, RGBA8Unorm]` in a pass of `[R8Unorm, R32Float]` stores the
/// state's color 1 at byte 1, which the pass's color 1 reads from byte 4; a state with color 1
/// alone stores it at byte 0, the pass's color 0). `None` when a format has no direct Vulkan format
/// or no whole-byte component or packed word.
pub fn color_record(formats: &[Option<PixelFormat>]) -> Option<Vec<Option<(u32, u32)>>> {
    let mut end = 0u32;
    let mut record = Vec::with_capacity(formats.len());
    for &format in formats {
        let Some(format) = format.filter(|&f| f != PixelFormat::Invalid) else {
            record.push(None);
            continue;
        };
        let block = direct_format(format)?.block()?;
        let align = block.vertex_alignment()?;
        let offset = end.checked_next_multiple_of(align)?;
        end = offset.checked_add(block.size)?;
        record.push(Some((offset, block.size)));
    }
    Some(record)
}

/// The aspects of `pf` (`COLOR`, `DEPTH`, `STENCIL`, or `DEPTH | STENCIL`), for formats with a
/// Vulkan representation.
pub fn aspects(pf: PixelFormat) -> Option<vk::ImageAspectFlags> {
    match repr(pf) {
        Repr::Candidates(aspects, _) => Some(*aspects),
        _ => None,
    }
}

/// Whether `pf` has a depth or stencil aspect.
pub fn is_depth_stencil(pf: PixelFormat) -> bool {
    aspects(pf)
        .is_some_and(|a| a.intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL))
}

/// The numeric type a shader reads `pf` as: `Uint`/`Sint` for integer formats and `Uint` for
/// stencil-only views, `Float` otherwise (normalized, float, sRGB, compressed, depth).
///
/// Decided by the registry numeric format of the first (direct) candidate's Vulkan format.
pub fn sampled_type(pf: PixelFormat) -> Option<SampledType> {
    let (aspects, candidates) = candidates(pf).ok()?;
    if aspects == vk::ImageAspectFlags::STENCIL {
        return Some(SampledType::Uint);
    }
    if aspects != vk::ImageAspectFlags::COLOR {
        // Depth (or combined depth/stencil read through its depth aspect).
        return Some(SampledType::Float);
    }
    // An extended-range format's values are floats, held raw in an integer format, and a bfloat
    // format's too.
    if matches!(
        candidates[0].emulation,
        FormatEmulation::ExtendedRange | FormatEmulation::Bfloat
    ) {
        return Some(SampledType::Float);
    }
    // Nothing reads a texture held for copies alone ([`copies_only`]).
    if candidates[0].emulation == FormatEmulation::CopiesOnly {
        return None;
    }
    numeric_type(candidates[0].format)
}

/// The fewest components a fragment color output to a color attachment of `pf` must have: the
/// position of the format's last channel in `(r, g, b, a)` order. Metal refuses a render pipeline
/// whose output at an attachment has fewer ("fragment shader color output does not have enough
/// components for the pixel format", whatever the write mask or blending), and `A8Unorm`, whose one
/// channel is alpha, needs all four ("requires 4 outputs"). Measured on an Apple M3 Max, macOS 26:
/// `R32Float` 1; `RG8Unorm` and `RG16Float` 2; `RG11B10Float` and `RGB9E5Float` 3; `RGB10A2Unorm`,
/// `RGBA8Unorm`, `BGRA8Unorm`, `RGBA16Float`, the `RGBA32` formats, and `A8Unorm` 4. The other
/// formats follow their channels, the two-plane YCbCr formats a pass renders ([`ycbcr_renders`])
/// too: 3, red, green and blue (not measured). `None` for a format that is no color attachment
/// (depth, stencil, compressed, and the placeholders).
pub(crate) fn color_output_components(pf: PixelFormat) -> Option<u8> {
    use PixelFormat as P;
    Some(match pf {
        P::R8Unorm
        | P::R8UnormSRGB
        | P::R8Snorm
        | P::R8Uint
        | P::R8Sint
        | P::R16Unorm
        | P::R16Snorm
        | P::R16Uint
        | P::R16Sint
        | P::R16Float
        | P::R32Uint
        | P::R32Sint
        | P::R32Float
        | P::R10UnormX6
        | P::R10UnormX6SRGB
        | P::R16Bfloat => 1,
        P::RG10UnormX12 | P::RG10UnormX12SRGB | P::RG16Bfloat => 2,
        P::RG8Unorm
        | P::RG8UnormSRGB
        | P::RG8Snorm
        | P::RG8Uint
        | P::RG8Sint
        | P::RG16Unorm
        | P::RG16Snorm
        | P::RG16Uint
        | P::RG16Sint
        | P::RG16Float
        | P::RG32Uint
        | P::RG32Sint
        | P::RG32Float => 2,
        P::B5G6R5Unorm | P::RG11B10Float | P::RGB9E5Float | P::BGR10XR | P::BGR10XRSRGB => 3,
        P::A8Unorm
        | P::A1BGR5Unorm
        | P::ABGR4Unorm
        | P::BGRA4Unorm
        | P::BGR5A1Unorm
        | P::RGBA8Unorm
        | P::RGBA8UnormSRGB
        | P::RGBA8Snorm
        | P::RGBA8Uint
        | P::RGBA8Sint
        | P::ARGB8Unorm
        | P::BGRA8Unorm
        | P::BGRA8UnormSRGB
        | P::RGB10A2Unorm
        | P::RGB10A2Uint
        | P::BGR10A2Unorm
        | P::RGBA16Unorm
        | P::RGBA16Snorm
        | P::RGBA16Uint
        | P::RGBA16Sint
        | P::RGBA16Float
        | P::BGRA10XR
        | P::BGRA10XRSRGB
        | P::RGB10A82PXR10
        | P::RGB10A82PXR10SRGB
        | P::RGB10A2UnormSRGB
        | P::RGBA16Bfloat
        | P::RGBA32Uint
        | P::RGBA32Sint
        | P::RGBA32Float => 4,
        // A two-plane YCbCr format a pipeline renders follows its channels, red, green and
        // blue (alpha reads 1; `ycbcr_renders`, `ycbcr_pass_refused`).
        _ if ycbcr_renders(pf) || ycbcr_pass_refused(pf) => 3,
        _ => return None,
    })
}

/// How a color attachment of a pixel format takes a fragment function's float output
/// ([`write_conversion`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WriteConversion {
    /// The format takes no float output (integer formats), or its pass is refused (a packed
    /// two-plane YCbCr format, [`ycbcr_pass_refused`]).
    Exact,
    /// A 32-bit float format: it stores the value as written, but a blend other than factors one
    /// and zero is the device's arithmetic, whose rounding and NaN need not be Metal's (NVIDIA's
    /// 615.71.09 on the RTX 3090 stores some source-over sums one `f32` ulp from Metal's, and a
    /// blended NaN as `0x7fffffff` where Metal stores `0x7fc00000`).
    Float,
    /// Metal converts each channel by its rule (red, green, blue, alpha; `None` for a channel
    /// the format lacks), as probes measured.
    Rules([Option<ChannelWrite>; 4]),
    /// The format converts the value, by a rule not measured on Metal.
    Unmeasured,
    /// One of Apple's extended-range formats: the attachment holds raw texels, which the
    /// fragment function encodes itself (`LoweringInputs::extended_range_colors`).
    Encoded,
}

/// How a color attachment of `pf` takes a fragment function's float output: Metal's measured
/// conversion of each channel (probes 4 to 6 on an Apple M3 Max and an M4 drew every code's exact
/// value and every tie with two `f32` steps either side, plain and blended with factors one and
/// zero): the 8-, 10-, 16- and 2-bit unorm and the 8- and 16-bit snorm channels round the exact
/// product to nearest, the 8-bit sRGB channels encode through Metal's twelve-bit table, and the
/// half-float channels and `RG11B10Float`'s unsigned ones round toward zero. The packed 16-bit
/// unorm formats' channels round the value to a half first and then as a unorm channel
/// (`ChannelWrite::HalfUnorm`; every half in `[0, 1]`, the midpoints between them and every code's
/// value and tie of 1, 4, 5 and 6 bits with `f32` steps either side, plain and blended with factors
/// one and zero, every channel of the four formats; and `BGRA4Unorm`'s four, measured the same way
/// on an Apple M3 Max under macOS 27.0.1 over 31,864 values a channel -- every `half` in `[0, 1]`,
/// every midpoint between two of them, every code's value and tie of 1, 4, 5 and 6 bits with two
/// `f32` steps either side, the values outside `[0, 1]` and the non-finite ones -- from a `float`
/// and a `half` output, plain and blended with factors one and zero, beside `ABGR4Unorm`'s and
/// `B5G6R5Unorm`'s recorded rules in the same process. Rounding the exact product without the
/// `half` first explains none of those legs: an `ABGR4Unorm` or `BGRA4Unorm` red of 0.0333404541
/// stores 0, not 1. The only ties these five formats reach round the same to nearest even and away
/// from zero, so this measurement does not separate the two; `A1BGR5Unorm`'s 1-bit alpha of 0.5,
/// which stores 0, is what does. `RGB9E5Float` takes no channel rule, its channels sharing one
/// exponent: Metal's word is measured (`word`'s module docs), and an attachment the device renders
/// itself stores the device's conversion of the output (`Unmeasured`), which truncates a `half`
/// output Metal rounds (`PrecisionNote::DeviceColorConversion`). `ARGB8Unorm` converts as
/// `RGBA8Unorm` and stores the codes rotated. A two-plane YCbCr format a pass renders
/// ([`ycbcr_renders`]) holds red, green and blue as `half`s rounded to nearest even
/// (`ChannelWrite::FloatNearestEven`; a NaN a NaN, the device's encoding of it,
/// `PrecisionNote::DeviceNanEncoding`, where what Metal's tile holds of one is not measured), and
/// alpha as written: an Apple M3 Max under macOS 27.0.1 stores the 4:2:0 chroma codes of those
/// `half`s at all 64 means of the conformance case `ycbcr-plane-targets-420-sweep`, 20 of them
/// drawn between two codes where a `half` rounded toward zero stores the lower code, and at the
/// two ties of `-420-draw`. A packed one's pass is refused (`Exact`). `None` for a format that is
/// no color attachment.
pub(crate) fn write_conversion(pf: PixelFormat) -> Option<WriteConversion> {
    use ChannelWrite as C;
    use PixelFormat as P;
    let u = |bits| Some(C::Unorm { bits });
    let s = |bits| {
        Some(C::Snorm {
            bits,
            blended: false,
        })
    };
    let f = |mantissa, signed| Some(C::FloatTowardZero { mantissa, signed });
    let h = f(10, true);
    let hu = |bits| Some(C::HalfUnorm { bits });
    let srgb = Some(C::Srgb);
    if ExtendedRange::of(pf).is_some() || extended_unorm(pf) {
        return Some(WriteConversion::Encoded);
    }
    // A two-plane YCbCr attachment a pass renders holds the function's red, green and blue as
    // `half`s (`FormatEmulation::YCbCrRendered`), each the nearest even to the value as Metal's
    // tile holds it, which the function rounds itself so the device's conversion is exact; the
    // runtime's store into the planes converts them (`RGB8_444_2P`'s and `RGB8_420_2P`'s alone,
    // `pipeline::YCbCrDraw`, under the pass's note). A packed one's pass is refused
    // (`ycbcr_pass_refused`).
    if ycbcr_renders(pf) {
        let nearest = Some(C::FloatNearestEven {
            mantissa: 10,
            signed: true,
        });
        return Some(WriteConversion::Rules([nearest, nearest, nearest, None]));
    }
    if ycbcr_pass_refused(pf) {
        return Some(WriteConversion::Exact);
    }
    let rules = match pf {
        P::R8Unorm => [u(8), None, None, None],
        P::RG8Unorm => [u(8), u(8), None, None],
        P::RGBA8Unorm | P::BGRA8Unorm => [u(8); 4],
        // Stored as `RGBA8Unorm`, its channels rotated after the conversion (16
        // colors, ties at half a code, NaN and infinities among them, byte for byte).
        P::ARGB8Unorm => [u(8); 4],
        P::R8UnormSRGB => [srgb, None, None, None],
        P::RG8UnormSRGB => [srgb, srgb, None, None],
        P::RGBA8UnormSRGB | P::BGRA8UnormSRGB => [srgb, srgb, srgb, u(8)],
        P::R16Unorm => [u(16), None, None, None],
        P::RG16Unorm => [u(16), u(16), None, None],
        P::RGBA16Unorm => [u(16); 4],
        P::RGB10A2Unorm | P::BGR10A2Unorm => [u(10), u(10), u(10), u(2)],
        P::R8Snorm => [s(8), None, None, None],
        P::RG8Snorm => [s(8), s(8), None, None],
        P::RGBA8Snorm => [s(8); 4],
        P::R16Snorm => [s(16), None, None, None],
        P::RG16Snorm => [s(16), s(16), None, None],
        P::RGBA16Snorm => [s(16); 4],
        P::R16Float => [h, None, None, None],
        P::RG16Float => [h, h, None, None],
        P::RGBA16Float => [h; 4],
        P::RG11B10Float => [f(6, false), f(6, false), f(5, false), None],
        P::A8Unorm => [None, None, None, u(8)],
        P::B5G6R5Unorm => [hu(5), hu(6), hu(5), None],
        P::A1BGR5Unorm | P::BGR5A1Unorm => [hu(5), hu(5), hu(5), hu(1)],
        P::ABGR4Unorm | P::BGRA4Unorm => [hu(4); 4],
        _ => {
            return color_output_components(pf).map(|_| match sampled_type(pf) {
                Some(SampledType::Float)
                    if matches!(pf, P::R32Float | P::RG32Float | P::RGBA32Float) =>
                {
                    WriteConversion::Float
                }
                Some(SampledType::Float) => WriteConversion::Unmeasured,
                _ => WriteConversion::Exact,
            });
        }
    };
    Some(WriteConversion::Rules(rules))
}

/// Whether a render pass's clear of an attachment of `pf` stores the device's conversion of the
/// clear value's `float`: a color attachment with a unorm, snorm or sRGB channel, whose code
/// Vulkan lets be either one nearest the value (`convertFloatToUint`, `convertFloatToInt`), an
/// sRGB channel's by the device's own encoding; one with a channel of a float narrower than 32
/// bits (a half float, `RG11B10Float`, `RGB9E5Float`), which the device rounds its own way; and a
/// depth attachment of a unorm depth (`Depth16Unorm`, `Depth24Unorm_Stencil8`). `false` for a
/// 32-bit float, whose clear stores the `float`, for an integer, extended-range or YCbCr format,
/// whose clear's codes are Metal's own, and for a format no pass renders.
pub fn clear_converted(pf: PixelFormat) -> bool {
    use PixelFormat as P;
    let converted = |rule: &ChannelWrite| {
        matches!(
            rule,
            ChannelWrite::Unorm { .. }
                | ChannelWrite::HalfUnorm { .. }
                | ChannelWrite::Snorm { .. }
                | ChannelWrite::Srgb
                | ChannelWrite::FloatTowardZero { .. }
        )
    };
    match write_conversion(pf) {
        Some(WriteConversion::Rules(rules)) => rules.iter().flatten().any(converted),
        Some(WriteConversion::Unmeasured) => true,
        Some(_) => false,
        None => matches!(pf, P::Depth16Unorm | P::Depth24UnormStencil8),
    }
}

/// Whether an out-of-bounds `read` of a texture (or texture buffer) of `pf` reads alpha 1 rather
/// than 0: whether `pf` has no alpha component. Metal reads a zero texel out of bounds, each
/// component the format has 0 and each it lacks at its default, 0 for red, green, and blue and 1
/// for alpha (MSL 4.1 sections 2.9.1 and 6.13; measured on an Apple M3 Max, macOS 26.7, for 2D
/// textures of 30 color formats including `A8Unorm`, `B5G6R5Unorm`, `RG11B10Float`, `RGB9E5Float`,
/// `RGB10A2Uint`, `BC1_RGBA`, and `BC4_RUnorm`, every texture kind, and texture buffers). A depth
/// or stencil format's missing components are undefined in Metal; Vulkan's component substitution
/// reads their alpha as 1, which this keeps. `None` for the placeholders `Invalid` and
/// `Unspecialized`, which are no format. The match names every format, so a new one must state its
/// answer.
pub(crate) fn out_of_bounds_alpha_one(pf: PixelFormat) -> Option<bool> {
    use PixelFormat as P;
    Some(match pf {
        P::Invalid | P::Unspecialized => return None,
        // Formats of which this crate holds no texture (`repr`'s `NotImplemented`).
        P::RGBA16FloatXR | P::AnyDepth | P::AnyStencil => return None,
        formats_named_not_held!() => return None,
        // Nothing reads one (`copies_only`).
        formats_held_for_copies!() => return None,
        // No alpha: a missing alpha reads 1.
        P::R10UnormX6 | P::RG10UnormX12 | P::R10UnormX6SRGB | P::RG10UnormX12SRGB => true,
        // The bfloat formats, by their channels.
        P::R16Bfloat | P::RG16Bfloat => true,
        P::RGBA16Bfloat => false,
        // A two-plane YCbCr texture's texels read alpha 1; outside them
        // unmeasured. `None` for the ones of which this crate holds no texture.
        two_plane_ycbcr!() => return ycbcr(pf).then_some(true),
        // No alpha component.
        P::R8Unorm
        | P::R8UnormSRGB
        | P::R8Snorm
        | P::R8Uint
        | P::R8Sint
        | P::R16Unorm
        | P::R16Snorm
        | P::R16Uint
        | P::R16Sint
        | P::R16Float
        | P::RG8Unorm
        | P::RG8UnormSRGB
        | P::RG8Snorm
        | P::RG8Uint
        | P::RG8Sint
        | P::B5G6R5Unorm
        | P::R32Uint
        | P::R32Sint
        | P::R32Float
        | P::RG16Unorm
        | P::RG16Snorm
        | P::RG16Uint
        | P::RG16Sint
        | P::RG16Float
        | P::RG11B10Float
        | P::RGB9E5Float
        | P::BGR10XR
        | P::BGR10XRSRGB
        | P::RG32Uint
        | P::RG32Sint
        | P::RG32Float
        | P::BC4RUnorm
        | P::BC4RSnorm
        | P::BC5RGUnorm
        | P::BC5RGSnorm
        | P::BC6HRGBFloat
        | P::BC6HRGBUfloat
        | P::PVRTCRGB2BPP
        | P::PVRTCRGB2BPPSRGB
        | P::PVRTCRGB4BPP
        | P::PVRTCRGB4BPPSRGB
        | P::EACR11Unorm
        | P::EACR11Snorm
        | P::EACRG11Unorm
        | P::EACRG11Snorm
        | P::ETC2RGB8
        | P::ETC2RGB8SRGB
        | P::GBGR422
        | P::BGRG422
        | P::Depth16Unorm
        | P::Depth32Float
        | P::Stencil8
        | P::Depth24UnormStencil8
        | P::Depth32FloatStencil8
        | P::X32Stencil8
        | P::X24Stencil8 => true,
        // The RGBX formats read alpha 1 everywhere, out of bounds too.
        P::RGBX8Unorm
        | P::RGBX8UnormSRGB
        | P::RGBX8Snorm
        | P::RGBX8Uint
        | P::RGBX8Sint
        | P::RGBX16Uint
        | P::RGBX16Sint
        | P::RGBX16Float
        | P::RGBX32Uint
        | P::RGBX32Sint
        | P::RGBX32Float => true,
        // An alpha component.
        P::A8Unorm
        | P::A1BGR5Unorm
        | P::ABGR4Unorm
        | P::BGRA4Unorm
        | P::BGR5A1Unorm
        | P::RGBA8Unorm
        | P::RGBA8UnormSRGB
        | P::RGBA8Snorm
        | P::RGBA8Uint
        | P::RGBA8Sint
        | P::BGRA8Unorm
        | P::BGRA8UnormSRGB
        | P::RGB10A2Unorm
        | P::RGB10A2Uint
        | P::BGR10A2Unorm
        | P::RGBA16Unorm
        | P::RGBA16Snorm
        | P::RGBA16Uint
        | P::RGBA16Sint
        | P::RGBA16Float
        | P::BGRA10XR
        | P::BGRA10XRSRGB
        | P::ARGB8Unorm
        | P::RGB10A82PXR10
        | P::RGB10A82PXR10SRGB
        | P::RGB10A2UnormSRGB
        | P::RGBA32Uint
        | P::RGBA32Sint
        | P::RGBA32Float
        | P::BC1RGBA
        | P::BC1RGBASRGB
        | P::BC2RGBA
        | P::BC2RGBASRGB
        | P::BC3RGBA
        | P::BC3RGBASRGB
        | P::BC7RGBAUnorm
        | P::BC7RGBAUnormSRGB
        | P::PVRTCRGBA2BPP
        | P::PVRTCRGBA2BPPSRGB
        | P::PVRTCRGBA4BPP
        | P::PVRTCRGBA4BPPSRGB
        | P::EACRGBA8
        | P::EACRGBA8SRGB
        | P::ETC2RGB8A1
        | P::ETC2RGB8A1SRGB
        | P::ASTC4x2SRGB
        | P::ASTC8x4SRGB
        | P::ASTC4x2LDR
        | P::ASTC8x4LDR
        | P::ASTC4x2HDR
        | P::ASTC8x4HDR
        | P::ASTC4x4SRGB
        | P::ASTC5x4SRGB
        | P::ASTC5x5SRGB
        | P::ASTC6x5SRGB
        | P::ASTC6x6SRGB
        | P::ASTC8x5SRGB
        | P::ASTC8x6SRGB
        | P::ASTC8x8SRGB
        | P::ASTC10x5SRGB
        | P::ASTC10x6SRGB
        | P::ASTC10x8SRGB
        | P::ASTC10x10SRGB
        | P::ASTC12x10SRGB
        | P::ASTC12x12SRGB
        | P::ASTC4x4LDR
        | P::ASTC5x4LDR
        | P::ASTC5x5LDR
        | P::ASTC6x5LDR
        | P::ASTC6x6LDR
        | P::ASTC8x5LDR
        | P::ASTC8x6LDR
        | P::ASTC8x8LDR
        | P::ASTC10x5LDR
        | P::ASTC10x6LDR
        | P::ASTC10x8LDR
        | P::ASTC10x10LDR
        | P::ASTC12x10LDR
        | P::ASTC12x12LDR
        | P::ASTC4x4HDR
        | P::ASTC5x4HDR
        | P::ASTC5x5HDR
        | P::ASTC6x5HDR
        | P::ASTC6x6HDR
        | P::ASTC8x5HDR
        | P::ASTC8x6HDR
        | P::ASTC8x8HDR
        | P::ASTC10x5HDR
        | P::ASTC10x6HDR
        | P::ASTC10x8HDR
        | P::ASTC10x10HDR
        | P::ASTC12x10HDR
        | P::ASTC12x12HDR => false,
    })
}

/// The channels a color texture of `pf` holds, `[red, green, blue, alpha]`: those its texels
/// carry, which Metal reads from them, where it reads each channel the format lacks as the
/// constant 0 (red, green, blue) or 1 (alpha) at every texel, mapped, unmapped or the border
/// (MSL 4.1 sections 2.9.1 and 6.13). `A8Unorm` holds alpha alone; a format without alpha holds
/// red, then green, then blue, as many as it has ([`color_output_components`], and the compressed
/// formats by their names). `None` for a depth or stencil format, whose missing components Metal
/// leaves undefined, for a format of no stated channels, and for the placeholders.
pub(crate) fn channels(pf: PixelFormat) -> Option<[bool; 4]> {
    use PixelFormat as P;
    if is_depth_stencil(pf) {
        return None;
    }
    let alpha = !out_of_bounds_alpha_one(pf)?;
    let color = match pf {
        P::A8Unorm => 0,
        _ if alpha => 3,
        P::BC4RUnorm | P::BC4RSnorm | P::EACR11Unorm | P::EACR11Snorm => 1,
        P::BC5RGUnorm | P::BC5RGSnorm | P::EACRG11Unorm | P::EACRG11Snorm => 2,
        P::BC6HRGBFloat
        | P::BC6HRGBUfloat
        | P::PVRTCRGB2BPP
        | P::PVRTCRGB2BPPSRGB
        | P::PVRTCRGB4BPP
        | P::PVRTCRGB4BPPSRGB
        | P::ETC2RGB8
        | P::ETC2RGB8SRGB
        | P::GBGR422
        | P::BGRG422 => 3,
        two_plane_ycbcr!() => 3,
        _ if x_channel(pf) => 3,
        _ => color_output_components(pf)?,
    };
    Some([color >= 1, color >= 2, color >= 3, alpha])
}

/// Whether a read of a colour texture of `pf` through `swizzle` reads what a read through each
/// channel's own does, at every texel, past the texture's extent included: each channel takes
/// itself, or, where `pf` lacks it, a source that reads the same constant there: `Zero` or a colour
/// channel `pf` lacks for a red, green or blue it lacks (each reads 0), `One` for an alpha it lacks
/// (each reads 1), as Metal reads each channel a format lacks at every texel (MSL 4.1 sections
/// 2.9.1 and 6.13). For `R32Sint` that is red from red, green and blue each from `Zero`, green or
/// blue, and alpha from `One` or alpha; for a format of four channels, the identity alone. `false`
/// for any other swizzle of a format of no stated channels (a depth or stencil format, the
/// placeholders).
pub fn swizzle_reads_unchanged(pf: PixelFormat, swizzle: TextureSwizzleChannels) -> bool {
    use crate::metal::TextureSwizzle as S;
    if swizzle == TextureSwizzleChannels::DEFAULT {
        return true;
    }
    let Some(present) = channels(pf) else {
        return false;
    };
    // What a source reads: the channel it names where `pf` holds it, else the constant 0 (a colour
    // channel it lacks, or `Zero`) or 1 (an alpha it lacks, or `One`).
    let read = |source: S| {
        let channel = match source {
            S::Zero => return Err(0),
            S::One => return Err(1),
            S::Red => 0,
            S::Green => 1,
            S::Blue => 2,
            S::Alpha => 3,
        };
        match (present[channel], channel) {
            (true, _) => Ok(channel),
            (false, 3) => Err(1),
            (false, _) => Err(0),
        }
    };
    let own = [S::Red, S::Green, S::Blue, S::Alpha];
    let taken = [swizzle.red, swizzle.green, swizzle.blue, swizzle.alpha];
    own.into_iter()
        .zip(taken)
        .all(|(own, taken)| read(own) == read(taken))
}

/// The non-storage format usages a texture created with Metal `usage` needs: `ShaderRead` →
/// sampled image; `RenderTarget` → color or depth/stencil attachment, except on a block-compressed
/// format. Metal accepts that bit on the texture but the format cannot be a render attachment.
/// Shader writes and atomics go through [`storage_image_choice`], and filtering is checked against
/// the sampler at plan time.
pub fn texture_usages(pf: PixelFormat, usage: TextureUsage) -> BTreeSet<FormatUsage> {
    let mut out = BTreeSet::new();
    if usage.contains(TextureUsage::SHADER_READ) {
        out.insert(FormatUsage::SampledImage);
    }
    if usage.contains(TextureUsage::RENDER_TARGET) && block_extent(pf).is_none() {
        out.insert(if is_depth_stencil(pf) {
            FormatUsage::DepthStencilAttachment
        } else {
            FormatUsage::ColorAttachment
        });
    }
    out
}

/// The view type of a Metal texture type (`None` for texture buffers, which are texel buffers).
pub fn image_view_type(ty: TextureType) -> Option<vk::ImageViewType> {
    use vk::ImageViewType as V;
    use TextureType as T;
    Some(match ty {
        T::Type1D => V::TYPE_1D,
        T::Type1DArray => V::TYPE_1D_ARRAY,
        T::Type2D | T::Type2DMultisample => V::TYPE_2D,
        T::Type2DArray | T::Type2DMultisampleArray => V::TYPE_2D_ARRAY,
        T::Cube => V::CUBE,
        T::CubeArray => V::CUBE_ARRAY,
        T::Type3D => V::TYPE_3D,
        T::TextureBuffer => return None,
    })
}

/// The image type and create flags of a Metal texture type (`None` for texture buffers).
pub fn image_type(ty: TextureType) -> Option<(vk::ImageType, vk::ImageCreateFlags)> {
    use vk::ImageType as I;
    use TextureType as T;
    let none = vk::ImageCreateFlags::empty();
    Some(match ty {
        T::Type1D | T::Type1DArray => (I::TYPE_1D, none),
        T::Type2D | T::Type2DArray | T::Type2DMultisample | T::Type2DMultisampleArray => {
            (I::TYPE_2D, none)
        }
        T::Cube | T::CubeArray => (I::TYPE_2D, vk::ImageCreateFlags::CUBE_COMPATIBLE),
        T::Type3D => (I::TYPE_3D, none),
        T::TextureBuffer => return None,
    })
}

/// What a storage choice serves: a texture (a storage image, whose format's optimal-tiling features
/// apply) or a texture buffer (a storage texel buffer, whose buffer features apply), and whether
/// the function reads and writes texels through it. Vulkan grants access without a format per
/// format, per usage, and per access (`VkFormatFeatureFlags2`'s `STORAGE_READ_WITHOUT_FORMAT` and
/// `STORAGE_WRITE_WITHOUT_FORMAT`), not by the device's features alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct StorageUse {
    /// A texture buffer; else a texture.
    pub texel_buffer: bool,
    pub read: bool,
    pub write: bool,
}

impl StorageUse {
    /// A texture read and written: the use a choice made without knowing the function's accesses
    /// serves ([`storage_image_choice`]).
    pub const READ_WRITE_TEXTURE: StorageUse = StorageUse {
        texel_buffer: false,
        read: true,
        write: true,
    };

    /// A texture the function reads (`read`) and writes (`write`).
    pub fn texture(read: bool, write: bool) -> StorageUse {
        StorageUse {
            texel_buffer: false,
            read,
            write,
        }
    }

    /// A texture buffer the function reads (`read`) and writes (`write`).
    pub fn texel_buffer(read: bool, write: bool) -> StorageUse {
        StorageUse {
            texel_buffer: true,
            read,
            write,
        }
    }

    /// The usage the bound format must support: `StorageImage` or `StorageTexelBuffer`.
    pub fn usage(self) -> FormatUsage {
        if self.texel_buffer {
            FormatUsage::StorageTexelBuffer
        } else {
            FormatUsage::StorageImage
        }
    }

    /// The without-format usages the use's accesses need, with the device feature of each: read,
    /// then write.
    fn without_format(self) -> impl Iterator<Item = (FormatUsage, VkFeature)> {
        use FormatUsage as U;
        let (read, write) = if self.texel_buffer {
            (
                U::StorageTexelBufferReadWithoutFormat,
                U::StorageTexelBufferWriteWithoutFormat,
            )
        } else {
            (
                U::StorageImageReadWithoutFormat,
                U::StorageImageWriteWithoutFormat,
            )
        };
        [
            (
                self.read,
                read,
                VkFeature::ShaderStorageImageReadWithoutFormat,
            ),
            (
                self.write,
                write,
                VkFeature::ShaderStorageImageWriteWithoutFormat,
            ),
        ]
        .into_iter()
        .filter_map(|(used, usage, feature)| used.then_some((usage, feature)))
    }
}

/// Whether a storage image or texel buffer viewed as `format` is declared without a format for
/// `use_` by preference on `profile`, so that one declaration, and with it one module, serves every
/// format a function accesses alike: for each access, the device's
/// `shaderStorageImage{Read,Write}WithoutFormat` and the format's without-format usage (the
/// profile's, which carries the per-format bits and what the specification implies). A device
/// without the feature that accesses formats by their own bits alone
/// ([`DeviceProfile::without_format_by_format_bits`]) keeps a typed declaration wherever SPIR-V
/// names the format, and takes one without a format only where nothing else declares the view
/// ([`without_format_gaps`]). A use that neither reads nor writes needs nothing.
pub(crate) fn accessed_without_format(
    format: vk::Format,
    use_: StorageUse,
    profile: &DeviceProfile,
) -> bool {
    let images = &profile.fields().images;
    use_.without_format().all(|(usage, feature)| {
        let enabled = match feature {
            VkFeature::ShaderStorageImageReadWithoutFormat => images.storage_read_without_format,
            _ => images.storage_write_without_format,
        };
        enabled && profile.supports_format(format, usage)
    })
}

/// What `format` lacks for `use_` through a declaration without a format on `profile`, empty where
/// it can be accessed so: for each access, the device's
/// `shaderStorageImage{Read,Write}WithoutFormat` or the formats' own bits
/// ([`DeviceProfile::without_format_by_format_bits`]: Vulkan 1.3 or
/// `VK_KHR_format_feature_flags2`), else the feature; then the format's without-format usage.
pub(crate) fn without_format_gaps(
    format: vk::Format,
    use_: StorageUse,
    profile: &DeviceProfile,
) -> Vec<Capability> {
    let images = &profile.fields().images;
    let bits = profile.without_format_by_format_bits();
    let mut gaps = Vec::new();
    for (usage, feature) in use_.without_format() {
        let enabled = match feature {
            VkFeature::ShaderStorageImageReadWithoutFormat => images.storage_read_without_format,
            _ => images.storage_write_without_format,
        };
        if !(enabled || bits) {
            gaps.push(Capability::Feature(feature));
        } else if !profile.supports_format(format, usage) {
            gaps.push(Capability::Format { format, usage });
        }
    }
    gaps
}

/// How a storage texture of format `pf` is declared in the shader and viewed for a function that
/// reads and writes it.
///
/// `Identity` when the direct format supports `StorageImage` and the shader can declare it: with
/// the format `Unknown` where the device reads and writes the format without one (the device's
/// `shaderStorageImage{Read,Write}WithoutFormat` and the format's own
/// `STORAGE_{READ,WRITE}_WITHOUT_FORMAT` optimal-tiling bits, or what the specification implies
/// for them), else with its SPIR-V image format. Otherwise an alias view (bgra8 through rgba8 and
/// bgr10a2 through rgb10a2 with `SwizzleBgra`, the 8-bit sRGB formats through their UNORM twin with
/// `SrgbEncode` or bgra8 sRGB through rgba8 with `SrgbEncodeBgra`, `RGB9E5Float` through `R32_UINT`
/// with `SharedExponentBits`, `A8Unorm` through `R8_UNORM` with `AlphaInRed`), else
/// `Unsupported{Format}`. A read-and-write choice serves any access to a storage image, so a
/// caller that does not know the function's accesses uses it. It does not serve a texture
/// buffer: Vulkan implies no buffer bit, so a format formatless as an image can need a declared
/// format as a texel buffer. The binder's plan chooses for the slot's own uses, image or texel
/// buffer, and names the variant it needs wherever that choice differs.
pub fn storage_image_choice(
    pf: PixelFormat,
    profile: &DeviceProfile,
) -> Result<StorageImageChoice, Error> {
    storage_choice(pf, StorageUse::READ_WRITE_TEXTURE, profile)
}

/// How a storage texture or texture buffer of format `pf` is declared in the shader and viewed
/// for `use_`.
///
/// `Identity` when the direct format supports the use's storage usage and the shader can declare
/// it: with the format `Unknown` where the format serves the use without one
/// ([`accessed_without_format`]; every such format of one numeric type shares one key, and
/// `StorageImageChoice::numeric` keeps the type), else with its SPIR-V image format: the device
/// converts every write, a half-float format's included. Otherwise an alias view of a
/// `MUTABLE_FORMAT` image (or the same bytes viewed as the alias format, for a texture buffer):
/// bgra8 through an rgba8 view and bgr10a2 through an rgb10a2 view (`A2R10G10B10` through
/// `A2B10G10R10`, which NVIDIA and lavapipe store where they do not store the former) with
/// `SwizzleBgra`, the 8-bit sRGB formats through their UNORM twin with `SrgbEncode` on every
/// device, one that stores the sRGB format itself among them (`BGRA8Unorm_sRGB`, where its twin is
/// not accessed without a format, through `R8G8B8A8_UNORM` with `SrgbEncodeBgra`), `RGB9E5Float`
/// through `R32_UINT` with `SharedExponentBits` on every device likewise, and
/// `A8Unorm` through `R8_UNORM` with `AlphaInRed` (no alias: such a texture's image is `R8_UNORM`
/// itself, [`FormatEmulation::AlphaInRed`]). Anything else is `Unsupported{Format}` naming what
/// each route lacks, a format's without-format usage included.
///
/// An RGBX format's choice ([`x_channel`]) is its RGBA twin's, which converts its texels in the
/// shader (`StorageImageChoice::x_channel`); its texture buffer, whose reads a texel buffer's view
/// cannot give alpha 1, is `NotImplemented(Format)`.
pub(crate) fn storage_choice(
    pf: PixelFormat,
    use_: StorageUse,
    profile: &DeviceProfile,
) -> Result<StorageImageChoice, Error> {
    let x = x_channel(pf);
    if x && use_.texel_buffer {
        return Err(Unsupported::not_implemented(Feature::Format).into());
    }
    let mut choice = held_storage_choice(pf, use_, profile)?;
    choice.x_channel = x;
    Ok(choice)
}

/// [`storage_choice`] of the format's held texels, without its RGBX conversion.
fn held_storage_choice(
    pf: PixelFormat,
    use_: StorageUse,
    profile: &DeviceProfile,
) -> Result<StorageImageChoice, Error> {
    use vk::Format as F;
    let (aspects, candidates) = candidates(pf)?;
    if aspects != vk::ImageAspectFlags::COLOR {
        // Metal has no shader writes to depth or stencil textures.
        return Err(Unsupported::not_representable(Feature::Format).into());
    }
    // A YCbCr texture's image holds converted values, not the planes' bytes a write would store
    // into: Metal drops a write-only slot's writes to a 4:2:0 or 4:2:2 format
    // ([`writes_dropped`]); the 4:4:4 formats' writes, which Metal stores into both planes, and a
    // slot that reads and writes any of them, are not modelled.
    // Nor does a function write a texture held for copies alone ([`copies_only`]), nor, through a
    // choice, one held as the UNORM codes of an extended-range format's bits, whose slot reads and
    // writes its raw texels instead ([`ExtendedRange::of_codes`]).
    if matches!(
        candidates[0].emulation,
        FormatEmulation::YCbCr | FormatEmulation::CopiesOnly | FormatEmulation::ExtendedRangeUnorm
    ) {
        return Err(Unsupported::not_implemented(Feature::Format).into());
    }
    // The first candidate is direct for every format but `ARGB8Unorm`'s, whose bytes the shader
    // rotates (a storage image ignores the view's component mapping), and an extended-range
    // format's, whose raw bytes its variant reads and writes.
    let image = candidates[0].format;
    let usage = use_.usage();
    let storage = |f: vk::Format| profile.supports_format(f, usage);
    // Declared without a format by preference where the device's features grant it, by its SPIR-V
    // image format where it has one, else without a format where the format's own bits allow it.
    let typed = |f: vk::Format| spirv_image_format(f).is_some();
    let formatless = |f: vk::Format| {
        accessed_without_format(f, use_, profile)
            || (!typed(f) && without_format_gaps(f, use_, profile).is_empty())
    };
    let declarable = |f: vk::Format| formatless(f) || typed(f);
    let rotated = candidates[0].emulation == FormatEmulation::RotatedView;
    let alias = match pf {
        PixelFormat::BGRA8Unorm => Some((F::R8G8B8A8_UNORM, StorageImageClass::SwizzleBgra)),
        // `A2R10G10B10`'s fields are `A2B10G10R10`'s with red and blue exchanged.
        PixelFormat::BGR10A2Unorm => {
            Some((F::A2B10G10R10_UNORM_PACK32, StorageImageClass::SwizzleBgra))
        }
        PixelFormat::ARGB8Unorm => Some((F::R8G8B8A8_UNORM, StorageImageClass::RotateArgb)),
        // `A8Unorm`'s byte in red, where the device holds no `A8_UNORM`: an image of its own. A
        // texture buffer's bytes take the view wherever `A8_UNORM` does not serve the use, whatever
        // the device's images hold (a texel buffer's view names its format alone).
        PixelFormat::A8Unorm if use_.texel_buffer || alpha_in_red(pf, profile) => {
            Some((F::R8_UNORM, StorageImageClass::AlphaInRed))
        }
        PixelFormat::RGB9E5Float => Some((F::R32_UINT, StorageImageClass::SharedExponentBits)),
        PixelFormat::R8UnormSRGB => Some((F::R8_UNORM, StorageImageClass::SrgbEncode)),
        PixelFormat::RG8UnormSRGB => Some((F::R8G8_UNORM, StorageImageClass::SrgbEncode)),
        PixelFormat::RGBA8UnormSRGB => Some((F::R8G8B8A8_UNORM, StorageImageClass::SrgbEncode)),
        PixelFormat::RGBX8UnormSRGB => Some((F::R8G8B8A8_UNORM, StorageImageClass::SrgbEncode)),
        PixelFormat::BGRA8UnormSRGB => Some((F::B8G8R8A8_UNORM, StorageImageClass::SrgbEncode)),
        _ => None,
    };
    // bgra8 sRGB takes both conversions through an rgba8 view where its own UNORM twin, which
    // has no SPIR-V image format, is not accessed without one.
    let second = match pf {
        PixelFormat::BGRA8UnormSRGB => Some((F::R8G8B8A8_UNORM, StorageImageClass::SrgbEncodeBgra)),
        _ => None,
    };
    // Vulkan's conversion to a shared-exponent texel rounds each mantissa half up, where Metal
    // truncates it: an `RGB9E5Float` write takes its word alias, whose encode is Metal's, even on a
    // device that stores the format.
    let word = matches!(alias, Some((_, StorageImageClass::SharedExponentBits)));
    // An 8-bit sRGB format takes its UNORM twin on every device, a device that stores the sRGB
    // format itself among them: one form, whose encode is the MSL transfer on every device.
    let srgb = matches!(alias, Some((_, StorageImageClass::SrgbEncode)));
    if storage(image) && declarable(image) && !rotated && !srgb && !word {
        if !formatless(image) {
            return Ok(StorageImageChoice::new(image, StorageImageClass::Identity));
        }
        // The declaration names no format; the choice keeps the format's numeric type for a
        // function that depends on it.
        let mut choice = StorageImageChoice::new(F::UNDEFINED, StorageImageClass::Identity);
        choice.numeric = crate::bind::neutral::numeric_type(image);
        return Ok(choice);
    }
    for (view, class) in alias.into_iter().chain(second) {
        if storage(view) && declarable(view) {
            let mut choice = StorageImageChoice::new(view, class);
            // `ARGB8Unorm`'s image is the view's format: its choice rotates without an alias. So is
            // the image of an `A8Unorm` texture held in red, whose `R8_UNORM` views no `A8_UNORM`
            // image (a class of its own).
            let own = view == image || class == StorageImageClass::AlphaInRed;
            choice.alias = (!own).then(|| AliasView::new(image));
            return Ok(choice);
        }
    }
    // What each route lacks: the direct format, then the alias view.
    let lacks = |f: vk::Format| {
        let mut missing: Vec<Capability> = exposure_gap(f, profile).into_iter().collect();
        if !storage(f) {
            missing.push(Capability::Format { format: f, usage });
        }
        if !declarable(f) {
            missing.extend(without_format_gaps(f, use_, profile));
        }
        missing
    };
    let mut alternatives = vec![lacks(image)];
    alternatives.extend(alias.into_iter().chain(second).map(|(view, _)| lacks(view)));
    Err(Unsupported::needs_any_of(Feature::Format, alternatives).into())
}

/// The formats a storage binding views a texture of `pf` as on `profile`, for any use: the
/// read-and-write choice's ([`storage_image_choice`]: its alias view's format, else the direct
/// format) and a written-only one's where it differs. A texture's image lists each among its view
/// formats. Empty where the device stores no texture of `pf`.
pub fn storage_view_formats(pf: PixelFormat, profile: &DeviceProfile) -> Vec<vk::Format> {
    let mut formats = Vec::new();
    for use_ in [
        StorageUse::READ_WRITE_TEXTURE,
        StorageUse::texture(false, true),
    ] {
        let Ok(choice) = storage_choice(pf, use_, profile) else {
            continue;
        };
        let format = match (choice.alias, choice.class) {
            (Some(_), _) | (None, StorageImageClass::AlphaInRed) => Some(choice.vk_format),
            (None, _) => direct_format(pf),
        };
        if let Some(format) = format {
            if !formats.contains(&format) {
                formats.push(format);
            }
        }
    }
    formats
}

/// The SPIR-V `Image Format` a storage image of Vulkan format `format` is declared with (Vulkan
/// spec "Compatibility Between SPIR-V Image Formats and Vulkan Formats"); `None` for formats only
/// a formatless (`Unknown`) declaration can access. Crate-private: only the lowering and the
/// planner read it, and its result is the grammar module's (`spv`) type.
pub(crate) fn spirv_image_format(format: vk::Format) -> Option<crate::spv::ImageFormat> {
    use crate::spv::ImageFormat as I;
    use vk::Format as F;
    Some(match format {
        F::R32G32B32A32_SFLOAT => I::Rgba32f,
        F::R16G16B16A16_SFLOAT => I::Rgba16f,
        F::R32_SFLOAT => I::R32f,
        F::R8G8B8A8_UNORM => I::Rgba8,
        F::R8G8B8A8_SNORM => I::Rgba8Snorm,
        F::R32G32_SFLOAT => I::Rg32f,
        F::R16G16_SFLOAT => I::Rg16f,
        F::B10G11R11_UFLOAT_PACK32 => I::R11fG11fB10f,
        F::R16_SFLOAT => I::R16f,
        F::R16G16B16A16_UNORM => I::Rgba16,
        F::A2B10G10R10_UNORM_PACK32 => I::Rgb10A2,
        F::R16G16_UNORM => I::Rg16,
        F::R8G8_UNORM => I::Rg8,
        F::R16_UNORM => I::R16,
        F::R8_UNORM => I::R8,
        F::R16G16B16A16_SNORM => I::Rgba16Snorm,
        F::R16G16_SNORM => I::Rg16Snorm,
        F::R8G8_SNORM => I::Rg8Snorm,
        F::R16_SNORM => I::R16Snorm,
        F::R8_SNORM => I::R8Snorm,
        F::R32G32B32A32_SINT => I::Rgba32i,
        F::R16G16B16A16_SINT => I::Rgba16i,
        F::R8G8B8A8_SINT => I::Rgba8i,
        F::R32_SINT => I::R32i,
        F::R32G32_SINT => I::Rg32i,
        F::R16G16_SINT => I::Rg16i,
        F::R8G8_SINT => I::Rg8i,
        F::R16_SINT => I::R16i,
        F::R8_SINT => I::R8i,
        F::R32G32B32A32_UINT => I::Rgba32ui,
        F::R16G16B16A16_UINT => I::Rgba16ui,
        F::R8G8B8A8_UINT => I::Rgba8ui,
        F::R32_UINT => I::R32ui,
        F::A2B10G10R10_UINT_PACK32 => I::Rgb10a2ui,
        F::R32G32_UINT => I::Rg32ui,
        F::R16G16_UINT => I::Rg16ui,
        F::R8G8_UINT => I::Rg8ui,
        F::R16_UINT => I::R16ui,
        F::R8_UINT => I::R8ui,
        F::R64_UINT => I::R64ui,
        F::R64_SINT => I::R64i,
        _ => return None,
    })
}

/// The Vulkan format SPIR-V image format `format` names: [`spirv_image_format`]'s inverse, `None`
/// for `Unknown`.
pub(crate) fn image_format_vk(format: crate::spv::ImageFormat) -> Option<vk::Format> {
    (vk::Format::KNOWN.iter().copied()).find(|&f| spirv_image_format(f) == Some(format))
}

/// Every Vulkan format a Metal pixel format (every candidate of every format) or vertex format
/// can map to, sorted and without duplicates: `FormatSupport::queries()` (some are defined by an
/// extension or a later core version; `FormatSupport::queries_for` filters them). Consumers call
/// `FormatSupport::queries`; crate-private.
pub(crate) fn queried_formats() -> Vec<vk::Format> {
    let set: BTreeSet<vk::Format> = PixelFormat::ALL
        .iter()
        .filter_map(|&pf| match repr(pf) {
            Repr::Candidates(_, c) => Some(c),
            _ => None,
        })
        .flatten()
        .map(|c| c.format)
        .chain(crate::metal::vertex::vertex_formats_queried())
        .collect();
    set.into_iter().collect()
}

#[cfg(test)]
pub(crate) mod tests;
