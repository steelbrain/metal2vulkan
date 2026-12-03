//! Texture buffers held as words: a texture buffer of a colour format the device does not hold
//! directly as a uniform texel buffer, a storage texel buffer and a storage texel buffer written
//! without a format is a view of its bytes as `R32_UINT`, which shaders read and write by
//! converting each texel themselves.
//!
//! A texture buffer's view is of a buffer of both texel-buffer usages, and without
//! `VK_KHR_maintenance5`, which the floor does not require, a view takes its buffer's usages
//! (`VUID-VkBufferViewCreateInfo-format-08778`, `-08779`), so its format must hold both; a shader
//! writes it through a storage texel buffer declared without a format, so its format must take
//! that write too, and reads one made both to be read and to be written through that storage
//! texel buffer (`access::read_write`), so its format must take that read too.
//! [`texel_buffer_form`] is the one place that decides, for each format and usage on each device:
//! the format's own view where the device holds it directly as a uniform texel buffer, a storage
//! texel buffer and a storage texel buffer written without a format, and, made both to be read
//! and to be written ([`texel_buffer_read_write`]), read without a format; else words where the
//! format has a word layout ([`texel_buffer_words`]), else its own view of the first two, whose
//! writes and reads without a format the runtime refuses where the format lacks them. Vulkan requires the first two of few formats
//! (its mandatory format tables: the 8-bit four-channel and the 32-bit formats, and the 16-bit
//! four-channel float and integer ones, [`required_storage_texel_buffer`]), which have no word
//! layout. `R32_UINT` is among them, and its storage texel buffer atomics are required too; a word
//! view's storage element is declared `R32ui`, so its writes ask no format's bit.
//!
//! A texture buffer's resource ID word carries its format's code wherever the format has a word
//! layout, and whether it was made both to be read and to be written, on every device, so a
//! program's IDs are the same on every device; a module takes the codes its device holds as words
//! for each usage from the profile it is compiled for ([`texel_buffer_word_codes`]), and reaches
//! the format's own view for any other.
//!
//! The view's elements are words: a texel of one or two bytes shares its word with its
//! neighbours, read by shifting it out and written by an atomic AND that clears its bits and an
//! atomic OR that sets them, so a write keeps its neighbours' bits; a texel of four bytes is one
//! word, and one of eight bytes two, its low word first. A texture buffer of `w` texels of `b`
//! bytes views `⌈w · b / 4⌉` words, the last holding `p` texels past the width (its padding, `0`
//! to `3`), which the texture buffer's resource ID word carries
//! (`resource_word::TextureWord::of_texture_buffer`) with its texels per word and whether a texel
//! is two words: its width is the view's words times its texels per word, halved where a texel is
//! two words, less `p`.

use std::collections::BTreeSet;

use crate::device::requirements::FormatUsage;
use crate::device::DeviceProfile;
use crate::metal::format::{ExtendedRange, FormatEmulation};
use crate::metal::{PixelFormat, TextureUsage};
use crate::vk;

/// How a texture buffer of a format held as words holds a texel (the module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TexelWords {
    /// The format's code: its place in [`WORD_FORMATS`] plus one, which a texture buffer's
    /// resource ID word carries (`resource_word::TextureWord::TEXEL_BUFFER_WORDS`).
    pub code: u32,
    /// The texel's bytes: 1, 2, 4 or 8.
    pub bytes: u32,
    /// What the texel's bits hold.
    pub layout: WordLayout,
}

/// What a texel held as words holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WordLayout {
    /// Red, green, blue and alpha, each a field of the texel's bits or absent (a missing colour
    /// channel reads 0, a missing alpha 1), of one numeric kind.
    Fields {
        /// The fields of red, green, blue and alpha.
        fields: [Option<TexelField>; 4],
        /// What each field's code holds.
        kind: FieldKind,
    },
    /// `RGB9E5Float`: red's, green's and blue's nine-bit mantissas from bit 0, under the shared
    /// exponent in bits 27 to 31; alpha reads 1.
    SharedExponent,
    /// `RG11B10Float`: red's unsigned 11-bit float from bit 0, green's from bit 11 and blue's
    /// unsigned 10-bit float from bit 22, each of a five-bit exponent; alpha reads 1.
    SmallFloats,
    /// One of Apple's extended-range formats held in one texel (`ExtendedRange::Bgr10` or
    /// `ExtendedRange::Bgra10`, `BGR10_XR` and `BGRA10_XR` as the forms not `srgb`), whose codes
    /// `metal::format::ExtendedRange` describes.
    Extended(ExtendedRange),
}

/// One channel's bits in a texel held as words.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TexelField {
    /// The field's lowest bit in the little-endian texel.
    pub shift: u8,
    /// The field's width in bits.
    pub bits: u8,
    /// The channel is an 8-bit sRGB colour channel (an unsigned normalized code through the sRGB
    /// transfer); alpha never is.
    pub srgb: bool,
}

/// The numeric kind of a texel's fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FieldKind {
    /// Unsigned normalized: code `c` of `n` bits is `c / (2^n - 1)`.
    Unorm,
    /// Signed normalized: code `c` of `n` bits, two's complement, is `max(c / (2^(n-1) - 1), -1)`.
    Snorm,
    /// Unsigned integer.
    Uint,
    /// Signed integer, two's complement.
    Sint,
    /// IEEE half floats.
    Half,
}

impl TexelWords {
    /// [`code`](Self::code).
    pub fn code(self) -> u32 {
        self.code
    }

    /// The view's element format: `R32_UINT`.
    pub fn element_format(self) -> vk::Format {
        vk::Format::R32_UINT
    }

    /// The bytes of one element of the view: 4.
    pub fn element_bytes(self) -> u32 {
        4
    }

    /// The texels one word holds: 4, 2 or 1 (a texel of eight bytes holds two words).
    pub fn texels_per_word(self) -> u32 {
        (4 / self.bytes).max(1)
    }

    /// A texel is two words: its bytes are eight.
    pub fn wide(self) -> bool {
        self.bytes == 8
    }

    /// The view's words for a texture buffer of `width` texels, and its padding: the texels its
    /// last word holds past the width. `None` where the words overflow a `u32`.
    pub fn elements(self, width: u32) -> Option<(u32, u32)> {
        if self.wide() {
            return Some((width.checked_mul(2)?, 0));
        }
        let per = self.texels_per_word();
        let words = width.div_ceil(per);
        Some((words, words * per - width))
    }
}

/// Whether Vulkan requires format `f` to hold a storage texel buffer, and with it a uniform one,
/// on every device: its mandatory format tables' `VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT`
/// (held equal to the committed requirements profile's tables by
/// `device::tests::required_formats`).
pub fn required_storage_texel_buffer(f: vk::Format) -> bool {
    use vk::Format as F;
    matches!(
        f,
        F::R8G8B8A8_UNORM
            | F::R8G8B8A8_SNORM
            | F::R8G8B8A8_UINT
            | F::R8G8B8A8_SINT
            | F::A8B8G8R8_UNORM_PACK32
            | F::A8B8G8R8_SNORM_PACK32
            | F::A8B8G8R8_UINT_PACK32
            | F::A8B8G8R8_SINT_PACK32
            | F::R16G16B16A16_UINT
            | F::R16G16B16A16_SINT
            | F::R16G16B16A16_SFLOAT
            | F::R32_UINT
            | F::R32_SINT
            | F::R32_SFLOAT
            | F::R32G32_UINT
            | F::R32G32_SINT
            | F::R32G32_SFLOAT
            | F::R32G32B32A32_UINT
            | F::R32G32B32A32_SINT
            | F::R32G32B32A32_SFLOAT
    )
}

/// How a texture buffer of `pf` holds its texels where it holds them as words: `Some` where `pf`
/// is a colour format whose direct Vulkan format Vulkan does not require as a storage texel buffer
/// ([`required_storage_texel_buffer`]), or which has none, and whose texels the word routines
/// convert; `None` where the format's own view holds them on every device (a format Vulkan
/// requires), and for a format no texture buffer holds. The same on every device: the resource ID
/// word carries its code (`resource_word::TextureWord::of_texture_buffer`), and
/// [`texel_buffer_form`] says whether a device holds it so.
pub fn texel_buffer_words(pf: PixelFormat) -> Option<TexelWords> {
    if super::direct_format(pf).is_some_and(required_storage_texel_buffer)
        && ExtendedRange::of(pf).is_none()
    {
        return None;
    }
    texel_words(pf)
}

/// How a texture buffer holds its texels on a device ([`texel_buffer_form`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TexelBufferForm {
    /// Its view is of the format's own Vulkan format.
    View(vk::Format),
    /// Its view is of words, whose texels shaders convert.
    Words(TexelWords),
}

/// The Vulkan uses a texture buffer's own view takes: a buffer view of both texel-buffer usages.
const VIEW_USES: [FormatUsage; 2] = [
    FormatUsage::UniformTexelBuffer,
    FormatUsage::StorageTexelBuffer,
];

/// The further uses a device holds a format for where a texture buffer of a format with a word
/// layout is its own view rather than words: the storage texel buffer's write without a format.
/// With [`VIEW_USES`] these are the three checks [`texel_buffer_form`] makes of every texture
/// buffer: a read (`access::read`) through the uniform texel buffer, the storage texel buffer the
/// view's usage takes, and a write through it declared without a format.
const NATIVE_USES: [FormatUsage; 1] = [FormatUsage::StorageTexelBufferWriteWithoutFormat];

/// The fourth check [`texel_buffer_form`] makes of a texture buffer made both to be read and to
/// be written ([`texel_buffer_read_write`]): a read through its storage texel buffer declared
/// without a format (`access::read_write`). A texture buffer made otherwise is never read so (a
/// slot's `access::read_write` needs both usages), and one of a format without a word layout whose
/// own view lacks it is refused that read at the draw or dispatch (`Gap::StorageElement`).
const READ_WRITE_USES: [FormatUsage; 1] = [FormatUsage::StorageTexelBufferReadWithoutFormat];

/// Whether a texture buffer made with `usage` (`MTLTextureUsage`, fixed at its making) is made
/// both to be read and to be written by shaders: its usage holds `ShaderRead` and `ShaderWrite`,
/// or is Metal's unknown usage, which allows every use. [`texel_buffer_form`] checks a fourth use
/// of such a texture buffer's format, and its resource ID word says so
/// (`resource_word::TextureWord::TEXEL_BUFFER_READ_WRITE`).
pub const fn texel_buffer_read_write(usage: TextureUsage) -> bool {
    usage.is_empty()
        || (usage.contains(TextureUsage::SHADER_READ) && usage.contains(TextureUsage::SHADER_WRITE))
}

/// How a texture buffer of `pf` made with `usage` holds its texels on a device of `profile`, the
/// one place that decides it (the module docs): one answer per format and usage per device. Its
/// own view ([`TexelBufferForm::View`]) where the device holds the format directly (with no
/// component mapping or conversion), of one colour texel an element, as a uniform texel buffer, a
/// storage texel buffer and a storage texel buffer written without a format, and, for a texture
/// buffer made both to be read and to be written ([`texel_buffer_read_write`]), a storage texel
/// buffer read without a format; else words ([`TexelBufferForm::Words`]) where the format has a
/// word layout ([`texel_buffer_words`]); else its own view where the device holds it so as the
/// two texel buffers alone (a format Vulkan requires, on a device that writes or reads none
/// without a format, whose write or read the runtime then refuses). `None` for any other format,
/// whose texture buffer is refused.
pub fn texel_buffer_form(
    pf: PixelFormat,
    usage: TextureUsage,
    profile: &DeviceProfile,
) -> Option<TexelBufferForm> {
    let uses: BTreeSet<FormatUsage> = VIEW_USES.into_iter().collect();
    let own = super::vk_format(pf, &uses, profile).ok().filter(|m| {
        m.emulation == FormatEmulation::Direct
            && m.aspects == vk::ImageAspectFlags::COLOR
            && super::block_extent(pf).is_none()
    });
    let read_write: &[FormatUsage] = match texel_buffer_read_write(usage) {
        true => &READ_WRITE_USES,
        false => &[],
    };
    let native = own.filter(|m| {
        (NATIVE_USES.iter().chain(read_write)).all(|&u| profile.supports_format(m.format, u))
    });
    match (native, texel_buffer_words(pf), own) {
        (Some(m), _, _) => Some(TexelBufferForm::View(m.format)),
        (None, Some(w), _) => Some(TexelBufferForm::Words(w)),
        (None, None, own) => own.map(|m| TexelBufferForm::View(m.format)),
    }
}

/// The codes of the formats a device holds texture buffers of as words ([`texel_buffer_form`]),
/// bit `c` set for code `c`, by usage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WordCodes {
    /// Of a texture buffer made to be read or written alone.
    pub(crate) alone: u64,
    /// Of one made both to be read and to be written ([`texel_buffer_read_write`]): those of
    /// [`alone`](Self::alone) and those whose own view a device holds for the three uses but not
    /// the fourth.
    pub(crate) read_write: u64,
}

impl WordCodes {
    /// The codes held as words for either usage: [`read_write`](Self::read_write)'s, which hold
    /// [`alone`](Self::alone)'s.
    pub(crate) fn any(self) -> u64 {
        self.alone | self.read_write
    }
}

/// The codes of the formats a device of `profile` holds texture buffers of as words, by usage
/// ([`WordCodes`]).
pub(crate) fn texel_buffer_word_codes(profile: &DeviceProfile) -> WordCodes {
    let codes = |usage| {
        WORD_FORMATS
            .iter()
            .filter_map(|&pf| match texel_buffer_form(pf, usage, profile)? {
                TexelBufferForm::Words(w) => Some(1u64 << w.code),
                TexelBufferForm::View(_) => None,
            })
            .fold(0, |codes, bit| codes | bit)
    };
    WordCodes {
        alone: codes(TextureUsage::SHADER_READ),
        read_write: codes(TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE),
    }
}

/// The formats a texture buffer may hold as words, in the order of their codes (1 for the first):
/// a resource ID's contract (`docs/RESOURCE-ID.md`), so a format keeps its place.
pub const WORD_FORMATS: [PixelFormat; 39] = {
    use PixelFormat as P;
    [
        P::A8Unorm,
        P::R8Unorm,
        P::R8UnormSRGB,
        P::R8Snorm,
        P::R8Uint,
        P::R8Sint,
        P::R16Unorm,
        P::R16Snorm,
        P::R16Uint,
        P::R16Sint,
        P::R16Float,
        P::RG8Unorm,
        P::RG8UnormSRGB,
        P::RG8Snorm,
        P::RG8Uint,
        P::RG8Sint,
        P::B5G6R5Unorm,
        P::A1BGR5Unorm,
        P::ABGR4Unorm,
        P::BGR5A1Unorm,
        P::RG16Unorm,
        P::RG16Snorm,
        P::RG16Uint,
        P::RG16Sint,
        P::RG16Float,
        P::RGBA8UnormSRGB,
        P::BGRA8Unorm,
        P::BGRA8UnormSRGB,
        P::RGB10A2Unorm,
        P::RGB10A2Uint,
        P::BGR10A2Unorm,
        P::RG11B10Float,
        P::RGB9E5Float,
        P::RGBA16Unorm,
        P::RGBA16Snorm,
        P::BGR10XR,
        P::BGR10XRSRGB,
        P::BGRA10XR,
        P::BGRA10XRSRGB,
    ]
};

/// The word layout of `pf`'s texels: `Some` for each colour format a texture buffer may hold as
/// words ([`WORD_FORMATS`]), every format [`texel_buffer_words`] takes and no other.
pub fn texel_words(pf: PixelFormat) -> Option<TexelWords> {
    let place = WORD_FORMATS.iter().position(|&f| f == pf)?;
    let code = u32::try_from(place).ok()? + 1;
    let (bytes, layout) = layout(pf)?;
    Some(TexelWords {
        code,
        bytes,
        layout,
    })
}

/// The format of code `code` ([`TexelWords::code`]).
pub fn word_format(code: u32) -> Option<PixelFormat> {
    let place = usize::try_from(code.checked_sub(1)?).ok()?;
    WORD_FORMATS.get(place).copied()
}

/// `pf`'s texel bytes and word layout.
fn layout(pf: PixelFormat) -> Option<(u32, WordLayout)> {
    use FieldKind::{Half, Sint, Snorm, Uint, Unorm};
    use PixelFormat as P;
    let f = |shift: u8, bits: u8| {
        Some(TexelField {
            shift,
            bits,
            srgb: false,
        })
    };
    let s = |shift: u8| {
        Some(TexelField {
            shift,
            bits: 8,
            srgb: true,
        })
    };
    let fields = |bytes: u32, fields: [Option<TexelField>; 4], kind: FieldKind| {
        (bytes, WordLayout::Fields { fields, kind })
    };
    // Metal names a packed format from its least significant bit.
    Some(match pf {
        P::A8Unorm => fields(1, [None, None, None, f(0, 8)], Unorm),
        P::R8Unorm => fields(1, [f(0, 8), None, None, None], Unorm),
        P::R8UnormSRGB => fields(1, [s(0), None, None, None], Unorm),
        P::R8Snorm => fields(1, [f(0, 8), None, None, None], Snorm),
        P::R8Uint => fields(1, [f(0, 8), None, None, None], Uint),
        P::R8Sint => fields(1, [f(0, 8), None, None, None], Sint),
        P::R16Unorm => fields(2, [f(0, 16), None, None, None], Unorm),
        P::R16Snorm => fields(2, [f(0, 16), None, None, None], Snorm),
        P::R16Uint => fields(2, [f(0, 16), None, None, None], Uint),
        P::R16Sint => fields(2, [f(0, 16), None, None, None], Sint),
        P::R16Float => fields(2, [f(0, 16), None, None, None], Half),
        P::RG8Unorm => fields(2, [f(0, 8), f(8, 8), None, None], Unorm),
        P::RG8UnormSRGB => fields(2, [s(0), s(8), None, None], Unorm),
        P::RG8Snorm => fields(2, [f(0, 8), f(8, 8), None, None], Snorm),
        P::RG8Uint => fields(2, [f(0, 8), f(8, 8), None, None], Uint),
        P::RG8Sint => fields(2, [f(0, 8), f(8, 8), None, None], Sint),
        P::B5G6R5Unorm => fields(2, [f(11, 5), f(5, 6), f(0, 5), None], Unorm),
        P::A1BGR5Unorm => fields(2, [f(11, 5), f(6, 5), f(1, 5), f(0, 1)], Unorm),
        P::ABGR4Unorm => fields(2, [f(12, 4), f(8, 4), f(4, 4), f(0, 4)], Unorm),
        P::BGR5A1Unorm => fields(2, [f(10, 5), f(5, 5), f(0, 5), f(15, 1)], Unorm),
        P::RG16Unorm => fields(4, [f(0, 16), f(16, 16), None, None], Unorm),
        P::RG16Snorm => fields(4, [f(0, 16), f(16, 16), None, None], Snorm),
        P::RG16Uint => fields(4, [f(0, 16), f(16, 16), None, None], Uint),
        P::RG16Sint => fields(4, [f(0, 16), f(16, 16), None, None], Sint),
        P::RG16Float => fields(4, [f(0, 16), f(16, 16), None, None], Half),
        P::RGBA8UnormSRGB => fields(4, [s(0), s(8), s(16), f(24, 8)], Unorm),
        P::BGRA8Unorm => fields(4, [f(16, 8), f(8, 8), f(0, 8), f(24, 8)], Unorm),
        P::BGRA8UnormSRGB => fields(4, [s(16), s(8), s(0), f(24, 8)], Unorm),
        P::RGB10A2Unorm => fields(4, [f(0, 10), f(10, 10), f(20, 10), f(30, 2)], Unorm),
        P::RGB10A2Uint => fields(4, [f(0, 10), f(10, 10), f(20, 10), f(30, 2)], Uint),
        P::BGR10A2Unorm => fields(4, [f(20, 10), f(10, 10), f(0, 10), f(30, 2)], Unorm),
        P::RG11B10Float => (4, WordLayout::SmallFloats),
        P::RGB9E5Float => (4, WordLayout::SharedExponent),
        P::RGBA16Unorm => fields(8, [f(0, 16), f(16, 16), f(32, 16), f(48, 16)], Unorm),
        P::RGBA16Snorm => fields(8, [f(0, 16), f(16, 16), f(32, 16), f(48, 16)], Snorm),
        P::BGR10XR | P::BGR10XRSRGB => {
            let srgb = pf == P::BGR10XRSRGB;
            (4, WordLayout::Extended(ExtendedRange::Bgr10 { srgb }))
        }
        P::BGRA10XR | P::BGRA10XRSRGB => {
            let srgb = pf == P::BGRA10XRSRGB;
            (8, WordLayout::Extended(ExtendedRange::Bgra10 { srgb }))
        }
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The formats a texture buffer holds as words are those Vulkan does not require as a storage
    /// texel buffer, and only those: the 8-bit four-channel and the 32-bit formats and the 16-bit
    /// four-channel float and integer ones keep their own view, and the rest of the formats with
    /// a word layout take words.
    #[test]
    fn words_are_the_formats_vulkan_does_not_require_as_storage_texel_buffers() {
        use PixelFormat as P;
        for pf in [
            P::RGBA8Unorm,
            P::RGBA8Snorm,
            P::RGBA8Uint,
            P::RGBA8Sint,
            P::R32Float,
            P::R32Uint,
            P::RG32Float,
            P::RGBA16Float,
            P::RGBA16Uint,
            P::RGBA32Float,
        ] {
            assert_eq!(texel_buffer_words(pf), None, "{pf:?}");
        }
        for pf in [
            P::A8Unorm,
            P::R8Unorm,
            P::R8UnormSRGB,
            P::R16Unorm,
            P::RG16Float,
            P::BGRA8Unorm,
            P::RGB10A2Unorm,
            P::RG11B10Float,
            P::RGB9E5Float,
            P::BGR10A2Unorm,
            P::RGBA16Unorm,
            P::R8Uint,
            P::RGB10A2Uint,
            P::BGR10XR,
            P::BGRA10XRSRGB,
        ] {
            assert!(texel_buffer_words(pf).is_some(), "{pf:?}");
        }
    }

    /// On every committed profile, for a texture buffer made to be read alone, written alone, and
    /// both read and written (and Metal's unknown usage, which is both), a format Vulkan requires
    /// as a storage texel buffer is its own view, each format with a word layout is words or its
    /// own view, the latter only where the profile holds it directly for the uses `VIEW_USES` and
    /// `NATIVE_USES` name and, made both to be read and to be written, `READ_WRITE_USES`, and the
    /// module's codes for each usage are the formats held as words for it, those made to be read
    /// alone among those made both. Prints each profile's formats held as words by usage.
    #[test]
    fn each_profile_holds_each_format_one_way_for_each_usage() {
        use PixelFormat as P;
        use TextureUsage as U;
        let profiles = crate::spirv::testing::committed_profiles().expect("committed profiles");
        assert!(!profiles.is_empty());
        let usages = [
            U::SHADER_READ,
            U::SHADER_WRITE,
            U::SHADER_READ | U::SHADER_WRITE,
            U::UNKNOWN,
        ];
        for (stem, profile) in &profiles {
            let held = texel_buffer_word_codes(profile);
            assert_eq!(held.alone & !held.read_write, 0, "{stem}: {held:?}");
            for usage in usages {
                let read_write = texel_buffer_read_write(usage);
                for pf in [P::RGBA8Unorm, P::R32Uint, P::RG32Float, P::RGBA16Float] {
                    let form = texel_buffer_form(pf, usage, profile);
                    assert!(
                        matches!(form, Some(TexelBufferForm::View(_))),
                        "{stem}: {pf:?} {usage:?}"
                    );
                }
                let mut words = Vec::new();
                let mut codes = 0u64;
                for &pf in &WORD_FORMATS {
                    match texel_buffer_form(pf, usage, profile) {
                        Some(TexelBufferForm::Words(w)) => {
                            assert_eq!(Some(w), texel_words(pf), "{stem}: {pf:?}");
                            codes |= 1 << w.code;
                            words.push(format!("{pf:?}"));
                        }
                        Some(TexelBufferForm::View(f)) => {
                            let fourth: &[FormatUsage] = match read_write {
                                true => &READ_WRITE_USES,
                                false => &[],
                            };
                            let mut uses = VIEW_USES.iter().chain(&NATIVE_USES).chain(fourth);
                            assert!(
                                uses.all(|&u| profile.supports_format(f, u)),
                                "{stem}: {pf:?} {usage:?}"
                            );
                        }
                        None => panic!("{stem}: {pf:?} {usage:?} has no form"),
                    }
                }
                let want = match read_write {
                    true => held.read_write,
                    false => held.alone,
                };
                assert_eq!(want, codes, "{stem}: {usage:?}");
                eprintln!("{stem}: {usage:?}: held as words: {}", words.join(" "));
            }
        }
    }

    /// Made both to be read and to be written, a texture buffer of a format whose own view takes
    /// the three uses but not the read without a format is words, and made to be read or written
    /// alone it is that own view: on ANV's Iris Xe (RPL-P), whose buffer features lack
    /// `STORAGE_READ_WITHOUT_FORMAT` for `B5G6R5Unorm`, `BGR5A1Unorm`, `BGRA8Unorm`,
    /// `RGB10A2Unorm`, `RGB10A2Uint`, `BGR10A2Unorm` and `RG11B10Float`, those seven are the codes
    /// held as words for that usage alone. On a profile whose `shaderStorageImageReadWithoutFormat`
    /// holds, the two usages' codes are the same.
    #[test]
    fn a_texture_buffer_made_to_be_read_and_written_is_words_where_its_own_view_reads_none_so() {
        use PixelFormat as P;
        use TextureUsage as U;
        let profiles = crate::spirv::testing::committed_profiles().expect("committed profiles");
        let both = U::SHADER_READ | U::SHADER_WRITE;
        let moved = [
            P::B5G6R5Unorm,
            P::BGR5A1Unorm,
            P::BGRA8Unorm,
            P::RGB10A2Unorm,
            P::RGB10A2Uint,
            P::BGR10A2Unorm,
            P::RG11B10Float,
        ];
        let mut iris = false;
        for (stem, profile) in &profiles {
            let held = texel_buffer_word_codes(profile);
            if profile.images().storage_read_without_format {
                assert_eq!(held.alone, held.read_write, "{stem}");
            }
            if stem != "intel-irisxe-rplp-anv" {
                continue;
            }
            iris = true;
            let mut codes = 0u64;
            for pf in moved {
                let words = texel_buffer_words(pf).expect("a word layout");
                codes |= 1 << words.code;
                for alone in [U::SHADER_READ, U::SHADER_WRITE] {
                    let form = texel_buffer_form(pf, alone, profile);
                    assert!(matches!(form, Some(TexelBufferForm::View(_))), "{pf:?}");
                }
                for usage in [both, U::UNKNOWN] {
                    let form = texel_buffer_form(pf, usage, profile);
                    assert_eq!(form, Some(TexelBufferForm::Words(words)), "{pf:?}");
                }
            }
            assert_eq!(held.read_write & !held.alone, codes);
        }
        assert!(iris, "no intel-irisxe-rplp-anv profile");
    }

    /// Each layout's fields lie inside its texel and never cross a 32-bit word, so a texel of
    /// eight bytes reads each field from one of its two words.
    #[test]
    fn fields_lie_inside_their_texel_and_word() {
        for pf in PixelFormat::ALL.iter().copied() {
            let Some(w) = texel_words(pf) else {
                continue;
            };
            assert!([1, 2, 4, 8].contains(&w.bytes), "{pf:?}");
            if let WordLayout::Fields { fields, .. } = w.layout {
                for field in fields.into_iter().flatten() {
                    let (lo, hi) = (u32::from(field.shift), u32::from(field.shift + field.bits));
                    assert!(hi <= 8 * w.bytes, "{pf:?}");
                    assert_eq!(lo / 32, (hi - 1) / 32, "{pf:?}");
                }
            }
        }
    }

    /// Every format of a code has a layout, and each code is its format's place plus one.
    #[test]
    fn codes_name_their_formats() {
        for code in 1..=39 {
            let pf = word_format(code).expect("a format");
            assert_eq!(texel_words(pf).map(TexelWords::code), Some(code), "{pf:?}");
        }
        assert_eq!(word_format(40), None);
        assert_eq!(word_format(0), None);
    }

    /// A texture buffer of `w` texels views `⌈w / per⌉` words, the last holding the padding, or
    /// `2w` where a texel is two words.
    #[test]
    fn elements_cover_the_width_and_count_the_padding() {
        let byte = texel_words(PixelFormat::A8Unorm).expect("A8Unorm");
        assert_eq!(byte.elements(5), Some((2, 3)));
        assert_eq!(byte.elements(8), Some((2, 0)));
        let half = texel_words(PixelFormat::R16Unorm).expect("R16Unorm");
        assert_eq!(half.elements(5), Some((3, 1)));
        let wide = texel_words(PixelFormat::RGBA16Unorm).expect("RGBA16Unorm");
        assert_eq!(wide.elements(5), Some((10, 0)));
        assert_eq!(wide.elements(u32::MAX), None);
        assert_eq!(wide.element_format(), vk::Format::R32_UINT);
    }
}
