//! The high word of a texture's `gpuResourceID`: what a shader reads of a texture it learns only
//! at run time, as a pure function of the Metal texture descriptor, so a guest computes it with
//! no round trip. `docs/RESOURCE-ID.md` is the specification; a sampler's word is
//! [`SamplerWord`](crate::metal::sampler::SamplerWord).

use crate::metal::{PixelFormat, TextureSwizzleChannels, TextureUsage};

/// The high word of a texture's `gpuResourceID`, from its pixel format and swizzle alone. The
/// bits:
///
/// | bits | field |
/// |---|---|
/// | 0-11 | [`BORDER_TEXELS`](Self::BORDER_TEXELS): Metal's border texel for each border color |
/// | 12 | [`OUT_OF_BOUNDS_ALPHA_ONE`](Self::OUT_OF_BOUNDS_ALPHA_ONE): the format has no alpha |
/// | 13-15 | 0 |
/// | 16-31 | [`PIXEL_FORMAT`](Self::PIXEL_FORMAT): the `MTLPixelFormat` raw value |
///
/// A texture buffer's word is [`of_texture_buffer`](Self::of_texture_buffer)'s: a texture's word
/// under each channel's own swizzle, and where its format has a word layout
/// (`metal::format::texel_buffer_words`) bit 13 set
/// ([`TEXEL_BUFFER_LAYOUT`](Self::TEXEL_BUFFER_LAYOUT)) and its bits 0-10 its padding
/// ([`TEXEL_BUFFER_PADDING`](Self::TEXEL_BUFFER_PADDING), bits 0-1), its word format's code
/// ([`TEXEL_BUFFER_WORDS`](Self::TEXEL_BUFFER_WORDS), bits 2-7), its texels per word
/// ([`TEXEL_BUFFER_PACKING`](Self::TEXEL_BUFFER_PACKING), bits 8-9), whether a texel is two
/// words ([`TEXEL_BUFFER_WIDE`](Self::TEXEL_BUFFER_WIDE), bit 10) and whether it was made both to
/// be read and to be written ([`TEXEL_BUFFER_READ_WRITE`](Self::TEXEL_BUFFER_READ_WRITE), bit 11)
/// in place of the border texels, which a read through a sampler then takes from the code.
/// Bit `3c + b` of the border texels is set where channel `c` (0 red to 3 alpha) of the texel a
/// Metal 4.1 read through a sampler hands back outside the level on a border axis, for border
/// color `b` (`MTLSamplerBorderColor`'s raw value: transparent black, opaque black, opaque
/// white), reads 1 rather than 0, after the swizzle. A color format's channels are its own; a
/// depth or stencil format reads as red, green and blue, alpha 1. An out-of-bounds `read` of a
/// format without alpha reads alpha 1 (MSL 4.1 sections 2.9.1 and 6.13). Every pixel format's
/// raw value is above 0, so a texture's word is never 0, and the nil `gpuResourceID`, 0, has the
/// word 0.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TextureWord(pub u32);

impl TextureWord {
    /// The border texels' bits.
    pub const BORDER_TEXELS: u32 = 0xfff;
    /// The format has no alpha: an out-of-bounds read reads alpha 1.
    pub const OUT_OF_BOUNDS_ALPHA_ONE: u32 = 1 << 12;
    /// A texture buffer of a format with a word layout (`metal::format::texel_buffer_words`): its
    /// bits 0-10 are [`TEXEL_BUFFER_FIELDS`](Self::TEXEL_BUFFER_FIELDS) in place of its border
    /// texels. Clear in every other word.
    pub const TEXEL_BUFFER_LAYOUT: u32 = 1 << 13;
    /// A texture buffer of a format with a word layout ([`TEXEL_BUFFER_LAYOUT`](Self::TEXEL_BUFFER_LAYOUT)),
    /// which a device that lacks its own view holds as words, a view of its bytes as `R32_UINT`
    /// that shaders convert: its format's code (`metal::format::TexelWords::code`, 1 to 63),
    /// shifted by [`TEXEL_BUFFER_CODE_SHIFT`](Self::TEXEL_BUFFER_CODE_SHIFT). Border texels in
    /// any other word.
    pub const TEXEL_BUFFER_WORDS: u32 = 0b11_1111 << Self::TEXEL_BUFFER_CODE_SHIFT;
    /// The lowest bit of [`TEXEL_BUFFER_WORDS`](Self::TEXEL_BUFFER_WORDS).
    pub const TEXEL_BUFFER_CODE_SHIFT: u32 = 2;
    /// A texture buffer held as words: the texels its last word holds past its width, 0 to 3.
    pub const TEXEL_BUFFER_PADDING: u32 = 0b11;
    /// A texture buffer held as words: the base-2 logarithm of the texels one word of its view
    /// holds (0, 1 or 2), shifted by [`TEXEL_BUFFER_PACKING_SHIFT`](Self::TEXEL_BUFFER_PACKING_SHIFT).
    pub const TEXEL_BUFFER_PACKING: u32 = 0b11 << Self::TEXEL_BUFFER_PACKING_SHIFT;
    /// The lowest bit of [`TEXEL_BUFFER_PACKING`](Self::TEXEL_BUFFER_PACKING).
    pub const TEXEL_BUFFER_PACKING_SHIFT: u32 = 8;
    /// A texture buffer held as words whose texel is two words of its view, the low word first.
    pub const TEXEL_BUFFER_WIDE: u32 = 1 << 10;
    /// A texture buffer of a format with a word layout made both to be read and to be written
    /// (`metal::format::texel_buffer_read_write`): a device holds its format as words for it
    /// where its own view lacks the read without a format (`metal::format::texel_buffer_form`), so
    /// a shader tests this bit beside the code. Clear for one made to be read or written alone.
    pub const TEXEL_BUFFER_READ_WRITE: u32 = 1 << 11;
    /// The bits a texture buffer of a format with a word layout carries in place of its border
    /// texels, beside [`TEXEL_BUFFER_LAYOUT`](Self::TEXEL_BUFFER_LAYOUT).
    pub const TEXEL_BUFFER_FIELDS: u32 = Self::TEXEL_BUFFER_PADDING
        | Self::TEXEL_BUFFER_WORDS
        | Self::TEXEL_BUFFER_PACKING
        | Self::TEXEL_BUFFER_WIDE
        | Self::TEXEL_BUFFER_READ_WRITE;
    /// The lowest bit of the pixel format.
    pub const PIXEL_FORMAT_SHIFT: u32 = 16;
    /// The pixel format's bits.
    pub const PIXEL_FORMAT: u32 = 0xffff << Self::PIXEL_FORMAT_SHIFT;

    /// The word of a texture of `pixel_format` made with `swizzle`. `None` for the placeholders
    /// (`Invalid`, `Unspecialized`) and the formats of which the translator holds no texture or
    /// which it only copies, which no shader reads.
    pub fn of(pixel_format: PixelFormat, swizzle: TextureSwizzleChannels) -> Option<TextureWord> {
        let border = crate::metal::sampler::border_texels(pixel_format, swizzle)?;
        let alpha_one = crate::metal::format::out_of_bounds_alpha_one(pixel_format)?;
        let mut w = border | (pixel_format.as_raw() << Self::PIXEL_FORMAT_SHIFT);
        if alpha_one {
            w |= Self::OUT_OF_BOUNDS_ALPHA_ONE;
        }
        Some(TextureWord(w))
    }

    /// The word of a texture buffer (`MTLTextureTypeTextureBuffer`) of `pixel_format`, `width`
    /// texels wide, made with `usage`: [`of`](Self::of)'s with each channel's own swizzle, and
    /// where its format has a word layout (`metal::format::texel_buffer_words`), on every device
    /// whether or not the device holds it as words, [`TEXEL_BUFFER_LAYOUT`](Self::TEXEL_BUFFER_LAYOUT)
    /// and [`TEXEL_BUFFER_FIELDS`](Self::TEXEL_BUFFER_FIELDS) in place of its border texels: its
    /// format's code, its texels per word, whether a texel is two words, its padding, and whether
    /// `usage` makes it both to be read and to be written
    /// (`metal::format::texel_buffer_read_write`). `None` for a format without a word, and for a
    /// texture buffer of a word layout whose words overflow a `u32`.
    pub fn of_texture_buffer(
        pixel_format: PixelFormat,
        width: u32,
        usage: TextureUsage,
    ) -> Option<TextureWord> {
        let TextureWord(w) = TextureWord::of(pixel_format, TextureSwizzleChannels::DEFAULT)?;
        let Some(words) = crate::metal::format::texel_buffer_words(pixel_format) else {
            return Some(TextureWord(w));
        };
        let (_, padding) = words.elements(width)?;
        let kept = w & !Self::BORDER_TEXELS;
        let code = words.code() << Self::TEXEL_BUFFER_CODE_SHIFT;
        let packing = words.texels_per_word().trailing_zeros() << Self::TEXEL_BUFFER_PACKING_SHIFT;
        let wide = match words.wide() {
            true => Self::TEXEL_BUFFER_WIDE,
            false => 0,
        };
        let read_write = match crate::metal::format::texel_buffer_read_write(usage) {
            true => Self::TEXEL_BUFFER_READ_WRITE,
            false => 0,
        };
        let fields = Self::TEXEL_BUFFER_LAYOUT | code | packing | wide | read_write | padding;
        Some(TextureWord(kept | fields))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal::TextureSwizzle;

    /// Each field lands in its bits: `RGBA8Unorm` (raw 70) has every channel, so white reads 1 in
    /// each and opaque black in alpha; `R8Unorm` (raw 10) has red alone, so its green and blue
    /// read 0 under every color, its alpha 1 under every color, and its out-of-bounds alpha is 1;
    /// a swizzle of red from one and green from zero sets and clears those channels' bits;
    /// `Invalid` has no word.
    #[test]
    fn each_field_lands_in_its_bits() {
        let rgba = TextureWord::of(PixelFormat::RGBA8Unorm, TextureSwizzleChannels::DEFAULT);
        assert_eq!(rgba, Some(TextureWord(70 << 16 | 0b110_100_100_100)));
        let r = TextureWord::of(PixelFormat::R8Unorm, TextureSwizzleChannels::DEFAULT);
        assert_eq!(r, Some(TextureWord(10 << 16 | 1 << 12 | 0b111_000_000_100)));
        let ones = TextureSwizzleChannels::new(
            TextureSwizzle::One,
            TextureSwizzle::Zero,
            TextureSwizzle::Blue,
            TextureSwizzle::Alpha,
        );
        let swizzled = TextureWord::of(PixelFormat::RGBA8Unorm, ones);
        assert_eq!(swizzled, Some(TextureWord(70 << 16 | 0b110_100_000_111)));
        assert_eq!(
            TextureWord::of(PixelFormat::Invalid, TextureSwizzleChannels::DEFAULT),
            None
        );
    }

    /// A texture buffer of a format with a word layout carries bit 13, its code, packing and
    /// padding in place of the border texels, and bit 11 where it is made both to be read and to
    /// be written (or with Metal's unknown usage); one of a format without a word layout has the
    /// texture's word, its border texels included, whatever its usage.
    #[test]
    fn a_texture_buffer_held_as_words_carries_its_padding() {
        let read = TextureUsage::SHADER_READ;
        let both = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
        let a8 = TextureWord::of_texture_buffer(PixelFormat::A8Unorm, 5, read);
        assert_eq!(
            a8,
            Some(TextureWord(1 << 16 | 1 << 13 | 2 << 8 | 1 << 2 | 3))
        );
        let r16 = TextureWord::of_texture_buffer(PixelFormat::R16Unorm, 6, read);
        let r16_word = 20 << 16 | 1 << 13 | 1 << 12 | 1 << 8 | 7 << 2;
        assert_eq!(r16, Some(TextureWord(r16_word)));
        let written = TextureWord::of_texture_buffer(PixelFormat::R16Unorm, 6, both);
        assert_eq!(written, Some(TextureWord(r16_word | 1 << 11)));
        let unknown =
            TextureWord::of_texture_buffer(PixelFormat::R16Unorm, 6, TextureUsage::UNKNOWN);
        assert_eq!(unknown, written);
        let alone =
            TextureWord::of_texture_buffer(PixelFormat::R16Unorm, 6, TextureUsage::SHADER_WRITE);
        assert_eq!(alone, r16);
        let wide = TextureWord::of_texture_buffer(PixelFormat::RGBA16Unorm, 5, read);
        assert_eq!(
            wide,
            Some(TextureWord(110 << 16 | 1 << 13 | 1 << 10 | 34 << 2))
        );
        let plain = TextureWord::of(PixelFormat::RGBA8Unorm, TextureSwizzleChannels::DEFAULT);
        for usage in [read, both] {
            let rgba = TextureWord::of_texture_buffer(PixelFormat::RGBA8Unorm, 5, usage);
            assert_eq!(rgba, plain);
            assert_eq!(rgba, Some(TextureWord(70 << 16 | 0b110_100_100_100)));
        }
    }
}
