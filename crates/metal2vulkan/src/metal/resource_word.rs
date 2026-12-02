//! The high word of a texture's `gpuResourceID`: what a shader reads of a texture it learns only
//! at run time, as a pure function of the Metal texture descriptor, so a guest computes it with
//! no round trip. `docs/RESOURCE-ID.md` is the specification; a sampler's word is
//! [`SamplerWord`](crate::metal::sampler::SamplerWord).

use crate::metal::{PixelFormat, TextureSwizzleChannels};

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
/// A texture buffer's word is [`of_texture_buffer`](Self::of_texture_buffer)'s: no texture buffer
/// is sampled or read through a sampler, so its bits 0-11 are 0, and where it is held as words
/// its bits 0-10 carry its padding
/// ([`TEXEL_BUFFER_PADDING`](Self::TEXEL_BUFFER_PADDING), bits 0-1), its word format's code
/// ([`TEXEL_BUFFER_WORDS`](Self::TEXEL_BUFFER_WORDS), bits 2-7), its texels per word
/// ([`TEXEL_BUFFER_PACKING`](Self::TEXEL_BUFFER_PACKING), bits 8-9) and whether a texel is two
/// words ([`TEXEL_BUFFER_WIDE`](Self::TEXEL_BUFFER_WIDE), bit 10) in place of the border texels.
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
    /// A texture buffer held as words (`metal::format::texel_buffer_words`), whose view is its bytes
    /// as `R32_UINT`, which shaders convert: its format's code (`metal::format::TexelWords::code`,
    /// 1 to 63), shifted by [`TEXEL_BUFFER_CODE_SHIFT`](Self::TEXEL_BUFFER_CODE_SHIFT); 0 for any
    /// other texture.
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
    /// The bits a texture buffer held as words carries in place of its border texels.
    pub const TEXEL_BUFFER_FIELDS: u32 = Self::TEXEL_BUFFER_PADDING
        | Self::TEXEL_BUFFER_WORDS
        | Self::TEXEL_BUFFER_PACKING
        | Self::TEXEL_BUFFER_WIDE;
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
    /// texels wide, with each channel's own swizzle: [`of`](Self::of)'s without its border texels,
    /// which no texture buffer reads (none is sampled or read through a sampler), and where the
    /// texture buffer is held as words (`metal::format::texel_buffer_words`) with
    /// [`TEXEL_BUFFER_FIELDS`](Self::TEXEL_BUFFER_FIELDS) in their place: its format's code, its
    /// texels per word, whether a texel is two words, and its padding. Bits 2-7 are 0 for any other
    /// texture buffer. `None` for a format without a word, and for a texture buffer held as words
    /// whose words overflow a `u32`.
    pub fn of_texture_buffer(pixel_format: PixelFormat, width: u32) -> Option<TextureWord> {
        let TextureWord(w) = TextureWord::of(pixel_format, TextureSwizzleChannels::DEFAULT)?;
        let kept = w & !Self::BORDER_TEXELS;
        let Some(words) = crate::metal::format::texel_buffer_words(pixel_format) else {
            return Some(TextureWord(kept));
        };
        let (_, padding) = words.elements(width)?;
        let code = words.code() << Self::TEXEL_BUFFER_CODE_SHIFT;
        let packing = words.texels_per_word().trailing_zeros() << Self::TEXEL_BUFFER_PACKING_SHIFT;
        let wide = match words.wide() {
            true => Self::TEXEL_BUFFER_WIDE,
            false => 0,
        };
        Some(TextureWord(kept | code | packing | wide | padding))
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

    /// A texture buffer held as words carries its code, packing and padding in place of the
    /// border texels; one of a format its own view holds has the texture's word without them.
    #[test]
    fn a_texture_buffer_held_as_words_carries_its_padding() {
        let a8 = TextureWord::of_texture_buffer(PixelFormat::A8Unorm, 5);
        assert_eq!(a8, Some(TextureWord(1 << 16 | 2 << 8 | 1 << 2 | 3)));
        let r16 = TextureWord::of_texture_buffer(PixelFormat::R16Unorm, 6);
        assert_eq!(r16, Some(TextureWord(20 << 16 | 1 << 12 | 1 << 8 | 7 << 2)));
        let wide = TextureWord::of_texture_buffer(PixelFormat::RGBA16Unorm, 5);
        assert_eq!(wide, Some(TextureWord(110 << 16 | 1 << 10 | 34 << 2)));
        let rgba = TextureWord::of_texture_buffer(PixelFormat::RGBA8Unorm, 5);
        let plain = TextureWord::of(PixelFormat::RGBA8Unorm, TextureSwizzleChannels::DEFAULT)
            .map(|TextureWord(w)| TextureWord(w & !TextureWord::BORDER_TEXELS));
        assert_eq!(rgba, plain);
        assert_eq!(rgba, Some(TextureWord(70 << 16)));
    }
}
