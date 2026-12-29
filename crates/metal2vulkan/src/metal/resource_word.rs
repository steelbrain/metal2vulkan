//! The high word of a texture's `gpuResourceID`: what a shader reads of a texture it learns only
//! at run time, as a pure function of the Metal texture descriptor, so a guest computes it with
//! no round trip. `docs/RESOURCE-ID.md` is the specification; a sampler's word is
//! [`SamplerWord`](crate::metal::sampler::SamplerWord).

use crate::metal::format::{YCbCrMatrix, YCbCrRange};
use crate::metal::{PixelFormat, TextureSwizzle, TextureSwizzleChannels, TextureUsage};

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
/// A two-plane YCbCr texture held as its planes (`metal::format::plane_formats`) has
/// [`of_ycbcr`](Self::of_ycbcr)'s word: its surface's range in bit 13
/// ([`YCBCR_FULL_RANGE`](Self::YCBCR_FULL_RANGE)) and matrix in bits 14-15
/// ([`YCBCR_MATRIX`](Self::YCBCR_MATRIX)), which the format code in bits 16-31 scopes; they are 0
/// in every other format's word.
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
    /// A two-plane YCbCr texture held as its planes ([`of_ycbcr`](Self::of_ycbcr)): its surface's
    /// codes are full range ([`YCbCrRange::Full`]); clear for video range. 0 in every other
    /// format's word.
    pub const YCBCR_FULL_RANGE: u32 = 1 << 13;
    /// A two-plane YCbCr texture held as its planes ([`of_ycbcr`](Self::of_ycbcr)): its surface's
    /// matrix, shifted by [`YCBCR_MATRIX_SHIFT`](Self::YCBCR_MATRIX_SHIFT): 0 BT.601, 1 BT.709, 2
    /// BT.2020; 3 is reserved ([`ycbcr_conversion`](Self::ycbcr_conversion) refuses it). 0 in
    /// every other format's word.
    pub const YCBCR_MATRIX: u32 = 0b11 << Self::YCBCR_MATRIX_SHIFT;
    /// The lowest bit of [`YCBCR_MATRIX`](Self::YCBCR_MATRIX).
    pub const YCBCR_MATRIX_SHIFT: u32 = 14;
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

    /// The word of a texture of `pixel_format` made with `swizzle` over a two-plane YCbCr surface
    /// of `range` and `matrix`, where the format is held as its planes
    /// (`metal::format::plane_formats`): [`of`](Self::of)'s, with the range in
    /// [`YCBCR_FULL_RANGE`](Self::YCBCR_FULL_RANGE) and the matrix in
    /// [`YCBCR_MATRIX`](Self::YCBCR_MATRIX). Metal makes such a texture only over a surface, so its
    /// word takes the surface's range and matrix beside the descriptor. `None` for any other
    /// format.
    pub fn of_ycbcr(
        pixel_format: PixelFormat,
        swizzle: TextureSwizzleChannels,
        range: YCbCrRange,
        matrix: YCbCrMatrix,
    ) -> Option<TextureWord> {
        crate::metal::format::plane_formats(pixel_format)?;
        let TextureWord(w) = TextureWord::of(pixel_format, swizzle)?;
        let range = match range {
            YCbCrRange::Video => 0,
            YCbCrRange::Full => Self::YCBCR_FULL_RANGE,
        };
        let matrix = Self::matrix_code(matrix) << Self::YCBCR_MATRIX_SHIFT;
        Some(TextureWord(w | range | matrix))
    }

    /// The value of [`YCBCR_MATRIX`](Self::YCBCR_MATRIX) that names `matrix`.
    pub(crate) fn matrix_code(matrix: YCbCrMatrix) -> u32 {
        match matrix {
            YCbCrMatrix::Bt601 => 0,
            YCbCrMatrix::Bt709 => 1,
            YCbCrMatrix::Bt2020 => 2,
        }
    }

    /// The range and matrix the word of a two-plane YCbCr texture held as its planes carries
    /// ([`of_ycbcr`](Self::of_ycbcr)): `Ok(None)` for a word of another format, whose bits 13-15
    /// say nothing of a surface.
    ///
    /// Err: [`ReservedYCbCrMatrix`] for the reserved matrix value 3, which no word
    /// [`of_ycbcr`](Self::of_ycbcr) makes carries.
    pub fn ycbcr_conversion(
        self,
    ) -> Result<Option<(YCbCrRange, YCbCrMatrix)>, ReservedYCbCrMatrix> {
        let raw = (self.0 & Self::PIXEL_FORMAT) >> Self::PIXEL_FORMAT_SHIFT;
        let held = PixelFormat::try_from(raw)
            .ok()
            .and_then(crate::metal::format::plane_formats);
        if held.is_none() {
            return Ok(None);
        }
        let range = match self.0 & Self::YCBCR_FULL_RANGE {
            0 => YCbCrRange::Video,
            _ => YCbCrRange::Full,
        };
        let matrix = match (self.0 & Self::YCBCR_MATRIX) >> Self::YCBCR_MATRIX_SHIFT {
            0 => YCbCrMatrix::Bt601,
            1 => YCbCrMatrix::Bt709,
            2 => YCbCrMatrix::Bt2020,
            _ => return Err(ReservedYCbCrMatrix),
        };
        Ok(Some((range, matrix)))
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

/// A two-plane YCbCr texture's word whose matrix bits hold the reserved value 3
/// ([`TextureWord::ycbcr_conversion`]): no surface's matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ReservedYCbCrMatrix;

impl std::fmt::Display for ReservedYCbCrMatrix {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a two-plane YCbCr word's matrix bits hold the reserved value 3")
    }
}

impl std::error::Error for ReservedYCbCrMatrix {}

/// A texture buffer's swizzle as an entry of the table a function compiled under
/// [`LoweringInputs::texel_swizzles`](crate::pipeline::LoweringInputs::texel_swizzles) reads: the
/// source of lane `c` (0 red to 3 alpha) in bits `3c` to `3c + 2`, a channel's number (0 to 3), 4
/// for 0 or 5 for 1, exclusive-or `c`. So each channel's own is 0, as is the entry of an index whose
/// texture buffer has no swizzle.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TexelSwizzle(pub u32);

impl TexelSwizzle {
    /// The entry of `swizzle`.
    pub fn of(swizzle: TextureSwizzleChannels) -> TexelSwizzle {
        let sources = [swizzle.red, swizzle.green, swizzle.blue, swizzle.alpha];
        let entry = (0u32..).zip(sources).fold(0, |entry, (lane, source)| {
            let source = match source {
                TextureSwizzle::Red => 0,
                TextureSwizzle::Green => 1,
                TextureSwizzle::Blue => 2,
                TextureSwizzle::Alpha => 3,
                TextureSwizzle::Zero => 4,
                TextureSwizzle::One => 5,
            };
            entry | (source ^ lane) << (3 * lane)
        });
        TexelSwizzle(entry)
    }
}

/// A texture's levels as an entry of the table a function that reads or writes a storage texture
/// through a handle at a level other than the constant 0 reads
/// ([`PushField::HandleLevels`](crate::pipeline::sym::PushField::HandleLevels)): the first element
/// of the run of set 1's storage array that holds a single-level view of each of its levels, in
/// order, in bits 0-23, and its last level in bits 24-31. 0 is an entry without a run: the texture
/// has one level. The function takes level 0 from the element the texture's resource ID's index
/// names, whatever the entry, and each later one from the run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HandleLevels(pub u32);

impl HandleLevels {
    /// The bit the last level begins at.
    pub const LAST_SHIFT: u32 = 24;

    /// The entry of a texture of `count` levels, one at least, whose run begins at element `first`,
    /// which is below 2^24.
    pub const fn of(first: u32, count: u8) -> HandleLevels {
        let last = count.saturating_sub(1) as u32;
        HandleLevels(first & ((1 << Self::LAST_SHIFT) - 1) | last << Self::LAST_SHIFT)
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

    /// A two-plane YCbCr texture held as its planes carries its surface's range in bit 13 and its
    /// matrix in bits 14-15 beside its texture word, and they read back; a format not held so has
    /// no such word, another format's word carries no conversion, and the reserved matrix value 3
    /// is refused.
    #[test]
    fn a_two_plane_word_carries_its_surface_s_range_and_matrix() {
        let d = TextureSwizzleChannels::DEFAULT;
        let pf = PixelFormat::YCBCR104202P;
        let plain = TextureWord::of(pf, d).expect("a word").0;
        let word = |range, matrix| TextureWord::of_ycbcr(pf, d, range, matrix).map(|w| w.0);
        assert_eq!(word(YCbCrRange::Video, YCbCrMatrix::Bt601), Some(plain));
        let full_709 = plain | 1 << 13 | 1 << 14;
        assert_eq!(word(YCbCrRange::Full, YCbCrMatrix::Bt709), Some(full_709));
        assert_eq!(
            word(YCbCrRange::Video, YCbCrMatrix::Bt2020),
            Some(plain | 2 << 14)
        );
        assert_eq!(
            TextureWord(full_709).ycbcr_conversion(),
            Ok(Some((YCbCrRange::Full, YCbCrMatrix::Bt709)))
        );
        let eight = PixelFormat::YCBCR84202P;
        let eight_plain = TextureWord::of(eight, d).expect("a word").0;
        let eight_word = TextureWord::of_ycbcr(eight, d, YCbCrRange::Full, YCbCrMatrix::Bt601)
            .expect("8-bit 4:2:0 plane word");
        assert_eq!(eight_word.0, eight_plain | 1 << 13);
        assert_eq!(
            eight_word.ycbcr_conversion(),
            Ok(Some((YCbCrRange::Full, YCbCrMatrix::Bt601)))
        );
        let unheld = PixelFormat::YCBCR104222PPACKED;
        let none = TextureWord::of_ycbcr(unheld, d, YCbCrRange::Video, YCbCrMatrix::Bt601);
        assert_eq!(none, None);
        assert_eq!(
            TextureWord(plain | 3 << 14).ycbcr_conversion(),
            Err(ReservedYCbCrMatrix)
        );
        let rgba = TextureWord::of(PixelFormat::RGBA8Unorm, d).expect("a word");
        assert_eq!(rgba.ycbcr_conversion(), Ok(None));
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

    /// Each channel's own is entry 0, and any other entry says each lane's source.
    #[test]
    fn a_texel_swizzle_says_each_lanes_source() {
        assert_eq!(
            TexelSwizzle::of(TextureSwizzleChannels::DEFAULT),
            TexelSwizzle(0)
        );
        let by = TextureSwizzleChannels {
            red: TextureSwizzle::Alpha,
            green: TextureSwizzle::Zero,
            blue: TextureSwizzle::One,
            alpha: TextureSwizzle::Red,
        };
        let entry = TexelSwizzle::of(by).0;
        let sources = [0, 1, 2, 3].map(|lane| entry >> (3 * lane) & 7 ^ lane);
        assert_eq!(sources, [3, 4, 5, 0]);
    }
}
