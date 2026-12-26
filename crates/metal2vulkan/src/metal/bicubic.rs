//! Metal's bicubic filter (`filter::bicubic`) per bound pixel format.
//!
//! Metal documents no bicubic filter; its standard library declares `filter::bicubic` under
//! `__HAVE_BICUBIC_FILTERING__`. Read on an Apple M3 Max (macOS 26.7), a 2D texture sampled
//! through a bicubic sampler is filtered by the Catmull-Rom kernel over its 4x4 footprint, or
//! bilinearly over the inner 2x2, and what is done with the sum depends on the bound pixel format
//! rather than on the shader: so the translation emulates the filter by fetches
//! (`lower::sampler`, `SampleOp::Bicubic`) and reads the format's treatment from the texture
//! slot's `PushField::BicubicTexels`, which [`texels`] computes from the bound format.
//!
//! Measured per format (authored cases `bicubic-impulse-weights-per-bound-format` and
//! `bicubic-random-texels-per-bound-format`, and 32 formats probed through the implicit sample;
//! the other sample forms were read through `rgba16Float`, `rgba32Float`, and `rgba8Unorm`; the
//! weights and each format's rounding were read by the cases). Those cases read the [`EXACT`] rule
//! on `R8Unorm`, `RGBA8Unorm`, the 8-bit snorm R and RGBA formats, and every 16-bit unorm and snorm
//! format but `RG16Unorm`; `RG8Unorm`, `RG8Snorm`, `RG16Unorm`, `BGRA8Unorm`, and `A8Unorm` take it
//! by family.
//!
//! - 32-bit float channels (`R32Float`, `RG32Float`, `RGBA32Float`, `Depth32Float` and the depth of
//!   `Depth32Float_Stencil8`): bilinear over the inner taps with the same 1/256 fraction
//!   ([`LINEAR`]).
//! - Normalized unsigned channels (8- and 16-bit, the packed 16-bit and 10:10:10:2 formats,
//!   `A8Unorm`, `Depth16Unorm`): Catmull-Rom, the sum clamped into `[0, 1]` ([`UNORM`]).
//! - Normalized signed channels: Catmull-Rom, the sum clamped into `[-1, 1]` ([`SNORM`]). The
//!   upper bound is measured; the lower is inferred from the format's range, since no sum read
//!   went below `-1`.
//! - Codes of 8-bit sRGB channels: Catmull-Rom over the decoded texels, the sum clamped into
//!   `[0, 1]` ([`UNORM`]).
//! - Extended-range channels: Catmull-Rom over the decoded texels, the sum clamped into the values
//!   of the codes 0 and 1023, alpha's into `[0, 1]` ([`EXTENDED`], [`SRGB`]).
//! - Half-float channels (`R16Float`, `RG16Float`, `RGBA16Float`) and the small floats
//!   (`RG11B10Float`, `RGB9E5Float`): Catmull-Rom, unclamped ([`HALF`]).
//!
//! Metal's arithmetic of the sum (its fixed-point weight table, an exact sum of an 8- or 16-bit
//! format's codes rounded half up onto its grid, its linear and two-pass accumulators of the float
//! formats, its rounding of a half format's sum to `half`) is not reproduced: the filter is the
//! Catmull-Rom polynomial's weights computed from the fraction and summed in the device's
//! arithmetic (`lower::sampler::bicubic::routines`, `PrecisionNote::BicubicFilterArithmetic`). The
//! bits that named that arithmetic stay the classes the consumer states: [`EXACT`] and [`WIDE16`]
//! the 8- and 16-bit normalized formats of one channel width (`R8Unorm`, `RG8Unorm`,
//! `RGBA8Unorm`, `BGRA8Unorm`, `A8Unorm`, the 8-bit signed formats, and the 16-bit unsigned and
//! signed ones but `Depth16Unorm`).
//!
//! A tap outside the texture under `clamp_to_zero` or `clamp_to_border` reads Metal's border texel
//! (`metal::sampler::border_texel`; the sampler's border color under either mode): the border color
//! in the format's channels, a missing red, green, or blue 0 and a missing alpha 1 (`r8Unorm` reads
//! `(0, 0, 0, 1)` for a transparent-black border, `(1, 0, 0, 1)` for an opaque white one),
//! `a8Unorm`'s alpha the color's red (white `(0, 0, 0, 1)`, opaque black `(0, 0, 0, 0)`), then the
//! texture's swizzle. The channels are the bits from [`PRESENT`]; the texel for each border color
//! is the bits from [`BORDER`], which [`texels`] sets for a texture without a swizzle and the
//! consumer for the bound texture's (`BicubicTexels::with_border`). A format of no measured family
//! (a padded plane, a stencil, an integer) has no treatment: [`texels`] is `None` and the consumer
//! refuses it.
//!
//! [`LINEAR`]: BicubicTexels::LINEAR
//! [`UNORM`]: BicubicTexels::UNORM
//! [`SNORM`]: BicubicTexels::SNORM
//! [`HALF`]: BicubicTexels::HALF
//! [`EXACT`]: BicubicTexels::EXACT
//! [`WIDE16`]: BicubicTexels::WIDE16
//! [`EXTENDED`]: BicubicTexels::EXTENDED
//! [`SRGB`]: BicubicTexels::SRGB
//! [`PRESENT`]: BicubicTexels::PRESENT
//! [`BORDER`]: BicubicTexels::BORDER

use crate::metal::{PixelFormat, TextureSwizzleChannels};

/// How Metal's bicubic filter treats the texels of a bound pixel format: the bits of the
/// slot's `PushField::BicubicTexels`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BicubicTexels(pub u32);

impl BicubicTexels {
    /// The texels are filtered bilinearly over the footprint's inner 2x2 taps (32-bit float
    /// channels), not by the Catmull-Rom kernel.
    pub const LINEAR: u32 = 1 << 0;
    /// The filtered value is clamped into `[0, 1]` (normalized unsigned channels).
    pub const UNORM: u32 = 1 << 1;
    /// The filtered value is clamped into `[-1, 1]` (normalized signed channels).
    pub const SNORM: u32 = 1 << 2;
    /// Half-float and small-float channels: the filtered value is unclamped.
    pub const HALF: u32 = 1 << 3;
    /// Bit `PRESENT + c` is set when the format has channel `c` (0 red, 1 green, 2 blue, 3
    /// alpha): a tap outside the texture under a border address reads the border's channel `c`
    /// there, and otherwise 0 for red, green, and blue and 1 for alpha.
    pub const PRESENT: u32 = 4;
    /// The channels are 8- or 16-bit normalized codes of one width, whose sum Metal computes
    /// exactly on the format's grid (module docs): `1/(16 · 255)` or `1/(16 · 127)`, or with
    /// [`WIDE16`](Self::WIDE16) `1/65535` or `1/32767`. Set with [`UNORM`](Self::UNORM) or
    /// [`SNORM`](Self::SNORM). The bicubic filter sums them in the device's arithmetic.
    pub const EXACT: u32 = 1 << 8;
    /// With [`EXACT`](Self::EXACT): the codes are 16-bit.
    pub const WIDE16: u32 = 1 << 9;
    /// The channels are an extended-range format's codes, whose filtered values are clamped into
    /// what codes 0 to 1023 read as: a color lane into `[(0 - 384) / 510, (1023 - 384) / 510]`,
    /// alpha into `[0, 1]`. A function reads it only where its slot may hold such a texture
    /// (`lower::sampler::bicubic`).
    pub const EXTENDED: u32 = 1 << 10;
    /// With [`EXTENDED`](Self::EXTENDED): the color lanes are an `_sRGB` twin's, read through the
    /// signed sRGB transfer, whose bounds are the transfer's of the linear codes'.
    pub const SRGB: u32 = 1 << 11;
    /// Bit `BORDER + 3c + b` is set when channel `c` (0 red to 3 alpha) of a tap outside the
    /// texture under a border address reads 1, not 0, for border color `b`, `MTLSamplerBorderColor`'s
    /// value: 0 transparent black, 1 opaque black, 2 opaque white. That is Metal's border texel
    /// (`metal::sampler::border_texel`) for the format's channels and the texture's swizzle.
    pub const BORDER: u32 = 12;

    /// The treatment of a slot bound to nothing the binding can read, whose neutral texture
    /// reads zero: every channel present, the sum unchanged, the border texels of a four-channel
    /// format without a swizzle (alpha 1 under opaque black, every channel 1 under white).
    pub const NEUTRAL: BicubicTexels =
        BicubicTexels(0xf << BicubicTexels::PRESENT | 0b110_100_100_100 << BicubicTexels::BORDER);

    /// The channels mask (red, green, blue, alpha in bits 0 to 3) and the flags.
    const fn new(flags: u32, channels: u32) -> BicubicTexels {
        BicubicTexels(flags | channels << BicubicTexels::PRESENT)
    }

    /// Whether the format has channel `c` (0 red to 3 alpha).
    pub fn has_channel(self, c: u32) -> bool {
        self.0 >> (BicubicTexels::PRESENT + c) & 1 != 0
    }

    /// These bits with the [`BORDER`](Self::BORDER) texels of a texture of `pf`, whose channels
    /// are these bits' [`PRESENT`](Self::PRESENT), made with `swizzle`.
    pub fn with_border(self, pf: PixelFormat, swizzle: TextureSwizzleChannels) -> BicubicTexels {
        let present = std::array::from_fn(|c| self.has_channel(c as u32));
        let mut bits = self.0 & !(0xfff << BicubicTexels::BORDER);
        for (b, color) in (0u32..).zip(crate::metal::sampler::BORDER_COLORS) {
            let texel = crate::metal::sampler::border_texel(pf, present, swizzle, color);
            for (c, one) in (0u32..).zip(texel) {
                if one {
                    bits |= 1 << (BicubicTexels::BORDER + 3 * c + b);
                }
            }
        }
        BicubicTexels(bits)
    }
}

const R: u32 = 0b0001;
const RG: u32 = 0b0011;
const RGB: u32 = 0b0111;
const RGBA: u32 = 0b1111;
const A: u32 = 0b1000;

/// Whether `pf` is an ASTC format whose blocks may hold values past 1.
fn hdr_blocks(pf: PixelFormat) -> bool {
    use PixelFormat as P;
    let raw = pf.as_raw();
    (P::ASTC4x2HDR.as_raw()..=P::ASTC12x12HDR.as_raw()).contains(&raw)
}

/// How Metal's bicubic filter treats the texels of `pf` (module docs), or `None` for a format of
/// no measured family.
pub fn texels(pf: PixelFormat) -> Option<BicubicTexels> {
    use BicubicTexels as T;
    use PixelFormat as P;
    let exact8u = T::UNORM | T::EXACT;
    let exact16u = exact8u | T::WIDE16;
    let exact8s = T::SNORM | T::EXACT;
    let exact16s = exact8s | T::WIDE16;
    let (flags, channels) = match pf {
        P::R32Float | P::Depth32Float | P::Depth32FloatStencil8 => (T::LINEAR, R),
        P::RG32Float => (T::LINEAR, RG),
        P::RGBA32Float => (T::LINEAR, RGBA),
        P::R8Unorm => (exact8u, R),
        P::RG8Unorm => (exact8u, RG),
        P::A8Unorm => (exact8u, A),
        P::RGBA8Unorm | P::BGRA8Unorm => (exact8u, RGBA),
        P::R8UnormSRGB => (T::UNORM, R),
        P::RG8UnormSRGB => (T::UNORM, RG),
        P::RGBA8UnormSRGB | P::BGRA8UnormSRGB => (T::UNORM, RGBA),
        P::BGR10XR => (T::EXTENDED, RGB),
        P::BGR10XRSRGB => (T::EXTENDED | T::SRGB, RGB),
        P::BGRA10XR => (T::EXTENDED, RGBA),
        P::BGRA10XRSRGB => (T::EXTENDED | T::SRGB, RGBA),
        P::R16Unorm => (exact16u, R),
        P::RG16Unorm => (exact16u, RG),
        P::RGBA16Unorm => (exact16u, RGBA),
        P::Depth16Unorm => (T::UNORM, R),
        P::B5G6R5Unorm => (T::UNORM, RGB),
        P::RGB10A2Unorm | P::BGR10A2Unorm | P::A1BGR5Unorm | P::ABGR4Unorm | P::BGR5A1Unorm => {
            (T::UNORM, RGBA)
        }
        P::R8Snorm => (exact8s, R),
        P::RG8Snorm => (exact8s, RG),
        P::RGBA8Snorm => (exact8s, RGBA),
        P::R16Snorm => (exact16s, R),
        P::RG16Snorm => (exact16s, RG),
        P::RGBA16Snorm => (exact16s, RGBA),
        P::R16Float => (T::HALF, R),
        P::RG16Float => (T::HALF, RG),
        P::RG11B10Float | P::RGB9E5Float => (T::HALF, RGB),
        P::RGBA16Float => (T::HALF, RGBA),
        // An RGBX format reads as its RGBA twin with alpha 1: the twin's family,
        // red, green and blue.
        P::RGBX32Float => (T::LINEAR, RGB),
        P::RGBX8Unorm => (exact8u, RGB),
        P::RGBX8Snorm => (exact8s, RGB),
        P::RGBX16Float => (T::HALF, RGB),
        // A 4:2:2 format reads as an `RGBA8Unorm` texture of its decoded codes, alpha 1 (our probe
        // on an Apple M3 Max under macOS 27.0.1: reads, nearest, linear and bicubic samples and
        // gathers bit for bit): `RGBX8Unorm`'s treatment.
        P::GBGR422 | P::BGRG422 => (exact8u, RGB),
        P::ARGB8Unorm => (T::UNORM, RGBA),
        P::R16Bfloat => (T::HALF, R),
        P::RG16Bfloat => (T::HALF, RG),
        P::RGBA16Bfloat => (T::HALF, RGBA),
        P::RGB10A82PXR10 => (T::EXTENDED, RGBA),
        // A two-plane video format reads as the red, green and blue its codes convert to.
        pf if crate::metal::format::plane_formats(pf).is_some() => (T::UNORM, RGB),
        P::BC4RUnorm | P::EACR11Unorm => (T::UNORM, R),
        P::BC5RGUnorm | P::EACRG11Unorm => (T::UNORM, RG),
        P::BC4RSnorm | P::EACR11Snorm => (T::SNORM, R),
        P::BC5RGSnorm | P::EACRG11Snorm => (T::SNORM, RG),
        P::BC6HRGBFloat | P::BC6HRGBUfloat => (T::HALF, RGB),
        P::ETC2RGB8
        | P::ETC2RGB8SRGB
        | P::PVRTCRGB2BPP
        | P::PVRTCRGB2BPPSRGB
        | P::PVRTCRGB4BPP
        | P::PVRTCRGB4BPPSRGB => (T::UNORM, RGB),
        pf if hdr_blocks(pf) => (T::HALF, RGBA),
        // Every other compressed format has the four channels, normalized.
        pf if crate::metal::format::block_extent(pf).is_some() => (T::UNORM, RGBA),
        _ => return None,
    };
    Some(T::new(flags, channels).with_border(pf, TextureSwizzleChannels::DEFAULT))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each family's flags, and the channels the border substitution reads (the border texels
    /// apart: `border_texels_are_metals`).
    #[test]
    fn each_measured_family_has_its_treatment() {
        let t =
            |pf| BicubicTexels(texels(pf).expect("measured").0 & !(0xfff << BicubicTexels::BORDER));
        assert_eq!(
            t(PixelFormat::RGBA32Float).0,
            BicubicTexels::LINEAR | 0xf << 4
        );
        let (exact, wide) = (BicubicTexels::EXACT, BicubicTexels::WIDE16);
        assert_eq!(
            t(PixelFormat::R8Unorm).0,
            BicubicTexels::UNORM | exact | 1 << 4
        );
        assert_eq!(
            t(PixelFormat::RGBA8Snorm).0,
            BicubicTexels::SNORM | exact | 0xf << 4
        );
        assert_eq!(
            t(PixelFormat::RG16Unorm).0,
            BicubicTexels::UNORM | exact | wide | 0x3 << 4
        );
        assert_eq!(
            t(PixelFormat::RGBA16Snorm).0,
            BicubicTexels::SNORM | exact | wide | 0xf << 4
        );
        // Packed and depth formats state no grid of an exact sum.
        for pf in [
            PixelFormat::B5G6R5Unorm,
            PixelFormat::RGB10A2Unorm,
            PixelFormat::Depth16Unorm,
        ] {
            assert_eq!(t(pf).0 & (exact | wide), 0, "{pf:?}");
        }
        assert_eq!(
            t(PixelFormat::RG11B10Float).0,
            BicubicTexels::HALF | 0x7 << 4
        );
        let a8 = t(PixelFormat::A8Unorm);
        assert!(!a8.has_channel(0) && a8.has_channel(3));
        assert!(BicubicTexels::NEUTRAL.has_channel(0) && BicubicTexels::NEUTRAL.has_channel(3));
        // sRGB codes and extended-range codes are filtered as what they read as.
        assert_eq!(
            t(PixelFormat::RGBA8UnormSRGB).0,
            BicubicTexels::UNORM | 0xf << 4
        );
        assert_eq!(
            t(PixelFormat::BGR10XR).0,
            BicubicTexels::EXTENDED | 0x7 << 4
        );
        assert_eq!(
            t(PixelFormat::BGR10XRSRGB).0,
            BicubicTexels::EXTENDED | BicubicTexels::SRGB | 0x7 << 4
        );
        assert_eq!(
            t(PixelFormat::BGRA10XRSRGB).0,
            BicubicTexels::EXTENDED | BicubicTexels::SRGB | 0xf << 4
        );
        // A compressed format takes its channels' family.
        for (pf, want) in [
            (PixelFormat::BC1RGBASRGB, BicubicTexels::UNORM | 0xf << 4),
            (PixelFormat::ETC2RGB8, BicubicTexels::UNORM | 0x7 << 4),
            (PixelFormat::BC5RGSnorm, BicubicTexels::SNORM | 0x3 << 4),
            (PixelFormat::BC6HRGBFloat, BicubicTexels::HALF | 0x7 << 4),
            (PixelFormat::ASTC4x4SRGB, BicubicTexels::UNORM | 0xf << 4),
            (PixelFormat::ASTC4x4HDR, BicubicTexels::HALF | 0xf << 4),
        ] {
            assert_eq!(t(pf).0, want, "{pf:?}");
        }
        // Integers and stencils have none.
        for pf in [PixelFormat::RGBA8Uint, PixelFormat::Stencil8] {
            assert_eq!(texels(pf), None, "{pf:?}");
        }
        // A 4:2:2 format takes `RGBX8Unorm`'s treatment.
        assert_eq!(t(PixelFormat::GBGR422).0, t(PixelFormat::RGBX8Unorm).0);
    }
    /// The border texels: per border color, the channels reading 1 after the
    /// format's channels and the swizzle. `R8Unorm` reads `(0, 0, 0, 1)` under transparent black
    /// and `(1, 0, 0, 1)` under white; `A8Unorm`'s alpha is the color's red, so its opaque black
    /// reads `(0, 0, 0, 0)`; a swizzle moves the channels, `ga0r` on `RGBA16Float` under opaque
    /// black reading `(0, 1, 0, 0)`. The neutral is a four-channel format's without a swizzle.
    #[test]
    fn border_texels_are_metals() {
        use crate::metal::TextureSwizzle as S;
        let ones = |t: BicubicTexels, b: u32| -> [bool; 4] {
            std::array::from_fn(|c| t.0 >> (BicubicTexels::BORDER + 3 * c as u32 + b) & 1 != 0)
        };
        let (zero, black, white) = (0, 1, 2);
        let r8 = texels(PixelFormat::R8Unorm).expect("measured");
        assert_eq!(ones(r8, zero), [false, false, false, true]);
        assert_eq!(ones(r8, black), [false, false, false, true]);
        assert_eq!(ones(r8, white), [true, false, false, true]);
        let a8 = texels(PixelFormat::A8Unorm).expect("measured");
        assert_eq!(ones(a8, zero), [false; 4]);
        assert_eq!(ones(a8, black), [false; 4]);
        assert_eq!(ones(a8, white), [false, false, false, true]);
        let ga0r = TextureSwizzleChannels::new(S::Green, S::Alpha, S::Zero, S::Red);
        let rgba16 = texels(PixelFormat::RGBA16Float)
            .expect("measured")
            .with_border(PixelFormat::RGBA16Float, ga0r);
        assert_eq!(ones(rgba16, black), [false, true, false, false]);
        assert_eq!(ones(rgba16, white), [true, true, false, true]);
        let rrr1 = TextureSwizzleChannels::new(S::Red, S::Red, S::Red, S::One);
        assert_eq!(
            ones(a8.with_border(PixelFormat::A8Unorm, rrr1), zero),
            [false, false, false, true]
        );
        assert_eq!(
            BicubicTexels(0xf << BicubicTexels::PRESENT)
                .with_border(PixelFormat::RGBA8Unorm, TextureSwizzleChannels::DEFAULT),
            BicubicTexels::NEUTRAL
        );
    }
}
