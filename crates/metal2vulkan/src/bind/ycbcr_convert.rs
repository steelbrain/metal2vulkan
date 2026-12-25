//! A YCbCr texture's texels as Metal reads them, converted from its IOSurface's two planes.
//!
//! **Metal's answers** (an Apple M4 under macOS 27.0.1; our own probes over CoreVideo surfaces). A
//! texture of a 4:2:0 two-plane format of `w x h` texels made over an IOSurface's plane 0 reads the
//! surface's luma plane (plane 0, a code `Y` a texel) and its chroma plane (plane 1, a Cb and then
//! a Cr code for each 2 x 2 texels, `⌈w / 2⌉ x ⌈h / 2⌉` of them at the plane's rows, whatever the
//! surface's own chroma layout). A code of `b` bits ([`YCbCrCodes`]) is a byte (8 bits) or the high
//! `b` bits of a little-endian 16-bit word (10 bits), or, packed, one of three 10-bit codes of a
//! little-endian 32-bit word (below). Texel `(x, y)` reads, for `YCBCR8_420_2P`
//! over `420v` and `420f` surfaces (every 8-bit code compared), and for `YCBCR10_420_2P` and
//! `RGB10_420_2P` over `x420`, `xf20`, `x422`, `xf22`, `x444` and `xf44` surfaces (random
//! codes), with no YCbCr matrix, BT.601, BT.709 and BT.2020 (500, 505, 520, 525 and 543, every
//! texel of 28 surfaces):
//!
//! - **Chroma**: the four nearest chroma texels, the nearer column and row weighted 3 and the
//!   farther 1 (`9 / 3 / 3 / 1`): column `⌊x / 2⌋` and the one after it for an odd `x`, the one
//!   before it for an even `x`, each clamped to the plane, and rows the same way. Each sum `S`
//!   rounds to a code of `b` bits, `C = (S + 8) >> 4`.
//! - **4:2:2 and 4:4:4 chroma** ([`YCbCrCodes::subsampling`]): a 4:2:2 format's
//!   chroma plane holds a pair for each 2 x 1 texels, `⌈w / 2⌉ x h` of them, a 4:4:4 one's a pair
//!   for each texel, `w x h`. Along an axis the plane does not halve, texel `(x, y)` reads the pair
//!   at its own column (or row) alone, weighted 4: a 4:2:2 texel the nearer of its row's two pairs
//!   weighted 3 and the farther 1, `C = (S + 2) >> 2`, a 4:4:4 texel its own pair's codes. Measured
//!   for `YCBCR8_422_2P`, `YCBCR8_444_2P`, `YCBCR10_422_2P`, `YCBCR10_444_2P` and their `_sRGB`
//!   twins over their own surfaces (`422v`, `422f`, `444v`, `444f`, `x422`, `xf22`, `x444`,
//!   `xf44`), every texel of random planes under no matrix, BT.601, BT.709 and BT.2020.
//! - **Packed codes** ([`YCbCrCodes::packed`]): the `_PACKED` formats' rows hold three 10-bit codes
//!   to a little-endian 32-bit word, at its bits 0, 10 and 20, in order: luma code `x` of a row in
//!   word `⌊x / 3⌋`, the chroma plane's pair `x` as codes `2 x` (Cb) and `2 x + 1` (Cr). Their
//!   texels read as the unpacked 10-bit formats' of the same codes, filter, range and matrix alike.
//!   Measured for `YCBCR10_420_2P_PACKED`, `YCBCR10_422_2P_PACKED`, `YCBCR10_444_2P_PACKED` and
//!   their `_sRGB` twins over `p420`, `pf20`, `p422`, `pf22`, `p444` and `pf44`, every texel of
//!   random planes under no matrix, BT.601, BT.709 and BT.2020.
//! - **Codes** ([`YCbCrOutput::Codes`], `RGB10_420_2P`, `RGB8_420_2P` and their 4:2:2 and 4:4:4
//!   formats): red `Cr`, green `Y` and blue `Cb`, each `code / (2^b - 1)`, alpha 1: an
//!   `RGB10A2Unorm` or an `RGBA8Unorm` texel of the codes. `RGB8_420_2P` over `420v` and `420f`
//!   reads them so (under BT.709 and BT.2020 alike), and `RGB8_422_2P`, `RGB8_444_2P`,
//!   `RGB10_422_2P` and `RGB10_444_2P` over their own surfaces, after their chroma filter (every
//!   texel of 24 surfaces; and our probes under every matrix).
//! - **Converted** ([`YCbCrOutput::Converted`]): the codes counted as 10-bit codes
//!   (`u = 10 - b`), `Cb' = (Cb << u) - 512`, `Cr' = (Cr << u) - 512`; luma video range (`420v`,
//!   `x4..`) `L = 9576 ((Y << u) - 64)`, full range (`420f`, `xf..`)
//!   `L = 256 ⌊(32768 Y + ⌊m / 2⌋) / m⌋` with `m = 2^b - 1`. Red, green and blue are each
//!   `v / 2048`, where `v = clamp((L + kb Cb' + kr Cr' + 2048) >> 12, 0, 2048)` (an arithmetic
//!   shift) with the channel's `(kb, kr)` of the range and matrix; alpha is 1.
//!   Every value lies on the grid of `1 / 2048`, which a half float holds exactly.
//! - **sRGB** ([`YCbCrOutput::Srgb`], the `_sRGB` twins `YCBCR8_420_2P_sRGB` over `420v` and `420f`
//!   and `YCBCR10_420_2P_sRGB` over `x420`, `xf20`, `x422` and `xf44`, as textures and as views of
//!   `YCBCR8_420_2P` and `YCBCR10_420_2P`; every channel, and every one of the 8193 steps below):
//!   the converted sum through the sRGB curve on the grid of `1 / 8192`. With `T = L + kb Cb' + kr
//!   Cr'` as above, the step `q = clamp((T + 512) >> 10, 0, 8192)` is decoded by the curve's knots
//!   at every 16th step, `K[j]` the step nearest `8192 · srgb(16 j / 8192)` (`srgb(c)` is `c /
//!   12.92` up to `0.04045`, `((c + 0.055) / 1.055)^2.4` above), joined by straight lines: with `i
//!   = min(q >> 4, 511)` and `f = q - 16 i`, the step `(16 K[i] + (K[i + 1] - K[i]) f) / 16`
//!   rounded to nearest even, each channel that step `/ 8192`; alpha is 1. A half float does not
//!   hold every step (above `1/4`).
//!
//! A consumer that holds such a texture as its texels computes them from the planes' bytes by
//! these rules.

use crate::metal::format::ChromaSubsampling;

pub(crate) use crate::metal::format::{YCbCrMatrix, YCbCrRange};

/// What a YCbCr texture's texels read of its codes (the module docs).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum YCbCrOutput {
    /// The color converted by the surface's range and matrix, each channel a multiple of
    /// `1 / 2048`.
    Converted,
    /// The codes themselves, red Cr, green Y and blue Cb, each `code / (2^b - 1)`.
    Codes,
    /// The converted color through the sRGB curve, each channel a multiple of `1 / 8192`.
    Srgb,
}

/// How a two-plane format's planes hold its codes, and what its texels read of them: the layouts
/// Metal's conversion is modelled for (the module docs).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct YCbCrCodes {
    /// The bits of each code: 8 or 10.
    pub bits: u32,
    /// The bytes of the unit a plane's row holds its codes in, one after the other: 1, a byte of
    /// one code; 2, a little-endian 16-bit word of one code in its high
    /// [`bits`](Self::bits) bits; or 4, a little-endian 32-bit word of three 10-bit codes at its
    /// bits 0, 10 and 20 ([`packed`](Self::packed)).
    pub bytes: u32,
    /// What a texel reads.
    pub output: YCbCrOutput,
    /// How many luma texels share a chroma pair, which picks the chroma filter (the module
    /// docs).
    pub subsampling: ChromaSubsampling,
    /// Whether the codes are packed (`_PACKED`), three to a 4-byte unit.
    pub packed: bool,
}

impl YCbCrCodes {
    /// The codes of a two-plane format of `format`'s layout, `None` for a layout the conversion
    /// does not model: the 4:2:0, 4:2:2 and 4:4:4 formats of unpacked codes, 8- and 10-bit ones read
    /// converted (`YCBCR8_420_2P`, `YCBCR10_444_2P`, ...), through the sRGB curve (their
    /// `_sRGB` twins) or as codes (`RGB8_420_2P`, `RGB10_422_2P`, ...), and the packed 10-bit ones
    /// read converted or through the sRGB curve (`YCBCR10_420_2P_PACKED`,
    /// `YCBCR10_444_2P_PACKED_sRGB`, ...), as Metal reads them (the module docs).
    pub fn of(format: crate::metal::format::YCbCrFormat) -> Option<YCbCrCodes> {
        use crate::metal::format::YCbCrReads;
        let output = match (format.reads, format.bits, format.packed) {
            (YCbCrReads::Converted, 8 | 10, false) | (YCbCrReads::Converted, 10, true) => {
                YCbCrOutput::Converted
            }
            (YCbCrReads::Srgb, 8 | 10, false) | (YCbCrReads::Srgb, 10, true) => YCbCrOutput::Srgb,
            (YCbCrReads::Codes, 8 | 10, false) => YCbCrOutput::Codes,
            _ => return None,
        };
        Some(YCbCrCodes {
            bits: format.bits,
            bytes: match format.packed {
                true => 4,
                false => format.bits.div_ceil(8),
            },
            output,
            subsampling: format.subsampling,
            packed: format.packed,
        })
    }
}

/// The sRGB curve's knots of an `_sRGB` twin's reads (the module docs, **sRGB**): `K[j]`, the
/// linear step of `1 / 8192` nearest `8192 srgb(16 j / 8192)`, of the encoded step `16 j`, `j` from
/// 0 to 512. The products nearest a tie lie `2^-12` of a step from it, far past an `f64` power's
/// error.
pub(crate) fn srgb_knots() -> [i32; 513] {
    std::array::from_fn(|j| {
        let c = j as f64 / 512.0;
        let v = match c <= 0.04045 {
            true => c / 12.92,
            false => ((c + 0.055) / 1.055).powf(2.4),
        };
        (v * 8192.0).round() as i32
    })
}

/// The `(kb, kr)` of red, green and blue for `range` and `matrix`, in the units of the module
/// docs' conversion (measured, the module docs): what a function lowered for a texture held as its
/// planes converts by (`lower::texture::planes`).
pub(crate) fn coefficients(range: YCbCrRange, matrix: YCbCrMatrix) -> [(i32, i32); 3] {
    match (range, matrix) {
        (YCbCrRange::Video, YCbCrMatrix::Bt601) => [(-9, 13123), (-3218, -6686), (16591, 9)],
        (YCbCrRange::Video, YCbCrMatrix::Bt709) => [(-1, 14743), (-1753, -4383), (17373, 1)],
        (YCbCrRange::Full, YCbCrMatrix::Bt601) => [(-8, 11483), (-2816, -5850), (14518, 8)],
        (YCbCrRange::Full, YCbCrMatrix::Bt709) => [(-1, 12900), (-1534, -3835), (15201, 1)],
        (YCbCrRange::Video, YCbCrMatrix::Bt2020) => [(0, 13806), (-1540, -5349), (17614, -1)],
        (YCbCrRange::Full, YCbCrMatrix::Bt2020) => [(0, 12080), (-1348, -4680), (15412, -1)],
    }
}

/// Where a texture's two planes lie in its surface's bytes, and how they convert.
#[cfg(test)]
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct YCbCrPlanes {
    /// The texture's width and height, in luma texels.
    pub size: [u32; 2],
    /// The luma plane's first byte, and the bytes from one of its rows to the next.
    pub luma: [u32; 2],
    /// The chroma plane's first byte, and the bytes from one of its rows to the next.
    pub chroma: [u32; 2],
    pub range: YCbCrRange,
    pub matrix: YCbCrMatrix,
    /// How the planes hold the codes, and what a texel reads.
    pub codes: YCbCrCodes,
}

#[cfg(test)]
impl YCbCrPlanes {
    /// The planes of a texture of `size` texels whose luma plane starts at byte `luma[0]` with
    /// rows `luma[1]` bytes apart, and whose chroma plane at `chroma[0]` with rows `chroma[1]`
    /// apart, holding `codes`.
    pub(crate) fn new(
        size: [u32; 2],
        luma: [u32; 2],
        chroma: [u32; 2],
        (range, matrix): (YCbCrRange, YCbCrMatrix),
        codes: YCbCrCodes,
    ) -> YCbCrPlanes {
        YCbCrPlanes {
            size,
            luma,
            chroma,
            range,
            matrix,
            codes,
        }
    }

    /// The chroma plane's texels across and down: `⌈w / 2⌉ x ⌈h / 2⌉` for 4:2:0 codes,
    /// `⌈w / 2⌉ x h` for 4:2:2 ones and `w x h` for 4:4:4 ones.
    pub(crate) fn chroma_size(&self) -> [u32; 2] {
        let halved = self.codes.subsampling.halved();
        [0, 1].map(|axis| match halved[axis] {
            true => self.size[axis].div_ceil(2),
            false => self.size[axis],
        })
    }
}

/// The luma term of the conversion for the code `y` of `bits` bits (the module docs).
#[cfg(test)]
fn luma_term(range: YCbCrRange, bits: u32, y: u32) -> i32 {
    let max = (1u32 << bits) - 1;
    match range {
        YCbCrRange::Video => 9576 * (((y << (10 - bits)) as i32) - 64),
        YCbCrRange::Full => 256 * ((y * 32768 + max / 2) / max) as i32,
    }
}

/// Metal's red, green and blue of a texel of luma code `y` whose chroma rounded to the 8-bit
/// codes `cb` and `cr` (the module docs), each `v` of the value `v / 2048`: [`ycbcr_read`] of
/// 8-bit codes read converted.
#[cfg(test)]
pub(crate) fn ycbcr_texel(
    range: YCbCrRange,
    matrix: YCbCrMatrix,
    y: u8,
    cb: u8,
    cr: u8,
) -> [u16; 3] {
    let codes = YCbCrCodes {
        bits: 8,
        bytes: 1,
        output: YCbCrOutput::Converted,
        subsampling: ChromaSubsampling::Chroma420,
        packed: false,
    };
    ycbcr_read(codes, (range, matrix), [y, cb, cr].map(u16::from))
}

/// Metal's red, green and blue of a texel of `codes` whose luma code is `y` and whose chroma
/// rounded to the codes `cb` and `cr` (the module docs): each `v` of the value `v / 2048` for
/// codes read converted, by `range` and `matrix`; the codes `cr`, `y` and `cb` of
/// `code / (2^bits - 1)` for codes read as codes. No texture is held of a format read through the
/// sRGB curve, so none is asked for.
#[cfg(test)]
pub(crate) fn ycbcr_read(
    codes: YCbCrCodes,
    (range, matrix): (YCbCrRange, YCbCrMatrix),
    [y, cb, cr]: [u16; 3],
) -> [u16; 3] {
    // The converted sums `T = L + kb Cb' + kr Cr'`.
    let sums = || {
        let l = luma_term(range, codes.bits, u32::from(y));
        let up = 10 - codes.bits;
        let (cb, cr) = (i32::from(cb) << up, i32::from(cr) << up);
        let (cb, cr) = (cb - 512, cr - 512);
        coefficients(range, matrix).map(|(kb, kr)| l + kb * cb + kr * cr)
    };
    match codes.output {
        YCbCrOutput::Codes => [cr, y, cb],
        YCbCrOutput::Converted => sums().map(|t| ((t + 2048) >> 12).clamp(0, 2048) as u16),
        YCbCrOutput::Srgb => unreachable!("no texture is held of an sRGB two-plane format"),
    }
}

#[cfg(test)]
mod tests;
