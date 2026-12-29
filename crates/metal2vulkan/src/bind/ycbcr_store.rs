//! A render pass's store into the planes of a texture of a converted two-plane YCbCr format, as
//! Metal stores it: the inverse of [`ycbcr_convert`](super::ycbcr_convert)'s read.
//!
//! **Metal's answers** (an Apple M3 Max under macOS 27.0.1: the conformance family
//! `ycbcr-converted-targets`, every byte of both planes of its cases over `420v`, `420f`, `444v`,
//! `444f`, `x420` and `xf20` surfaces under BT.601, BT.709 and BT.2020). A pass into a texture of
//! `YCBCR8_420_2P`, `YCBCR8_444_2P` or `YCBCR10_420_2P` renders into a tile that holds each red,
//! green and blue written there as the `half` nearest to it, ties to even, as the two-plane RGB
//! formats' does, or of 10-bit codes as the nearest toward zero where a fragment function wrote a
//! `float` (`metal::format::ycbcr_renders`), and its store writes each texel's codes:
//!
//! - **Steps**: each channel's `half` is clamped to `[0, 1]`, a NaN 0, and taken to its step
//!   `n = RoundEven(2048 h)`, an integer from 0 to 2048.
//! - **Codes**: a code of `b` bits of a row ([`StoreRow`]) is
//!   `clamp(((offset << s) + N_r n_r + N_g n_g + N_b n_b + (1 << (s - 1))) >> s, 0, 2^b - 1)`, an
//!   exact half rounding up, as every tie the cases met stored. A 10-bit code is the high bits of
//!   its little-endian 16-bit word, the low six bits 0.
//! - **Rows** ([`store_rows`]): a full-range luma row is `(2^b - 1) K / 2^26` with no offset, `K`
//!   the matrix's luma weights in units of `2^-15`, which sum to `2^15`; a video-range luma row
//!   holds weights of their own at `2^-20` with the offset `16 · 2^(b - 8)`, and a chroma row at
//!   `2^-20` with the offset `128 · 2^(b - 8)`; a 10-bit row's weights are four times the 8-bit
//!   row's. 4:4:4 takes 4:2:0's rows of the same range and matrix.
//! - **4:2:0 chroma**: the mean of the 2 x 2 group's: each texel's sum before its rounding term,
//!   shifted right by `s - f` (`f` 6 at 8 bits, 4 at 10, an arithmetic shift), the four added, `t`,
//!   then `clamp((t + 2^(f + 1)) >> (f + 2), 0, 2^b - 1)`: each texel's value floored to `2^-f`,
//!   their mean rounded half up. A 4:4:4 chroma pair is its texel's own codes.
//!
//! A sweep of every step of each channel alone and of gray, the special values a store clamps and
//! random colours, and a case of colours chosen where any other table that fits the sweeps stores
//! another code (`-pin`), each over every range and matrix, leave this rule alone of those the
//! cases were fitted to. A 4:2:2 chroma pair is its 2 x 1 texels' by the 4:2:0 rule for two:
//! `clamp((t + 2^f) >> (f + 1), 0, 2^b - 1)` of the two sums' `t`: every code of a draw over `422v`
//! and of draws over `x422` and `xf22` (an Apple M4 under macOS 27.0.1, probes of our own:
//! `tests::CASES`; `YCBCR8_422_2P` on an Apple M3 Max the same). `YCBCR10_444_2P` stores by the
//! 10-bit rows, a pair a texel: every code of
//! draws and clears over `x444` and `xf44` under BT.601 and BT.709 (an Apple M4 under macOS 27.0.1,
//! a probe of our own: `tests::CASES`). Of a loaded pass, Metal stores only the 32 x 32 tiles a
//! draw touches, each texel as its read, then this store, gives it; a loaded pass with no draw
//! keeps its planes (`ycbcr-converted-targets-420v-601-load`).

//!
//! **The `_sRGB` twins** (the cases `ycbcr-converted-targets-*-srgb*`: every code of both planes of
//! the sweep over `444v` under BT.601, `420f` under BT.709 and `x420` under BT.601; of
//! `YCBCR10_444_2P_sRGB` eight colours a pass cleared an `x444` surface to under BT.601, an Apple
//! M3 Max, macOS 27.0.1, no sweep, load or blend). A pass into `YCBCR8_420_2P_sRGB`,
//! `YCBCR8_444_2P_sRGB`, `YCBCR10_420_2P_sRGB` or `YCBCR10_444_2P_sRGB` stores the codes of its
//! colours through the sRGB curve, by the same rows on steps of `1 / 8192` ([`encoded_rows`]):
//!
//! - **Linear step**: `x = RoundEven(8192 h)` of the clamped `half`, an integer from `1 / 8` up.
//! - **Encoded step** (`encoded_step`): the inverse of the twins' read
//!   ([`ycbcr_convert`](super::ycbcr_convert), **sRGB**), whose decode `D` takes each encoded step
//!   to a linear one. Where steps `a` to `b` decode to `x`, `(a + b + 1) >> 1`, the middle one;
//!   where none does, the nearer of the two about the gap, the later at a tie; and 0 of 0.

use super::ycbcr_convert::{YCbCrMatrix, YCbCrRange};

/// One row of Metal's store (the module docs): a code is
/// `((offset << shift) + weights . n + (1 << (shift - 1))) >> shift`, clamped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StoreRow {
    /// The bits the sum is shifted right by.
    pub shift: u32,
    /// The code's offset.
    pub offset: i64,
    /// The weights of red, green and blue's steps.
    pub weights: [i64; 3],
}

/// The matrix's luma weights in units of `2^-15`, red, green and blue, summing to `2^15`.
fn luma_weights(matrix: YCbCrMatrix) -> [i64; 3] {
    match matrix {
        YCbCrMatrix::Bt601 => [9797, 19235, 3736],
        YCbCrMatrix::Bt709 => [6967, 23436, 2365],
        YCbCrMatrix::Bt2020 => [8608, 22217, 1943],
    }
}

/// The video-range luma weights at 8 bits, in units of `2^-20`.
fn video_luma_weights(matrix: YCbCrMatrix) -> [i64; 3] {
    match matrix {
        YCbCrMatrix::Bt601 => [33524, 65820, 12784],
        YCbCrMatrix::Bt709 => [23840, 80196, 8092],
        YCbCrMatrix::Bt2020 => [29456, 76024, 6648],
    }
}

/// The Cb and Cr weights at 8 bits, in units of `2^-20`.
fn chroma_weights(range: YCbCrRange, matrix: YCbCrMatrix) -> [[i64; 3]; 2] {
    match (range, matrix) {
        (YCbCrRange::Video, YCbCrMatrix::Bt601) => {
            [[-19380, -37964, 57344], [57344, -48056, -9288]]
        }
        (YCbCrRange::Video, YCbCrMatrix::Bt709) => {
            [[-13144, -44200, 57344], [57344, -52092, -5252]]
        }
        (YCbCrRange::Video, YCbCrMatrix::Bt2020) => {
            [[-16012, -41336, 57344], [57344, -52732, -4612]]
        }
        (YCbCrRange::Full, YCbCrMatrix::Bt601) => {
            [[-22148, -43384, 65532], [65536, -54920, -10616]]
        }
        (YCbCrRange::Full, YCbCrMatrix::Bt709) => [[-15024, -50516, 65536], [65536, -59536, -6004]],
        (YCbCrRange::Full, YCbCrMatrix::Bt2020) => {
            [[-18296, -47240, 65536], [65536, -60268, -5272]]
        }
    }
}

/// The luma, Cb and Cr rows of Metal's store of codes of `bits` bits (8 or 10) over a surface of
/// `range` and `matrix` (the module docs).
pub(crate) fn store_rows(range: YCbCrRange, matrix: YCbCrMatrix, bits: u32) -> [StoreRow; 3] {
    let up = 1i64 << (bits - 8);
    let luma = match range {
        YCbCrRange::Full => StoreRow {
            shift: 26,
            offset: 0,
            weights: luma_weights(matrix).map(|k| ((1 << bits) - 1) * k),
        },
        YCbCrRange::Video => StoreRow {
            shift: 20,
            offset: 16 * up,
            weights: video_luma_weights(matrix).map(|k| up * k),
        },
    };
    let [cb, cr] = chroma_weights(range, matrix).map(|weights| StoreRow {
        shift: 20,
        offset: 128 * up,
        weights: weights.map(|k| up * k),
    });
    [luma, cb, cr]
}

/// [`store_rows`] on steps of `1 / 8192`, four of them to each of its own, as an `_sRGB` twin's
/// store takes them (the module docs): the weights a quarter where each is a multiple of 4, else
/// two bits more shifted, so that every row but a full-range luma one keeps within an `i32`.
pub(crate) fn encoded_rows(range: YCbCrRange, matrix: YCbCrMatrix, bits: u32) -> [StoreRow; 3] {
    store_rows(range, matrix, bits).map(|row| match row.weights.iter().all(|w| w % 4 == 0) {
        true => StoreRow {
            weights: row.weights.map(|w| w / 4),
            ..row
        },
        false => StoreRow {
            shift: row.shift + 2,
            ..row
        },
    })
}

/// The encoded step of `1 / 8192` Metal's store of an `_sRGB` twin takes linear step `x` to, from 0
/// to 8192 (the module docs), by the read's knots `k` (`ycbcr_convert::srgb_knots`): with `K[i] <=
/// x < K[i + 1]` and `d = K[i + 1] - K[i]`, encoded step `16 i + f` decodes to `K[i] + d f / 16`
/// rounded to nearest even, so the first step to decode to at least `x` is `a` and the last to at
/// most `x` is `b`, each a division. The store's kernel works the same sums
/// (`pipeline::own::converted`).
#[cfg(test)]
pub(crate) fn encoded_step(k: &[i32; 513], x: i32) -> i32 {
    let i = k[..512].partition_point(|&at| at <= x) as i32 - 1;
    let at = |i: i32| k[i as usize];
    let (first, d) = (16 * i, at(i + 1) - at(i));
    // An odd `x` takes neither half about it.
    let odd = x & 1;
    let r = 16 * (x - at(i));
    let a = match r {
        0 => first - (8 - odd) / (at(i) - at((i - 1).max(0))).max(1),
        _ => first + (r - 8 + odd + d - 1) / d,
    };
    let b = first + (r + 8 - odd) / d;
    // No step decodes to `x` where `a` is past `b`: `a` is the middle, unless it decodes to two
    // steps past `x` and `b` to one before.
    let far = a > b && d * (a - first) >= r + 24 + odd;
    match x {
        0 => 0,
        _ => ((a + b + 1) >> 1) - i32::from(far),
    }
}

/// The bits a subsampled chroma row's texel sums keep below the code's unit before their mean (the
/// module docs): 6 at 8 bits, 4 at 10.
pub(crate) fn mean_bits(bits: u32) -> u32 {
    match bits {
        8 => 6,
        _ => 4,
    }
}

#[cfg(test)]
mod tests;
