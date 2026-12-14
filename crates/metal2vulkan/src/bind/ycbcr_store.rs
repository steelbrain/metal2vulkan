//! A render pass's store into the planes of a texture of a converted two-plane YCbCr format, as
//! Metal stores it: the inverse of [`ycbcr_convert`](super::ycbcr_convert)'s read.
//!
//! **Metal's answers** (an Apple M3 Max under macOS 27.0.1: the conformance family
//! `ycbcr-converted-targets`, every byte of both planes of its cases over `420v`, `420f`, `444v`,
//! `444f`, `x420` and `xf20` surfaces under BT.601, BT.709 and BT.2020). A pass into a texture of
//! `YCBCR8_420_2P`, `YCBCR8_444_2P` or `YCBCR10_420_2P` renders into a tile that holds each red,
//! green and blue written there as the `half` nearest to it, ties to even, as the two-plane RGB
//! formats' does (`metal::format::ycbcr_renders`), and its store writes each texel's codes:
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
//! cases were fitted to. Of a loaded pass, Metal stores only the 32 x 32 tiles a draw touches,
//! each texel as its read, then this store, gives it; a loaded pass with no draw keeps its planes
//! (`ycbcr-converted-targets-420v-601-load`).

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
        (YCbCrRange::Full, YCbCrMatrix::Bt709) => {
            [[-15024, -50516, 65536], [65536, -59536, -6004]]
        }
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

/// The bits a 4:2:0 chroma row's texel sums keep below the code's unit before their mean (the
/// module docs): 6 at 8 bits, 4 at 10.
pub(crate) fn mean_bits(bits: u32) -> u32 {
    match bits {
        8 => 6,
        _ => 4,
    }
}

#[cfg(test)]
mod tests;
