//! ETC2 and EAC blocks as programs use them: of every mode, moved, viewed and in the faces of cubes.
//!
//! `etc_textures` reads each format's decode over blocks drawn at random. These cases ask for each
//! way a block holds its texels by name, and whether what a shader reads follows every way blocks come
//! into a texture, on a device that samples the blocks and on one whose runtime keeps an unpacked image
//! beside them.
//!
//! - `etc-modes`: every texel of 128 blocks in each of the ten formats. The blocks of colours go round
//!   the individual, differential, T, H and planar modes, of a format with punch-through alpha each with
//!   its opaque bit set and clear; the blocks of a channel round a multiplier of 0, one of 15, whose
//!   values reach past the ends, a base of -128, which a signed channel reads as -127, and any other,
//!   through all sixteen tables.
//! - `etc-blocks-moved`: what `astc-blocks-moved` asks, of five of the formats.
//! - `etc-cubes`: what `astc-cubes` asks, of the same five.
//!
//! **Tolerances.** An 8-bit texel of `etc-modes` is Metal's code, one step off in an sRGB format's
//! colours, which pass through the device's conversions both ways. An 11-bit channel, read as a
//! `float`, may lie a step of sixteen bits from Metal's `c / 2047` and `c / 1023`
//! (`etc_textures`). The other cases' bounds are `astc_pictures`' and `astc_shapes`';
//! a colour of an sRGB format, read nearest as a `float`, names Metal's code.
//!
//! # Why this family is safe
//!
//! Each command is a blit inside its textures or a few rectangles over at most 64 by 32 pixels, whose
//! fragment function takes one sample each.

use super::astc_pictures::{
    moved_bounds_of, moved_of, shown_as, shows_every_texel, within, Kind, SCREEN, STEP,
};
use super::astc_shapes::{cubes_bounds_of, cubes_of};
use super::etc_textures::{step_of_sixteen_bits, FORMATS};
use crate::allowance::Allowance;
use crate::degradation::Degradation;
use crate::scene::{Bench, Scene};
use crate::texture::{TextureRequest, Upload};
use metal2vulkan::bind::EtcDecode;
use metal2vulkan::metal::format::srgb_raw_twin;
use metal2vulkan::metal::PixelFormat;

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    const NOTES: &[Degradation] = &[
        Degradation::PixelSamplerScaling,
        Degradation::CompressedTexelDecode,
    ];
    vec![
        // Row: EAC/ETC pixel formats, from Apple2
        Scene::new("etc-modes", modes)
            .announcing(NOTES)
            .or(modes_bounds),
        // Row: EAC/ETC pixel formats, from Apple2
        Scene::new("etc-blocks-moved", |b| moved_of(b, &KINDS))
            .announcing(NOTES)
            .or(|| moved_bounds_of(&KINDS)),
        // Row: EAC/ETC pixel formats, from Apple2
        Scene::new("etc-cubes", |b| cubes_of(b, &KINDS))
            .announcing(NOTES)
            .or(|| cubes_bounds_of(&KINDS)),
    ]
}

/// The formats blocks are moved in: of each size of block and each kind of channel.
pub(super) const KINDS: [Kind; 5] = [
    kind(1, PixelFormat::ETC2RGB8),
    kind(2, PixelFormat::ETC2RGB8A1SRGB),
    kind(5, PixelFormat::EACRGBA8),
    kind(7, PixelFormat::EACR11Snorm),
    kind(8, PixelFormat::EACRG11Unorm),
];

/// The format at `at` of [`FORMATS`], under its name there; `sibling` shares its blocks.
const fn kind(at: usize, sibling: PixelFormat) -> Kind {
    let of = &FORMATS[at];
    Kind {
        name: of.name,
        format: of.format,
        sibling,
        block: [4, 4],
    }
}

// ---- Every mode -------------------------------------------------------------------------------------

/// How a block of colours holds its texels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Mode {
    Individual,
    Differential,
    T,
    H,
    Planar,
}

/// The mode of the block `v`, whose first byte is the highest; `punch`: of a format with punch-through
/// alpha, which has no individual mode.
fn mode(v: u64, punch: bool) -> Mode {
    if !punch && v >> 33 & 1 == 0 {
        return Mode::Individual;
    }
    // A base of five bits and a signed step of three under it: the second base.
    let past = |low: u32| {
        let held = (v >> low & 0xff) as i32;
        let step = (held & 7) - 2 * (held & 4);
        !(0..32).contains(&((held >> 3) + step))
    };
    match [56, 48, 40].map(past) {
        [true, ..] => Mode::T,
        [_, true, _] => Mode::H,
        [_, _, true] => Mode::Planar,
        _ => Mode::Differential,
    }
}

/// What the blocks of colours of a format go round: each mode, and the value of bit 33, which tells a
/// block with punch-through alpha whether it is opaque.
fn rounds(punch: bool) -> Vec<(Mode, bool)> {
    use Mode::*;
    match punch {
        true => [Differential, T, H, Planar]
            .into_iter()
            .flat_map(|mode| [(mode, true), (mode, false)])
            .collect(),
        false => vec![
            (Individual, false),
            (Differential, true),
            (T, true),
            (H, true),
            (Planar, true),
        ],
    }
}

/// The `n`th block of a channel, of the bits `drawn`: its table, and of each four one with a multiplier
/// of 0, one of 15 and one with a base of -128.
fn channel_block(n: usize, drawn: u64) -> u64 {
    const BASE: u64 = 0xff << 56;
    const MULTIPLIER: u64 = 0xf << 52;
    let held = match n % 4 {
        0 => drawn & !MULTIPLIER,
        1 => drawn | MULTIPLIER,
        2 => drawn & !BASE | 0x80 << 56,
        _ => drawn,
    };
    held & !(0xf << 48) | (n as u64 / 4 % 16) << 48
}

/// The blocks of [`modes`]' texture in `format`, one behind the other: [`SCREEN`]'s.
fn blocks(format: PixelFormat) -> Vec<u64> {
    let decode = EtcDecode::of(format).expect("a format of ETC2 or EAC");
    let mut state = 0x9e37_79b9_7f4a_7c15 ^ u64::from(format.as_raw());
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let punch = decode == EtcDecode::Rgb8A1;
    let rounds = rounds(punch);
    let colors = |n: usize, next: &mut dyn FnMut() -> u64| {
        let (wanted, bit) = rounds[n % rounds.len()];
        loop {
            let drawn = next() & !(1 << 33) | u64::from(bit) << 33;
            if mode(drawn, punch) == wanted {
                return drawn;
            }
        }
    };
    let count = (SCREEN[0] / 4 * (SCREEN[1] / 4)) as usize;
    (0..count)
        .flat_map(|n| match decode {
            EtcDecode::Rgb8 | EtcDecode::Rgb8A1 => vec![colors(n, &mut next)],
            EtcDecode::Rgba8 => vec![channel_block(n, next()), colors(n, &mut next)],
            EtcDecode::R11Unorm | EtcDecode::R11Snorm => vec![channel_block(n, next())],
            _ => vec![channel_block(n, next()), channel_block(n + 1, next())],
        })
        .collect()
}

fn modes_bounds() -> Vec<Allowance> {
    FORMATS
        .iter()
        .filter_map(|of| {
            let decode = EtcDecode::of(of.format)?;
            let srgb = srgb_raw_twin(of.format).map(|_| STEP);
            Some((of.name, step_of_sixteen_bits(decode).or(srgb)?))
        })
        .flat_map(|(row, bound)| within(row, &["texels".to_owned()], bound))
        .collect()
}

fn modes(b: &mut Bench<'_>) {
    for of in &FORMATS {
        b.row(of.name, |b| {
            let bytes: Vec<u8> = (blocks(of.format).iter())
                .flat_map(|block| block.to_be_bytes())
                .collect();
            let [width, height] = SCREEN;
            let rows = height / 4;
            let upload = Upload::level_0(SCREEN, bytes.len() as u32 / rows, rows, &bytes);
            let request = TextureRequest::read_2d(of.format.as_raw(), width, height);
            let texture = b.texture(&request.loaded(&[upload]))?;
            shows_every_texel(b, "texels", texture, shown_as(of.format))
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// Every format of colours shows each mode it has several times over, with punch-through alpha
    /// opaque and not, whose clear texels the decoder reads as nothing.
    #[test]
    fn every_mode_is_shown() {
        for of in &FORMATS {
            let decode = EtcDecode::of(of.format).unwrap();
            let (each, first) = match decode {
                EtcDecode::Rgb8 | EtcDecode::Rgb8A1 => (1, 0),
                EtcDecode::Rgba8 => (2, 1),
                _ => continue,
            };
            let punch = decode == EtcDecode::Rgb8A1;
            let held = blocks(of.format);
            assert_eq!(held.len(), 128 * each, "{}", of.name);
            for (wanted, bit) in rounds(punch) {
                let shown = (held.iter().skip(first).step_by(each))
                    .filter(|&&v| mode(v, punch) == wanted && (v >> 33 & 1 == 1) == bit)
                    .count();
                assert!(shown >= 16, "{} {wanted:?} {bit}: {shown}", of.name);
            }
            if punch {
                let clear = (held.iter())
                    .flat_map(|block| decode.block_values(&block.to_be_bytes()))
                    .filter(|[texel, _]| *texel == 0)
                    .count();
                assert!(clear > 100, "{}: {clear} clear texels", of.name);
            }
        }
    }

    /// Every block of a channel goes through each table with a multiplier of 0, one of 15 and a base of
    /// -128, and the 11-bit ones reach both ends of their range.
    #[test]
    fn every_kind_of_channel_block_is_shown() {
        for of in &FORMATS {
            let decode = EtcDecode::of(of.format).unwrap();
            let each = decode.block_bytes() as usize / 8;
            let held = blocks(of.format);
            let channels = match decode {
                EtcDecode::Rgb8 | EtcDecode::Rgb8A1 => continue,
                EtcDecode::Rgba8 => 1,
                _ => each,
            };
            for channel in 0..channels {
                let of_kind = |kind: fn(u64) -> bool| -> BTreeSet<u64> {
                    (held.iter().skip(channel).step_by(each))
                        .filter(|&&v| kind(v))
                        .map(|v| v >> 48 & 0xf)
                        .collect()
                };
                let what = format!("{} channel {channel}", of.name);
                assert_eq!(of_kind(|v| v >> 52 & 0xf == 0).len(), 16, "{what}");
                assert_eq!(of_kind(|v| v >> 52 & 0xf == 15).len(), 16, "{what}");
                assert_eq!(of_kind(|v| v >> 56 == 0x80).len(), 16, "{what}");
            }
            if decode.eleven_bit() {
                let values: BTreeSet<i32> = (held.chunks(each))
                    .flat_map(|blocks| {
                        let bytes: Vec<u8> = blocks.iter().flat_map(|v| v.to_be_bytes()).collect();
                        decode.block_values(&bytes)
                    })
                    .map(|[red, _]| red)
                    .collect();
                let signed = matches!(decode, EtcDecode::R11Snorm | EtcDecode::Rg11Snorm);
                let ends = if signed { [-1023, 1023] } else { [0, 2047] };
                assert!(ends.iter().all(|end| values.contains(end)), "{}", of.name);
            }
        }
    }
}
