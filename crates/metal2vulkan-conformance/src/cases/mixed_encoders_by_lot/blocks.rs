//! Compressed blocks: the words of some whose texels every device decodes alike, and those texels.
//!
//! A device interpolates between the two ends of a BC1 or a BC3 block in a way of its own, so a
//! texel of one is known here where it is an end alone, and an end's channel of five or six bits
//! where that is 0 or full. A BC7 block's texels are integers by its format, which is followed for
//! mode 6.

use super::held::Texel;
use super::lot::a_part;
use super::*;

/// The words of a block of each of [`PACKS`].
pub(super) const WIDE: [u32; 3] = [2, 4, 4];
/// Where in the shared buffer the blocks of each of [`PACKS`] lie, to where the next's do.
const REGIONS: [u32; 4] = [0, 256, 512, WORDS];
/// The low bit of each of a BC1 block's sixteen indices, and of a BC3 block's sixteen alphas'.
const TWOS: u32 = 0x5555_5555;
const THREES: u64 = 0x2492_4924_9249;

/// The blocks along each side of `image`.
pub(super) fn along(image: Image) -> u32 {
    image.side().div_ceil(4)
}

/// The word of a buffer at `at` where it holds blocks.
pub(super) fn word_of_a_block(at: u32, salt: u32) -> u32 {
    let pack = (1..PACKS.len())
        .filter(|&pack| REGIONS[pack] <= at)
        .max()
        .unwrap_or(0);
    let (block, lane) = (at / WIDE[pack], at % WIDE[pack]);
    let any = [0, 1, 2, 3].map(|lane| {
        let any = (4 * block + lane + 1 + salt * 0x1003).wrapping_mul(0x9e37_79b1);
        let any = (any ^ any >> 15).wrapping_mul(0x85eb_ca6b);
        any ^ any >> 13
    });
    a_block(pack, any)[lane as usize]
}

/// A block of `pack` whose texels are all known.
fn a_block(pack: usize, any: [u32; 4]) -> [u32; 4] {
    let ends = |any: u32| {
        let end =
            |any: u32| ((any & 1) * 0xf800) | ((any >> 1 & 1) * 0x07e0) | ((any >> 2 & 1) * 0x001f);
        (end(any >> 8), end(any >> 12))
    };
    let (one, other) = ends(any[0]);
    match pack {
        0 => {
            // Of three colours, the fourth index is black without alpha.
            let clear = one <= other && any[0] >> 16 & 1 == 1;
            let indices = (any[1] & TWOS) * if clear { 3 } else { 1 };
            [one | other << 16, indices, 0, 0]
        }
        1 => {
            let (first, second) = (any[2] & 255, any[2] >> 8 & 255);
            let mut indices = (u64::from(any[3]) << 20 ^ u64::from(any[2] >> 8)) & THREES;
            if first <= second && any[0] >> 16 & 1 == 1 {
                // The sixth and the seventh are 0 and full.
                indices |= 6 * THREES;
            }
            let alphas = u64::from(first | second << 8) | indices << 16;
            let colors = [one | other << 16, any[1] & TWOS];
            [alphas as u32, (alphas >> 32) as u32, colors[0], colors[1]]
        }
        _ => [any[0] & !0x7f | 0x40, any[1], any[2], any[3]],
    }
}

/// The codes a block of `pack` holds at `x`, `y`, where every device decodes them alike.
pub(super) fn decoded(pack: usize, block: [u32; 4], x: u32, y: u32) -> Texel {
    let at = 4 * (y % 4) + x % 4;
    match pack {
        0 => a_color(block[0], block[1], at, true),
        1 => {
            let [r, g, b, _] = a_color(block[2], block[3], at, false)?;
            Some([r, g, b, an_alpha(block[0], block[1], at)?])
        }
        _ => of_mode_six(block, at),
    }
}

/// The colour of BC1 at texel `at`; `three` where a block may hold three colours and black.
fn a_color(ends: u32, indices: u32, at: u32, three: bool) -> Texel {
    let (one, other) = (ends & 0xffff, ends >> 16);
    let channel = |end: u32, by: u32, full: u32| match end >> by & full {
        0 => Some(0),
        held if held == full => Some(255),
        _ => None,
    };
    let color = |end| -> Texel {
        Some([
            channel(end, 11, 31)?,
            channel(end, 5, 63)?,
            channel(end, 0, 31)?,
            255,
        ])
    };
    match indices >> (2 * at) & 3 {
        0 => color(one),
        1 => color(other),
        3 if three && one <= other => Some([0; 4]),
        // Between two that are one.
        _ => color(one).filter(|_| one == other),
    }
}

/// The alpha of BC3 at texel `at`.
fn an_alpha(low: u32, high: u32, at: u32) -> Option<u32> {
    let (one, other) = (low & 255, low >> 8 & 255);
    let indices = u64::from(low >> 16) | u64::from(high) << 16;
    match indices >> (3 * at) & 7 {
        0 => Some(one),
        1 => Some(other),
        6 if one <= other => Some(0),
        7 if one <= other => Some(255),
        _ => (one == other).then_some(one),
    }
}

/// The texel `at` of a BC7 block of mode 6.
fn of_mode_six(block: [u32; 4], at: u32) -> Texel {
    const WEIGHTS: [u32; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];
    let bits = (block.iter().rev()).fold(0, |bits, &word| bits << 32 | u128::from(word));
    let field = |from: u32, wide: u32| (bits >> from) as u32 & ((1 << wide) - 1);
    if field(0, 7) != 0x40 {
        return None;
    }
    let index = match at {
        0 => field(65, 3),
        at => field(64 + 4 * at, 4),
    };
    let weight = WEIGHTS[index as usize];
    Some([0, 1, 2, 3].map(|lane| {
        let [one, other] =
            [0, 1].map(|end| field(7 + 14 * lane + 7 * end, 7) << 1 | field(63 + end, 1));
        ((64 - weight) * one + weight * other + 32) >> 6
    }))
}

/// A compressed image.
pub(super) fn a_pack(lot: &mut Lot) -> Bound {
    Bound {
        image: Image {
            texture: PACKED + lot.below(PACKS.len() as u32) as usize,
            level: lot.below(PACK_LEVELS),
            slice: lot.below(SLICES),
        },
        viewed: lot.one_in(2),
    }
}

/// Whole blocks of `image`, all of them one time in three.
fn some_blocks(lot: &mut Lot, image: Image) -> Area {
    let blocks = Area::drawn(lot, along(image));
    let within = |of: u32| (4 * of).min(image.side());
    Area {
        origin: blocks.origin.map(|at| 4 * at),
        size: [0, 1]
            .map(|axis| within(blocks.origin[axis] + blocks.size[axis]) - 4 * blocks.origin[axis]),
    }
}

/// Blocks into a compressed image from a buffer, out of one into a buffer, or from one to another.
pub(super) fn a_blit_of_blocks(lot: &mut Lot) -> Command {
    loop {
        let bound = a_pack(lot);
        let image = bound.image;
        let area = some_blocks(lot, image);
        let pack = image.texture - PACKED;
        if lot.one_in(4) {
            let into = Bound {
                image: Image {
                    texture: image.texture,
                    ..a_pack(lot).image
                },
                viewed: lot.one_in(2),
            };
            // The one block of a level of four texels or fewer goes to another such level alone.
            let small = image.side().min(into.image.side()) <= 4;
            let alike = image.side() == into.image.side();
            let room = [0, 1].map(|axis| area.size[axis] <= into.image.side());
            if into.image == image || small && !alike || room != [true; 2] {
                continue;
            }
            let origin = area.size.map(|size| {
                let blocks = size.div_ceil(4);
                4 * lot.below(along(into.image) - blocks + 1)
            });
            return Command::Across {
                from: bound,
                area,
                into,
                origin,
            };
        }
        let wide = WIDE[pack];
        let [across, down] = area.size.map(|size| size.div_ceil(4));
        let pitch = lot.of(&[PITCH, wide * across]);
        let inward = !lot.one_in(3);
        let (buffer, first) = match inward && !lot.one_in(5) {
            true => {
                let room = REGIONS[pack + 1] - REGIONS[pack];
                let long = pitch * (down - 1) + wide * across;
                let first = room
                    .checked_sub(long)
                    .map(|room| lot.below(room / wide + 1));
                let Some(first) = first else { continue };
                (SHARED, REGIONS[pack] + first * wide)
            }
            false => {
                let (buffer, first) = a_part(lot);
                (buffer, first / wide * wide)
            }
        };
        // As many rows as texels, which is past what the blocks need.
        if first + pitch * area.size[1] <= WORDS {
            return Command::Rows {
                buffer: (buffer, first),
                pitch,
                image: bound,
                area,
                inward,
            };
        }
    }
}
