//! The kernels' texels on the interpreter against the decoder's ([`EtcDecode::unpacked`]), whose
//! values Metal's reads hold.

use super::{modifiers, unpack_blocks};
use crate::bind::etc_decode::EAC_MODIFIERS;
use crate::bind::EtcDecode;
use crate::pipeline::own::{own_kernel, OwnKernel, UnpackBlock};
use crate::spirv::interp::{run, Buffer, Config, Resources};

/// Where the interpreter puts the blocks, and the texels.
const BLOCKS: u64 = 0x1_0000_0000;
const TEXELS: u64 = 0x2_0000_0000;
/// What the texels' memory holds before.
const BEFORE: u8 = 0xEE;

const DECODES: [EtcDecode; 7] = [
    EtcDecode::Rgb8,
    EtcDecode::Rgb8A1,
    EtcDecode::Rgba8,
    EtcDecode::R11Unorm,
    EtcDecode::R11Snorm,
    EtcDecode::Rg11Unorm,
    EtcDecode::Rg11Snorm,
];

/// Numbers of a xorshift64* from `state`.
fn next(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    state.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

/// The modes of a block of colours.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Mode {
    Individual,
    Differential,
    T,
    H,
    Planar,
}

/// The mode of the 64 bits `v` of a block of colours.
fn mode(v: u64, punch: bool) -> Mode {
    if !punch && v >> 33 & 1 == 0 {
        return Mode::Individual;
    }
    let past = |at: u32| {
        let delta = (v >> at & 7) as i32;
        let sum = (v >> (at + 3) & 31) as i32 + (delta ^ 4) - 4;
        !(0..32).contains(&sum)
    };
    match [56, 48, 40].map(past) {
        [true, ..] => Mode::T,
        [_, true, _] => Mode::H,
        [_, _, true] => Mode::Planar,
        _ => Mode::Differential,
    }
}

/// `count` blocks of `decode`'s: of colours as drawn, whose bits meet every mode; of a channel as
/// drawn but for each eighth, whose multiplier is 0, and the one behind it, whose base is the lowest
/// signed one.
fn blocks_of(decode: EtcDecode, seed: u64, count: usize) -> Vec<u8> {
    let mut state = seed | 1;
    let halves = count * decode.block_bytes() as usize / 8;
    (0..halves)
        .flat_map(|i| {
            let drawn = next(&mut state);
            let of = match (decode.eleven_bit(), i / 2 % 8) {
                (true, 0) => drawn & !(0xF << 52),
                (true, 1) => drawn & !(0xFF << 56) | 0x80 << 56,
                _ => drawn,
            };
            of.to_be_bytes()
        })
        .collect()
}

/// What a dispatch is told of.
struct Told {
    /// The box's blocks, the texels the level has of it, and its slices.
    count: [u32; 2],
    extent: [u32; 2],
    slices: u32,
    /// The blocks past a row's and past a slice's rows of them, and the same of the texels.
    past: [u32; 2],
    texels_past: [u32; 2],
}

impl Told {
    /// The bytes from a row of texels to the next, and from a slice's to the next slice's.
    fn texel_steps(&self, decode: EtcDecode) -> [u32; 2] {
        let row = self.extent[0] + self.texels_past[0];
        let slice = row * self.extent[1] + self.texels_past[1];
        [row, slice].map(|texels| texels * decode.unpacked_bytes())
    }
}

/// The texels' memory once the kernel has run over `blocks`, in tight rows.
fn written(decode: EtcDecode, of: &Told, blocks: &[u8]) -> Vec<u8> {
    let module = unpack_blocks(decode).expect("the module");
    let bytes = decode.block_bytes();
    let row = of.count[0] + of.past[0];
    let slice = bytes * (row * of.count[1] + of.past[1]);
    let row = bytes * row;
    let [texel_row, texel_slice] = of.texel_steps(decode);
    let mut push = BLOCKS.to_le_bytes().to_vec();
    let mut words = |words: &[u32]| {
        push.extend(words.iter().flat_map(|word| word.to_le_bytes()));
    };
    words(&[row, slice, 0, (TEXELS >> 32) as u32, texel_row, texel_slice]);
    words(&[of.count, of.extent, [4, 4], [0, 0]].concat());
    assert_eq!(push.len(), UnpackBlock::BYTES as usize);
    // The blocks as the row's and the slice's bytes lay them out.
    let mut held = vec![BEFORE; (slice * of.slices) as usize];
    for (i, block) in blocks.chunks_exact(bytes as usize).enumerate() {
        let i = i as u32;
        let (x, i) = (i % of.count[0], i / of.count[0]);
        let (y, z) = (i % of.count[1], i / of.count[1]);
        let at = (z * slice + y * row + bytes * x) as usize;
        held[at..at + block.len()].copy_from_slice(block);
    }
    let texels = vec![BEFORE; (texel_slice * of.slices) as usize];
    let buffers = [(BLOCKS, held), (TEXELS, texels)].map(|(address, bytes)| Buffer {
        slot: None,
        address: Some(address),
        bytes,
    });
    let resources = Resources {
        buffers: buffers.into(),
        push,
        spec: Default::default(),
    };
    let group = UnpackBlock::GROUP;
    let config = Config {
        workgroups: [
            of.count[0].div_ceil(group),
            of.count[1].div_ceil(group),
            of.slices,
        ],
        step_limit: 1 << 32,
        ..Config::default()
    };
    let mut ran = run(&module, &config, resources).expect("the run");
    ran.buffers.swap_remove(1)
}

/// Every texel of 512 blocks of every format, colours of each mode its blocks have, opaque and not,
/// is the decoder's.
#[test]
fn the_kernels_unpack_every_format_as_the_decoder_does() {
    let of = Told {
        count: [16, 32],
        extent: [64, 128],
        slices: 1,
        past: [0; 2],
        texels_past: [0; 2],
    };
    for decode in DECODES {
        let size = decode.block_bytes() as usize;
        let blocks = blocks_of(decode, decode as u64 * 977 + 5, 512);
        if !decode.eleven_bit() {
            let punch = decode == EtcDecode::Rgb8A1;
            let seen: std::collections::BTreeSet<(Mode, bool)> = blocks
                .chunks_exact(size)
                .map(|block| {
                    let (_, half) = block.split_last_chunk::<8>().expect("a half");
                    let v = u64::from_be_bytes(*half);
                    (mode(v, punch), punch && v >> 33 & 1 == 0)
                })
                .collect();
            assert_eq!(
                seen.len(),
                if punch { 8 } else { 5 },
                "{decode:?}: {seen:?}"
            );
        }
        let want = decode.unpacked(&blocks, [64, 128, 1]);
        let got = written(decode, &of, &blocks);
        assert_eq!(got.len(), want.len());
        let bytes = decode.unpacked_bytes() as usize;
        let texels = |of: &[u8]| {
            of.chunks_exact(bytes)
                .map(<[u8]>::to_vec)
                .collect::<Vec<_>>()
        };
        for (i, (got, want)) in texels(&got).into_iter().zip(texels(&want)).enumerate() {
            let (x, y) = (i % 64, i / 64);
            let at = (y / 4 * 16 + x / 4) * size;
            let block = &blocks[at..at + size];
            assert_eq!(
                got, want,
                "{decode:?}: texel ({x}, {y}), block {block:02x?}"
            );
        }
    }
}

/// A box whose last blocks lie on the level's edge, over slices whose rows lie apart, writes the
/// texels the level has, each in its place, and nothing between the rows and the slices: of texels of
/// two bytes, which rows of an odd width do not start on a word with, and of four.
#[test]
fn a_box_writes_its_texels_alone_and_nothing_past_the_level() {
    for decode in [EtcDecode::R11Snorm, EtcDecode::Rgb8A1] {
        // The last block of a row 1 texel wide, those of the last row 2 high.
        let of = Told {
            count: [10, 2],
            extent: [37, 6],
            slices: 2,
            past: [2, 3],
            texels_past: [2, 5],
        };
        let blocks = blocks_of(decode, 5, 40);
        let got = written(decode, &of, &blocks);
        let bytes = decode.unpacked_bytes() as usize;
        let [w, h] = of.extent.map(|side| side as usize);
        let want = decode.unpacked(&blocks, [of.extent[0], of.extent[1], of.slices]);
        let [row, slice] = of.texel_steps(decode).map(|step| step as usize);
        let mut inside = 0;
        for (i, &got) in got.iter().enumerate() {
            let (z, y, x) = (i / slice, i % slice / row, i % slice % row);
            let want = match y < h && x < bytes * w {
                true => {
                    inside += 1;
                    want[(z * h + y) * bytes * w + x]
                }
                false => BEFORE,
            };
            assert_eq!(got, want, "{decode:?}: byte {x} of row {y} of slice {z}");
        }
        assert_eq!(inside, want.len());
    }
}

/// A word of modifiers holds its table: four sizes, and the last four modifiers one less.
#[test]
fn a_table_s_word_holds_it() {
    for table in EAC_MODIFIERS {
        let word = modifiers(table);
        for (k, size) in (0..4).map(|k| (k, (word >> (4 * k) & 15) as i32)) {
            assert_eq!([table[k], table[k + 4]], [-size, size - 1], "{table:?}");
        }
    }
}

/// The kernels are valid SPIR-V (the owned verifier and `spirv-val`) on every committed profile,
/// and the public function makes them there.
#[test]
fn the_kernels_are_valid_on_every_committed_profile() {
    let profiles = crate::spirv::testing::committed_profiles().expect("the profiles");
    for (stem, profile) in &profiles {
        for decode in DECODES {
            let module = unpack_blocks(decode).expect("the module");
            if let Err(e) = crate::spirv::testing::check_valid(module, profile) {
                panic!("{stem}, {decode:?}: {e}");
            }
            if let Err(e) = own_kernel(OwnKernel::EtcUnpack(decode), profile) {
                panic!("{stem}, {decode:?}: {e}");
            }
        }
    }
    assert!(!profiles.is_empty(), "no committed profile");
}
