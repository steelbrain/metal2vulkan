//! The kernel's texels on the interpreter against the decoder's
//! ([`AstcDecode::unpacked`]), which Metal's reads hold.

use super::{color_word, unpack_blocks, weight_word, AstcUnpackBlock};
use crate::bind::astc_decode::{Range, COLOR_RANGES, WEIGHT_RANGES};
use crate::bind::AstcDecode;
use crate::metal::PixelFormat;
use crate::pipeline::own::{own_kernel, OwnKernel};
use crate::spirv::interp::{run, Buffer, Config, Resources};

/// Where the interpreter puts the blocks, and the texels.
const BLOCKS: u64 = 0x1_0000_0000;
const TEXELS: u64 = 0x2_0000_0000;
/// What the texels' memory holds before.
const BEFORE: u8 = 0xEE;

/// The LDR and the `_sRGB` formats, of every footprint.
fn formats() -> Vec<(PixelFormat, AstcDecode)> {
    let decoded = PixelFormat::ALL.iter();
    let decoded = decoded.filter_map(|&pf| AstcDecode::of(pf).map(|d| (pf, d)));
    decoded.filter(|(_, d)| !d.hdr).collect()
}

/// Numbers of a xorshift64* from `state`.
fn next(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    state.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

/// `count` blocks for `decode`'s footprint: valid ones of any mode, but for each eighth, which is
/// as it was drawn (an error block of some kind most often), and a void-extent one beside it.
fn blocks_of(decode: AstcDecode, seed: u64, count: usize) -> Vec<u8> {
    let mut state = seed | 1;
    let mut out = Vec::with_capacity(16 * count);
    for i in 0..count {
        let block = loop {
            let mut low = next(&mut state);
            let high = next(&mut state);
            if i % 8 == 1 {
                low = low & !0xFFF | 0xDFC;
            }
            if i % 16 == 1 {
                low |= ((1 << 52) - 1) << 12;
            }
            let block = u128::from(high) << 64 | u128::from(low);
            let block = block.to_le_bytes();
            if i % 8 < 2 || decode.block_values(&block).is_some() {
                break block;
            }
        };
        out.extend_from_slice(&block);
    }
    out
}

/// What a dispatch is told of.
struct Told {
    /// The box's blocks, the texels the level has of it, and its slices.
    count: [u32; 2],
    extent: [u32; 2],
    slices: u32,
    /// The bytes past a row's blocks and past a slice's rows of them.
    past: [u32; 2],
    /// The same of the texels.
    texels_past: [u32; 2],
}

impl Told {
    /// The bytes from a row of texels to the next, and from a slice's to the next slice's.
    fn texel_steps(&self) -> [u32; 2] {
        let row = 4 * self.extent[0] + self.texels_past[0];
        [row, row * self.extent[1] + self.texels_past[1]]
    }
}

/// The texels' memory once the kernel has run over `blocks`, in tight rows.
fn written(decode: AstcDecode, of: &Told, blocks: &[u8]) -> Vec<u8> {
    let module = unpack_blocks().expect("the module");
    let row = 16 * of.count[0] + of.past[0];
    let slice = row * of.count[1] + of.past[1];
    let [texel_row, texel_slice] = of.texel_steps();
    let mut push = BLOCKS.to_le_bytes().to_vec();
    let mut words = |words: &[u32]| {
        push.extend(words.iter().flat_map(|word| word.to_le_bytes()));
    };
    words(&[row, slice, 0, (TEXELS >> 32) as u32, texel_row, texel_slice]);
    words(&[of.count, of.extent, decode.block_extent()].concat());
    words(&[u32::from(decode.srgb), 0]);
    assert_eq!(push.len(), AstcUnpackBlock::BYTES as usize);
    // The blocks as the row's and the slice's bytes lay them out.
    let mut bytes = vec![BEFORE; (slice * of.slices) as usize];
    for (i, block) in blocks.as_chunks::<16>().0.iter().enumerate() {
        let i = i as u32;
        let (x, i) = (i % of.count[0], i / of.count[0]);
        let (y, z) = (i % of.count[1], i / of.count[1]);
        let at = (z * slice + y * row + 16 * x) as usize;
        bytes[at..at + 16].copy_from_slice(block);
    }
    let texels = vec![BEFORE; (texel_slice * of.slices) as usize];
    let buffers = [(BLOCKS, bytes), (TEXELS, texels)].map(|(address, bytes)| Buffer {
        slot: None,
        address: Some(address),
        bytes,
    });
    let resources = Resources {
        buffers: buffers.into(),
        push,
        spec: Default::default(),
    };
    let group = AstcUnpackBlock::GROUP;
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

/// Every texel of 64 blocks of every footprint and both profiles is the decoder's.
#[test]
fn the_kernel_unpacks_every_footprint_as_the_decoder_does() {
    for (pf, decode) in formats() {
        let of = Told {
            count: [8; 2],
            extent: [8 * decode.width, 8 * decode.height],
            slices: 1,
            past: [0; 2],
            texels_past: [0; 2],
        };
        let blocks = blocks_of(decode, pf as u64 * 77, 64);
        let want = decode.unpacked(&blocks, [of.extent[0], of.extent[1], 1]);
        let got = written(decode, &of, &blocks);
        assert_eq!(got.len(), want.len());
        let texels = |bytes: &[u8]| bytes.as_chunks::<4>().0.to_vec();
        for (i, (got, want)) in (0..).zip(texels(&got).into_iter().zip(texels(&want))) {
            let (x, y) = (i % of.extent[0], i / of.extent[0]);
            let (bx, by) = (x / decode.width, y / decode.height);
            let at = 16 * (by * 8 + bx) as usize;
            let block = &blocks[at..at + 16];
            assert_eq!(got, want, "{pf:?}: texel ({x}, {y}), block {block:02x?}");
        }
    }
}

/// A box whose last blocks lie on the level's edge, over slices whose rows lie apart, writes the
/// texels the level has, each in its place, and nothing between the rows and the slices.
#[test]
fn a_box_writes_its_texels_alone_and_nothing_past_the_level() {
    let decode = AstcDecode::of(PixelFormat::ASTC6x5LDR).expect("a decode");
    // The last block of a row 1 texel wide, those of the last row 2 high.
    let of = Told {
        count: [10, 2],
        extent: [55, 7],
        slices: 2,
        past: [32, 48],
        texels_past: [12, 20],
    };
    let blocks = blocks_of(decode, 5, 40);
    let got = written(decode, &of, &blocks);
    let [w, h] = of.extent.map(|side| side as usize);
    let want = decode.unpacked(&blocks, [of.extent[0], of.extent[1], of.slices]);
    let [row, slice] = of.texel_steps().map(|step| step as usize);
    let mut inside = 0;
    for (i, &got) in got.iter().enumerate() {
        let (z, y, x) = (i / slice, i % slice / row, i % slice % row);
        let want = match y < h && x < 4 * w {
            true => {
                inside += 1;
                want[(z * h + y) * 4 * w + x]
            }
            false => BEFORE,
        };
        assert_eq!(got, want, "byte {x} of row {y} of slice {z}");
    }
    assert_eq!(inside, want.len());
}

/// The words of the ranges hold their bits and their base apart, and no colour range's word is 0,
/// which says that none fits.
#[test]
fn a_range_s_word_holds_its_parts() {
    let words = COLOR_RANGES.map(|range| (range, color_word(range)));
    let weights = WEIGHT_RANGES.map(|range| (range, weight_word(range)));
    for (Range { bits, base }, word) in words.into_iter().chain(weights) {
        assert_ne!(word, 0);
        assert_eq!(word >> 22 & 15, bits);
        assert_eq!([1, 3, 5][(word >> 26) as usize], base);
    }
}

/// The kernel is valid SPIR-V (the owned verifier and `spirv-val`) on every committed profile, and
/// the public function makes it there.
#[test]
fn the_kernel_is_valid_on_every_committed_profile() {
    let profiles = crate::spirv::testing::committed_profiles().expect("the profiles");
    for (stem, profile) in &profiles {
        let module = unpack_blocks().expect("the module");
        if let Err(e) = crate::spirv::testing::check_valid(module, profile) {
            panic!("{stem}: {e}");
        }
        if let Err(e) = own_kernel(OwnKernel::AstcUnpack, profile) {
            panic!("{stem}: {e}");
        }
    }
    assert!(!profiles.is_empty(), "no committed profile");
}
