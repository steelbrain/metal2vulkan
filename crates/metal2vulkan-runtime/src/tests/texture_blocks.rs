//! Textures held as their blocks (`crate::texture::blocks`), without a device: how the copies
//! between buffers are cut, where the levels lie, which boxes meet, how the unpacks are cut into pieces
//! of the passing memory, what a dispatch pushes and its copy names, which levels the moves name, and
//! which textures the runtime unpacks over the committed profiles, every other one answered as
//! before.

use super::super::listed_tests::profile;
use super::super::{checked, form};
use super::*;
use crate::{
    Error, Gap, PixelFormat, TextureDescriptor, TextureFormatCause, TextureType, TextureUsage,
};
use ash::vk::Handle;

/// Blocks of 6 x 5 texels of sRGB codes.
fn decode() -> Decode {
    Decode::of(PixelFormat::ASTC6x5SRGB).expect("an ASTC format")
}

fn boxed(level: u32, [layer, slices]: [u32; 2], first: [u32; 2], count: [u32; 2]) -> Boxed {
    Boxed {
        level,
        layer,
        slices,
        first,
        count,
        bytes: 16,
    }
}

fn rows(at: u64, row: u64, slice: u64) -> BlockRows {
    BlockRows {
        buffer: vk::Buffer::from_raw(1),
        at,
        row,
        slice,
    }
}

/// The texels of a box of `slices` slices of `rows` rows of blocks, `row` bytes of texels each,
/// all of whose slices a dispatch takes.
fn shaped(slices: u32, rows: u32, row: u64) -> Shaped {
    Shaped {
        slices,
        rows,
        slice: u64::from(rows) * row,
        row,
        most: slices,
    }
}

/// The unpack of `boxed` of an image whose box is `texels` large, from blocks of 6 x 5 texels.
fn unpack(image: u64, home: vk::ImageLayout, boxed: Boxed, texels: [u32; 2]) -> Unpack {
    let row = u64::from(texels[0]) * 5 * 4;
    Unpack {
        image: vk::Image::from_raw(image),
        volume: false,
        home,
        filled: match home {
            vk::ImageLayout::GENERAL => home,
            _ => vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        },
        boxed,
        blocks: 0x1_2345_6780,
        strides: [0xb0, 0x630],
        texels,
        shaped: Shaped {
            slice: u64::from(texels[0]) * u64::from(texels[1]) * 4,
            ..shaped(boxed.slices, boxed.count[1], row)
        },
        decode: decode(),
        pipeline: vk::Pipeline::null(),
    }
}

#[test]
fn levels_and_slices_lie_tight() {
    // 61 x 43 texels in blocks of 6 x 5: 11 x 9 blocks, then 30 x 21 in 5 x 5 and 15 x 10 in 3 x 2.
    let (starts, len) = laid([61, 43], ([6, 5], 16), 3, Slices::Layers(2));
    assert_eq!(starts, [0, 2 * 99 * 16, 2 * (99 + 25) * 16]);
    assert_eq!(len, 2 * (99 + 25 + 6) * 16);
    // The last level of a chain is one block, whatever the texture's other axis.
    let (starts, len) = laid([8, 1], ([12, 12], 16), 4, Slices::Layers(1));
    assert_eq!((starts, len), (vec![0, 16, 32, 48], 64));
    // Blocks of 8 bytes: 16 x 11 of them, then 8 x 6.
    let (starts, len) = laid([61, 43], ([4, 4], 8), 2, Slices::Layers(6));
    assert_eq!((starts, len), (vec![0, 6 * 176 * 8], 6 * (176 + 48) * 8));
    // A 3D texture's planes halve with each level, to one: 7, 3, 1 and 1.
    let (starts, len) = laid([61, 43], ([6, 5], 16), 4, Slices::Planes(7));
    let ends = [7 * 99, 3 * 25, 6, 2].map(|blocks| blocks * 16);
    assert_eq!(
        starts,
        [0, ends[0], ends[0] + ends[1], ends[0] + ends[1] + ends[2]]
    );
    assert_eq!(len, ends.iter().sum::<u64>());
}

#[test]
fn what_lies_packed_in_both_goes_in_one_copy() {
    let of = |slices, count, from: BlockRows, to: BlockRows| {
        let boxed = boxed(0, [0, slices], [0, 0], count);
        (regions(&from, &to, &boxed).iter())
            .map(|r| (r.src_offset, r.dst_offset, r.size))
            .collect::<Vec<_>>()
    };
    // Three blocks a row, two rows, two slices.
    let packed = |at| rows(at, 48, 96);
    assert_eq!(of(2, [3, 2], packed(7), packed(32)), [(7, 32, 192)]);
    assert_eq!(
        of(2, [3, 2], packed(7), rows(32, 48, 128)),
        [(7, 32, 96), (103, 160, 96)]
    );
    assert_eq!(
        of(2, [3, 2], packed(7), rows(32, 64, 128)),
        [(7, 32, 48), (55, 96, 48), (103, 160, 48), (151, 224, 48)]
    );
    // The stride of one row alone, and of one slice alone, says nothing.
    assert_eq!(of(1, [3, 1], packed(0), rows(0, 5, 9)), [(0, 0, 48)]);
    assert_eq!(of(1, [3, 2], packed(0), rows(0, 48, 9)), [(0, 0, 96)]);
    // Of blocks of 8 bytes a row is half as long.
    let small = Boxed {
        bytes: 8,
        ..boxed(0, [0, 2], [0, 0], [3, 2])
    };
    let held = small.packed(vk::Buffer::null(), 5);
    assert_eq!((held.row, held.slice, small.len()), (24, 48, 96));
    let copies = regions(&held, &rows(0, 32, 64), &small);
    let ends: Vec<_> = copies.iter().map(|r| (r.src_offset, r.size)).collect();
    assert_eq!(ends, [(5, 24), (29, 24), (53, 24), (77, 24)]);
}

#[test]
fn boxes_meet_where_they_hold_a_block_both() {
    let kept = boxed(1, [2, 2], [4, 4], [4, 4]);
    for (what, meets, other) in [
        ("itself", true, kept),
        ("its last block", true, boxed(1, [3, 1], [7, 7], [9, 9])),
        ("its first block", true, boxed(1, [0, 3], [0, 0], [5, 5])),
        ("blocks after it", false, boxed(1, [2, 2], [8, 4], [1, 4])),
        ("blocks before it", false, boxed(1, [2, 2], [0, 4], [4, 4])),
        ("rows under it", false, boxed(1, [2, 2], [4, 8], [4, 1])),
        ("slices past it", false, boxed(1, [4, 1], [4, 4], [4, 4])),
        ("slices before it", false, boxed(1, [0, 2], [4, 4], [4, 4])),
        ("another level", false, boxed(0, [2, 2], [4, 4], [4, 4])),
    ] {
        assert_eq!(kept.meets(&other), meets, "{what}");
        assert_eq!(other.meets(&kept), meets, "{what}, the other way");
    }
    assert_eq!(kept.len(), 2 * 16 * 16);
}

/// The parts of a piece as (box, slices from which, rows from which, first byte).
fn parts(piece: &[Part]) -> Vec<(usize, [u32; 2], [u32; 2], u64)> {
    (piece.iter())
        .map(|p| (p.of, [p.slice, p.slices], [p.row, p.rows], p.at))
        .collect()
}

#[test]
fn small_boxes_share_a_piece_and_a_large_one_is_cut() {
    // All in one, each on a line of its own.
    let pieces = cut([shaped(2, 3, 100), shaped(1, 1, 8)].into_iter(), 1024);
    assert_eq!(pieces.len(), 1);
    assert_eq!(
        parts(&pieces[0]),
        [(0, [0, 2], [0, 3], 0), (1, [0, 1], [0, 1], 768)]
    );
    // Slices go whole while one fits the memory: what is left of a piece takes as many as it holds.
    let pieces = cut([shaped(1, 1, 300), shaped(4, 2, 200)].into_iter(), 1024);
    let pieces: Vec<_> = pieces.iter().map(|piece| parts(piece)).collect();
    assert_eq!(
        pieces,
        [
            vec![(0, [0, 1], [0, 1], 0), (1, [0, 1], [0, 2], 512)],
            vec![(1, [1, 2], [0, 2], 0)],
            vec![(1, [3, 1], [0, 2], 0)],
        ]
    );
    // One longer than the memory goes by rows of blocks, a slice after another.
    let pieces = cut([shaped(2, 5, 300)].into_iter(), 1024);
    let pieces: Vec<_> = pieces.iter().map(|piece| parts(piece)).collect();
    assert_eq!(
        pieces,
        [
            vec![(0, [0, 1], [0, 3], 0)],
            vec![(0, [0, 1], [3, 2], 0)],
            vec![(0, [1, 1], [0, 3], 0)],
            vec![(0, [1, 1], [3, 2], 0)],
        ]
    );
    // The most slices a dispatch takes.
    let few = Shaped {
        most: 3,
        ..shaped(7, 1, 16)
    };
    let pieces = cut([few].into_iter(), PIECE);
    assert_eq!(
        parts(&pieces[0]),
        [
            (0, [0, 3], [0, 1], 0),
            (0, [3, 3], [0, 1], 256),
            (0, [6, 1], [0, 1], 512),
        ]
    );
}

/// Over boxes of many sizes and memory of many lengths, every row of blocks of every slice lies in
/// one part, no two parts of a piece share a byte, and none passes the memory's end.
#[test]
fn every_row_of_blocks_is_in_one_part() {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut below = |limit: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 32) % limit
    };
    for _ in 0..2000 {
        let boxes: Vec<Shaped> = (0..1 + below(6))
            .map(|_| {
                let (slices, rows) = (1 + below(5) as u32, 1 + below(9) as u32);
                let mut of = shaped(slices, rows, 4 * (1 + below(400)));
                // The edge may cut the last row's texels.
                of.slice -= 4 * below(of.row / 4);
                of.most = 1 + below(u64::from(slices)) as u32;
                of
            })
            .collect();
        let len = 1600 + below(20_000);
        let mut seen = std::collections::BTreeSet::new();
        for piece in cut(boxes.iter().copied(), len) {
            let mut end = 0;
            for part in piece {
                let of = &boxes[part.of];
                assert!(part.at >= end && part.at % ALIGN == 0, "{part:?}");
                assert!(part.slices <= of.most, "{part:?}");
                let whole = part.rows == of.rows;
                assert!(part.slices == 1 || whole, "{part:?}");
                end = part.at
                    + match whole {
                        true => u64::from(part.slices) * of.slice,
                        false => u64::from(part.rows) * of.row,
                    };
                assert!(end <= len, "{part:?} of {len}");
                for slice in part.slice..part.slice + part.slices {
                    for row in part.row..part.row + part.rows {
                        assert!(seen.insert((part.of, slice, row)), "{part:?}: twice");
                    }
                }
            }
        }
        let rows: u32 = boxes.iter().map(|of| of.slices * of.rows).sum();
        assert_eq!(seen.len(), rows as usize, "{boxes:?} in {len}");
    }
}

#[test]
fn a_part_s_dispatch_and_copy_name_its_blocks_and_texels() {
    let home = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
    // Slices 5 to 7 of level 2: 7 x 3 blocks from the block (4, 2), of 37 x 13 texels.
    let one = unpack(1, home, boxed(2, [5, 3], [4, 2], [7, 3]), [37, 13]);
    let read = |part: &Part| {
        let push = one.push(part, 0x9_8765_4300);
        let words: Vec<u32> = (push.as_chunks::<4>().0.iter())
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        let word = move |at: u32| words[at as usize / 4];
        let long = |at| u64::from(word(at + 4)) << 32 | u64::from(word(at));
        let pair = |at| [word(at), word(at + 4)];
        assert_eq!(long(UnpackBlock::TEXELS_AT), 0x9_8765_4300);
        assert_eq!(word(UnpackBlock::ROW_AT), 0xb0);
        assert_eq!(word(UnpackBlock::SLICE_AT), 0x630);
        assert_eq!(word(UnpackBlock::TEXEL_ROW_AT), 37 * 4);
        assert_eq!(pair(UnpackBlock::FOOTPRINT_AT), [6, 5]);
        assert_eq!(word(UnpackBlock::SRGB_AT), 1);
        (
            long(UnpackBlock::BLOCKS_AT) - one.blocks,
            word(UnpackBlock::TEXEL_SLICE_AT),
            pair(UnpackBlock::COUNT_AT),
            pair(UnpackBlock::EXTENT_AT),
        )
    };
    let copied = |part: &Part| {
        let region = one.region(part, 0x700);
        assert_eq!(region.buffer_offset, 0x700);
        assert_eq!(
            (region.buffer_row_length, region.buffer_image_height),
            (0, 0)
        );
        let (of, at, size) = (
            region.image_subresource,
            region.image_offset,
            region.image_extent,
        );
        assert_eq!((of.mip_level, at.z, size.depth), (2, 0, 1));
        (
            [of.base_array_layer, of.layer_count],
            [at.x, at.y],
            [size.width, size.height],
        )
    };
    let whole = Part {
        of: 0,
        slice: 1,
        slices: 2,
        row: 0,
        rows: 3,
        at: 0,
    };
    assert_eq!(read(&whole), (0x630, 37 * 13 * 4, [7, 3], [37, 13]));
    assert_eq!(copied(&whole), ([6, 2], [24, 10], [37, 13]));
    // Its last row of blocks, which the level's edge cuts at 3 rows of texels.
    let last = Part {
        slices: 1,
        row: 2,
        rows: 1,
        ..whole
    };
    assert_eq!(read(&last), (0x630 + 2 * 0xb0, 37 * 3 * 4, [7, 1], [37, 3]));
    assert_eq!(copied(&last), ([6, 1], [24, 20], [37, 3]));
    // Of a 3D image the slices are planes of its one layer.
    let volume = Unpack {
        volume: true,
        ..unpack(1, home, one.boxed, [37, 13])
    };
    let region = volume.region(&whole, 0);
    let of = region.image_subresource;
    assert_eq!(
        (of.mip_level, of.base_array_layer, of.layer_count),
        (2, 0, 1)
    );
    assert_eq!((region.image_offset.z, region.image_extent.depth), (6, 2));
}

#[test]
fn the_moves_name_each_level_once_over_the_layers_written() {
    let sampled = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
    let general = vk::ImageLayout::GENERAL;
    let [from, to] = [sampled, vk::ImageLayout::TRANSFER_DST_OPTIMAL].map(vk::ImageLayout::as_raw);
    let home = general.as_raw();
    let at = |image, home, level, layers| {
        unpack(image, home, boxed(level, layers, [0, 0], [1, 1]), [6, 5])
    };
    // Planes of a 3D image, whose level a barrier names whole.
    let volume = |planes| Unpack {
        volume: true,
        ..at(3, general, 0, planes)
    };
    let every = [0, vk::REMAINING_ARRAY_LAYERS];
    let unpacks = Unpacks {
        noted: vec![
            at(1, sampled, 0, [4, 1]),
            at(1, sampled, 1, [0, 1]),
            at(1, sampled, 0, [1, 2]),
            at(2, general, 0, [0, 1]),
            volume([3, 2]),
            volume([0, 1]),
        ],
        through: None,
    };
    let [away, back] = unpacks.moves();
    let named = |moves: &[vk::ImageMemoryBarrier2<'_>]| {
        (moves.iter())
            .map(|of| {
                let range = of.subresource_range;
                (
                    of.image.as_raw(),
                    [of.old_layout, of.new_layout].map(vk::ImageLayout::as_raw),
                    range.base_mip_level,
                    [range.base_array_layer, range.layer_count],
                )
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(
        named(&away),
        [
            (1, [from, to], 0, [1, 4]),
            (1, [from, to], 1, [0, 1]),
            (2, [home, home], 0, [0, 1]),
            (3, [home, home], 0, every),
        ]
    );
    assert_eq!(
        named(&back),
        [
            (1, [to, from], 0, [1, 4]),
            (1, [to, from], 1, [0, 1]),
            (2, [home, home], 0, [0, 1]),
            (3, [home, home], 0, every),
        ]
    );
}

/// What a dispatch is told of an ETC2 or EAC box: blocks of 4 x 4 texels, and texels of two bytes of
/// one 11-bit channel, of four of every other format.
#[test]
fn an_etc_box_s_dispatch_says_its_texels_bytes() {
    let home = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
    let whole = Part {
        of: 0,
        slice: 0,
        slices: 1,
        row: 0,
        rows: 2,
        at: 0,
    };
    for (format, block, texel) in [
        (PixelFormat::EACR11Snorm, 8, 2),
        (PixelFormat::EACRG11Unorm, 16, 4),
        (PixelFormat::ETC2RGB8A1SRGB, 8, 4),
        (PixelFormat::EACRGBA8, 16, 4),
    ] {
        let decode = Decode::of(format).expect("a decode");
        assert_eq!(
            (decode.block(), decode.texel()),
            (block, texel),
            "{format:?}"
        );
        let one = Unpack {
            decode,
            ..unpack(1, home, boxed(0, [0, 1], [3, 1], [3, 2]), [9, 7])
        };
        let push = one.push(&whole, 0);
        let word = |at: u32| {
            let at = at as usize;
            u32::from_le_bytes(push[at..at + 4].try_into().expect("a word"))
        };
        assert_eq!(word(UnpackBlock::TEXEL_ROW_AT), 9 * texel, "{format:?}");
        assert_eq!(word(UnpackBlock::TEXEL_SLICE_AT), 63 * texel, "{format:?}");
        assert_eq!(word(UnpackBlock::FOOTPRINT_AT), 4, "{format:?}");
        assert_eq!(word(UnpackBlock::SRGB_AT), 0, "{format:?}");
        let region = one.region(&whole, 0);
        assert_eq!((region.image_offset.x, region.image_offset.y), (12, 4));
    }
}

/// A new texture's image is cleared to what its blocks of zeros unpack to, which an sRGB image takes
/// through the curve.
#[test]
fn a_new_image_is_cleared_to_what_zeros_unpack_to() {
    use PixelFormat as P;
    let two = 2.0 / 255.0;
    for (format, want) in [
        (P::ASTC4x4LDR, [1.0, 0.0, 1.0, 1.0]),
        (P::ETC2RGB8, [two, two, two, 1.0]),
        (
            P::ETC2RGB8SRGB,
            [two / 12.92, two / 12.92, two / 12.92, 1.0],
        ),
        (P::ETC2RGB8A1, [0.0, 0.0, 0.0, 1.0]),
        (P::EACRGBA8, [two, two, two, 0.0]),
        (P::EACR11Unorm, [32.0 / 65535.0, 0.0, 0.0, 1.0]),
        (
            P::EACRG11Snorm,
            [-96.0 / 32767.0, -96.0 / 32767.0, 0.0, 1.0],
        ),
    ] {
        let decode = Decode::of(format).expect("a decode");
        assert_eq!(decode.zeros(), want, "{format:?}");
    }
}

/// The committed profiles that state their formats' features whole, each with whether its device
/// samples ASTC's 8-bit formats, and ETC2 and EAC.
const PROFILES: [(&str, bool); 3] = [
    ("lavapipe", false),
    ("nvidia-rtx50-linux", false),
    ("intel-irisxe-anv", true),
];

fn descriptor(texture_type: TextureType, format: PixelFormat) -> TextureDescriptor {
    let mut d = TextureDescriptor::new(texture_type, format, 64, 64);
    d.usage = TextureUsage::SHADER_READ;
    d
}

/// Over every profile the runtime unpacks ASTC's 8-bit formats, ETC2 and EAC exactly where the
/// format query does not offer them, the two footprints no Vulkan format has everywhere: into an
/// image shaders sample and copies alone write, with no copy unit, so a copy that does not ask for
/// the blocks finds none.
#[test]
fn the_format_query_alone_says_which_are_unpacked() {
    for (stem, samples) in PROFILES {
        let (_, profile) = profile(stem);
        for (format, direct, view) in [
            (PixelFormat::ASTC8x8LDR, samples, vk::Format::R8G8B8A8_UNORM),
            (PixelFormat::ASTC6x5SRGB, samples, vk::Format::R8G8B8A8_SRGB),
            (PixelFormat::ASTC4x2LDR, false, vk::Format::R8G8B8A8_UNORM),
            (PixelFormat::ASTC8x4SRGB, false, vk::Format::R8G8B8A8_SRGB),
            (PixelFormat::ETC2RGB8, samples, vk::Format::R8G8B8A8_UNORM),
            (
                PixelFormat::ETC2RGB8A1SRGB,
                samples,
                vk::Format::R8G8B8A8_SRGB,
            ),
            (PixelFormat::EACRGBA8, samples, vk::Format::R8G8B8A8_UNORM),
            (PixelFormat::EACR11Snorm, samples, vk::Format::R16_SNORM),
            (PixelFormat::EACRG11Unorm, samples, vk::Format::R16G16_UNORM),
        ] {
            let decode = Decode::of(format).expect("a decode");
            let read = TextureUsage::SHADER_READ;
            for (texture_type, asked) in [
                (TextureType::Type2D, read),
                (TextureType::Type2DArray, read),
                (TextureType::Cube, read),
                (TextureType::CubeArray, read),
                (TextureType::Type3D, read),
                (TextureType::Type2D, TextureUsage::RENDER_TARGET),
                (TextureType::Type2D, TextureUsage::PIXEL_FORMAT_VIEW),
            ] {
                // Metal makes no 3D texture of ETC2 or EAC.
                let etc = matches!(decode, Decode::Etc(..));
                if etc && texture_type == TextureType::Type3D {
                    continue;
                }
                let what = format!("{stem}: {format:?} {texture_type:?} {asked:?}");
                let mut d = descriptor(texture_type, format);
                d.usage = asked;
                let (_, usage) = checked(&d).expect("a texture");
                let form = form(&profile, &d, usage).unwrap_or_else(|e| panic!("{what}: {e}"));
                assert_eq!(form.unpacked.is_none(), direct, "{what}");
                if direct {
                    assert!(form.unit.is_some(), "{what}: no copy unit");
                    continue;
                }
                let how = form.unpacked.expect("its blocks are unpacked");
                assert_eq!(how.decode, decode, "{what}");
                // A 3D image takes no attachment usage, which would have its planes laid apart, nor
                // one of 16-bit channels, which not every device renders into.
                let volume = texture_type == TextureType::Type3D;
                let attached = form.own_usage() == vk::ImageUsageFlags::COLOR_ATTACHMENT;
                let rendered = !volume && decode.bytes();
                assert_eq!((how.volume, attached), (volume, rendered), "{what}");
                assert!(form.format == view, "{what}: its view's format");
                assert!(form.image_format() == view, "{what}: its image's");
                assert!(form.usage == super::usage(), "{what}: its usage");
                assert!(form.unit.is_none(), "{what}: a copy unit");
                assert!(
                    form.own_views(form.usage).is_none(),
                    "{what}: views of less"
                );
                let shaders = (form.read, form.sampled.is_some());
                assert_eq!(shaders, (asked == read, asked == read), "{what}: sampled");
                // Its sRGB twin is listed behind it, and for 16-bit channels nothing is.
                let first = listed(view).first().copied();
                assert!(
                    first == decode.bytes().then_some(view),
                    "{what}: its own format listed second"
                );
                // Its own blocks are no plain image's: every other source answers as before.
                refused(&what, format, form.unblocked(format));
            }
        }
    }
}

/// `answer` is the refusal of a texture of `format` that no Vulkan format holds, whose words the
/// consumers' logs show.
fn refused(what: &str, format: PixelFormat, answer: Result<Plan, Error>) {
    match answer {
        Err(Error::Unsupported(Gap::TextureFormat {
            pixel_format,
            cause: TextureFormatCause::Conversion,
        })) => assert_eq!(pixel_format, format, "{what}"),
        Err(other) => panic!("{what}: refused as {other:?}"),
        Ok(_) => panic!("{what}: made"),
    }
}

/// What the runtime does not unpack stays refused in the words it had: ASTC's half-float formats and
/// PVRTC, and a texture of blocks of a type Metal makes none in.
#[test]
fn what_is_not_unpacked_is_refused_as_before() {
    use PixelFormat as P;
    let read = TextureUsage::SHADER_READ;
    let (_, profile) = profile("nvidia-rtx50-linux");
    let flat = TextureType::Type2D;
    for (texture_type, format, usage) in [
        (flat, P::ASTC4x4HDR, read),
        (flat, P::ASTC12x12HDR, read),
        (flat, P::PVRTCRGBA4BPP, read),
        (TextureType::Type3D, P::ETC2RGB8, read),
        (TextureType::Type3D, P::EACR11Unorm, read),
        (TextureType::Type1D, P::ASTC8x8LDR, read),
        (TextureType::Type2DMultisample, P::ASTC4x4LDR, read),
    ] {
        let mut d = descriptor(texture_type, format);
        d.usage = usage;
        let what = format!("{format:?} {texture_type:?} {usage:?}");
        match checked(&d) {
            Ok((_, usage)) => refused(&what, format, form(&profile, &d, usage)),
            // Metal's own refusal comes first, as before.
            Err(error) => println!("{what}: {error}"),
        }
    }
}
