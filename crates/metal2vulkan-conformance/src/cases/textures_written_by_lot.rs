//! Kernels drawn by lot that write, read back and count in storage textures
//! (`scripts/drawn-programs/written_textures.py`).
//!
//! - `textures-written-by-lot`: twenty-four pairs of kernels, each over one to six of twenty-three
//!   textures of every type a kernel writes, texture buffers and levels among them, in nineteen formats,
//!   in slots, in arrays of two and in an argument buffer. The first kernel's threads write texels of
//!   their own, read them again behind a fence, read the ones their group's other threads wrote behind
//!   a barrier, and join numbers in them by the texture atomics, at a level the text names or the run
//!   picks. The second reads every texel of every level and hashes them.
//! - `textures-written-by-lot-without-optimization`: the same of a library built without
//!   optimization.
//!
//! Every number written is one its format holds exactly, a texel belongs to one thread, and a barrier
//! stands between any two threads' turns at one, so each word has one answer, which the script works
//! out too.
//!
//! # Why this family is safe
//!
//! Every loop has its bound in the text, which the script holds each module to, and every texel written
//! or read lies in its texture.

use crate::case::{Failure, Handle, Side};
use crate::shader_programs::{answer, given, Buffer, Image, Row, ShaderPrograms, Word};
use crate::texture::{TextureRequest, Upload};
use crate::transcript::Element::U32;
use metal2vulkan::metal::{PixelFormat, TextureType, TextureUsage};

/// Every case of the family.
pub fn all() -> Vec<ShaderPrograms> {
    vec![
        ShaderPrograms {
            name: "textures-written-by-lot",
            rows: || rows("shader_programs/written_textures"),
            allowances: Vec::new,
        },
        ShaderPrograms {
            name: "textures-written-by-lot-without-optimization",
            rows: || rows("shader_programs/written_textures_o0"),
            allowances: Vec::new,
        },
    ]
}

/// A texture of the script's table: its type, format, size, levels and array slices.
type Written = (TextureType, PixelFormat, [u32; 3], u32, u32);

const TEXTURES: [Written; 23] = [
    (TextureType::Type2D, PixelFormat::R32Uint, [16, 8, 1], 3, 1),
    (
        TextureType::Type2D,
        PixelFormat::RGBA8Unorm,
        [16, 12, 1],
        2,
        1,
    ),
    (
        TextureType::Type2D,
        PixelFormat::RGBA16Float,
        [9, 8, 1],
        1,
        1,
    ),
    (
        TextureType::Type2DArray,
        PixelFormat::RGBA32Sint,
        [8, 8, 1],
        2,
        3,
    ),
    (
        TextureType::Type2DArray,
        PixelFormat::R8Uint,
        [8, 4, 1],
        1,
        4,
    ),
    (
        TextureType::Type3D,
        PixelFormat::RGBA16Uint,
        [8, 6, 5],
        2,
        1,
    ),
    (TextureType::Type3D, PixelFormat::R32Sint, [8, 8, 4], 2, 1),
    (
        TextureType::Type1D,
        PixelFormat::R32Float,
        [128, 1, 1],
        1,
        1,
    ),
    (
        TextureType::Type1DArray,
        PixelFormat::RGBA8Snorm,
        [64, 1, 1],
        1,
        3,
    ),
    (
        TextureType::TextureBuffer,
        PixelFormat::R32Uint,
        [256, 1, 1],
        1,
        1,
    ),
    (
        TextureType::TextureBuffer,
        PixelFormat::RGBA16Float,
        [128, 1, 1],
        1,
        1,
    ),
    (TextureType::Cube, PixelFormat::RGBA8Uint, [8, 8, 1], 2, 1),
    (
        TextureType::CubeArray,
        PixelFormat::R16Float,
        [4, 4, 1],
        1,
        2,
    ),
    (
        TextureType::Type2D,
        PixelFormat::RG11B10Float,
        [12, 10, 1],
        1,
        1,
    ),
    (
        TextureType::Type2D,
        PixelFormat::RGB10A2Unorm,
        [12, 10, 1],
        2,
        1,
    ),
    (
        TextureType::Type2D,
        PixelFormat::BGRA8Unorm,
        [10, 9, 1],
        1,
        1,
    ),
    (TextureType::Type2D, PixelFormat::RG16Unorm, [8, 9, 1], 1, 1),
    (
        TextureType::Type2DArray,
        PixelFormat::R32Uint,
        [8, 8, 1],
        1,
        3,
    ),
    (TextureType::Type2D, PixelFormat::RG32Uint, [8, 8, 1], 1, 1),
    (TextureType::Type2D, PixelFormat::R16Sint, [16, 8, 1], 2, 1),
    (
        TextureType::Type2D,
        PixelFormat::RGBA32Float,
        [8, 8, 1],
        1,
        1,
    ),
    (
        TextureType::Type2D,
        PixelFormat::RGB10A2Uint,
        [12, 8, 1],
        1,
        1,
    ),
    (
        TextureType::Type1DArray,
        PixelFormat::R32Uint,
        [32, 1, 1],
        1,
        4,
    ),
];

/// The bytes of a texel of `format`.
fn texel(format: PixelFormat) -> u32 {
    match format {
        PixelFormat::R8Uint => 1,
        PixelFormat::R16Sint | PixelFormat::R16Float => 2,
        PixelFormat::RGBA16Uint | PixelFormat::RGBA16Float | PixelFormat::RG32Uint => 8,
        PixelFormat::RGBA32Sint | PixelFormat::RGBA32Float => 16,
        _ => 4,
    }
}

/// Texture `at` of the table with zeros in every texel, made by `side`.
pub fn stored(side: &mut dyn Side, at: u32) -> Result<Handle, Failure> {
    let (texture_type, format, size, levels, slices) = TEXTURES[at as usize];
    let usage = TextureUsage::SHADER_READ.union(TextureUsage::SHADER_WRITE);
    let usage = match format {
        PixelFormat::R32Uint | PixelFormat::R32Sint => usage.union(TextureUsage::SHADER_ATOMIC),
        _ => usage,
    };
    let texel = texel(format);
    let zeros = vec![0; (size[0] * size[1] * size[2] * texel) as usize];
    if texture_type == TextureType::TextureBuffer {
        let bytes = zeros.len() as u64;
        let buffer = side.buffer(&zeros)?;
        let request = TextureRequest::texel_buffer(format.as_raw(), size[0], buffer, 0, bytes);
        return side.texture(&request.used(usage));
    }
    let faces = match texture_type {
        TextureType::Cube | TextureType::CubeArray => 6,
        _ => 1,
    };
    let mut uploads = Vec::new();
    for level in 0..levels {
        let [x, y, z] = size.map(|side| (side >> level).max(1));
        let (row, image) = (x * texel, x * texel * y);
        for slice in 0..slices * faces {
            uploads.push(Upload {
                level,
                slice,
                size: [x, y, z],
                image_pitch: match texture_type {
                    TextureType::Type3D => image,
                    _ => 0,
                },
                ..Upload::level_0([x, y], row, y, &zeros[..(image * z) as usize])
            });
        }
    }
    side.texture(&TextureRequest {
        texture_type,
        size,
        levels,
        slices,
        usage,
        uploads: &uploads,
        ..TextureRequest::read_2d(format.as_raw(), 1, 1)
    })
}

/// The kernels of a pair, and the textures of its slots and of its argument buffer.
type Pair = (&'static [&'static str; 2], &'static [u32], &'static [u32]);

const PAIRS: [Pair; 24] = [
    (&["written_0", "written_0_seen"], &[18, 21], &[15]),
    (&["written_1", "written_1_seen"], &[20, 1, 21, 9], &[18]),
    (&["written_2", "written_2_seen"], &[5, 12, 15, 13], &[]),
    (&["written_3", "written_3_seen"], &[17, 16, 14, 15], &[]),
    (&["written_4", "written_4_seen"], &[0], &[2]),
    (&["written_5", "written_5_seen"], &[15, 16, 8, 17], &[]),
    (&["written_6", "written_6_seen"], &[18, 21], &[]),
    (&["written_7", "written_7_seen"], &[], &[8, 10]),
    (&["written_8", "written_8_seen"], &[14, 13, 10], &[]),
    (&["written_9", "written_9_seen"], &[4, 22, 17], &[6]),
    (&["written_10", "written_10_seen"], &[5], &[]),
    (&["written_11", "written_11_seen"], &[1, 2, 9], &[]),
    (&["written_12", "written_12_seen"], &[5, 0, 9], &[]),
    (&["written_13", "written_13_seen"], &[2, 7], &[]),
    (&["written_14", "written_14_seen"], &[11, 14, 16, 13], &[9]),
    (&["written_15", "written_15_seen"], &[21, 14, 13], &[]),
    (&["written_16", "written_16_seen"], &[8], &[17, 4, 6]),
    (&["written_17", "written_17_seen"], &[2, 22], &[]),
    (&["written_18", "written_18_seen"], &[12], &[16, 13]),
    (&["written_19", "written_19_seen"], &[9, 3, 0, 6], &[]),
    (&["written_20", "written_20_seen"], &[21, 11, 18, 4], &[]),
    (&["written_21", "written_21_seen"], &[11], &[13, 14, 16]),
    (&["written_22", "written_22_seen"], &[0, 3, 19], &[2]),
    (&["written_23", "written_23_seen"], &[], &[20]),
];

/// The words the kernels read through buffer 1.
const GIVEN: [u32; 8] = [7, 1, 0x10, 3, 0x8000_0001, 12, 0xFFFF, 5];
/// The threads of a kernel and of its threadgroups, and the words each writes: the first kernel's, and
/// one a texture argument of the second's.
const THREADS: u32 = 64;
const GROUP: u32 = 16;
const WORDS: u32 = 8 + 4;

fn rows(fixture: &'static str) -> Vec<Row> {
    let row = |(entries, slots, held): &Pair| {
        let mut buffers = vec![answer(0, (THREADS * WORDS) as usize, U32), given(1, GIVEN)];
        if !held.is_empty() {
            let words: Vec<_> = (held.iter().map(|&at| Word::Texture(Image::Stored(at)))).collect();
            buffers.push(Buffer::argument(words).at(2, 0));
        }
        Row::new(entries[0], fixture, *entries, THREADS)
            .over([THREADS, 1, 1], [GROUP, 1, 1])
            .buffers(buffers)
            .textures((0..).zip(slots.iter().map(|&at| Image::Stored(at))))
    };
    PAIRS.iter().map(row).collect()
}
