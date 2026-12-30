//! Kernels drawn by lot that sample, gather, compare and read textures
//! (`scripts/drawn-programs/sampled_textures.py`).
//!
//! - `textures-sampled-by-lot`: fifteen kernels of eight steps, each over one to three of fourteen
//!   textures of every type but the multisampled ones, some as an array the kernel picks from. A step
//!   takes a texel's channels, four texels of a gather or a comparison with a depth, at a place up to
//!   a texture's width outside it, through a sampler of the encoder's or of the kernel's own text with
//!   any addressing mode on each axis, border colour, coordinate space, level filter and level clamp.
//! - `textures-sampled-by-lot-without-optimization`: the same of a library built without
//!   optimization.
//!
//! Filters are nearest and every place lies a quarter of a texel or more from where two texels meet,
//! so each word has one answer, which the script works out too.

use crate::allowance::Allowance;
use crate::degradation::Degradation;
use crate::replay::notice_allowance;
use crate::shader_programs::{answer, given, half_bits, Image, Row, ShaderPrograms, State};
use crate::texture::{TextureRequest, Upload};
use crate::transcript::Element::U32;
use metal2vulkan::metal::{PixelFormat, TextureType};

/// Every case of the family.
pub fn all() -> Vec<ShaderPrograms> {
    vec![
        ShaderPrograms {
            name: "textures-sampled-by-lot",
            rows: || rows("shader_programs/sampled_textures"),
            allowances: notices,
        },
        ShaderPrograms {
            name: "textures-sampled-by-lot-without-optimization",
            rows: || rows("shader_programs/sampled_textures_o0"),
            allowances: notices,
        },
    ]
}

/// What a device may answer otherwise and none of these words shows: a coordinate in texels lies well
/// inside one, a depth lies in `[0, 1]`, and no texture has a swizzle.
pub(super) fn notices() -> Vec<Allowance> {
    [
        Degradation::PixelSamplerScaling,
        Degradation::RestrictedDepthRange,
        Degradation::RestrictedDepthUpload,
        Degradation::SwizzledOpaqueBlackBorder,
    ]
    .map(|kind| notice_allowance(kind.code()))
    .into()
}

/// A texture of the script's table: its type, format, size, levels and array slices.
type Drawn = (TextureType, PixelFormat, [u32; 3], u32, u32);

const TEXTURES: [Drawn; 14] = [
    (
        TextureType::Type2D,
        PixelFormat::RGBA16Float,
        [8, 8, 1],
        4,
        1,
    ),
    (TextureType::Type2D, PixelFormat::R32Float, [7, 5, 1], 3, 1),
    (
        TextureType::Type2D,
        PixelFormat::RGBA16Uint,
        [16, 4, 1],
        3,
        1,
    ),
    (
        TextureType::Type2DArray,
        PixelFormat::RG16Float,
        [6, 6, 1],
        2,
        3,
    ),
    (
        TextureType::Type2DArray,
        PixelFormat::RGBA32Sint,
        [4, 8, 1],
        2,
        4,
    ),
    (
        TextureType::Type3D,
        PixelFormat::RGBA16Float,
        [4, 6, 5],
        2,
        1,
    ),
    (TextureType::Cube, PixelFormat::RGBA16Float, [8, 8, 1], 3, 1),
    (
        TextureType::CubeArray,
        PixelFormat::R32Uint,
        [4, 4, 1],
        2,
        2,
    ),
    (TextureType::Type1D, PixelFormat::R32Float, [9, 1, 1], 1, 1),
    (
        TextureType::Type1DArray,
        PixelFormat::RGBA16Float,
        [8, 1, 1],
        1,
        3,
    ),
    (
        TextureType::Type2D,
        PixelFormat::Depth32Float,
        [8, 6, 1],
        3,
        1,
    ),
    (
        TextureType::Type2DArray,
        PixelFormat::Depth32Float,
        [4, 4, 1],
        1,
        3,
    ),
    (
        TextureType::Cube,
        PixelFormat::Depth32Float,
        [8, 8, 1],
        2,
        1,
    ),
    (TextureType::Type2D, PixelFormat::RGBA8Uint, [5, 3, 1], 1, 1),
];

/// The channels of a texel of `format`, and one channel's bytes for the script's number.
fn coded(format: PixelFormat) -> (u32, fn(u32) -> Vec<u8>) {
    match format {
        PixelFormat::RGBA16Float => (4, |v| half_bits(v).to_le_bytes().to_vec()),
        PixelFormat::RG16Float => (2, |v| half_bits(v).to_le_bytes().to_vec()),
        PixelFormat::R32Float => (1, |v| (v as f32).to_le_bytes().to_vec()),
        PixelFormat::Depth32Float => (1, |v| (v as f32 / 4096.0).to_le_bytes().to_vec()),
        PixelFormat::RGBA16Uint => (4, |v| (v as u16).to_le_bytes().to_vec()),
        PixelFormat::RGBA8Uint => (4, |v| vec![v as u8]),
        PixelFormat::RGBA32Sint => (4, |v| match v as i32 {
            odd if odd & 1 == 1 => (-odd).to_le_bytes().to_vec(),
            even => even.to_le_bytes().to_vec(),
        }),
        _ => (1, |v| v.to_le_bytes().to_vec()),
    }
}

/// The bytes of slice `slice` of level `level` of texture `at`, whose sides are `size`.
fn texels(at: u32, level: u32, slice: u32, size: [u32; 3]) -> Vec<u8> {
    let (_, format, ..) = TEXTURES[at as usize];
    let (channels, bytes) = coded(format);
    let least = if format == PixelFormat::RGBA8Uint {
        251
    } else {
        2039
    };
    let mut all = Vec::new();
    for z in 0..size[2] {
        for y in 0..size[1] {
            for x in 0..size[0] {
                for c in 0..channels {
                    let place = x * 73 + y * 179 + z * 283 + x * y * 31;
                    let whole = place + slice * 419 + level * 547 + c * 911 + at * 101;
                    all.extend(bytes(1 + whole % least));
                }
            }
        }
    }
    all
}

/// Texture `at` of the table with its texels, made by `make`.
pub fn textured<T>(at: u32, make: impl FnOnce(&TextureRequest<'_>) -> T) -> T {
    let (texture_type, format, size, levels, slices) = TEXTURES[at as usize];
    let faces = match texture_type {
        TextureType::Cube | TextureType::CubeArray => 6,
        _ => 1,
    };
    let deep = texture_type == TextureType::Type3D;
    let (channels, bytes) = coded(format);
    let mut parts = Vec::new();
    for level in 0..levels {
        let side = size.map(|side| (side >> level).max(1));
        for slice in 0..slices * faces {
            parts.push((level, slice, side, texels(at, level, slice, side)));
        }
    }
    let pitch = |side: [u32; 3]| side[0] * channels * bytes(1).len() as u32;
    let uploads: Vec<Upload<'_>> = (parts.iter())
        .map(|&(level, slice, side, ref bytes)| Upload {
            level,
            slice,
            size: side,
            image_pitch: if deep { pitch(side) * side[1] } else { 0 },
            ..Upload::level_0([side[0], side[1]], pitch(side), side[1], bytes)
        })
        .collect();
    make(&TextureRequest {
        texture_type,
        size,
        levels,
        slices,
        uploads: &uploads,
        ..TextureRequest::read_2d(format.as_raw(), 1, 1)
    })
}

/// The kernels with the textures each takes, and the samplers.
type Sampled = (&'static [&'static str; 1], &'static [u32], &'static [u32]);

const SAMPLED: [Sampled; 15] = [
    (&["sampled_0"], &[9], &[0]),
    (&["sampled_1"], &[3, 0, 1], &[]),
    (&["sampled_2"], &[13, 2], &[]),
    (&["sampled_3"], &[3, 6], &[]),
    (&["sampled_4"], &[13, 4], &[]),
    (&["sampled_5"], &[2, 13, 8, 8], &[0, 1]),
    (&["sampled_6"], &[13, 12], &[]),
    (&["sampled_7"], &[4, 11, 6], &[0]),
    (&["sampled_8"], &[11, 0, 1, 4], &[]),
    (&["sampled_9"], &[2, 12, 9], &[]),
    (&["sampled_10"], &[2, 13, 9], &[1]),
    (&["sampled_11"], &[2, 13], &[0]),
    (&["sampled_12"], &[3], &[0]),
    (&["sampled_13"], &[0, 11, 1, 0], &[0]),
    (&["sampled_14"], &[3], &[0, 1]),
];

/// The words the kernels read through buffer 1.
pub(super) const GIVEN: [u32; 8] = [7, 1, 0x10, 3, 0x8000_0001, 12, 0xFFFF, 5];
/// The threads of a kernel, and the words each writes.
const THREADS: u32 = 32;
const WORDS: u32 = 8;

fn rows(fixture: &'static str) -> Vec<Row> {
    let row = |(entries, textures, samplers): &Sampled| {
        Row::new(entries[0], fixture, *entries, THREADS)
            .buffers([answer(0, (THREADS * WORDS) as usize, U32), given(1, GIVEN)])
            .textures((0..).zip(textures.iter().map(|&at| Image::Lot(at))))
            .samplers((samplers.iter()).map(|&at| (at, [State::Repeat, State::Clamp][at as usize])))
    };
    SAMPLED.iter().map(row).collect()
}
