//! What a kernel's `read` of a cube and of a cube array answers by face, cube and level, inside the
//! texture and outside it.
//!
//! - `cube-reads-by-face`: every texel of every face and level of a cube of four floats, of four
//!   words, of a depth, and of eight-bit sRGB codes, the last beside the reads just outside.
//! - `cube-array-reads-by-face`: the same of two cubes of one signed word and of a depth.
//!
//! Each row's reads are every texel of the texture and then the ones outside it: one past the
//! level's side on each axis, the seventh face, the cube past the last, the level past the last, and
//! the largest word in each operand.
//!
//! The runtime reads a cube by a sample at the texel's centre, since Vulkan fetches from no cube, so
//! a face's axes, a level's extent and the texel outside are its own work.
//!
//! # Why this family is safe
//!
//! Each command is a dispatch of a thread a read, over cubes of 4 by 4 texels. A read outside the
//! texture is Metal's texel outside, which no page stands behind.

use crate::case::Abort;
use crate::degradation::Degradation;
use crate::render::{Dispatch, RenderWork};
use crate::scene::{Bench, Scene};
use crate::texture::{TextureRequest, Upload};
use crate::transcript::Element;
use metal2vulkan::metal::{PixelFormat, TextureType};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("cube-reads-by-face", cubes).announcing(DEPTHS),
        Scene::new("cube-array-reads-by-face", cube_arrays).announcing(DEPTHS),
    ]
}

/// The note of every upload into a 32-bit float depth. Each depth here lies from 0 to 1, which it
/// leaves as it is.
const DEPTHS: &[Degradation] = &[Degradation::RestrictedDepthUpload];

const FIXTURE: &str = "engine/cube_face_reads";
/// A face's side at level 0.
const SIDE: u32 = 4;
const FACES: u32 = 6;

/// One texture and the kernel that reads it.
struct Read {
    row: &'static str,
    entry: &'static str,
    format: PixelFormat,
    /// The bytes of the texel numbered so, a number no two texels of the texture share.
    texel: fn(u32) -> Vec<u8>,
    levels: u32,
    /// The cubes of an array, or `None` for a cube.
    cubes: Option<u32>,
    /// The type of the four words a read stores.
    element: Element,
}

fn words(words: [u32; 4]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn floats(number: u32) -> Vec<u8> {
    let of = |channel: u32| (number as f32 + channel as f32 * 0.25).to_bits();
    words([of(0), of(1), of(2), of(3)])
}

/// A depth of `[0, 1)` with an exact code.
fn depth(number: u32) -> Vec<u8> {
    ((number + 1) as f32 / 512.0).to_le_bytes().to_vec()
}

fn cubes(b: &mut Bench<'_>) {
    let cube = |row, entry, format, texel, element| Read {
        row,
        entry,
        format,
        texel,
        levels: 3,
        cubes: None,
        element,
    };
    for read in [
        cube(
            "floats",
            "cfr_float",
            PixelFormat::RGBA32Float,
            floats,
            Element::F32,
        ),
        cube(
            "words",
            "cfr_uint",
            PixelFormat::RGBA32Uint,
            |number| words([number, number << 8, number << 16, !number]),
            Element::U32,
        ),
        cube(
            "depths",
            "cfr_depth",
            PixelFormat::Depth32Float,
            depth,
            Element::F32,
        ),
        // Codes 0 and 255 alone, which decode exactly.
        cube(
            "srgb",
            "cfr_float",
            PixelFormat::RGBA8UnormSRGB,
            |number| {
                (0..4)
                    .map(|bit| ((number >> bit) as u8 & 1) * 255)
                    .collect()
            },
            Element::F32,
        ),
    ] {
        b.row(read.row, |b| reads(b, &read));
    }
}

fn cube_arrays(b: &mut Bench<'_>) {
    for read in [
        Read {
            row: "words",
            entry: "cfr_int_array",
            format: PixelFormat::R32Sint,
            texel: |number| (number as i32 * -3 - 1).to_le_bytes().to_vec(),
            levels: 2,
            cubes: Some(2),
            element: Element::I32,
        },
        Read {
            row: "depths",
            entry: "cfr_depth_array",
            format: PixelFormat::Depth32Float,
            texel: depth,
            levels: 2,
            cubes: Some(2),
            element: Element::F32,
        },
    ] {
        b.row(read.row, |b| reads(b, &read));
    }
}

/// The reads of `levels` levels of `cubes` cubes: x, y, face, level and cube.
fn places(levels: u32, cubes: u32) -> Vec<[u32; 5]> {
    let mut places = Vec::new();
    for level in 0..levels {
        let side = SIDE >> level;
        for (cube, face) in (0..cubes).flat_map(|cube| (0..FACES).map(move |face| (cube, face))) {
            for y in 0..side {
                places.extend((0..side).map(|x| [x, y, face, level, cube]));
            }
        }
    }
    for level in 0..levels {
        let side = SIDE >> level;
        places.extend([[side, 0, 1, level, 0], [0, side, 2, level, 0]]);
    }
    places.extend([[1, 1, FACES, 0, 0], [0, 0, 3, levels, 0]]);
    for operand in 0..4 {
        let mut place = [1, 1, 1, 0, 0];
        place[operand] = u32::MAX;
        places.push(place);
    }
    if cubes > 1 {
        places.extend([[1, 1, 1, 0, cubes], [1, 1, 1, 0, u32::MAX]]);
    }
    places
}

fn reads(b: &mut Bench<'_>, read: &Read) -> Result<(), Abort> {
    let cubes = read.cubes.unwrap_or(1);
    let mut number = 0;
    let mut held = Vec::new();
    for level in 0..read.levels {
        let side = SIDE >> level;
        for slice in 0..FACES * cubes {
            let texels = (number..number + side * side).flat_map(read.texel);
            held.push((level, slice, side, texels.collect::<Vec<u8>>()));
            number += side * side;
        }
    }
    let uploads: Vec<Upload<'_>> = (held.iter())
        .map(|(level, slice, side, bytes)| Upload {
            level: *level,
            slice: *slice,
            ..Upload::level_0([*side, *side], bytes.len() as u32 / side, *side, bytes)
        })
        .collect();
    let texture = b.texture(&TextureRequest {
        texture_type: match read.cubes {
            Some(_) => TextureType::CubeArray,
            None => TextureType::Cube,
        },
        levels: read.levels,
        slices: cubes,
        uploads: &uploads,
        ..TextureRequest::read_2d(read.format.as_raw(), SIDE, SIDE)
    })?;
    let places = places(read.levels, cubes);
    let operands: Vec<u32> = (places.iter())
        .flat_map(|&[x, y, face, level, cube]| [x, y, face, level, cube, 0, 0, 0])
        .collect();
    let at = b.words(&operands)?;
    let length = places.len() * 16;
    let into = b.zeroed(length)?;
    let pipeline = b.kernel(FIXTURE, read.entry)?;
    b.render(&[RenderWork::Dispatch(Dispatch {
        pipeline,
        buffers: vec![(at, 0), (into, 0)],
        textures: vec![texture],
        grid: [places.len() as u32, 1, 1],
        threads: [1, 1, 1],
    })])?;
    let texels = b.read(into, length)?;
    b.shows("reads", texels, read.element, 4);
    Ok(())
}
