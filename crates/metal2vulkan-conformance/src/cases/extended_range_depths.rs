//! Textures of extended range with a third coordinate.
//!
//! - `an-extended-array-sampled-at-a-slice`: an array of three slices of a format whose sampler has
//!   to decode a texel before it filters, sampled by a kernel inside a footprint, between texels
//!   and past the edges, clamped and repeated.
//! - `an-extended-volume-written-and-read`: a 3D texture of a two-plane format, one slice written by
//!   a kernel, then every texel read and sampled and its size asked.
//!
//! # Why this family is safe
//!
//! Dispatches of one thread a texel or a point, over textures of 8 by 4 texels.

use crate::compute_pass::ComputeStep;
use crate::degradation::Degradation;
use crate::scene::{Bench, Scene};
use crate::texture::{TextureRequest, Upload};
use crate::transcript::Element;
use metal2vulkan::metal::{PixelFormat, TextureType, TextureUsage};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("an-extended-array-sampled-at-a-slice", sampled)
            .announcing(&[Degradation::PixelSamplerScaling]),
        Scene::new("an-extended-volume-written-and-read", volume),
    ]
}

const FIXTURE: &str = "shader_programs/extended_depths";
const SIZE: [u32; 2] = [8, 4];
const TEXELS: usize = (SIZE[0] * SIZE[1]) as usize;
const SLICES: u32 = 3;
/// The volume's depth, which Metal does not answer: it answers a quarter of the width.
const DEPTH: u32 = 3;
/// Points: a texel's centre, between two texels, between four, past each edge, and each slice.
#[rustfmt::skip]
const POINTS: [f32; 32] = [
    0.3125, 0.375, 0.0, 0.0,   0.375, 0.375, 1.0, 0.0,
    0.5, 0.5, 2.0, 0.0,        0.0, 0.625, 1.0, 0.0,
    1.0, 1.0, 0.0, 0.0,        -0.125, 0.25, 2.0, 0.0,
    1.25, 0.75, 1.0, 0.0,      0.9375, 0.875, 2.0, 0.0,
];

fn sampled(b: &mut Bench<'_>) {
    for (name, format) in [
        ("bgr10-xr-srgb", PixelFormat::BGR10XRSRGB),
        ("bgr10-xr", PixelFormat::BGR10XR),
    ] {
        b.row(name, |b| {
            // A component of ten bits holds `510 x + 384`: 0 and 1 by turns, red, green and blue
            // apart.
            let slices: Vec<Vec<u8>> = (0..SLICES)
                .map(|slice| {
                    (0..SIZE[0] * SIZE[1])
                        .flat_map(|at| {
                            let bits = at % SIZE[0] + 3 * (at / SIZE[0]) + slice;
                            let code = |bit: u32| 384 + 510 * ((bits >> bit) & 1);
                            (code(0) | code(1) << 10 | code(2) << 20).to_le_bytes()
                        })
                        .collect()
                })
                .collect();
            let uploads: Vec<Upload<'_>> = (0..)
                .zip(&slices)
                .map(|(slice, bytes)| Upload {
                    slice,
                    ..Upload::level_0(SIZE, 4 * SIZE[0], SIZE[1], bytes)
                })
                .collect();
            let texture = b.texture(&TextureRequest {
                texture_type: TextureType::Type2DArray,
                slices: SLICES,
                uploads: &uploads,
                ..TextureRequest::read_2d(format.as_raw(), SIZE[0], SIZE[1])
            })?;
            let points = POINTS.len() / 4;
            let at = b.floats(&POINTS)?;
            let out = b.zeroed(3 * points * 16)?;
            let pipeline = b.kernel(FIXTURE, "ed_array")?;
            b.compute(&[
                ComputeStep::Pipeline(pipeline),
                ComputeStep::Texture { texture, index: 0 },
                bound(at, 0),
                bound(out, 1),
                ComputeStep::DispatchThreads {
                    grid: [points as u32, 1, 1],
                    threads: [8, 1, 1],
                },
            ])?;
            let read = b.read(out, 3 * points * 16)?;
            for (name, part) in ["clamped", "repeated", "nearest"]
                .iter()
                .zip(read.chunks(points * 16))
            {
                b.shows(name, part.to_vec(), Element::F32, 4);
            }
            Ok(())
        });
    }
}

/// `buffer` bound at `index`, from its start.
fn bound(buffer: crate::case::Handle, index: u32) -> ComputeStep {
    ComputeStep::Buffer {
        buffer,
        offset: 0,
        index,
    }
}

fn volume(b: &mut Bench<'_>) {
    for (name, format) in [
        ("rgb10a8-2p-xr10", PixelFormat::RGB10A82PXR10),
        ("rgb10a8-2p-xr10-srgb", PixelFormat::RGB10A82PXR10SRGB),
    ] {
        b.row(name, |b| {
            let texture = b.texture(&TextureRequest {
                texture_type: TextureType::Type3D,
                size: [SIZE[0], SIZE[1], DEPTH],
                usage: TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE,
                ..TextureRequest::read_2d(format.as_raw(), SIZE[0], SIZE[1])
            })?;
            let write = b.kernel(FIXTURE, "ed_write")?;
            let read = b.kernel(FIXTURE, "ed_read")?;
            let slice = b.words(&[0])?;
            let length = 2 * DEPTH as usize * TEXELS * 16;
            let out = b.zeroed(length)?;
            let size = b.zeroed(16)?;
            let grid = |depth| ComputeStep::DispatchThreads {
                grid: [SIZE[0], SIZE[1], depth],
                threads: [8, 4, 1],
            };
            b.compute(&[
                ComputeStep::Texture { texture, index: 0 },
                ComputeStep::Pipeline(write),
                bound(slice, 0),
                grid(1),
                ComputeStep::Pipeline(read),
                bound(out, 0),
                bound(size, 1),
                grid(DEPTH),
            ])?;
            let texels = b.read(out, length)?;
            b.shows("texels", texels, Element::F32, 8);
            let asked = b.read(size, 16)?;
            b.shows("size", asked, Element::U32, 4);
            Ok(())
        });
    }
}
