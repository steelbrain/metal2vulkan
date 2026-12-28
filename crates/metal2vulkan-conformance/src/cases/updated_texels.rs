//! Texels a threadgroup updates and reads again, of a texture an argument buffer holds.
//!
//! - `texels-updated-and-read-at-a-level`: each thread of a threadgroup of 16 writes a texel of its
//!   own, reads another thread's, updates one of five the group shares (`atomic_fetch_or`,
//!   `atomic_fetch_add`) or stores its neighbour's (`write`), and reads its own again, with
//!   `threadgroup_barrier(mem_flags::mem_texture)` between the four. The first level is named by a
//!   number the run finds, by the constant 0, or by one and then the other.
//!
//! Every value is a whole number and every order the barriers' own, so one answer is right.
//!
//! # Why this family is safe
//!
//! A command is one dispatch of 128 threads without a loop. Each texel a thread reaches lies in the
//! texture, by the fixture's `at`, and the texture is set and declared.

use crate::case::{Abort, ArgumentSlot};
use crate::compute_pass::{ComputeStep, PassResource, USAGE_READ, USAGE_WRITE};
use crate::scene::{Bench, Scene};
use crate::texture::{TextureRequest, Upload};
use crate::transcript::Element;
use metal2vulkan::metal::{PixelFormat, TextureType, TextureUsage};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![Scene::new("texels-updated-and-read-at-a-level", updated)]
}

const FIXTURE: &str = "forms/updated_texels";
const WIDTH: u32 = 16;
const HEIGHT: u32 = 8;
const LEVELS: u32 = 3;

fn updated(b: &mut Bench<'_>) {
    let rows = [
        ("tu_or", PixelFormat::R32Uint, 1),
        ("tu_or_first", PixelFormat::R32Uint, 1),
        ("tu_add_signed", PixelFormat::R32Sint, 1),
        ("tu_store_layers", PixelFormat::R32Uint, 2),
    ];
    for (entry, format, slices) in rows {
        b.row(entry, |b| {
            let zeros = vec![0; (4 * WIDTH * HEIGHT) as usize];
            let mut uploads = Vec::new();
            for (level, slice) in
                (0..LEVELS).flat_map(|level| (0..slices).map(move |slice| (level, slice)))
            {
                let [width, height] = [WIDTH >> level, HEIGHT >> level];
                uploads.push(Upload {
                    level,
                    slice,
                    origin: [0; 3],
                    size: [width, height, 1],
                    bytes: &zeros[..(4 * width * height) as usize],
                    row_pitch: 4 * width,
                    rows: height,
                    image_pitch: 0,
                });
            }
            let usage = TextureUsage::SHADER_READ
                | TextureUsage::SHADER_WRITE
                | TextureUsage::SHADER_ATOMIC;
            let mut request = TextureRequest::read_2d(format.as_raw(), WIDTH, HEIGHT)
                .levels(LEVELS)
                .used(usage)
                .loaded(&uploads);
            if slices > 1 {
                (request.texture_type, request.slices) = (TextureType::Type2DArray, slices);
            }
            let texture = b.texture(&request)?;
            let held = b.arguments(&[ArgumentSlot::Texture(texture)])?;
            let out = b.zeroed((8 * WIDTH * HEIGHT) as usize)?;
            let kernel = b.kernel(FIXTURE, entry)?;
            b.compute(&[
                ComputeStep::UseResources {
                    resources: vec![PassResource::Texture(texture)],
                    usage: USAGE_READ | USAGE_WRITE,
                },
                ComputeStep::Pipeline(kernel),
                ComputeStep::Buffer {
                    buffer: held,
                    offset: 0,
                    index: 0,
                },
                ComputeStep::Buffer {
                    buffer: out,
                    offset: 0,
                    index: 1,
                },
                ComputeStep::Bytes {
                    bytes: 0u32.to_le_bytes().to_vec(),
                    index: 2,
                },
                ComputeStep::DispatchThreads {
                    grid: [WIDTH * HEIGHT, 1, 1],
                    threads: [16, 1, 1],
                },
            ])?;
            let read = b.read(out, (8 * WIDTH * HEIGHT) as usize)?;
            b.shows("read", read, Element::U32, 2 * WIDTH);
            Ok::<_, Abort>(())
        });
    }
}
