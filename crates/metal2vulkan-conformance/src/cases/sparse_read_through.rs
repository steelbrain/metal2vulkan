//! `sparse-read-through`: what Metal 4.1's `sparse_read(sampler s, coord, offset, lod)` answers
//! through a sampler of a texture that is not sparse: each read's colour, and its residency
//! (`sparse_color::resident()`).
//!
//! The kernel is the owned fixture `a2_sparse_read_through`. Thread `i` reads a 4 × 4
//! `RGBA32Float` texture of two levels at [`POSITIONS`]`[i]` (x, y, then the level) through four
//! constexpr samplers, `clamp_to_edge`, `clamp_to_zero`, `clamp_to_border` (opaque white) and
//! `repeat`, and stores the four colours' words, then the four residencies (1 for resident). The
//! positions lie inside the texture, one and several texels past each edge, at level 1 (which a
//! sampler without a mip filter reads as level 0), and at levels past the texture's last.
//!
//! Our own probe of this kernel on the Apple M3 Max (macOS 27.0.1), plain and under Metal's
//! validation layer (which reported nothing), read every residency as resident, at every position
//! and through every sampler, with the colours of a read through a sampler (the conformance family
//! `read_through`): the edge texel through `clamp_to_edge` and `repeat`, the border texel through
//! `clamp_to_zero` and `clamp_to_border`, zero in every lane at a level past the last. The runtime
//! answers resident, a constant, so the recording, which is the M3 Max's, holds it to that answer.
//!
//! One compute pass of [`THREADS`] threads, no loop, and every coordinate outside the texture is
//! the sampler's to address: nothing here can fault a GPU.

use crate::case::{call, made, Abort, Bindings, Case, Failure, Input, MetalSource, Side};
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::texture::{TextureRequest, Upload};
use crate::transcript::{ByteLayout, Digest, Element, Gaps, Node, Observed, Region, Sites};
use metal2vulkan::metal::PixelFormat;

/// The fixture the kernel lives in, and the kernel.
const FIXTURE: &str = "a2_sparse_read_through";

/// The texture's width and height at level 0.
const SIDE: u32 = 4;

/// The texture's levels.
const LEVELS: u32 = 2;

/// Each thread's position: x, y, the level, and a word the kernel does not read.
pub const POSITIONS: [[i32; 4]; 12] = [
    [1, 2, 0, 0],
    [3, 3, 0, 0],
    [4, 1, 0, 0],
    [-1, 2, 0, 0],
    [2, -1, 0, 0],
    [7, 9, 0, 0],
    [-6, -5, 0, 0],
    [1, 1, 1, 0],
    [3, 0, 1, 0],
    [5, 5, 1, 0],
    [0, 0, 2, 0],
    [2, 1, 5, 0],
];

/// The threads: one a position.
pub const THREADS: u32 = POSITIONS.len() as u32;

/// The bytes a thread stores: five `uint4`s.
const STORED: u32 = 80;

/// The byte every output word holds before the dispatch.
const BLANK: u8 = 0xab;

/// The texel at `(x, y)` of `level`: distinct within and between the levels, and exact in
/// `float`.
pub fn texel(level: u32, x: u32, y: u32) -> [f32; 4] {
    let (x, y) = (x as f32, y as f32);
    match level {
        0 => [x + 0.25, y + 0.5, (x + 4.0 * y) / 16.0, 1.0],
        _ => [x + 10.25, y + 10.5, 0.75, 0.5],
    }
}

/// Each level's bytes, row by row.
fn levels() -> Vec<Vec<u8>> {
    (0..LEVELS)
        .map(|level| {
            let side = SIDE >> level;
            (0..side)
                .flat_map(|y| (0..side).map(move |x| (x, y)))
                .flat_map(|(x, y)| texel(level, x, y))
                .flat_map(f32::to_le_bytes)
                .collect()
        })
        .collect()
}

/// The uploads of `levels`' bytes, one a level.
fn uploads(levels: &[Vec<u8>]) -> Vec<Upload<'_>> {
    (0..LEVELS)
        .zip(levels)
        .map(|(level, bytes)| {
            let side = SIDE >> level;
            Upload {
                level,
                ..Upload::level_0([side, side], side * 16, side, bytes)
            }
        })
        .collect()
}

/// The texture of `uploads`.
fn request<'a>(uploads: &'a [Upload<'a>]) -> TextureRequest<'a> {
    TextureRequest::read_2d(PixelFormat::RGBA32Float.as_raw(), SIDE, SIDE)
        .levels(LEVELS)
        .loaded(uploads)
}

/// Buffer 0: each thread's position, four `int`s.
fn positions() -> Vec<u8> {
    POSITIONS
        .iter()
        .flatten()
        .flat_map(|word| word.to_le_bytes())
        .collect()
}

/// The layout the stored words compare under: one row a thread.
fn stored_layout() -> ByteLayout {
    let length = THREADS * STORED;
    ByteLayout {
        region: Region::Buffer {
            offset: 0,
            length: u64::from(length),
        },
        element: Element::U32,
        row_offset: 0,
        row_elements: STORED / 4,
        row_pitch: STORED,
        rows: THREADS,
        image_pitch: length,
        images: 1,
        gaps: Gaps::Ignored,
    }
}

/// The case.
pub struct SparseReadThrough;

impl Case for SparseReadThrough {
    fn name(&self) -> &'static str {
        "sparse-read-through"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<crate::allowance::Allowance> {
        // One declaration, which loosens no value: the kernel writes `out[5 * i + k]` for five
        // `k`, stores the translator does not find disjoint between two threads of one
        // SIMD-group, so the runtime's pipeline notes SIMD-group access pairs on every device
        // (`crate::replay::simdgroup_access_order_notice`; measured through the rt side on
        // lavapipe). Each thread writes slots of its own, so the note moves no value.
        vec![crate::replay::simdgroup_access_order_notice()]
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let fixture = Fixture {
            name: FIXTURE,
            entry: FIXTURE,
        };
        let mut shaders = Vec::new();
        for extension in [RUNTIME_TEXT, METAL_TEXT] {
            shaders.push(ShaderRef {
                fixture: format!("{FIXTURE}{extension}"),
                entry: FIXTURE.to_owned(),
                source_sha256: crate::sha256_hex(fixture.text(extension)?.as_bytes()),
            });
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let fixture = Fixture::new(FIXTURE);
        let levels = levels();
        Ok(vec![
            Input {
                name: "air".to_owned(),
                digest: Digest::sha256(fixture.text(RUNTIME_TEXT)?.as_bytes()),
            },
            Input {
                name: "air-typed".to_owned(),
                digest: Digest::sha256(fixture.text(METAL_TEXT)?.as_bytes()),
            },
            Input::bytes("texture", &request(&uploads(&levels)).words()),
            Input::bytes("positions", &positions()),
        ])
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let loaded = Fixture::new(FIXTURE).loaded().map_err(|why| Abort {
            at: "library".to_owned(),
            failure: Failure::named("FixtureNotRead", why),
        })?;
        let library = made(sites, "library", side.library(&loaded.source()))?;
        let pipeline = made(sites, "pipeline", side.compute_pipeline(library, FIXTURE))?;
        let levels = levels();
        let uploads = uploads(&levels);
        let texture = made(sites, "texture", side.texture(&request(&uploads)))?;
        let positions = made(sites, "buffer/positions", side.buffer(&positions()))?;
        let blank = vec![BLANK; (THREADS * STORED) as usize];
        let out = made(sites, "buffer/out", side.buffer(&blank))?;
        let command_buffer = made(
            sites,
            "dispatch",
            side.dispatch_threads(
                pipeline,
                &Bindings::new(&[texture], &[positions, out]),
                &[],
                [THREADS, 1, 1],
                [THREADS, 1, 1],
            ),
        )?;
        call(sites, "status", side.wait(command_buffer), Clone::clone)?;
        let stored = call(
            sites,
            "read-back",
            side.read_buffer(out, 0, blank.len()),
            |_| crate::transcript::Value::Absent,
        )?;
        sites.push(Node::leaf(
            "stored",
            Observed::bytes(stored, stored_layout()),
        ));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// Every texel of the two levels is distinct, so a read of the wrong texel or the wrong level
    /// shows as a value, and the uploads hold each level whole.
    #[test]
    fn every_texel_is_distinct() {
        let mut seen = BTreeSet::new();
        for level in 0..LEVELS {
            let side = SIDE >> level;
            for y in 0..side {
                for x in 0..side {
                    let bits = texel(level, x, y).map(f32::to_bits);
                    assert!(seen.insert(bits), "{level} ({x}, {y})");
                }
            }
        }
        let levels = levels();
        for upload in uploads(&levels) {
            assert_eq!(
                upload.bytes.len(),
                upload.needed(),
                "level {}",
                upload.level
            );
        }
    }
}
