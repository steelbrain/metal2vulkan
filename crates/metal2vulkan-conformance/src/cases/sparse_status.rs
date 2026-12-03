//! `sparse-status-plain`: what `sparse_sample`, `sparse_gather` and `sparse_read` answer over a
//! texture that is not sparse: each one's colour, and its residency (`sparse_color::resident()`).
//!
//! The kernel is the owned fixture `a2_sparse_status`. Thread `i` of [`THREADS`] takes texel
//! `(i & 3, i >> 2)` of two 4 × 4 `RGBA32Float` textures: it samples the first at the texel's
//! centre through a constexpr nearest, clamp-to-edge sampler at level 0, gathers the first's red
//! channel there, and reads the second at the texel. It stores the three colours' words, then the
//! three residencies (1 for resident) and a tag word, `0xA2`.
//!
//! Metal's answer over a texture that is not sparse is not the same on every Mac. Our own probe of
//! this kernel, plain and under Metal's validation layer (which reported nothing), read every
//! residency as resident on the Apple M3 Max (macOS 27.0.1) and on the AMD Radeon Pro 5300M (macOS
//! 26.7.1), and as not resident on the Intel UHD Graphics 630 of the same MacBook (macOS 26.7.1),
//! with the same colours on all three. Both answers are Metal's. The runtime answers resident, the
//! M3 Max's and the 5300M's, so the recording, which is the M3 Max's, holds it to that answer, and
//! the colours compare on every venue.
//!
//! One compute pass of [`THREADS`] threads, no loop, and every coordinate inside the textures:
//! nothing here can fault a GPU.

use crate::case::{call, made, Abort, Bindings, Case, Failure, Input, MetalSource, Side};
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::texture::{TextureRequest, Upload};
use crate::transcript::{ByteLayout, Digest, Element, Gaps, Node, Observed, Region, Sites};
use metal2vulkan::metal::PixelFormat;

/// The fixture the kernel lives in, and the kernel.
const FIXTURE: &str = "a2_sparse_status";

/// The textures' width and height.
const SIDE: u32 = 4;

/// The threads: one a texel.
pub const THREADS: u32 = SIDE * SIDE;

/// The bytes a thread stores: four `uint4`s.
const STORED: u32 = 64;

/// The byte every output word holds before the dispatch.
const BLANK: u8 = 0xab;

/// The sampled texture's texel at `(x, y)`, and the read texture's: distinct within and between
/// them, and exact in `float`.
pub fn texel(read: bool, x: u32, y: u32) -> [f32; 4] {
    let (x, y) = (x as f32, y as f32);
    match read {
        false => [x + 0.25, y + 0.5, (x + 4.0 * y) / 16.0, 1.0],
        true => [x + 0.75, y + 0.25, (x + 4.0 * y) / 16.0 + 0.5, 0.5],
    }
}

/// A texture's bytes, row by row.
fn texels(read: bool) -> Vec<u8> {
    (0..SIDE)
        .flat_map(|y| (0..SIDE).map(move |x| (x, y)))
        .flat_map(|(x, y)| texel(read, x, y))
        .flat_map(f32::to_le_bytes)
        .collect()
}

/// The upload of `bytes` into level 0.
fn upload(bytes: &[u8]) -> [Upload<'_>; 1] {
    [Upload::level_0([SIDE, SIDE], SIDE * 16, SIDE, bytes)]
}

/// A plain texture of `uploads`.
fn request<'a>(uploads: &'a [Upload<'a>]) -> TextureRequest<'a> {
    TextureRequest::read_2d(PixelFormat::RGBA32Float.as_raw(), SIDE, SIDE).loaded(uploads)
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
pub struct SparseStatusPlain;

impl Case for SparseStatusPlain {
    fn name(&self) -> &'static str {
        "sparse-status-plain"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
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
        let (sampled, read) = (texels(false), texels(true));
        Ok(vec![
            Input {
                name: "air".to_owned(),
                digest: Digest::sha256(fixture.text(RUNTIME_TEXT)?.as_bytes()),
            },
            Input {
                name: "air-typed".to_owned(),
                digest: Digest::sha256(fixture.text(METAL_TEXT)?.as_bytes()),
            },
            Input::bytes("texture:sampled", &request(&upload(&sampled)).words()),
            Input::bytes("texture:read", &request(&upload(&read)).words()),
        ])
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let loaded = Fixture::new(FIXTURE).loaded().map_err(|why| Abort {
            at: "library".to_owned(),
            failure: Failure::named("FixtureNotRead", why),
        })?;
        let library = made(sites, "library", side.library(&loaded.source()))?;
        let pipeline = made(sites, "pipeline", side.compute_pipeline(library, FIXTURE))?;
        let (sampled, read) = (texels(false), texels(true));
        let (sampled, read) = (upload(&sampled), upload(&read));
        let sampled = made(sites, "texture/sampled", side.texture(&request(&sampled)))?;
        let read = made(sites, "texture/read", side.texture(&request(&read)))?;
        let blank = vec![BLANK; (THREADS * STORED) as usize];
        let out = made(sites, "buffer/out", side.buffer(&blank))?;
        let command_buffer = made(
            sites,
            "dispatch",
            side.dispatch_threads(
                pipeline,
                &Bindings::new(&[sampled, read], &[out]),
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

    /// Every texel of the two textures is distinct, so a sample, gather or read of the wrong texel
    /// or the wrong texture shows as a value.
    #[test]
    fn every_texel_is_distinct() {
        let mut seen = BTreeSet::new();
        for read in [false, true] {
            for y in 0..SIDE {
                for x in 0..SIDE {
                    let bits = texel(read, x, y).map(f32::to_bits);
                    assert!(seen.insert(bits), "{read} ({x}, {y})");
                }
            }
        }
        assert_eq!(texels(false).len(), (SIDE * SIDE * 16) as usize);
    }
}
