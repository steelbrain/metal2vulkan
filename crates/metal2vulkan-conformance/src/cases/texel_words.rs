//! Texels as the words they are, in two places no other case holds them.
//!
//! - `heap-texture-buffers-written`: two texture buffers of one placement heap
//!   (`newTextureWithDescriptor:offset:` of a texture buffer's descriptor), 1,024 bytes apart,
//!   filled, read and written by turns in one command buffer, in Private and in Shared memory.
//! - `unknown-usage-viewed-as-words`: textures of `MTLTextureUsageUnknown`, which Metal takes as
//!   every usage, viewed as the unsigned integers of their texel's size and read as the bytes they
//!   were given.
//!
//! # Why this family is safe
//!
//! Each command is a dispatch of a thread a texel, over 64 texels at most, inside its texture.

use crate::case::Abort;
use crate::heap_query::HeapSpec;
use crate::render::{Dispatch, RenderWork};
use crate::scene::{Bench, Scene};
use crate::texture::{Over, TextureRequest, Upload};
use crate::texture_query::Storage;
use crate::transcript::Element;
use metal2vulkan::metal::{PixelFormat, TextureType, TextureUsage};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("heap-texture-buffers-written", heap_buffers),
        Scene::new("unknown-usage-viewed-as-words", unknown_usage),
    ]
}

const FIXTURE: &str = "engine/texel_words";
/// The texels of a heap's texture buffer.
const TEXELS: u32 = 64;
/// The bytes from the first texture buffer's place in the heap to the second's.
const APART: u64 = 1024;
/// The sides of the textures viewed, whose rows `txw_read` lays eight texels apart.
const SIDE: u32 = 8;

fn heap_buffers(b: &mut Bench<'_>) {
    for (row, storage) in [("private", Storage::Private), ("shared", Storage::Shared)] {
        b.row(row, |b| {
            let heap = b.heap(&HeapSpec::placement(1 << 16, storage))?;
            let mut held = Vec::new();
            for offset in [0, APART] {
                let request = TextureRequest {
                    texture_type: TextureType::TextureBuffer,
                    usage: TextureUsage::SHADER_READ.union(TextureUsage::SHADER_WRITE),
                    private: matches!(storage, Storage::Private),
                    over: Some(Over::Heap { heap, offset }),
                    ..TextureRequest::read_2d(PixelFormat::R32Uint.as_raw(), TEXELS, 1)
                };
                held.push(b.texture(&request)?);
            }
            let length = TEXELS as usize * 4;
            let mut work = Vec::new();
            let mut shown = Vec::new();
            // What a heap's memory first holds is undefined, so each is filled before it is read.
            for (entry, texture, base) in [
                ("txw_fill", 0, 5),
                ("txw_fill", 1, 1000),
                ("txw_change", 0, 1),
                ("txw_change", 1, 2),
                ("txw_change", 0, 3),
                ("txw_change", 1, 4),
                ("txw_change", 0, 5),
            ] {
                let pipeline = b.kernel(FIXTURE, entry)?;
                let base = b.words(&[base])?;
                let into = b.zeroed(length)?;
                if entry == "txw_change" {
                    shown.push(into);
                }
                work.push(RenderWork::Dispatch(Dispatch {
                    pipeline,
                    buffers: vec![(base, 0), (into, 0)],
                    textures: vec![held[texture]],
                    grid: [TEXELS, 1, 1],
                    threads: [1, 1, 1],
                }));
            }
            b.render(&work)?;
            for (turn, into) in shown.into_iter().enumerate() {
                let words = b.read(into, length)?;
                b.shows(&format!("turn-{turn}"), words, Element::U32, 16);
            }
            Ok(())
        });
    }
}

fn unknown_usage(b: &mut Bench<'_>) {
    for (row, format, as_words, size) in [
        ("r8", PixelFormat::R8Unorm, PixelFormat::R8Uint, 1),
        ("rg8", PixelFormat::RG8Unorm, PixelFormat::RG8Uint, 2),
        ("r32", PixelFormat::R32Float, PixelFormat::R32Uint, 4),
    ] {
        b.row(row, |b| viewed(b, format, as_words, size));
    }
}

fn viewed(
    b: &mut Bench<'_>,
    format: PixelFormat,
    as_words: PixelFormat,
    size: u32,
) -> Result<(), Abort> {
    let bytes: Vec<u8> = (0..SIDE * SIDE * size)
        .map(|at| (at * 37 + 11) as u8)
        .collect();
    let request = TextureRequest {
        usage: TextureUsage::UNKNOWN,
        uploads: &[Upload::level_0([SIDE; 2], SIDE * size, SIDE, &bytes)],
        ..TextureRequest::read_2d(format.as_raw(), SIDE, SIDE)
    };
    let texture = b.texture(&request)?;
    let view = TextureRequest {
        usage: TextureUsage::UNKNOWN,
        ..TextureRequest::read_2d(as_words.as_raw(), SIDE, SIDE)
    };
    let view = b.texture(&view.viewing(texture))?;
    let words = b.read_by(
        (FIXTURE, "txw_read"),
        view,
        [SIDE; 2],
        (SIDE * SIDE * 8) as usize,
    )?;
    b.shows("words", words, Element::U32, 2 * SIDE);
    Ok(())
}
