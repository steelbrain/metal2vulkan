//! What kernels read through argument buffers another kernel wrote, or that other argument buffers
//! point at.
//!
//! | row | what it reads |
//! |---|---|
//! | `written-by-the-gpu` | a texture through the argument buffer a kernel copied it into, in the same command buffer |
//! | `behind-a-pointer` | texel (0, 0) of the texture of each element of an array of argument buffers that a pointer of the bound one reaches |
//! | `behind-a-context` | texels through the same two steps, the pointer kept in a struct of the thread's own beside an array of structs that point into it |
//!
//! # Why this family is safe
//!
//! Every index is below the length of what it indexes, every texture and buffer a kernel reaches is
//! bound beside what names it, which makes it resident, and no fixture's loop runs past six steps.

use crate::case::{Abort, ArgumentSlot, Case, Handle};
use crate::render::{Dispatch, RenderWork};
use crate::scene::{Bench, Scene};
use crate::texture::{TextureRequest, Upload};
use crate::transcript::Element;
use metal2vulkan::metal::PixelFormat;

/// The case's name.
pub const WRITTEN: &str = "shader-written-argument-buffers";

/// Every case.
pub fn all() -> Vec<Box<dyn Case>> {
    vec![Box::new(Scene::new(WRITTEN, written))]
}

/// A one-row texture of four `float4` texels: texel `x` is `(first + x, x, 0, 1)`.
fn row(b: &mut Bench<'_>, first: f32) -> Result<Handle, Abort> {
    let texels: Vec<u8> = [0.0, 1.0, 2.0, 3.0f32]
        .iter()
        .flat_map(|&x| [first + x, x, 0.0, 1.0])
        .flat_map(f32::to_le_bytes)
        .collect();
    let upload = [Upload::level_0([4, 1], 64, 1, &texels)];
    let mut request = TextureRequest::read_2d(PixelFormat::RGBA32Float.as_raw(), 4, 1);
    request.uploads = &upload;
    b.texture(&request)
}

/// The kernel `pipeline` over `threads` threads of one threadgroup, `buffers` from index 0, with
/// `textures` bound that it reaches through the buffers.
fn over(pipeline: Handle, buffers: &[Handle], textures: &[Handle], threads: u32) -> RenderWork {
    RenderWork::Dispatch(Dispatch {
        pipeline,
        buffers: buffers.iter().map(|&buffer| (buffer, 0)).collect(),
        textures: textures.to_vec(),
        grid: [threads, 1, 1],
        threads: [threads, 1, 1],
    })
}

fn written(b: &mut Bench<'_>) {
    const TIER: &str = "ab_tier2";
    b.row("written-by-the-gpu", |b| {
        let copy = b.kernel(TIER, "ab_copy")?;
        let read = b.kernel(TIER, "ab_read")?;
        let texture = row(b, 0.25)?;
        let from = b.arguments(&[ArgumentSlot::Texture(texture)])?;
        let to = b.arguments(&[ArgumentSlot::Plain(0)])?;
        let out = b.zeroed(16)?;
        b.render(&[
            over(copy, &[from, to], &[], 1),
            over(read, &[to, out], &[texture], 1),
        ])?;
        let held = b.read(out, 16)?;
        b.shows("texel", held, Element::F32, 4);
        Ok(())
    });
    b.row("behind-a-pointer", |b| {
        let read = b.kernel(TIER, "ab_indexed")?;
        let textures = [row(b, 0.25)?, row(b, 10.5)?, row(b, -3.0)?];
        let held = b.arguments(&textures.map(ArgumentSlot::Texture))?;
        let address = ArgumentSlot::Address {
            buffer: held,
            offset: 0,
        };
        let table = b.arguments(&[address])?;
        let out = b.zeroed(48)?;
        b.render(&[over(read, &[table, out, held], &textures, 3)])?;
        let texels = b.read(out, 48)?;
        b.shows("texels", texels, Element::F32, 4);
        Ok(())
    });
    b.row("behind-a-context", |b| {
        const THREADS: u32 = 8;
        let read = b.kernel("pooled_cells", "pooled_context")?;
        let textures = [row(b, 0.25)?, row(b, 10.5)?];
        let held = b.arguments(&textures.map(ArgumentSlot::Texture))?;
        let address = ArgumentSlot::Address {
            buffer: held,
            offset: 0,
        };
        let anchor = b.arguments(&[address])?;
        let input: Vec<f32> = (0..THREADS).map(|t| t as f32 + 0.5).collect();
        let input = b.floats(&input)?;
        let length = 32 * THREADS as usize;
        let out = b.zeroed(length)?;
        b.render(&[over(read, &[out, input, anchor, held], &textures, THREADS)])?;
        let words = b.read(out, length)?;
        b.shows("closures", words, Element::F32, 8);
        Ok(())
    });
}
