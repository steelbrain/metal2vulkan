//! Which textures over memory a program already has Metal answers nil for on an Apple GPU, and goes on.
//!
//! - `compressed-textures-over-a-shared-buffer`: `newTextureWithDescriptor:offset:bytesPerRow:` of the
//!   block compressed formats, over a buffer that holds their rows, and of a plain format over the
//!   same bytes, which is made.
//! - `compressed-textures-over-a-private-buffer`: the same over a private buffer.
//!   Which of the two are made is the GPU family's: an AMD GPU of an Intel Mac has none of the
//!   compressed formats over either, an Intel GPU of an Intel Mac has all of them over both, and an
//!   M3 Max has them over the private buffer alone.
//! - `texture-over-a-plane-past-the-surface-s`: `newTextureWithDescriptor:iosurface:plane:` of each of
//!   a surface's two planes, and of the one after.
//!
//! A row holds whether the texture is made. Most other descriptors a buffer or a surface takes no
//! texture of end the process (a depth or stencil format, levels, a type of another shape, rows
//! shorter than a row of texels), so no case asks for them; and what the memory's end decides is
//! `creations-past-their-memory`'s.
//!
//! # Why this family is safe
//!
//! Nothing reaches the GPU.

use crate::buffer_texture::BufferTextureRequest;
use crate::case::{SurfacePlane, SurfaceRoute, SurfaceTexture};
use crate::scene::{Bench, Scene};
use crate::texture_query::Storage;
use metal2vulkan::metal::PixelFormat;

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("compressed-textures-over-a-shared-buffer", |b| {
            compressed(b, Storage::Shared)
        }),
        Scene::new("compressed-textures-over-a-private-buffer", |b| {
            compressed(b, Storage::Private)
        }),
        Scene::new("texture-over-a-plane-past-the-surface-s", past_the_planes),
    ]
}

fn compressed(b: &mut Bench<'_>, storage: Storage) {
    const SIDES: [u32; 2] = [64, 64];
    // Each format, and the bytes of a row of its blocks or texels.
    for (name, format, row_bytes) in [
        ("bc1", PixelFormat::BC1RGBA, 128),
        ("bc3", PixelFormat::BC3RGBA, 256),
        ("bc4", PixelFormat::BC4RUnorm, 128),
        ("bc5", PixelFormat::BC5RGUnorm, 256),
        ("bc6h", PixelFormat::BC6HRGBFloat, 256),
        ("bc7", PixelFormat::BC7RGBAUnorm, 256),
        ("rgba8unorm", PixelFormat::RGBA8Unorm, 256),
    ] {
        b.row(name, |b| {
            let request = BufferTextureRequest::texture_2d(1 << 16, format, SIDES, 4, 0, 256)
                .over(storage)
                .descriptor_storage(storage);
            let request = BufferTextureRequest {
                row_bytes,
                ..request
            };
            b.shows_whether_made("made", |b| b.buffer_texture(&request))
        });
    }
}

fn past_the_planes(b: &mut Bench<'_>) {
    for plane in 0..3 {
        b.row(&format!("plane-{plane}"), |b| {
            let laid = |format, size, texel, offset| SurfacePlane {
                format,
                size,
                texel,
                offset,
                bytes_per_row: 256,
            };
            let surface = SurfaceTexture {
                ostype: *b"420v",
                planar: true,
                planes: vec![
                    laid(PixelFormat::R8Unorm, [64, 64], 1, 0),
                    laid(PixelFormat::RG8Unorm, [32, 32], 2, 256 * 64),
                ],
                length: 256 * 96,
                plane,
                rendered: false,
                viewed: false,
                route: SurfaceRoute::VaApi,
            };
            b.shows_whether_made("made", |b| b.surface_texture(&surface))
        });
    }
}
