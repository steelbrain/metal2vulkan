//! What the host writes into a texture and reads of it with `replaceRegion:` and `getBytes:`, where
//! something else reaches the same texels.
//!
//! - `texture-host-writes-two-queues`: `replaceRegion:` returns once it has the bytes, and the next
//!   command buffer of either of two queues reads them, as `getBytes:` does; a write between the two
//!   queues' command buffers is the second one's alone.
//! - `surface-plane-host-texels`: three textures of one, two and four bytes a texel over one plane of
//!   a surface: what `replaceRegion:` writes through one, `getBytes:` and a blit read through each.
//!   Every texture's texels are of its own format, whatever the surface's elements are.
//!
//! On the runtime's side a buffer stands for the surface, and each texture lies over the buffer
//! ([`crate::render::PlaneTexels`]).
//!
//! # Why this family is safe
//!
//! Each command is a blit of at most 64 by 8 texels, and the host writes no texture a command that
//! has not completed uses.

use crate::case::{Abort, Handle};
use crate::cases::plane_textures::{self as planes, extent, PLANE, SHAPES};
use crate::render::{Plane, ReadAt, RenderWork};
use crate::scene::{Bench, Scene};
use crate::texture::{TextureRequest, Upload};
use crate::transcript::Element;
use metal2vulkan::metal::PixelFormat;

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("texture-host-writes-two-queues", two_queues),
        Scene::new("surface-plane-host-texels", plane_texels),
    ]
}

/// The sides of the texture two queues read.
const SIZE: [u32; 2] = [8, 8];

/// `size` texels of four bytes, each its place and `seed`'s.
fn texels(size: [u32; 2], seed: u8) -> Vec<u8> {
    (0..size[0] * size[1])
        .flat_map(|at| [at as u8, seed, 255 - at as u8, seed.wrapping_mul(17)])
        .collect()
}

fn two_queues(b: &mut Bench<'_>) {
    for (name, managed) in [("shared", false), ("managed", true)] {
        b.row(name, |b| {
            let first = texels(SIZE, 1);
            let uploads = [Upload::level_0(SIZE, 4 * SIZE[0], SIZE[1], &first)];
            let format = PixelFormat::RGBA8Unorm.as_raw();
            let mut request = TextureRequest::read_2d(format, SIZE[0], SIZE[1]).loaded(&uploads);
            request.managed = managed;
            let texture = b.texture(&request)?;
            let read =
                |b: &mut Bench<'_>, name: &str| b.shows_texels(name, texture, SIZE, Element::U8, 4);
            let write = |b: &mut Bench<'_>, origin, size: [u32; 2], seed| {
                // A command buffer of the write alone: the write is the host's, at once.
                b.render(&[RenderWork::ReplaceRegion {
                    texture,
                    origin,
                    size,
                    row_pitch: 4 * size[0],
                    bytes: texels(size, seed),
                }])
            };
            read(b, "made/first-queue")?;
            b.on_the_other_queue()?;
            read(b, "made/second-queue")?;
            write(b, [0, 0], SIZE, 2)?;
            read(b, "written-whole/second-queue")?;
            b.on_the_other_queue()?;
            read(b, "written-whole/first-queue")?;
            write(b, [2, 1], [3, 4], 3)?;
            read(b, "written-in-part/first-queue")?;
            write(b, [4, 3], [4, 5], 4)?;
            b.on_the_other_queue()?;
            read(b, "written-in-part-again/second-queue")?;
            b.shows_host_texels("written-in-part-again/host", texture, SIZE, Element::U8, 4)
        });
    }
}

fn plane_texels(b: &mut Bench<'_>) {
    let length = (PLANE.size[0] * PLANE.size[1]) as usize;
    for (at, (_, texel, name)) in SHAPES.into_iter().enumerate() {
        b.row(&format!("written-through-the-{name}"), |b| {
            let made: [Handle; 3] = planes::shapes(b)?;
            // Bytes 8 to 40 of rows 2 to 6 of the plane.
            let size = [32 / texel, 5];
            let write = RenderWork::ReplaceRegion {
                texture: made[at],
                origin: [8 / texel, 2],
                size,
                row_pitch: 32,
                bytes: planes::bytes(3 + at as u8)[..160].to_vec(),
            };
            b.render(&[write])?;
            for (texture, (_, texel, name)) in made.into_iter().zip(SHAPES) {
                let size = extent(texel);
                let name = format!("{name}/host");
                b.shows_host_texels(&name, texture, size, Element::U8, texel)?;
            }
            for (texture, (_, texel, name)) in made.into_iter().zip(SHAPES) {
                let into = b.zeroed(length)?;
                b.render(&[RenderWork::ReadTexture {
                    texture,
                    into,
                    offset: 0,
                    row_pitch: PLANE.size[0],
                    size: extent(texel),
                    plane: Plane::Whole,
                    at: ReadAt::BASE,
                }])?;
                let bytes = b.read(into, length)?;
                b.shows(&format!("{name}/blit"), bytes, Element::U8, PLANE.size[0]);
            }
            Ok::<(), Abort>(())
        });
    }
}
