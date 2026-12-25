//! Blit copies of a texture's region to and from a buffer at offsets and row strides that no
//! Vulkan copy command takes: a 16-bit depth at an offset 2 past a multiple of 4, a stencil at any
//! byte, and compressed blocks at half a block or with rows half a block further apart.
//!
//! **Why these.** Vulkan asks an offset at a multiple of 4 for a depth or stencil aspect and of the
//! texel block for a colour, and rows of whole blocks, so the runtime copies the part of such a
//! region that a command cannot reach through memory of its own (`Metrics::aside_copies`). A
//! program that uploads a part of a 16-bit depth meets the first. Of a colour of single texels there
//! is nothing to ask: Metal's documentation wants its offset, its rows and the images of a 3D region
//! at whole texels, which Vulkan takes too.
//!
//! Each texture is private and filled from tight bytes. A region of 5 x 4 blocks from (3, 2) is
//! then copied into it from a buffer at the shape's layout, the texture copied out whole, and the
//! same region copied out at the same layout into a buffer of `BEFORE`. Both buffers are read
//! whole, so a byte that lands elsewhere, or one around the region that changes, is a difference.
//!
//! Nothing here can fault a GPU: blit copies between textures and buffers the program makes, every
//! region inside its texture and its buffer, no dispatch, no draw and no loop.

use crate::allowance::Allowance;
use crate::case::{made, Abort, Case, Failure, Input, MetalSource, Side};
use crate::transcript::{ByteLayout, Element, Observed, Sites, Value};
use crate::work::{Plane, Resource, Step, TextureSpec, Work};
use metal2vulkan::metal::PixelFormat;

/// The case's name, as the report and the recording spell it.
pub const NAME: &str = "copies-at-odd-offsets";

/// The byte each destination holds before the copy out, so a byte no copy reached is a recorded
/// value rather than whatever was there.
const BEFORE: u8 = 0xcd;

/// Every texture's size in blocks, the region's origin in it and the region's size.
const WHOLE: [u64; 2] = [12, 8];
const AT: [u64; 2] = [3, 2];
const SIZE: [u64; 2] = [5, 4];

/// One texture and the layout of its region in a buffer.
struct Shape {
    site: &'static str,
    format: PixelFormat,
    plane: Plane,
    /// A texel block's bytes and its texels a side.
    bytes: u64,
    block: u64,
    offset: u64,
    bytes_per_row: u64,
}

const fn flat(
    site: &'static str,
    (format, plane, bytes, block): (PixelFormat, Plane, u64, u64),
    offset: u64,
    bytes_per_row: u64,
) -> Shape {
    Shape {
        site,
        format,
        plane,
        bytes,
        block,
        offset,
        bytes_per_row,
    }
}

const D16: (PixelFormat, Plane, u64, u64) = (PixelFormat::Depth16Unorm, Plane::Whole, 2, 1);
const S8: (PixelFormat, Plane, u64, u64) = (PixelFormat::Stencil8, Plane::Whole, 1, 1);
const BESIDE: (PixelFormat, Plane, u64, u64) =
    (PixelFormat::Depth32FloatStencil8, Plane::Stencil, 1, 1);
const BC1: (PixelFormat, Plane, u64, u64) = (PixelFormat::BC1RGBA, Plane::Whole, 8, 4);
const BC3: (PixelFormat, Plane, u64, u64) = (PixelFormat::BC3RGBA, Plane::Whole, 16, 4);

const SHAPES: [Shape; 12] = [
    flat("d16-at-2-tight", D16, 2, 10),
    flat("d16-at-6", D16, 6, 24),
    flat("d16-at-202", D16, 202, 128),
    flat("s8-at-1-tight", S8, 1, 5),
    flat("s8-at-2", S8, 2, 8),
    flat("s8-at-3", S8, 3, 7),
    flat("d32s8-stencil-at-1", BESIDE, 1, 6),
    flat("d32s8-stencil-at-2-tight", BESIDE, 2, 5),
    flat("bc1-at-4-tight", BC1, 4, 40),
    flat("bc1-at-8-rows-44", BC1, 8, 44),
    flat("bc1-at-4-rows-52", BC1, 4, 52),
    flat("bc3-at-8-rows-88", BC3, 8, 88),
];

impl Shape {
    /// The whole texture's bytes, tight.
    fn whole(&self) -> u64 {
        WHOLE[0] * WHOLE[1] * self.bytes
    }

    /// The bytes of a buffer that holds the region: to its last byte and 16 more.
    fn length(&self) -> u64 {
        self.offset + (SIZE[1] - 1) * self.bytes_per_row + SIZE[0] * self.bytes + 16
    }

    /// `length` bytes, each its position's, those of `set` 1 apart from those of 0.
    fn pattern(length: u64, set: u64) -> Vec<u8> {
        (0..length)
            .map(|i| (i * 31 + i / 256 * 7 + set * 101 + 11) as u8)
            .collect()
    }

    fn texture(&self) -> TextureSpec {
        let format = self.format.as_raw();
        let [width, height] = WHOLE.map(|blocks| blocks * self.block);
        TextureSpec::texture_2d(format, width, height)
    }

    /// `[width, height]` blocks, in texels.
    fn texels(&self, [width, height]: [u64; 2]) -> [u64; 3] {
        [width * self.block, height * self.block, 1]
    }
}

/// The case.
pub struct CopiesAtOddOffsets;

impl CopiesAtOddOffsets {
    /// The program, and the reads it ends in: each shape's texture, then its buffer.
    fn program() -> Work {
        let mut work = Work::new();
        let mut reads = Vec::new();
        for shape in &SHAPES {
            let texture = work.add(Resource::Texture {
                spec: shape.texture(),
            });
            let tight_row = WHOLE[0] * shape.bytes;
            let filled = work.buffer(Shape::pattern(shape.whole(), 0));
            work.step(Step::CopyBufferToTexture {
                buffer: filled,
                offset: 0,
                bytes_per_row: tight_row,
                bytes_per_image: 0,
                size: shape.texels(WHOLE),
                texture,
                slice: 0,
                level: 0,
                origin: [0; 3],
                plane: shape.plane,
            });
            let origin = [AT[0] * shape.block, AT[1] * shape.block, 0];
            let source = work.buffer(Shape::pattern(shape.length(), 1));
            work.step(Step::CopyBufferToTexture {
                buffer: source,
                offset: shape.offset,
                bytes_per_row: shape.bytes_per_row,
                bytes_per_image: 0,
                size: shape.texels(SIZE),
                texture,
                slice: 0,
                level: 0,
                origin,
                plane: shape.plane,
            });
            let whole = work.buffer(vec![BEFORE; shape.whole() as usize]);
            work.step(Step::CopyTextureToBuffer {
                texture,
                slice: 0,
                level: 0,
                origin: [0; 3],
                size: shape.texels(WHOLE),
                buffer: whole,
                offset: 0,
                bytes_per_row: tight_row,
                bytes_per_image: 0,
                plane: shape.plane,
            });
            let region = work.buffer(vec![BEFORE; shape.length() as usize]);
            work.step(Step::CopyTextureToBuffer {
                texture,
                slice: 0,
                level: 0,
                origin,
                size: shape.texels(SIZE),
                buffer: region,
                offset: shape.offset,
                bytes_per_row: shape.bytes_per_row,
                bytes_per_image: 0,
                plane: shape.plane,
            });
            reads.extend([(whole, shape.whole()), (region, shape.length())]);
        }
        work.step(Step::Commit);
        for (buffer, length) in reads {
            work.step(Step::ReadBuffer {
                buffer,
                offset: 0,
                length: length as usize,
            });
        }
        work
    }
}

impl Case for CopiesAtOddOffsets {
    fn name(&self) -> &'static str {
        NAME
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        super::compressed_moves::block_allowances()
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let shapes: Vec<u8> = (SHAPES.iter())
            .flat_map(|shape| {
                [
                    u64::from(shape.format.as_raw()),
                    shape.offset,
                    shape.bytes_per_row,
                ]
            })
            .chain([WHOLE, AT, SIZE].into_iter().flatten())
            .flat_map(u64::to_le_bytes)
            .collect();
        Ok(vec![Input::bytes("shapes", &shapes)])
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let done = made(sites, "work", side.work(&Self::program()))?;
        let reads = (SHAPES.iter()).flat_map(|shape| {
            [
                (format!("{}/texture", shape.site), shape.whole()),
                (format!("{}/buffer", shape.site), shape.length()),
            ]
        });
        for (at, (site, length)) in reads.enumerate() {
            let bytes = done.read(at).map_err(|why| Abort {
                at: site.clone(),
                failure: Failure::named("UnansweredRead", why),
            })?;
            let layout = ByteLayout::buffer(0, length, Element::U8);
            sites.leaf(&site, Observed::bytes(bytes.to_vec(), layout));
        }
        sites.value(
            "statuses",
            Value::Lines(done.statuses.iter().map(Clone::clone).collect()),
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each shape's bytes lie where no Vulkan copy command reaches them: at no multiple of 4 for a
    /// depth or a stencil, of the block's bytes for another, or its rows at no whole number of
    /// blocks.
    #[test]
    fn every_shape_lies_where_no_copy_command_reaches() {
        for shape in &SHAPES {
            let align = match shape.block == 1 {
                true => 4,
                false => shape.bytes,
            };
            let off = shape.offset % align != 0;
            let rows = shape.bytes_per_row % shape.bytes != 0;
            assert!(off || rows, "{}", shape.site);
            assert!(
                shape.bytes_per_row >= SIZE[0] * shape.bytes,
                "{}",
                shape.site
            );
        }
    }

    /// The recording holds what a copy of the region's bytes and no other leaves, each way.
    #[test]
    fn the_recorded_copies_moved_the_region_alone() {
        let recording = crate::recording::read(NAME)
            .unwrap_or_else(|why| panic!("no recording: {why}; run `conformance record`"));
        for outcome in (recording.answers.iter()).flat_map(|answer| &answer.outcomes) {
            for shape in &SHAPES {
                let source = Shape::pattern(shape.length(), 1);
                let mut texture = Shape::pattern(shape.whole(), 0);
                let mut buffer = vec![BEFORE; shape.length() as usize];
                let row = (SIZE[0] * shape.bytes) as usize;
                for y in 0..SIZE[1] {
                    let from = (shape.offset + y * shape.bytes_per_row) as usize;
                    let texel = ((AT[1] + y) * WHOLE[0] + AT[0]) * shape.bytes;
                    let texel = texel as usize;
                    texture[texel..texel + row].copy_from_slice(&source[from..from + row]);
                    buffer[from..from + row].copy_from_slice(&source[from..from + row]);
                }
                for (site, wanted) in [("texture", texture), ("buffer", buffer)] {
                    let named = format!("{}/{site}", shape.site);
                    let node = (outcome.transcript.root.child(&named))
                        .unwrap_or_else(|| panic!("no site {named}"));
                    let Value::Bytes(bytes) = &node.observed.value else {
                        panic!("{}/{site}: no bytes", shape.site);
                    };
                    assert_eq!(*bytes, wanted, "{}/{site}", shape.site);
                }
            }
        }
    }
}
