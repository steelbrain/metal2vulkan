//! Copies between two textures whose region ends past the destination's edge.
//!
//! **Why.** macOS's viewer of High Performance Screen Sharing puts a display together from strips:
//! four of 544 rows make one of 2160, so the last strip's last 16 rows lie past the display's. Each
//! shape here is a copy of that kind: past the bottom of the two planes such a strip has, past the
//! right, past both, past the images of a 3D texture, past a smaller level and one slice of an
//! array, past the one image of a 2D slice, and within one texture, whose rows move down in it.
//!
//! Every texel of the source and of the destination holds bytes of its own. The destination's level
//! is copied out whole after the copy, so a texel that lands elsewhere, or one around the region
//! that changes, is a difference.
//!
//! Metal's validation layer stops each copy: "(destinationOrigin.y + destinationSize.height)(2176)
//! must be <= height(2160)." Plain Metal, the oracle, lands the texels inside the destination and
//! leaves every other as it was (probe `copies_past_an_edge.m`, an Apple M2 Max). A region that ends
//! past the source's edge is not here: plain Metal repeats the texels of that edge, which is the
//! device's own answer to a read outside a texture.
//!
//! Nothing here can fault a GPU: blit copies between textures and buffers the program makes, no
//! dispatch, no draw and no loop, and the shape of the copies is one macOS itself makes.

use crate::allowance::Allowance;
use crate::case::{made, Abort, Case, Failure, Input, MetalSource, Side};
use crate::transcript::{ByteLayout, Element, Observed, Sites, Value};
use crate::work::{Plane, Resource, Step, TextureSpec, Work};
use metal2vulkan::metal::PixelFormat;

/// The case's name, as the report and the recording spell it.
pub const NAME: &str = "copies-past-an-edge";

/// The byte each read-back buffer holds before it, so a byte no copy reached is a recorded value.
const BEFORE: u8 = 0xcd;

/// A level of one slice of a texture.
#[derive(Clone, Copy)]
struct Place {
    spec: TextureSpec,
    slice: u64,
    level: u64,
}

/// One copy: `size` texels of `bytes` bytes from the first of `from` to `at` in `into`, or, where
/// `from` is `None`, from the first of `into` itself.
struct Shape {
    site: &'static str,
    bytes: u64,
    from: Option<Place>,
    into: Place,
    at: [u64; 3],
    size: [u64; 3],
}

const R8: u32 = PixelFormat::R8Unorm.as_raw();
const RG8: u32 = PixelFormat::RG8Unorm.as_raw();
const RGBA8: u32 = PixelFormat::RGBA8Unorm.as_raw();

const fn flat(format: u32, width: u64, height: u64) -> Place {
    whole(TextureSpec::texture_2d(format, width, height))
}

const fn whole(spec: TextureSpec) -> Place {
    Place {
        spec,
        slice: 0,
        level: 0,
    }
}

const SHAPES: [Shape; 8] = [
    Shape {
        site: "the-last-strip-s-luma",
        bytes: 1,
        from: Some(flat(R8, 48, 34)),
        into: flat(R8, 48, 135),
        at: [0, 102, 0],
        size: [48, 34, 1],
    },
    Shape {
        site: "the-last-strip-s-chroma",
        bytes: 2,
        from: Some(flat(RG8, 24, 17)),
        into: flat(RG8, 24, 67),
        at: [0, 51, 0],
        size: [24, 17, 1],
    },
    Shape {
        site: "past-the-right",
        bytes: 4,
        from: Some(flat(RGBA8, 32, 16)),
        into: flat(RGBA8, 40, 20),
        at: [21, 3, 0],
        size: [32, 16, 1],
    },
    Shape {
        site: "past-both",
        bytes: 4,
        from: Some(flat(RGBA8, 32, 32)),
        into: flat(RGBA8, 24, 24),
        at: [5, 7, 0],
        size: [32, 32, 1],
    },
    Shape {
        site: "past-the-images-of-a-3d-texture",
        bytes: 4,
        from: Some(whole(TextureSpec::texture_2d(RGBA8, 12, 12).volume(6))),
        into: whole(TextureSpec::texture_2d(RGBA8, 16, 16).volume(5)),
        at: [2, 3, 3],
        size: [12, 12, 6],
    },
    Shape {
        site: "into-a-smaller-level-of-a-slice",
        bytes: 4,
        from: Some(flat(RGBA8, 32, 32)),
        into: Place {
            spec: TextureSpec::texture_2d(RGBA8, 44, 36).levels(3).array(3),
            slice: 1,
            level: 1,
        },
        at: [4, 6, 0],
        size: [32, 32, 1],
    },
    Shape {
        site: "images-into-a-2d-slice",
        bytes: 4,
        from: Some(whole(TextureSpec::texture_2d(RGBA8, 12, 12).volume(3))),
        into: Place {
            spec: TextureSpec::texture_2d(RGBA8, 16, 16).array(3),
            slice: 1,
            level: 0,
        },
        at: [2, 2, 0],
        size: [12, 12, 3],
    },
    Shape {
        site: "rows-down-in-a-texture",
        bytes: 4,
        from: None,
        into: flat(RGBA8, 32, 40),
        at: [0, 24, 0],
        size: [32, 24, 1],
    },
];

impl Place {
    fn extent(&self) -> [u64; 3] {
        let TextureSpec {
            width,
            height,
            depth,
            ..
        } = self.spec;
        [width, height, depth].map(|texels| (texels >> self.level).max(1))
    }

    /// The bytes of the level, packed, for texels of `bytes`.
    fn length(&self, bytes: u64) -> u64 {
        self.extent().iter().product::<u64>() * bytes
    }

    /// Its level's bytes, each its position's, those of `set` 1 apart from those of 0.
    fn pattern(&self, bytes: u64, set: u64) -> Vec<u8> {
        (0..self.length(bytes))
            .map(|i| (i * 31 + i / 256 * 7 + set * 101 + 11) as u8)
            .collect()
    }

    /// Writes its level of `texture` from a buffer of its pattern.
    fn fill(&self, work: &mut Work, texture: usize, bytes: u64, set: u64) {
        let [width, height, _] = self.extent();
        let buffer = work.buffer(self.pattern(bytes, set));
        work.step(Step::CopyBufferToTexture {
            buffer,
            offset: 0,
            bytes_per_row: width * bytes,
            bytes_per_image: width * height * bytes,
            size: self.extent(),
            texture,
            slice: self.slice,
            level: self.level,
            origin: [0; 3],
            plane: Plane::Whole,
        });
    }
}

/// The case.
pub struct CopiesPastAnEdge;

impl CopiesPastAnEdge {
    /// The program, and a read of each destination's level at its end.
    fn program() -> Work {
        let mut work = Work::new();
        let mut reads = Vec::new();
        for shape in &SHAPES {
            let into = work.add(Resource::Texture {
                spec: shape.into.spec,
            });
            shape.into.fill(&mut work, into, shape.bytes, 0);
            let (from, of) = match &shape.from {
                Some(place) => {
                    let from = work.add(Resource::Texture { spec: place.spec });
                    place.fill(&mut work, from, shape.bytes, 1);
                    (from, place)
                }
                None => (into, &shape.into),
            };
            work.step(Step::CopyTextureToTexture {
                from,
                from_slice: of.slice,
                from_level: of.level,
                from_origin: [0; 3],
                size: shape.size,
                to: into,
                to_slice: shape.into.slice,
                to_level: shape.into.level,
                to_origin: shape.at,
            });
            let [width, height, _] = shape.into.extent();
            let length = shape.into.length(shape.bytes);
            let back = work.buffer(vec![BEFORE; length as usize]);
            work.step(Step::CopyTextureToBuffer {
                texture: into,
                slice: shape.into.slice,
                level: shape.into.level,
                origin: [0; 3],
                size: shape.into.extent(),
                buffer: back,
                offset: 0,
                bytes_per_row: width * shape.bytes,
                bytes_per_image: width * height * shape.bytes,
                plane: Plane::Whole,
            });
            reads.push((back, length));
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

impl Case for CopiesPastAnEdge {
    fn name(&self) -> &'static str {
        NAME
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        Vec::new()
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let program = super::compressed_moves::fingerprint(&Self::program());
        Ok(vec![Input::bytes("program", &program)])
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let done = made(sites, "work", side.work(&Self::program()))?;
        for (at, shape) in SHAPES.iter().enumerate() {
            let bytes = done.read(at).map_err(|why| Abort {
                at: shape.site.to_owned(),
                failure: Failure::named("UnansweredRead", why),
            })?;
            let layout = ByteLayout::buffer(0, shape.into.length(shape.bytes), Element::U8);
            sites.leaf(shape.site, Observed::bytes(bytes.to_vec(), layout));
        }
        sites.value("statuses", Value::Lines(done.statuses.clone()));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    impl Shape {
        /// The destination's level after a copy of the texels inside it and of no other.
        fn landed(&self) -> Vec<u8> {
            let (source, set) = match &self.from {
                Some(place) => (place, 1),
                None => (&self.into, 0),
            };
            let (texels, held) = (source.pattern(self.bytes, set), source.extent());
            let (mut into, room) = (self.into.pattern(self.bytes, 0), self.into.extent());
            let index = |[width, height, _]: [u64; 3], [x, y, z]: [u64; 3]| {
                (((z * height + y) * width + x) * self.bytes) as usize
            };
            let inside = [0, 1, 2].map(|axis| self.size[axis].min(room[axis] - self.at[axis]));
            let row = (inside[0] * self.bytes) as usize;
            for z in 0..inside[2] {
                for y in 0..inside[1] {
                    let from = index(held, [0, y, z]);
                    let to = index(room, [self.at[0], self.at[1] + y, self.at[2] + z]);
                    into[to..to + row].copy_from_slice(&texels[from..from + row]);
                }
            }
            into
        }
    }

    /// Each copy ends past its destination's edge and inside its source's.
    #[test]
    fn every_copy_leaves_its_destination_alone() {
        for shape in &SHAPES {
            let source = shape.from.as_ref().unwrap_or(&shape.into);
            let (held, room) = (source.extent(), shape.into.extent());
            let past = |axis: usize| shape.at[axis] + shape.size[axis] > room[axis];
            assert!((0..3).any(past), "{}", shape.site);
            for axis in 0..3 {
                assert!(shape.size[axis] <= held[axis], "{}", shape.site);
                assert!(shape.at[axis] < room[axis], "{}", shape.site);
            }
        }
    }

    /// A copy of the texels inside each destination, and of no other, leaves the bytes Metal left:
    /// the FNV-1a 64 the probe `copies_past_an_edge.m` printed for each shape, on an Apple M2 Max
    /// (macOS 27.4, 26D5036l).
    #[test]
    fn the_texels_inside_are_the_ones_metal_landed() {
        let probe: [u64; 8] = [
            0x9e10_6943_8178_7995,
            0x5b9b_4497_9c18_0b55,
            0xd4b6_34f6_0eda_b0d9,
            0x9441_b97a_7878_b3f9,
            0x5945_908a_4b15_a925,
            0x929f_1240_cb7d_3435,
            0x4f0e_020b_3c58_efc5,
            0x4bb8_2744_306e_7e25,
        ];
        for (shape, metal) in SHAPES.iter().zip(probe) {
            let hash = (shape.landed().iter()).fold(0xcbf2_9ce4_8422_2325_u64, |hash, &byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
            });
            assert_eq!(hash, metal, "{}", shape.site);
        }
    }
}
