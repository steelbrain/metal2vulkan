//! Every level of a depth texture written by a copy and read right behind it, level 0 first.
//!
//! A small level's texels share a device's memory with its neighbours', and what orders a copy's
//! writes before a read of them has to reach that memory whichever level it names. So each level is
//! written alone and read before the next one is written, and then written and read once more with
//! other depths, so that a cache may hold the level's bytes of before.
//!
//! | site | how the level is written |
//! |---|---|
//! | `copied/…` | by a blit from a buffer, which a second blit of the same encoder copies out |
//! | `replaced/…` | by `replaceRegion:`, and a command buffer's blit copies it out |
//!
//! | site | the texture, `Depth32Float` | its levels |
//! |---|---|---|
//! | `…/16-of-3` | 16 x 16 texels, 3 levels | all |
//! | `…/64-of-7` | 64 x 64 texels, 7 levels | 0 and 1 |
//! | `…/256-of-3` | 256 x 256 texels, 3 levels | 2, the last |
//! | `…/256-of-9` | 256 x 256 texels, 9 levels | 2 and 3 |
//!
//! Under each a site a level and turn. Each depth is a number of 1/65536ths of its own within its
//! level, below 1, which a float holds exactly. Nothing here can fault a GPU: no shader, and copies
//! of whole levels alone.

use crate::allowance::Allowance;
use crate::case::{call, Abort, Case, Input, MetalSource, Side};
use crate::transcript::{ByteLayout, Element, Gaps, Node, Observed, Sites, Value};
use crate::work::{Plane, Rect, Resource, Step, Storage, TextureSpec, Work};
use metal2vulkan::metal::{PixelFormat, TextureUsage};

/// The bytes of a texel.
const TEXEL: u64 = 4;

/// Each texture: its name, its side, how many levels it has and which are written and read.
const TEXTURES: [(&str, u64, u64, &[u64]); 4] = [
    ("16-of-3", 16, 3, &[0, 1, 2]),
    ("64-of-7", 64, 7, &[0, 1]),
    ("256-of-3", 256, 3, &[2]),
    ("256-of-9", 256, 9, &[2, 3]),
];

/// What writes a level.
const WRITERS: [&str; 2] = ["copied", "replaced"];

/// The case.
pub struct DepthLevelWrites;

/// The texels of a level `side` texels a side, the `level`th, at its first or second turn.
fn texels(level: u64, turn: u64, side: u64) -> Vec<u8> {
    (0..side * side)
        .map(|at| (at * 3 + level * 1000 + turn * 20000 + 1) % 65536)
        .flat_map(|code| (code as f32 / 65536.0).to_le_bytes())
        .collect()
}

/// Each of `levels` twice, in turn.
fn turns(levels: &[u64]) -> impl Iterator<Item = (u64, u64)> + '_ {
    levels.iter().flat_map(|&level| [(level, 0), (level, 1)])
}

/// The program that writes and reads each of `levels` of one texture, a read a level and turn.
fn work(replaced: bool, side: u64, many: u64, levels: &[u64]) -> Work {
    let mut work = Work::new();
    let texture = work.add(Resource::Texture {
        spec: TextureSpec {
            levels: many,
            storage: Storage::Shared,
            render_target: true,
            usage: Some(
                TextureUsage::SHADER_READ
                    .union(TextureUsage::RENDER_TARGET)
                    .as_raw(),
            ),
            ..TextureSpec::texture_2d(PixelFormat::Depth32Float.as_raw(), side, side)
        },
    });
    for (level, turn) in turns(levels) {
        let wide = side >> level;
        let (row, bytes) = (wide * TEXEL, texels(level, turn, wide));
        let length = bytes.len();
        let out = work.buffer(vec![0xee; length]);
        if replaced {
            work.step(Step::ReplaceRegion {
                texture,
                level,
                slice: 0,
                region: Rect::new(0, 0, wide, wide),
                bytes,
                rows: wide,
                bytes_per_row: row,
                bytes_per_image: 0,
            });
        } else {
            let buffer = work.buffer(bytes);
            work.step(Step::CopyBufferToTexture {
                buffer,
                offset: 0,
                bytes_per_row: row,
                bytes_per_image: 0,
                size: [wide, wide, 1],
                texture,
                slice: 0,
                level,
                origin: [0; 3],
                plane: Plane::Whole,
            });
        }
        work.step(Step::CopyTextureToBuffer {
            texture,
            slice: 0,
            level,
            origin: [0; 3],
            size: [wide, wide, 1],
            buffer: out,
            offset: 0,
            bytes_per_row: row,
            bytes_per_image: 0,
            plane: Plane::Whole,
        });
        work.step(Step::Commit);
        work.step(Step::ReadBuffer {
            buffer: out,
            offset: 0,
            length,
        });
    }
    work
}

impl Case for DepthLevelWrites {
    fn name(&self) -> &'static str {
        // Row: none, core Metal
        "depth-levels-copied-and-read-in-turn"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // A copy from a buffer into a 32-bit float depth carries a note of depths outside 0 to 1
        // (`restricted-depth-upload`). Every depth here lies between them, so no byte moves.
        vec![crate::replay::notice_allowance(
            crate::degradation::Degradation::RestrictedDepthUpload.code(),
        )]
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut words = Vec::new();
        for (name, side, many, levels) in TEXTURES {
            words.extend(name.as_bytes());
            for word in [side, many].iter().chain(levels) {
                words.extend(word.to_le_bytes());
            }
        }
        Ok(vec![
            Input::bytes("writers", WRITERS.concat().as_bytes()),
            Input::bytes("textures", &words),
            Input::bytes("texels", &texels(1, 1, 64)),
        ])
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        for writer in WRITERS {
            for (name, wide, many, levels) in TEXTURES {
                let site = format!("{writer}/{name}");
                let work = work(writer == "replaced", wide, many, levels);
                let done = call(sites, &site, side.work(&work), |_| Value::Absent)?;
                for ((level, turn), texels) in turns(levels).zip(done.reads) {
                    let wide = u32::try_from(wide >> level).expect("a side in a u32");
                    let layout =
                        ByteLayout::rows(wide, Element::F32, wide, wide * 4, Gaps::Ignored);
                    sites.push(Node::leaf(
                        format!("{site}/level-{level}/turn-{turn}"),
                        Observed::bytes(texels, layout),
                    ));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// No two texels of a level the case writes hold one depth, none is nothing, which a texture nobody wrote
    /// holds, and no texel of a level holds one depth at both turns.
    #[test]
    fn a_level_s_depths_are_its_own() {
        for (level, side) in (TEXTURES.iter())
            .flat_map(|&(_, side, _, levels)| levels.iter().map(move |at| (*at, side >> at)))
        {
            let [before, bytes] = [0, 1].map(|turn| texels(level, turn, side));
            assert!(!before.as_chunks::<4>().0.contains(&[0; 4]));
            let mut both = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .zip(before.as_chunks::<4>().0);
            assert!(both.all(|(a, b)| a != b));
            let mut seen: Vec<[u8; 4]> = bytes.as_chunks::<4>().0.to_vec();
            assert!(!seen.contains(&[0; 4]));
            seen.sort_unstable();
            seen.dedup();
            assert_eq!(seen.len() as u64, side * side);
        }
    }
}
