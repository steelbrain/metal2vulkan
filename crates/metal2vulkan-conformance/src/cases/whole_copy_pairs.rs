//! `blit-whole-copies-of-unlike-textures`: `copyFromTexture:toTexture:` between two textures that
//! differ in their first level's size, their level count, their slice count or their type.
//!
//! `MTLBlitCommandEncoder.h` states the rule: the first level of one texture pairs with the level
//! of the other that has its size, then as many levels and slices copy as both hold.
//! `blit-whole-texture-copy` asks it of two textures of one shape and `blit-whole-cube-copies` of
//! two cubes; every pair here is of two shapes, and each states the surfaces the copy moves and
//! the ones it leaves. The destination is written first and read whole after the copy, so a
//! surface that moved when it should not, or stayed, is a word that differs.
//!
//! Only pairs the header's rule covers are here: where neither texture has a level of the other's
//! first level's size, the header states no copy.
//!
//! Nothing here can fault a GPU: every copy names whole surfaces of the program's own textures, and
//! there is no shader.

use crate::case::{made, Abort, Case, Failure, Input, MetalSource, Side};
use crate::transcript::{ByteLayout, Element, Node, Observed, Sites, Value};
use crate::work::{Plane, Resource, Step, TextureKind, TextureSpec, Work};
use metal2vulkan::metal::{PixelFormat, TextureUsage};

/// The word every texel of a destination holds before its copy.
const BEFORE: u32 = 0xcdcd_cdcd;

/// Two textures of the walk.
struct Pair {
    name: &'static str,
    from: TextureSpec,
    to: TextureSpec,
}

fn flat(side: u64, levels: u64) -> TextureSpec {
    TextureSpec::texture_2d(PixelFormat::R32Uint.as_raw(), side, side)
        .levels(levels)
        .used(TextureUsage::SHADER_READ.as_raw())
}

/// Every pair, by the rule it reads.
fn pairs() -> Vec<Pair> {
    let pair = |name, from, to| Pair { name, from, to };
    vec![
        pair("source-one-level-larger", flat(8, 4), flat(4, 3)),
        pair("destination-one-level-larger", flat(4, 3), flat(8, 4)),
        pair("odd-sides", flat(7, 3), flat(3, 2)),
        pair("one-level-into-four", flat(8, 1), flat(8, 4)),
        pair("four-levels-into-one", flat(8, 4), flat(8, 1)),
        pair("last-level-alone", flat(8, 4), flat(1, 1)),
        pair(
            "three-slices-into-two",
            flat(4, 2).array(3),
            flat(4, 3).array(2),
        ),
        pair(
            "two-slices-into-three",
            flat(4, 3).array(2),
            flat(4, 2).array(3),
        ),
        pair("volume-levels", flat(8, 2).volume(4), flat(4, 2).volume(2)),
        pair("array-into-cube", flat(4, 3).array(6), flat(4, 3).cube(4)),
    ]
}

/// The slices a copy names of `spec`: a cube's six faces among them.
fn slices(spec: &TextureSpec) -> u64 {
    match spec.kind {
        TextureKind::Cube | TextureKind::CubeArray => 6 * spec.slices,
        _ => spec.slices,
    }
}

pub(super) fn size(spec: &TextureSpec, level: u64) -> [u64; 3] {
    [spec.width, spec.height, spec.depth].map(|axis| (axis >> level).max(1))
}

/// Each surface of `spec`, slice by slice and level by level, with its first word in a buffer that
/// holds them all tight.
pub(super) fn surfaces(spec: &TextureSpec) -> Vec<(u64, u64, u64)> {
    let mut at = 0;
    let mut out = Vec::new();
    for slice in 0..slices(spec) {
        for level in 0..spec.levels {
            out.push((slice, level, at));
            at += size(spec, level).iter().product::<u64>();
        }
    }
    out
}

/// The words a texture of `spec` is written with: its slice, its level and the texel's place in
/// that surface.
fn words(spec: &TextureSpec) -> Vec<u32> {
    let mut out = Vec::new();
    for (slice, level, _) in surfaces(spec) {
        let texels = size(spec, level).iter().product::<u64>();
        out.extend((0..texels).map(|texel| {
            u32::try_from((slice + 1) << 16 | (level + 1) << 12 | texel).unwrap_or(u32::MAX)
        }));
    }
    out
}

pub(super) fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// Bytes of a level's rows and of its images.
fn pitches([width, height, _]: [u64; 3]) -> (u64, u64) {
    (width * 4, width * height * 4)
}

pub(super) fn write(work: &mut Work, buffer: usize, texture: usize, spec: &TextureSpec) {
    for (slice, level, word) in surfaces(spec) {
        let size = size(spec, level);
        let (bytes_per_row, bytes_per_image) = pitches(size);
        work.step(Step::CopyBufferToTexture {
            buffer,
            offset: word * 4,
            bytes_per_row,
            bytes_per_image,
            size,
            texture,
            slice,
            level,
            origin: [0; 3],
            plane: Plane::Whole,
        });
    }
}

pub(super) fn read(work: &mut Work, texture: usize, buffer: usize, spec: &TextureSpec) {
    for (slice, level, word) in surfaces(spec) {
        let size = size(spec, level);
        let (bytes_per_row, bytes_per_image) = pitches(size);
        work.step(Step::CopyTextureToBuffer {
            texture,
            slice,
            level,
            origin: [0; 3],
            size,
            buffer,
            offset: word * 4,
            bytes_per_row,
            bytes_per_image,
            plane: Plane::Whole,
        });
    }
}

/// One command buffer a pair: both textures written, the copy, the destination read.
fn program() -> Work {
    let mut work = Work::new();
    for pair in pairs() {
        let from = work.add(Resource::Texture { spec: pair.from });
        let to = work.add(Resource::Texture { spec: pair.to });
        let source = work.buffer(bytes(&words(&pair.from)));
        let before = vec![BEFORE; words(&pair.to).len()];
        let length = before.len() * 4;
        let before = work.buffer(bytes(&before));
        let into = work.buffer(vec![0; length]);
        write(&mut work, before, to, &pair.to);
        write(&mut work, source, from, &pair.from);
        work.step(Step::CopyWholeTexture { from, to });
        read(&mut work, to, into, &pair.to);
        work.step(Step::Commit);
        work.step(Step::ReadBuffer {
            buffer: into,
            offset: 0,
            length,
        });
    }
    work
}

/// The case.
pub struct WholeCopyPairs;

impl Case for WholeCopyPairs {
    fn name(&self) -> &'static str {
        "blit-whole-copies-of-unlike-textures"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let input = |pair: &Pair| {
            let mut words = Vec::new();
            for spec in [&pair.from, &pair.to] {
                words.extend(spec.format.to_le_bytes());
                words.push(spec.kind as u8);
                for axis in [
                    spec.width,
                    spec.height,
                    spec.depth,
                    spec.levels,
                    spec.slices,
                ] {
                    words.extend(axis.to_le_bytes());
                }
            }
            Input::bytes(pair.name, &words)
        };
        Ok(pairs().iter().map(input).collect())
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let work = program();
        let done = made(sites, "work", side.work(&work))?;
        if done.reads.len() != work.reads() {
            return Err(Abort {
                at: "work".to_owned(),
                failure: Failure::named(
                    "UnansweredRead",
                    format!("{} of {} reads", done.reads.len(), work.reads()),
                ),
            });
        }
        for (pair, bytes) in pairs().iter().zip(&done.reads) {
            let layout = ByteLayout::buffer(0, bytes.len() as u64, Element::U32);
            sites.push(Node::leaf(
                pair.name,
                Observed::bytes(bytes.clone(), layout),
            ));
        }
        sites.push(Node::leaf(
            "statuses",
            Observed::value(Value::Lines(done.statuses)),
        ));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recording::only_outcome;

    /// The first pair of levels the header's rule names, the source's and the destination's.
    fn paired(from: &TextureSpec, to: &TextureSpec) -> Option<(u64, u64)> {
        let holds = |of: &TextureSpec, first| (0..of.levels).find(|at| size(of, *at) == first);
        holds(from, size(to, 0))
            .map(|level| (level, 0))
            .or_else(|| holds(to, size(from, 0)).map(|level| (0, level)))
    }

    /// Every pair has a first pair of levels, and leaves a surface of one of its textures out, so
    /// no pair asks what two textures of one shape answer; the array into a cube differs by type.
    #[test]
    fn every_pair_is_of_two_shapes_the_rule_covers() {
        for pair in pairs() {
            assert!(paired(&pair.from, &pair.to).is_some(), "{}", pair.name);
            let shape = |spec: &TextureSpec| (spec.kind, size(spec, 0), spec.levels, spec.slices);
            assert_ne!(shape(&pair.from), shape(&pair.to), "{}", pair.name);
        }
    }

    /// Metal's recording is the header's rule: the paired surfaces hold the source's words and
    /// every other surface its own.
    #[test]
    fn metal_copied_the_surfaces_the_header_pairs() {
        let root = only_outcome("blit-whole-copies-of-unlike-textures").root;
        for pair in pairs() {
            let (from_level, to_level) = paired(&pair.from, &pair.to).expect("a first pair");
            let levels = (pair.from.levels - from_level).min(pair.to.levels - to_level);
            let slices = slices(&pair.from).min(slices(&pair.to));
            let mut want = Vec::new();
            for (slice, level, _) in surfaces(&pair.to) {
                let texels = size(&pair.to, level).iter().product::<u64>();
                let copied = slice < slices && (to_level..to_level + levels).contains(&level);
                want.extend((0..texels).map(|texel| {
                    let source = level.wrapping_sub(to_level).wrapping_add(from_level);
                    match copied {
                        true => ((slice + 1) << 16 | (source + 1) << 12 | texel) as u32,
                        false => BEFORE,
                    }
                }));
            }
            let Some(Value::Bytes(got)) = root.child(pair.name).map(|node| &node.observed.value)
            else {
                panic!("{} holds no bytes", pair.name);
            };
            assert_eq!(*got, bytes(&want), "{}", pair.name);
        }
    }
}
