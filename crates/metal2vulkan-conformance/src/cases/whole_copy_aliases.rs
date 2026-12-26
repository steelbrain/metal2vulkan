//! `blit-whole-copies-onto-an-alias`: `copyFromTexture:toTexture:` between two textures of one
//! placement heap whose memory overlaps, one 256 KiB past the other, either way.
//!
//! Metal's validation layer takes that call between aliases ("blitting between aliasing resources
//! is defined on a placement heap only when using a blit method copying entire texture surfaces"),
//! so the answer is a defined one: every surface of the destination holds what the source's held
//! before the copy, though the copy writes over the source's own memory.
//!
//! The source is written whole in a command buffer of its own, which has completed before the copy
//! is encoded: the heap's resources are not tracked. Of each surface the first, the middle and the
//! last texels are read, 64 of each.
//!
//! Nothing here can fault a GPU: every copy names whole surfaces of textures inside the heap, and
//! there is no shader.

use super::whole_copy_pairs::{read, size, surfaces, write};
use crate::case::{made, Abort, Case, Failure, Input, MetalSource, Side};
use crate::texture_query::Storage;
use crate::transcript::{ByteLayout, Element, Node, Observed, Sites, Value};
use crate::work::{Resource, Step, TextureSpec, Work};
use metal2vulkan::metal::{PixelFormat, TextureUsage};

const HEAP: u64 = 8 << 20;
/// How far the one texture lies past the other: a multiple of what any device aligns one to, and
/// less than the least texture here takes.
const APART: u64 = 256 << 10;
/// The texels read at each place of a surface.
const TEXELS: u64 = 64;

/// A copy: both textures' shape, and where the source and the destination lie in the heap.
struct Row {
    name: &'static str,
    spec: TextureSpec,
    places: [u64; 2],
}

fn rows() -> [Row; 3] {
    let flat = |levels| {
        TextureSpec::texture_2d(PixelFormat::R32Uint.as_raw(), 512, 512)
            .levels(levels)
            .used(TextureUsage::SHADER_READ.as_raw())
    };
    let row = |name, spec, places| Row { name, spec, places };
    [
        row("one-level-on", flat(1), [0, APART]),
        row("one-level-back", flat(1), [APART, 0]),
        row("levels-and-slices", flat(3).array(2), [0, APART]),
    ]
}

/// The word of texel `at` of the source's surfaces, counted through all of them.
fn word(at: u64) -> u32 {
    (at as u32).wrapping_mul(0x9e37_79b1)
}

/// The texels of all of a texture's surfaces.
fn texels(spec: &TextureSpec) -> u64 {
    let of = |level| size(spec, level).iter().product::<u64>();
    surfaces(spec).iter().map(|&(_, level, _)| of(level)).sum()
}

/// The first texel of each place read: a surface's first, one inside it, and its last.
fn places(spec: &TextureSpec) -> Vec<u64> {
    (surfaces(spec).iter())
        .flat_map(|&(_, level, first)| {
            let count = size(spec, level).iter().product::<u64>();
            [0, count / 2 + 7, count - TEXELS].map(|at| first + at)
        })
        .collect()
}

/// Two command buffers a row: the source written; the copy, and the destination read.
fn program() -> Work {
    let mut work = Work::new();
    for Row {
        spec, places: at, ..
    } in rows()
    {
        let heap = work.add(Resource::Heap {
            size: HEAP,
            storage: Storage::Private,
        });
        let [from, to] = at.map(|offset| work.add(Resource::HeapTexture { heap, spec, offset }));
        let words = (0..texels(&spec)).flat_map(|at| word(at).to_le_bytes());
        let source = work.buffer(words.collect());
        let into = work.buffer(vec![0; 4 * texels(&spec) as usize]);
        write(&mut work, source, from, &spec);
        work.step(Step::Commit);
        work.step(Step::CopyWholeTexture { from, to });
        read(&mut work, to, into, &spec);
        work.step(Step::Commit);
        for at in places(&spec) {
            work.step(Step::ReadBuffer {
                buffer: into,
                offset: 4 * at,
                length: 4 * TEXELS as usize,
            });
        }
    }
    work
}

/// The case.
pub struct WholeCopyAliases;

impl Case for WholeCopyAliases {
    fn name(&self) -> &'static str {
        "blit-whole-copies-onto-an-alias"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let input = |row: &Row| {
            let spec = &row.spec;
            let mut words = spec.format.to_le_bytes().to_vec();
            words.push(spec.kind as u8);
            for number in [
                spec.width,
                spec.height,
                spec.levels,
                spec.slices,
                row.places[0],
                row.places[1],
                HEAP,
                TEXELS,
            ] {
                words.extend(number.to_le_bytes());
            }
            Input::bytes(row.name, &words)
        };
        Ok(rows().iter().map(input).collect())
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
        let mut reads = done.reads.iter();
        for row in rows() {
            let bytes: Vec<u8> = (reads.by_ref().take(places(&row.spec).len()).flatten())
                .copied()
                .collect();
            let layout = ByteLayout::buffer(0, bytes.len() as u64, Element::U32);
            sites.push(Node::leaf(row.name, Observed::bytes(bytes, layout)));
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

    /// Metal's recording is the source's texels from before the copy, at every place read.
    #[test]
    fn metal_left_the_source_s_texels_from_before_the_copy() {
        let root = only_outcome("blit-whole-copies-onto-an-alias").root;
        for row in rows() {
            let want: Vec<u8> = (places(&row.spec).iter())
                .flat_map(|&at| (at..at + TEXELS).flat_map(|at| word(at).to_le_bytes()))
                .collect();
            let Some(Value::Bytes(got)) = root.child(row.name).map(|node| &node.observed.value)
            else {
                panic!("{} holds no bytes", row.name);
            };
            assert_eq!(*got, want, "{}", row.name);
        }
    }
}
