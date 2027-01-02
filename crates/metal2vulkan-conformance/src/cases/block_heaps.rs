//! Pictures of ASTC, ETC2 and EAC blocks placed in a heap.
//!
//! - `compressed-pictures-in-a-heap`: two arrays of blocks, of two formats, at one place of a
//!   private placement heap, by turns. Each turn a blit writes every block of one, and its texels are
//!   then sampled and its blocks copied out (`turn-N`, `turn-N-blocks`); the first has a second turn,
//!   with other blocks. Then, in one command buffer, the second is written, copied into an array of
//!   memory of its own, and the first written over it once more: both show what was written last
//!   (`behind-the-other`, `copied-before`).
//!
//! A texture's blocks are all written before one is read, as Metal asks where another resource was
//! last in its place; so nothing here reads what Metal leaves undefined. The heap is tracked: Metal
//! orders the encoders by it.
//!
//! The formats are [`super::astc_pictures`]' three and two of [`super::etc_pictures`]', each with the
//! next one for its neighbour, and a texel's bound is theirs. Blocks compare exactly.
//!
//! # Why this family is safe
//!
//! Each command is a blit inside its texture or one rectangle of 32 pixels, whose fragment function
//! takes one sample each. The heap is 4 MiB, of which a texture takes some tens of kilobytes.

use super::astc_pictures::{pool, within, Kind, KINDS};
use super::etc_pictures;
use super::sampled_shapes::{shows, Place};
use crate::allowance::Allowance;
use crate::case::{Abort, Handle, SamplerSpec};
use crate::degradation::Degradation;
use crate::heap_query::HeapSpec;
use crate::render::{BlitPass, BlitStep, BufferRows, Plane, ReadAt, RenderWork, TexelPlace};
use crate::scene::{Bench, Scene};
use crate::texture::{Over, TextureRequest};
use crate::texture_query::Storage;
use crate::transcript::Element;
use crate::values::HazardTrackingMode;
use metal2vulkan::metal::{SamplerMipFilter, TextureType};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        // Row: ASTC pixel formats, from Apple2
        // Row: EAC/ETC pixel formats, from Apple2
        Scene::new("compressed-pictures-in-a-heap", pictures)
            .announcing(&[
                Degradation::PixelSamplerScaling,
                Degradation::CompressedTexelDecode,
            ])
            .or(bounds),
    ]
}

/// The formats, each a row.
const HELD: [&Kind; 5] = [
    &KINDS[0],
    &KINDS[1],
    &KINDS[2],
    &etc_pictures::KINDS[1],
    &etc_pictures::KINDS[4],
];

const HEAP: u64 = 4 << 20;
/// Where in the heap both textures lie, a multiple of every size a device aligns one to.
const PLACE: u64 = 1 << 18;

const SIZE: [u32; 2] = [61, 46];
const LEVELS: u32 = 2;
const SLICES: u32 = 2;

/// The turns: which of the two textures each is of.
const TURNS: [usize; 3] = [0, 1, 0];

const BEHIND: &str = "behind-the-other";
const BEFORE: &str = "copied-before";

fn bounds() -> Vec<Allowance> {
    // The sites that show the row's own texture, and those of the other.
    let mut sites = [vec![BEHIND.to_owned()], vec![BEFORE.to_owned()]];
    for (turn, which) in TURNS.into_iter().enumerate() {
        sites[which].push(format!("turn-{turn}"));
    }
    (0..HELD.len())
        .flat_map(|n| {
            let kinds = [HELD[n], HELD[(n + 1) % HELD.len()]];
            let of = |which: usize| within(HELD[n].name, &sites[which], kinds[which].near());
            [of(0), of(1)].concat()
        })
        .collect()
}

/// Each level of each slice, and its size.
fn every() -> impl Iterator<Item = (ReadAt, [u32; 2])> {
    (0..SLICES)
        .flat_map(|slice| (0..LEVELS).map(move |level| (slice, level)))
        .map(|(slice, level)| (ReadAt::new(level, slice), SIZE.map(|side| side >> level)))
}

/// An array of `kind`'s blocks, in memory of its own or at [`PLACE`] of `heap`.
fn array(b: &mut Bench<'_>, kind: &Kind, heap: Option<Handle>) -> Result<Handle, Abort> {
    let [width, height] = SIZE;
    let mut request = TextureRequest::read_2d(kind.format.as_raw(), width, height)
        .levels(LEVELS)
        .private();
    request.texture_type = TextureType::Type2DArray;
    request.slices = SLICES;
    request.over = heap.map(|heap| Over::Heap {
        heap,
        offset: PLACE,
    });
    b.texture(&request)
}

/// The blit of blocks drawn by `seed` over every block of `into`.
fn writes(
    b: &mut Bench<'_>,
    (kind, pool): (&Kind, &[[u8; 16]]),
    seed: u32,
    into: Handle,
) -> Result<RenderWork, Abort> {
    let mut steps = Vec::new();
    for (n, (at, size)) in (0u32..).zip(every()) {
        let (row_pitch, bytes) = kind.level(pool, seed + n, size, 1);
        steps.push(BlitStep::In {
            from: BufferRows {
                buffer: b.buffer(&bytes)?,
                offset: 0,
                row_pitch,
            },
            size,
            into,
            into_place: TexelPlace::first(at),
            plane: Plane::Whole,
        });
    }
    Ok(RenderWork::Blit(BlitPass::new(steps)))
}

/// Emit at `name` eight texels of each level and slice of `texture`, the corners' among them, and at
/// `name-blocks` its blocks.
fn shown(b: &mut Bench<'_>, name: &str, kind: &Kind, texture: Handle) -> Result<(), Abort> {
    let mut nearest = SamplerSpec::new();
    nearest.mip_filter = SamplerMipFilter::Nearest;
    let places: Vec<Place> = every()
        .flat_map(|(at, [width, height])| {
            (0..8).map(move |n| {
                let x = n * 5 % 8 * (width - 1) / 7;
                let y = n * (height - 1) / 7;
                let along = |at: u32, side: u32| (at as f32 + 0.5) / side as f32;
                Place::at([along(x, width), along(y, height), 0.0])
                    .of_layer(at.slice)
                    .of_level(at.level)
            })
        })
        .collect();
    shows(b, name, "pc_at_array", (texture, &nearest), &places)?;

    let bytes_of = |size: [u32; 2]| {
        let [across, down] = kind.across_and_down(size);
        (across * kind.bytes(), across * down * kind.bytes())
    };
    let length: u32 = every().map(|(_, size)| bytes_of(size).1).sum();
    let buffer = b.zeroed(length as usize)?;
    let mut offset = 0;
    let mut steps = Vec::new();
    for (at, size) in every() {
        let (row_pitch, bytes) = bytes_of(size);
        steps.push(BlitStep::Out {
            from: texture,
            from_place: TexelPlace::first(at),
            size,
            into: BufferRows {
                buffer,
                offset,
                row_pitch,
            },
            plane: Plane::Whole,
        });
        offset += u64::from(bytes);
    }
    b.render(&[RenderWork::Blit(BlitPass::new(steps))])?;
    let bytes = b.read(buffer, length as usize)?;
    b.shows(&format!("{name}-blocks"), bytes, Element::U8, kind.bytes());
    Ok(())
}

fn pictures(b: &mut Bench<'_>) {
    for (n, kind) in HELD.into_iter().enumerate() {
        let kinds = [kind, HELD[(n + 1) % HELD.len()]];
        let pools = kinds.map(|kind| pool(kind.format));
        let of = |which: usize| (kinds[which], &pools[which][..]);
        b.row(kind.name, |b| {
            let tracked = HazardTrackingMode::Tracked;
            let heap = HeapSpec::placement(HEAP, Storage::Private).tracked(tracked);
            let heap = b.heap(&heap)?;
            let two = [
                array(b, kinds[0], Some(heap))?,
                array(b, kinds[1], Some(heap))?,
            ];
            for (turn, which) in TURNS.into_iter().enumerate() {
                let written = writes(b, of(which), 16 * turn as u32, two[which])?;
                b.render(&[written])?;
                shown(b, &format!("turn-{turn}"), kinds[which], two[which])?;
            }
            let copy = array(b, kinds[1], None)?;
            let across = every().map(|(at, size)| BlitStep::Across {
                from: two[1],
                from_place: TexelPlace::first(at),
                size,
                into: copy,
                into_place: TexelPlace::first(at),
            });
            let across = RenderWork::Blit(BlitPass::new(across.collect()));
            let work = [
                writes(b, of(1), 64, two[1])?,
                across,
                writes(b, of(0), 80, two[0])?,
            ];
            b.render(&work)?;
            shown(b, BEHIND, kinds[0], two[0])?;
            shown(b, BEFORE, kinds[1], copy)
        });
    }
}
