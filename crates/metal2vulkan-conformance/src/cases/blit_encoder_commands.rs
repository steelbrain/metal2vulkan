//! The blit encoder's commands no other case encodes: the two un-optioned copy selectors, the two
//! whole-texture copies, the mipmap filter, the four layout hints, the two host
//! synchronizations and a fence between two of one command buffer's encoders.
//!
//! `MTLBlitCommandEncoder` has twenty-two implemented items and the suite reached five of them: a
//! region copy each way, a texture-to-texture region copy, a buffer fill and a buffer copy. The
//! twelve cases here drive thirteen more. Each is read the same way the family's existing cases are
//! read: **every byte of the read-back, the bytes a copy must not touch included**. A destination
//! buffer is made holding one guard byte, `0x7e`, and each copy is given a slot wider than its
//! region, so a copy that ran long, landed at the wrong offset or wrote a row's padding shows up
//! as a guard byte that moved rather than as a value nobody looked at.
//!
//! - [`whole_texture_copy`]: `copyFromTexture:toTexture:` between two 4 by 4 `R32Uint` arrays of
//!   three levels and two slices, the destination written first so every byte compared is a byte
//!   the case wrote. It pins **which levels and which slices** that selector pairs, which is the
//!   whole content of a call that names no region at all.
//! - [`texture_slice_counts`]: the same pair under
//!   `copyFromTexture:sourceSlice:sourceLevel:toTexture:destinationSlice:destinationLevel:
//!   sliceCount:levelCount:`, two slices of two levels from level 1 — so level 0 of both slices
//!   must still read what the case wrote into it and levels 1 and 2 must read the source's.
//! - [`whole_cube_copies`]: a cube of three levels onto a cube under `copyFromTexture:toTexture:`,
//!   and four of its faces at two of its levels into slices 1 to 4 of a five-slice array under the
//!   counted call. A cube's `arrayLength` is 1 and it has six faces, so the first says **whether
//!   the whole copy counts faces or array elements**, which Apple's header leaves open.
//! - [`slices_onto_later_ones`]: the same call within one texture, two slices onto the two behind
//!   them and then the last slice onto the first, so nothing is read after it was written over.
//! - [`fills_in_a_row`]: ten `fillBuffer:range:value:` calls of one encoder, adjacent and apart, of
//!   one value and of others, one back over an earlier one, with a copy out between them and one
//!   behind them.
//! - [`texture_counts_of_none`]: the same call with `sliceCount` 0 and with `levelCount` 0. Plain
//!   Metal copies nothing for either, so the row's answer is a negative fact and the destination's
//!   own bytes, and a side that moved a texel emits bytes where Metal emits the fact.
//! - [`generated_mipmaps`]: `generateMipmapsForTexture:` over an 8 by 8 `RGBA8Unorm` texture of
//!   four levels, every level read back. **The one case here whose answer is a filter's rather
//!   than a move's**, so it is its own case: an implementation whose box filter rounds otherwise,
//!   or weights the corners otherwise, diverges here and in none of the others.
//! - [`generated_slice_mipmaps`]: the same call over an array, a cube and a 3D texture whose slices
//!   hold one color each: which slices and planes each level is filtered from.
//! - [`generated_srgb_view_mipmaps`]: the same call over the texture's `RGBA8Unorm_sRGB` view,
//!   whose texels decode by a curve: Metal averages the view's linear values, not the texture's.
//! - [`generated_xr_mipmaps`] and [`generated_xra_mipmaps`]: the same filter over a 64 by 64
//!   `Shared` extended-range texture of seven levels (`BGR10_XR`, `BGRA10_XR`), as a consumer
//!   uploads one: level 0 written with `replaceRegion:` and read back with `getBytes:` before the
//!   filter runs (the host round trip of the format at that size), then every level read back
//!   with `getBytes:` after it.
//! - [`optimized_contents`]: the four layout hints —
//!   `optimizeContentsForCPUAccess:`, `optimizeContentsForGPUAccess:slice:level:`,
//!   `optimizeContentsForCPUAccess:slice:level:` and `optimizeContentsForGPUAccess:` — encoded
//!   between a copy in and a copy out **of one command buffer**, so the bytes read back are the
//!   bytes those four hints were asked about and not a second run's.
//! - [`synchronized_managed_buffer`]: `synchronizeResource:` of a `Managed` buffer, read by the
//!   host through `contents`. This is the one case of the family whose call is **load-bearing on
//!   our own leg**: the runtime keeps a managed buffer's host copy apart from the device's, and
//!   nothing but this call copies the device's writes back into it. The buffer is given a known
//!   byte and synchronized once before the fill the case is about, so the bytes outside that fill
//!   are bytes the case wrote.
//! - [`synchronized_managed_texture`]: `synchronizeTexture:slice:level:` of a `Managed` texture,
//!   read by the host with `getBytes:` at a pitch six times its row — so the answer holds the
//!   padding between the rows and after the last one, which no device write may touch.
//! - [`unoptioned_copies`]: the two selectors that take **no** `MTLBlitOption`, beside the two
//!   that do, over the same bytes in one command buffer. Our runtime binds one method for each
//!   pair (Apple's header defines the shorter selector as the longer one with
//!   `MTLBlitOptionNone`), so what this case can still catch is **Metal's** two selectors
//!   disagreeing, and that is the honest claim: it exercises the item and holds Metal to its own
//!   equivalence, and it cannot fail on our side alone.
//! - [`fenced_encoders`]: `updateFence:` on one blit encoder of a command buffer and
//!   `waitForFence:` on the next, with the copy in before the fence and the copy out after it.
//!   Stated plainly: **Metal orders a command buffer's encoders anyway**, so the fence is
//!   redundant here and this case does not prove it orders anything. What it pins is that
//!   encoding the pair changes none of the bytes, which is what a consumer that encodes fences
//!   defensively needs, and it is what makes the two items exercised rather than named.
//!
//! # Why every case here is safe
//!
//! Every command is a blit the program's own resources are the operands of, every region lies
//! inside its level and slice (`every_region_lies_inside_its_texture`), there is no shader, no
//! draw, no dispatch and no loop, and every wait is bounded. The mipmap case names an
//! uncompressed, linearly filterable colour format, which is the shape `generateMipmapsForTexture:`
//! is defined for. Nothing allocates more than a few kibibytes.

use crate::case::{made, Abort, Case, Failure, Input, MetalSource, Side};
use crate::transcript::{ByteLayout, Element, Negative, Node, Observed, Sites, Value};
use crate::work::{Plane, Rect, Resource, Step, Storage, TextureSpec, Work};
use metal2vulkan::metal::{PixelFormat, TextureUsage};

/// The byte every read-back buffer is made holding, so the bytes no copy wrote are a value the
/// case put there rather than whatever the allocator left.
const GUARD: u8 = 0x7e;

/// The byte a destination texture is written with before the copy the case is about, so a texel
/// the copy left alone is a recorded value too.
const BEFORE: u8 = 0xcd;

/// Bytes between one read-back slot's start and the next: wider than the widest region any case
/// reads into one, so each slot carries its own padding after the region.
const SLOT: usize = 320;

/// Bytes of guard before the first slot, so a copy that landed short of its offset shows.
const LEAD: usize = 32;

/// `length` bytes, byte `i` holding `i % 251`: a period no power of two divides, so a copy that
/// lands at the wrong offset shows in the values and not only in the guard.
fn counting(length: usize) -> Vec<u8> {
    (0..length).map(|index| (index % 251) as u8).collect()
}

/// The read-back buffer for `slots` slots: guard throughout, with the lead-in before the first.
fn read_back(slots: usize) -> Vec<u8> {
    vec![GUARD; LEAD + slots * SLOT]
}

/// Where slot `at` of a read-back buffer starts.
fn slot_at(at: usize) -> u64 {
    (LEAD + at * SLOT) as u64
}

/// The levels of a texture `width` by `width`, as their width and their bytes a texel: level `l`
/// is `width >> l` wide, down to one texel.
fn level_widths(width: u64, levels: u64) -> Vec<u64> {
    (0..levels).map(|level| (width >> level).max(1)).collect()
}

/// The 4 by 4 `R32Uint` array of three levels and two slices the texture-copy cases use. Both the
/// source and the destination are one of these, so every level pairs with one of its own size and
/// the copies the cases make are the shapes those selectors are defined for.
fn array_spec() -> TextureSpec {
    TextureSpec::texture_2d(PixelFormat::R32Uint.as_raw(), ARRAY_WIDTH, ARRAY_WIDTH)
        .levels(ARRAY_LEVELS)
        .array(ARRAY_SLICES)
        .used(TextureUsage::SHADER_READ.as_raw())
}

/// The array textures' extent, levels and slices.
const ARRAY_WIDTH: u64 = 4;
const ARRAY_LEVELS: u64 = 3;
const ARRAY_SLICES: u64 = 2;

/// Bytes one texel of the array textures takes.
const ARRAY_TEXEL: u64 = 4;

/// Each (slice, level) of an array of `slices` slices, or of a cube's six faces, of the array
/// textures' extent and levels, in the order the programs write and read them, with
/// the level's width and the bytes it holds.
fn array_regions(slices: u64) -> Vec<(u64, u64, u64, u64)> {
    let widths = level_widths(ARRAY_WIDTH, ARRAY_LEVELS);
    let mut out = Vec::new();
    for slice in 0..slices {
        for (level, width) in widths.iter().enumerate() {
            out.push((slice, level as u64, *width, width * width * ARRAY_TEXEL));
        }
    }
    out
}

/// The bytes a buffer holds that writes every region of a texture of `slices` slices, packed in
/// [`array_regions`]'s order with each level's rows tight.
fn array_source(slices: u64, byte: Option<u8>) -> Vec<u8> {
    let total: u64 = array_regions(slices)
        .iter()
        .map(|(_, _, _, bytes)| bytes)
        .sum();
    match byte {
        Some(byte) => vec![byte; total as usize],
        None => counting(total as usize),
    }
}

/// Where the region at `index` of [`array_regions`] starts in an [`array_source`] buffer.
fn array_offset(slices: u64, index: usize) -> u64 {
    array_regions(slices)
        .iter()
        .take(index)
        .map(|(_, _, _, bytes)| bytes)
        .sum()
}

/// Write every region of `texture`, of `slices` slices, from `buffer`, which holds them in
/// [`array_regions`]'s order.
fn write_array(work: &mut Work, buffer: usize, texture: usize, slices: u64) {
    for (at, (slice, level, width, _)) in array_regions(slices).into_iter().enumerate() {
        work.step(Step::CopyBufferToTexture {
            buffer,
            offset: array_offset(slices, at),
            bytes_per_row: width * ARRAY_TEXEL,
            bytes_per_image: 0,
            size: [width, width, 1],
            texture,
            slice,
            level,
            origin: [0, 0, 0],
            plane: Plane::Whole,
        });
    }
}

/// Read every region of `texture`, of `slices` slices, into its own slot of `into`.
fn read_array(work: &mut Work, texture: usize, into: usize, slices: u64) {
    for (at, (slice, level, width, _)) in array_regions(slices).into_iter().enumerate() {
        work.step(Step::CopyTextureToBuffer {
            texture,
            slice,
            level,
            origin: [0, 0, 0],
            size: [width, width, 1],
            buffer: into,
            offset: slot_at(at),
            bytes_per_row: width * ARRAY_TEXEL,
            bytes_per_image: 0,
            plane: Plane::Whole,
        });
    }
}

/// A read-back buffer's bytes as a site: every byte compared, guard included, so the padding
/// around each region is a field of the answer.
fn bytes_site(name: &str, bytes: Vec<u8>) -> Node {
    let length = bytes.len() as u64;
    Node::leaf(
        name,
        Observed::bytes(bytes, ByteLayout::buffer(0, length, Element::U8)),
    )
}

/// The command buffers' statuses, in commit order.
fn statuses_site(statuses: Vec<String>) -> Node {
    Node::leaf("statuses", Observed::value(Value::Lines(statuses)))
}

/// One case of the family: its name, the program it runs, the sites it emits and what it feeds its
/// run.
struct Row {
    /// The case's name: its recording's file name, and its row in the report.
    case: &'static str,
    /// The program the case runs.
    program: fn() -> Work,
    /// The sites the case emits from what the program read.
    sites: fn(&crate::work::Done) -> Vec<Node>,
    /// What the case sets that no resource's bytes carry, as its input fingerprint.
    parameters: fn() -> Vec<u8>,
}

/// A case of the family: one row.
pub struct BlitEncoderCommands {
    row: &'static Row,
}

impl Case for BlitEncoderCommands {
    fn name(&self) -> &'static str {
        self.row.case
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        // Every byte the program feeds its run, in resource order, and the geometry of every step:
        // either moving makes the recording's answer another program's.
        let work = (self.row.program)();
        let mut inputs = Vec::new();
        for (at, resource) in work.resources.iter().enumerate() {
            match resource {
                Resource::Buffer { bytes } => {
                    inputs.push(Input::bytes(format!("buffer:{at}"), bytes));
                }
                Resource::UnwrittenBuffer { length, storage } => {
                    let mut words = length.to_le_bytes().to_vec();
                    words.extend(storage.word().as_bytes());
                    inputs.push(Input::bytes(format!("unwritten-buffer:{at}"), &words));
                }
                Resource::Texture { spec } => {
                    inputs.push(Input::bytes(format!("texture:{at}"), &spec_words(spec)));
                }
                Resource::Fence => {
                    inputs.push(Input::bytes(format!("fence:{at}"), b"newFence"));
                }
                Resource::View {
                    texture,
                    format,
                    level,
                    level_count,
                    slice,
                    slice_count,
                    kind,
                } => {
                    let mut words = Vec::new();
                    for word in [
                        *texture as u64,
                        u64::from(*format),
                        *level,
                        *level_count,
                        *slice,
                        *slice_count,
                        u64::from(kind.is_some()),
                    ] {
                        words.extend(word.to_le_bytes());
                    }
                    inputs.push(Input::bytes(format!("view:{at}"), &words));
                }
                other => {
                    return Err(format!(
                        "{}: resource {at} is {other:?}, which this family does not state",
                        self.row.case
                    ))
                }
            }
        }
        inputs.push(Input::bytes("steps", &(self.row.parameters)()));
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let work = (self.row.program)();
        let done = made(sites, "work", side.work(&work))?;
        if done.reads.len() != work.reads() {
            return Err(Abort {
                at: "work".to_owned(),
                failure: Failure::named(
                    "UnansweredRead",
                    format!(
                        "the run answered {} of {} reads",
                        done.reads.len(),
                        work.reads()
                    ),
                ),
            });
        }
        for node in (self.row.sites)(&done) {
            sites.push(node);
        }
        Ok(())
    }
}

/// Every field of a texture a case of this family states, as the words its fingerprint covers.
fn spec_words(spec: &TextureSpec) -> Vec<u8> {
    let mut words = spec.format.to_le_bytes().to_vec();
    for axis in [
        spec.width,
        spec.height,
        spec.depth,
        spec.levels,
        spec.slices,
    ] {
        words.extend(axis.to_le_bytes());
    }
    words.extend(spec.storage.word().as_bytes());
    words.extend(spec.usage.unwrap_or(0).to_le_bytes());
    words
}

/// `copyFromTexture:toTexture:` between two arrays of the same shape.
static WHOLE_TEXTURE: Row = Row {
    case: "blit-whole-texture-copy",
    program: || {
        let mut work = Work::new();
        let source = work.add(Resource::Texture { spec: array_spec() });
        let destination = work.add(Resource::Texture { spec: array_spec() });
        let written = work.buffer(array_source(ARRAY_SLICES, None));
        let before = work.buffer(array_source(ARRAY_SLICES, Some(BEFORE)));
        let into = work.buffer(read_back(array_regions(ARRAY_SLICES).len()));
        let left = work.buffer(read_back(array_regions(ARRAY_SLICES).len()));
        // The destination's starting bytes, so every byte the case compares is one it wrote, then
        // the source's, then the one copy, then both read back: all in one command buffer, so the
        // read-back is of what this copy left rather than of a second run's.
        write_array(&mut work, before, destination, ARRAY_SLICES);
        write_array(&mut work, written, source, ARRAY_SLICES);
        work.step(Step::CopyWholeTexture {
            from: source,
            to: destination,
        });
        read_array(&mut work, destination, into, ARRAY_SLICES);
        read_array(&mut work, source, left, ARRAY_SLICES);
        work.step(Step::Commit);
        for buffer in [into, left] {
            work.step(Step::ReadBuffer {
                buffer,
                offset: 0,
                length: read_back(array_regions(ARRAY_SLICES).len()).len(),
            });
        }
        work
    },
    sites: |done| {
        let read = |at: usize| done.reads.get(at).cloned().unwrap_or_default();
        vec![
            bytes_site("destination", read(0)),
            bytes_site("source", read(1)),
            statuses_site(done.statuses.clone()),
        ]
    },
    parameters: || b"copyFromTexture:toTexture:".to_vec(),
};

/// The slices and the levels [`texture_slice_counts`] copies, from level 1 of slice 0.
const COUNTS: (u64, u64, u64, u64) = (0, 1, ARRAY_SLICES, 2);

/// `copyFromTexture:...sliceCount:levelCount:` over two slices of two levels.
static SLICE_COUNTS: Row = Row {
    case: "blit-texture-slice-and-level-counts",
    program: || {
        let (slice, level, slices, levels) = COUNTS;
        let mut work = Work::new();
        let source = work.add(Resource::Texture { spec: array_spec() });
        let destination = work.add(Resource::Texture { spec: array_spec() });
        let written = work.buffer(array_source(ARRAY_SLICES, None));
        let before = work.buffer(array_source(ARRAY_SLICES, Some(BEFORE)));
        let into = work.buffer(read_back(array_regions(ARRAY_SLICES).len()));
        write_array(&mut work, before, destination, ARRAY_SLICES);
        write_array(&mut work, written, source, ARRAY_SLICES);
        work.step(Step::CopyTextureSlices {
            from: source,
            from_slice: slice,
            from_level: level,
            to: destination,
            to_slice: slice,
            to_level: level,
            slice_count: slices,
            level_count: levels,
        });
        read_array(&mut work, destination, into, ARRAY_SLICES);
        work.step(Step::Commit);
        work.step(Step::ReadBuffer {
            buffer: into,
            offset: 0,
            length: read_back(array_regions(ARRAY_SLICES).len()).len(),
        });
        work
    },
    sites: |done| {
        vec![
            bytes_site(
                "destination",
                done.reads.first().cloned().unwrap_or_default(),
            ),
            statuses_site(done.statuses.clone()),
        ]
    },
    parameters: || {
        let (slice, level, slices, levels) = COUNTS;
        [slice, level, slices, levels]
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect()
    },
};

/// The faces and the levels [`whole_cube_copies`] copies by count, from face 2 at level 1, into the
/// slices from 1 of an array of five.
const FACE_COUNTS: (u64, u64, u64, u64) = (2, 1, 4, 2);
const FACES: u64 = 6;
const FACES_INTO: (u64, u64) = (5, 1);

/// `copyFromTexture:toTexture:` between two cubes, and `copyFromTexture:...sliceCount:levelCount:`
/// from four of the first's faces into an array.
static WHOLE_CUBE: Row = Row {
    case: "blit-whole-cube-copies",
    program: || {
        let (face, level, faces, levels) = FACE_COUNTS;
        let (slices, to_slice) = FACES_INTO;
        let mut work = Work::new();
        let cube = array_spec().cube(ARRAY_WIDTH);
        let source = work.add(Resource::Texture { spec: cube });
        let whole = work.add(Resource::Texture { spec: cube });
        let array = work.add(Resource::Texture {
            spec: array_spec().array(slices),
        });
        let written = work.buffer(array_source(FACES, None));
        let before = work.buffer(array_source(FACES, Some(BEFORE)));
        let into_whole = work.buffer(read_back(array_regions(FACES).len()));
        let into_array = work.buffer(read_back(array_regions(slices).len()));
        write_array(&mut work, before, whole, FACES);
        write_array(&mut work, before, array, slices);
        write_array(&mut work, written, source, FACES);
        work.step(Step::CopyWholeTexture {
            from: source,
            to: whole,
        });
        work.step(Step::CopyTextureSlices {
            from: source,
            from_slice: face,
            from_level: level,
            to: array,
            to_slice,
            to_level: level,
            slice_count: faces,
            level_count: levels,
        });
        read_array(&mut work, whole, into_whole, FACES);
        read_array(&mut work, array, into_array, slices);
        work.step(Step::Commit);
        for (buffer, slices) in [(into_whole, FACES), (into_array, slices)] {
            work.step(Step::ReadBuffer {
                buffer,
                offset: 0,
                length: read_back(array_regions(slices).len()).len(),
            });
        }
        work
    },
    sites: |done| {
        let read = |at: usize| done.reads.get(at).cloned().unwrap_or_default();
        vec![
            bytes_site("cube", read(0)),
            bytes_site("array", read(1)),
            statuses_site(done.statuses.clone()),
        ]
    },
    parameters: || {
        let (face, level, faces, levels) = FACE_COUNTS;
        let (slices, to_slice) = FACES_INTO;
        let mut words = b"a cube onto a cube; faces of a cube into a 2D array".to_vec();
        for word in [face, level, faces, levels, slices, to_slice] {
            words.extend(word.to_le_bytes());
        }
        words
    },
};

/// The slices [`slices_onto_later_ones`] copies: from which, how many, onto which, of a texture of
/// how many; and the slice then copied back onto the first.
const ONTO: (u64, u64, u64, u64) = (0, 2, 2, 5);

/// `copyFromTexture:...sliceCount:levelCount:` within one texture, onto later slices and back.
static SLICES_ONTO: Row = Row {
    case: "blit-slices-onto-others-of-one-texture",
    program: || {
        let (first, count, to, slices) = ONTO;
        let mut work = Work::new();
        let texture = work.add(Resource::Texture {
            spec: array_spec().array(slices),
        });
        let written = work.buffer(array_source(slices, None));
        let into = work.buffer(read_back(array_regions(slices).len()));
        write_array(&mut work, written, texture, slices);
        for (from_slice, slice_count, to_slice) in [(first, count, to), (slices - 1, 1, first)] {
            work.step(Step::CopyTextureSlices {
                from: texture,
                from_slice,
                from_level: 0,
                to: texture,
                to_slice,
                to_level: 0,
                slice_count,
                level_count: ARRAY_LEVELS,
            });
        }
        read_array(&mut work, texture, into, slices);
        work.step(Step::Commit);
        work.step(Step::ReadBuffer {
            buffer: into,
            offset: 0,
            length: read_back(array_regions(slices).len()).len(),
        });
        work
    },
    sites: |done| {
        vec![
            bytes_site("texture", done.reads.first().cloned().unwrap_or_default()),
            statuses_site(done.statuses.clone()),
        ]
    },
    parameters: || {
        let (first, count, to, slices) = ONTO;
        [first, count, to, slices]
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect()
    },
};

/// The fills of [`fills_in_a_row`], each an offset, a length and a value: behind the one before with
/// its value and with another, past a gap, back over an earlier one, and between bytes that begin
/// and end no word.
const FILLS: [(u64, u64, u8); 10] = [
    (0, 64, 1),
    (64, 64, 1),
    (128, 32, 2),
    (192, 32, 2),
    (224, 3, 2),
    (227, 5, 3),
    (232, 1, 3),
    (32, 40, 9),
    (240, 16, 4),
    (250, 5, 5),
];
const FILLED: u64 = 272;
/// How many of the fills lie before the copy between them.
const FILLS_BEFORE: usize = 6;

/// `fillBuffer:range:value:` by turns in one encoder, with a copy out of the buffer among them and
/// one behind them.
static FILLS_IN_A_ROW: Row = Row {
    case: "blit-fills-in-a-row",
    program: || {
        let mut work = Work::new();
        let filled = work.buffer(vec![GUARD; FILLED as usize]);
        let into = work.buffer(vec![BEFORE; 2 * FILLED as usize]);
        let (before, behind) = FILLS.split_at(FILLS_BEFORE);
        for (fills, to_offset) in [(before, 0), (behind, FILLED)] {
            for &(offset, length, value) in fills {
                work.step(Step::FillBuffer {
                    buffer: filled,
                    offset,
                    length,
                    value,
                });
            }
            work.step(Step::CopyBufferToBuffer {
                from: filled,
                from_offset: 0,
                to: into,
                to_offset,
                length: FILLED,
            });
        }
        work.step(Step::Commit);
        work.step(Step::ReadBuffer {
            buffer: into,
            offset: 0,
            length: 2 * FILLED as usize,
        });
        work
    },
    sites: |done| {
        vec![
            bytes_site("buffer", done.reads.first().cloned().unwrap_or_default()),
            statuses_site(done.statuses.clone()),
        ]
    },
    parameters: || {
        let mut words = (FILLS_BEFORE as u64).to_le_bytes().to_vec();
        for (offset, length, value) in FILLS {
            for word in [offset, length, value.into()] {
                words.extend(word.to_le_bytes());
            }
        }
        words
    },
};

/// `copyFromTexture:...sliceCount:levelCount:` of no slices, and of no levels.
static COUNTS_OF_NONE: Row = Row {
    case: "blit-texture-counts-of-none",
    program: || {
        let mut work = Work::new();
        let source = work.add(Resource::Texture { spec: array_spec() });
        let destination = work.add(Resource::Texture { spec: array_spec() });
        let written = work.buffer(array_source(ARRAY_SLICES, None));
        let before = work.buffer(array_source(ARRAY_SLICES, Some(BEFORE)));
        let into = work.buffer(read_back(array_regions(ARRAY_SLICES).len()));
        write_array(&mut work, before, destination, ARRAY_SLICES);
        write_array(&mut work, written, source, ARRAY_SLICES);
        for (slices, levels) in [(0, ARRAY_LEVELS), (ARRAY_SLICES, 0)] {
            work.step(Step::CopyTextureSlices {
                from: source,
                from_slice: 0,
                from_level: 0,
                to: destination,
                to_slice: 0,
                to_level: 0,
                slice_count: slices,
                level_count: levels,
            });
        }
        read_array(&mut work, destination, into, ARRAY_SLICES);
        work.step(Step::Commit);
        work.step(Step::ReadBuffer {
            buffer: into,
            offset: 0,
            length: read_back(array_regions(ARRAY_SLICES).len()).len(),
        });
        work
    },
    sites: |done| {
        let after = done.reads.first().cloned().unwrap_or_default();
        // The row's answer is a negative fact, so it is stated as one: a side that moved a texel
        // emits its bytes here instead, and the two differ in kind rather than in a byte nobody
        // reads twice.
        let untouched = untouched_array(&after);
        let changed = if untouched {
            Node::leaf(
                "changed",
                Observed::value(Value::Nothing(Negative::CopiedNoBytes)),
            )
        } else {
            bytes_site("changed", after.clone())
        };
        vec![
            changed,
            bytes_site("destination", after),
            statuses_site(done.statuses.clone()),
        ]
    },
    parameters: || b"sliceCount 0 levelCount 3; sliceCount 2 levelCount 0".to_vec(),
};

/// Whether every region of an array read-back still holds [`BEFORE`], its guard untouched.
fn untouched_array(bytes: &[u8]) -> bool {
    if bytes.len() != read_back(array_regions(ARRAY_SLICES).len()).len() {
        return false;
    }
    let mut want = read_back(array_regions(ARRAY_SLICES).len());
    for (at, (_, _, _, size)) in array_regions(ARRAY_SLICES).into_iter().enumerate() {
        let from = slot_at(at) as usize;
        want[from..from + size as usize].fill(BEFORE);
    }
    bytes == want.as_slice()
}

/// The mipmap case's texture: 8 by 8 `RGBA8Unorm`, four levels, one slice.
const MIP_WIDTH: u64 = 8;
const MIP_LEVELS: u64 = 4;
const MIP_TEXEL: u64 = 4;

/// The mipmap case's levels, as their width and the bytes each holds.
fn mip_regions() -> Vec<(u64, u64)> {
    level_widths(MIP_WIDTH, MIP_LEVELS)
        .into_iter()
        .map(|width| (width, width * width * MIP_TEXEL))
        .collect()
}

/// `generateMipmapsForTexture:` of a filterable colour texture, or of its view in the format
/// `viewed`, every level read back from the texture.
fn mipmaps(viewed: Option<PixelFormat>) -> Work {
    let mut work = Work::new();
    let usage = match viewed {
        Some(_) => TextureUsage::SHADER_READ | TextureUsage::PIXEL_FORMAT_VIEW,
        None => TextureUsage::SHADER_READ,
    };
    let spec = TextureSpec::texture_2d(PixelFormat::RGBA8Unorm.as_raw(), MIP_WIDTH, MIP_WIDTH)
        .levels(MIP_LEVELS)
        .used(usage.as_raw());
    let texture = work.add(Resource::Texture { spec });
    let filtered = match viewed {
        Some(format) => work.add(Resource::View {
            texture,
            format: format.as_raw(),
            level: 0,
            level_count: MIP_LEVELS,
            slice: 0,
            slice_count: 1,
            kind: None,
        }),
        None => texture,
    };
    let level0 = (MIP_WIDTH * MIP_WIDTH * MIP_TEXEL) as usize;
    let written = work.buffer(counting(level0));
    // Every level is given a known byte first, so a level the filter did not write is a value
    // the case wrote rather than fresh memory, and only then is level 0 written with the
    // pattern the filter reads.
    let before = work.buffer(vec![BEFORE; level0]);
    let into = work.buffer(read_back(mip_regions().len()));
    for (at, (width, _)) in mip_regions().into_iter().enumerate() {
        work.step(Step::CopyBufferToTexture {
            buffer: before,
            offset: 0,
            bytes_per_row: width * MIP_TEXEL,
            bytes_per_image: 0,
            size: [width, width, 1],
            texture,
            slice: 0,
            level: at as u64,
            origin: [0, 0, 0],
            plane: Plane::Whole,
        });
    }
    work.step(Step::CopyBufferToTexture {
        buffer: written,
        offset: 0,
        bytes_per_row: MIP_WIDTH * MIP_TEXEL,
        bytes_per_image: 0,
        size: [MIP_WIDTH, MIP_WIDTH, 1],
        texture,
        slice: 0,
        level: 0,
        origin: [0, 0, 0],
        plane: Plane::Whole,
    });
    work.step(Step::GenerateMipmaps { texture: filtered });
    for (at, (width, _)) in mip_regions().into_iter().enumerate() {
        work.step(Step::CopyTextureToBuffer {
            texture,
            slice: 0,
            level: at as u64,
            origin: [0, 0, 0],
            size: [width, width, 1],
            buffer: into,
            offset: slot_at(at),
            bytes_per_row: width * MIP_TEXEL,
            bytes_per_image: 0,
            plane: Plane::Whole,
        });
    }
    work.step(Step::Commit);
    work.step(Step::ReadBuffer {
        buffer: into,
        offset: 0,
        length: read_back(mip_regions().len()).len(),
    });
    work
}

/// [`mipmaps`]' sites: every level, and the statuses.
fn mip_sites(done: &crate::work::Done) -> Vec<Node> {
    vec![
        bytes_site("levels", done.reads.first().cloned().unwrap_or_default()),
        statuses_site(done.statuses.clone()),
    ]
}

/// `generateMipmapsForTexture:` of a filterable colour texture.
static GENERATED_MIPMAPS: Row = Row {
    case: "blit-generated-mipmaps",
    program: || mipmaps(None),
    sites: mip_sites,
    parameters: || b"generateMipmapsForTexture: over 4 levels of 8x8 RGBA8Unorm".to_vec(),
};

/// `generateMipmapsForTexture:` of a view of that texture whose texels decode by the sRGB curve.
static GENERATED_SRGB_VIEW_MIPMAPS: Row = Row {
    case: "blit-generated-mipmaps-srgb-view",
    program: || mipmaps(Some(PixelFormat::RGBA8UnormSRGB)),
    sites: mip_sites,
    parameters: || {
        b"generateMipmapsForTexture: over the RGBA8Unorm_sRGB view of 4 levels of 8x8 RGBA8Unorm"
            .to_vec()
    },
};

/// The slices or planes at each level of a texture of [`sliced_specs`], as their slice, level and
/// `z` and the width of the level.
fn sliced_regions(spec: &TextureSpec) -> Vec<(u64, u64, u64, u64)> {
    let mut out = Vec::new();
    for (level, width) in (0..).zip(level_widths(spec.width, spec.levels)) {
        for slice in 0..spec.faces() {
            for plane in 0..(spec.depth >> level).max(1) {
                out.push((slice, level, plane, width));
            }
        }
    }
    out
}

/// An array of three slices, a cube and a 3D texture of four planes, each of three levels.
fn sliced_specs() -> [(&'static str, TextureSpec); 3] {
    let flat = TextureSpec {
        format: PixelFormat::RGBA8Unorm.as_raw(),
        ..array_spec()
    };
    [
        ("array", flat.array(3)),
        ("cube", flat.array(1).cube(ARRAY_WIDTH)),
        ("volume", flat.array(1).volume(ARRAY_WIDTH)),
    ]
}

/// The color of every texel of slice `slice` and plane `plane` of level 0. Planes 0 and 1 hold one
/// color and 2 and 3 another, whose mean is a code of every channel.
fn sliced_color(slice: u64, plane: u64) -> [u8; 4] {
    let code =
        |from: u64, slices: u64, planes: u64| (from + slices * slice + planes * (plane / 2)) as u8;
    [code(10, 20, 100), code(200, 7, 20), code(5, 30, 64), 255]
}

/// `generateMipmapsForTexture:` of each of [`sliced_specs`], whose levels under level 0 are written
/// first with [`BEFORE`]. A level's slices hold one color each, so what a level holds after it says
/// which slice or planes it was filtered from and rests on no filter's rounding.
static GENERATED_SLICE_MIPMAPS: Row = Row {
    case: "blit-generated-mipmaps-of-slices",
    program: || {
        let mut work = Work::new();
        let mut read = Vec::new();
        let level0 = ARRAY_WIDTH * ARRAY_WIDTH;
        for (_, spec) in sliced_specs() {
            let texture = work.add(Resource::Texture { spec });
            let regions = sliced_regions(&spec);
            for &(slice, level, plane, width) in &regions {
                let texel = match level {
                    0 => sliced_color(slice, plane),
                    _ => [BEFORE; 4],
                };
                let buffer = work.buffer(texel.repeat(level0 as usize));
                work.step(Step::CopyBufferToTexture {
                    buffer,
                    offset: 0,
                    bytes_per_row: width * ARRAY_TEXEL,
                    bytes_per_image: 0,
                    size: [width, width, 1],
                    texture,
                    slice,
                    level,
                    origin: [0, 0, plane],
                    plane: Plane::Whole,
                });
            }
            work.step(Step::GenerateMipmaps { texture });
            let into = work.buffer(read_back(regions.len()));
            for (at, &(slice, level, plane, width)) in regions.iter().enumerate() {
                work.step(Step::CopyTextureToBuffer {
                    texture,
                    slice,
                    level,
                    origin: [0, 0, plane],
                    size: [width, width, 1],
                    buffer: into,
                    offset: slot_at(at),
                    bytes_per_row: width * ARRAY_TEXEL,
                    bytes_per_image: 0,
                    plane: Plane::Whole,
                });
            }
            read.push((into, read_back(regions.len()).len()));
        }
        work.step(Step::Commit);
        for (buffer, length) in read {
            work.step(Step::ReadBuffer {
                buffer,
                offset: 0,
                length,
            });
        }
        work
    },
    sites: |done| {
        let mut sites: Vec<Node> = (sliced_specs().iter().zip(&done.reads))
            .map(|((name, _), bytes)| bytes_site(name, bytes.clone()))
            .collect();
        sites.push(statuses_site(done.statuses.clone()));
        sites
    },
    parameters: || {
        b"generateMipmapsForTexture: over 3 levels of a 4x4 RGBA8Unorm array, cube and volume"
            .to_vec()
    },
};

/// The extended-range mipmap cases' texture: 64 by 64, seven levels, the size of the upload whose
/// round trip and generated levels were reported off Metal's on MoltenVK.
const XR_MIP_WIDTH: u64 = 64;
const XR_MIP_LEVELS: u64 = 7;

/// `generateMipmapsForTexture:` over a `Shared` extended-range texture of `format`, `texel` bytes
/// a texel: every level under level 0 written by the host with [`BEFORE`], level 0 with
/// [`counting`] bytes (its fields' padding bits among them) and read back before the filter runs,
/// then every level read back after it, each `getBytes:` at a tight pitch into [`GUARD`] bytes.
fn xr_mipmaps(format: PixelFormat, texel: u64) -> Work {
    let mut work = Work::new();
    let spec = TextureSpec::texture_2d(format.as_raw(), XR_MIP_WIDTH, XR_MIP_WIDTH)
        .levels(XR_MIP_LEVELS)
        .stored(Storage::Shared)
        .used(TextureUsage::SHADER_READ.as_raw());
    let texture = work.add(Resource::Texture { spec });
    let widths = level_widths(XR_MIP_WIDTH, XR_MIP_LEVELS);
    for (level, &width) in widths.iter().enumerate() {
        let length = (width * width * texel) as usize;
        work.step(Step::ReplaceRegion {
            texture,
            level: level as u64,
            slice: 0,
            region: Rect::new(0, 0, width, width),
            bytes: match level {
                0 => counting(length),
                _ => vec![BEFORE; length],
            },
            rows: width,
            bytes_per_row: width * texel,
            bytes_per_image: 0,
        });
    }
    let read = |work: &mut Work, level: usize| {
        let width = widths[level];
        work.step(Step::GetBytes {
            texture,
            level: level as u64,
            slice: 0,
            region: Rect::new(0, 0, width, width),
            bytes_per_row: width * texel,
            bytes_per_image: 0,
            length: (width * width * texel) as usize,
            before: GUARD,
        });
    };
    read(&mut work, 0);
    work.step(Step::GenerateMipmaps { texture });
    work.step(Step::Commit);
    for level in 0..widths.len() {
        read(&mut work, level);
    }
    work
}

/// [`xr_mipmaps`]' sites: level 0 as the host wrote it and read it back, then every level after
/// the filter, each in `element`s of the format's fields.
fn xr_mip_sites(done: &crate::work::Done, element: Element) -> Vec<Node> {
    let site = |name: String, bytes: Vec<u8>| {
        let length = bytes.len() as u64;
        Node::leaf(
            name,
            Observed::bytes(bytes, ByteLayout::buffer(0, length, element)),
        )
    };
    let mut reads = done.reads.iter().cloned();
    let mut sites = vec![site(
        "round-trip".to_owned(),
        reads.next().unwrap_or_default(),
    )];
    for level in 0..XR_MIP_LEVELS {
        sites.push(site(
            format!("level-{level}"),
            reads.next().unwrap_or_default(),
        ));
    }
    sites.push(statuses_site(done.statuses.clone()));
    sites
}

/// `generateMipmapsForTexture:` of a 64 by 64 `BGR10_XR` texture, its upload's round trip first.
static GENERATED_BGR10_XR_MIPMAPS: Row = Row {
    case: "blit-generated-mipmaps-bgr10xr",
    program: || xr_mipmaps(PixelFormat::BGR10XR, 4),
    sites: |done| xr_mip_sites(done, Element::U32),
    parameters: || {
        b"replaceRegion: of counting bytes into level 0 of 7 levels of 64x64 Shared BGR10_XR, \
          getBytes: of it, generateMipmapsForTexture:, getBytes: of every level"
            .to_vec()
    },
};

/// `generateMipmapsForTexture:` of a 64 by 64 `BGRA10_XR` texture, its upload's round trip first.
static GENERATED_BGRA10_XR_MIPMAPS: Row = Row {
    case: "blit-generated-mipmaps-bgra10xr",
    program: || xr_mipmaps(PixelFormat::BGRA10XR, 8),
    sites: |done| xr_mip_sites(done, Element::U16),
    parameters: || {
        b"replaceRegion: of counting bytes into level 0 of 7 levels of 64x64 Shared BGRA10_XR, \
          getBytes: of it, generateMipmapsForTexture:, getBytes: of every level"
            .to_vec()
    },
};

/// The four hints [`optimized_contents`] encodes, in that order: `None` is the whole-texture
/// selector, `Some` names a slice and a level.
const HINTS: [(bool, Option<(u64, u64)>); 4] = [
    (false, None),
    (true, Some((1, 1))),
    (false, Some((0, 0))),
    (true, None),
];

/// The four layout hints, between a copy in and a copy out of one command buffer.
static OPTIMIZED_CONTENTS: Row = Row {
    case: "blit-optimized-contents",
    program: || {
        let mut work = Work::new();
        let source = work.add(Resource::Texture { spec: array_spec() });
        let written = work.buffer(array_source(ARRAY_SLICES, None));
        let into = work.buffer(read_back(array_regions(ARRAY_SLICES).len()));
        write_array(&mut work, written, source, ARRAY_SLICES);
        for (gpu, at) in HINTS {
            work.step(if gpu {
                Step::OptimizeForGpuAccess {
                    texture: source,
                    at,
                }
            } else {
                Step::OptimizeForCpuAccess {
                    texture: source,
                    at,
                }
            });
        }
        read_array(&mut work, source, into, ARRAY_SLICES);
        work.step(Step::Commit);
        work.step(Step::ReadBuffer {
            buffer: into,
            offset: 0,
            length: read_back(array_regions(ARRAY_SLICES).len()).len(),
        });
        work
    },
    sites: |done| {
        vec![
            bytes_site(
                "after-the-hints",
                done.reads.first().cloned().unwrap_or_default(),
            ),
            statuses_site(done.statuses.clone()),
        ]
    },
    parameters: || {
        let mut words = Vec::new();
        for (gpu, at) in HINTS {
            words.push(u8::from(gpu));
            match at {
                None => words.push(0),
                Some((slice, level)) => {
                    words.push(1);
                    words.extend(slice.to_le_bytes());
                    words.extend(level.to_le_bytes());
                }
            }
        }
        words
    },
};

/// The managed buffer's length, and the fill the case is about: an unaligned range inside it, so
/// the bytes before and after it are padding the fill must not reach.
const MANAGED: u64 = 192;
const MANAGED_FILL: (u64, u64, u8) = (37, 70, 0x9a);

/// `synchronizeResource:` of a `Managed` buffer the host then reads through `contents`.
static SYNCHRONIZED_BUFFER: Row = Row {
    case: "blit-synchronized-managed-buffer",
    program: || {
        let (offset, length, value) = MANAGED_FILL;
        let mut work = Work::new();
        let managed = work.unwritten(MANAGED, Storage::Managed);
        // The whole buffer takes a known byte and is synchronized, so every byte the case reads
        // past the fill is a byte it wrote; then the fill the case is about, synchronized again.
        work.step(Step::FillBuffer {
            buffer: managed,
            offset: 0,
            length: MANAGED,
            value: GUARD,
        });
        work.step(Step::SynchronizeResource { resource: managed });
        work.step(Step::Commit);
        work.step(Step::FillBuffer {
            buffer: managed,
            offset,
            length,
            value,
        });
        work.step(Step::SynchronizeResource { resource: managed });
        work.step(Step::Commit);
        work.step(Step::ReadBuffer {
            buffer: managed,
            offset: 0,
            length: MANAGED as usize,
        });
        work
    },
    sites: |done| {
        vec![
            bytes_site("contents", done.reads.first().cloned().unwrap_or_default()),
            statuses_site(done.statuses.clone()),
        ]
    },
    parameters: || {
        let (offset, length, value) = MANAGED_FILL;
        let mut words = offset.to_le_bytes().to_vec();
        words.extend(length.to_le_bytes());
        words.push(value);
        words
    },
};

/// The managed texture's extent, and the pitch the host reads it at: six times its row, so the
/// answer holds the padding between the rows and after the last one.
const MANAGED_WIDTH: u64 = 4;
const MANAGED_PITCH: u64 = MANAGED_WIDTH * ARRAY_TEXEL * 6;

/// `synchronizeTexture:slice:level:` of a `Managed` texture the host then reads with `getBytes:`.
static SYNCHRONIZED_TEXTURE: Row = Row {
    case: "blit-synchronized-managed-texture",
    program: || {
        let mut work = Work::new();
        let spec =
            TextureSpec::texture_2d(PixelFormat::R32Uint.as_raw(), MANAGED_WIDTH, MANAGED_WIDTH)
                .stored(Storage::Managed)
                .used(TextureUsage::SHADER_READ.as_raw());
        let texture = work.add(Resource::Texture { spec });
        let written = work.buffer(counting(
            (MANAGED_WIDTH * MANAGED_WIDTH * ARRAY_TEXEL) as usize,
        ));
        work.step(Step::CopyBufferToTexture {
            buffer: written,
            offset: 0,
            bytes_per_row: MANAGED_WIDTH * ARRAY_TEXEL,
            bytes_per_image: 0,
            size: [MANAGED_WIDTH, MANAGED_WIDTH, 1],
            texture,
            slice: 0,
            level: 0,
            origin: [0, 0, 0],
            plane: Plane::Whole,
        });
        work.step(Step::SynchronizeTexture {
            texture,
            slice: 0,
            level: 0,
        });
        work.step(Step::Commit);
        work.step(Step::GetBytes {
            texture,
            level: 0,
            slice: 0,
            region: Rect::new(0, 0, MANAGED_WIDTH, MANAGED_WIDTH),
            bytes_per_row: MANAGED_PITCH,
            bytes_per_image: 0,
            length: (MANAGED_PITCH * MANAGED_WIDTH) as usize,
            before: GUARD,
        });
        work
    },
    sites: |done| {
        vec![
            bytes_site("get-bytes", done.reads.first().cloned().unwrap_or_default()),
            statuses_site(done.statuses.clone()),
        ]
    },
    parameters: || {
        let mut words = MANAGED_PITCH.to_le_bytes().to_vec();
        words.push(GUARD);
        words
    },
};

/// The two un-optioned selectors beside the two that take an option, over the same bytes.
static UNOPTIONED: Row = Row {
    case: "blit-unoptioned-buffer-and-texture-copies",
    program: || {
        let mut work = Work::new();
        let spec = TextureSpec::texture_2d(PixelFormat::R32Uint.as_raw(), ARRAY_WIDTH, ARRAY_WIDTH)
            .used(TextureUsage::SHADER_READ.as_raw());
        let unoptioned = work.add(Resource::Texture { spec });
        let optioned = work.add(Resource::Texture { spec });
        let row = ARRAY_WIDTH * ARRAY_TEXEL;
        let texels = (row * ARRAY_WIDTH) as usize;
        let written = work.buffer(counting(texels));
        let into = work.buffer(read_back(2));
        work.step(Step::CopyBufferToTextureWithoutOptions {
            buffer: written,
            offset: 0,
            bytes_per_row: row,
            bytes_per_image: 0,
            size: [ARRAY_WIDTH, ARRAY_WIDTH, 1],
            texture: unoptioned,
            slice: 0,
            level: 0,
            origin: [0, 0, 0],
        });
        work.step(Step::CopyBufferToTexture {
            buffer: written,
            offset: 0,
            bytes_per_row: row,
            bytes_per_image: 0,
            size: [ARRAY_WIDTH, ARRAY_WIDTH, 1],
            texture: optioned,
            slice: 0,
            level: 0,
            origin: [0, 0, 0],
            plane: Plane::Whole,
        });
        work.step(Step::CopyTextureToBufferWithoutOptions {
            texture: unoptioned,
            slice: 0,
            level: 0,
            origin: [0, 0, 0],
            size: [ARRAY_WIDTH, ARRAY_WIDTH, 1],
            buffer: into,
            offset: slot_at(0),
            bytes_per_row: row,
            bytes_per_image: 0,
        });
        work.step(Step::CopyTextureToBuffer {
            texture: optioned,
            slice: 0,
            level: 0,
            origin: [0, 0, 0],
            size: [ARRAY_WIDTH, ARRAY_WIDTH, 1],
            buffer: into,
            offset: slot_at(1),
            bytes_per_row: row,
            bytes_per_image: 0,
            plane: Plane::Whole,
        });
        work.step(Step::Commit);
        work.step(Step::ReadBuffer {
            buffer: into,
            offset: 0,
            length: read_back(2).len(),
        });
        work
    },
    sites: |done| {
        vec![
            bytes_site(
                "both-selectors",
                done.reads.first().cloned().unwrap_or_default(),
            ),
            statuses_site(done.statuses.clone()),
        ]
    },
    parameters: || b"unoptioned at slot 0; MTLBlitOptionNone at slot 1".to_vec(),
};

/// The bytes [`fenced_encoders`] moves.
const FENCED: usize = 128;

/// `updateFence:` on one blit encoder of a command buffer and `waitForFence:` on the next.
static FENCED_ENCODERS: Row = Row {
    case: "blit-fenced-encoders",
    program: || {
        let mut work = Work::new();
        let fence = work.add(Resource::Fence);
        let written = work.buffer(counting(FENCED));
        let between = work.unwritten(FENCED as u64, Storage::Private);
        let into = work.buffer(vec![GUARD; FENCED]);
        // One command buffer, two encoders: the copy in, the fence update, then the wait and the
        // copy out. Committing between them would make the second encoder read what the first
        // left in another command buffer's run, which is the shape that makes a round trip pass
        // without the first half having run at all.
        work.step(Step::CopyBufferToBuffer {
            from: written,
            from_offset: 0,
            to: between,
            to_offset: 0,
            length: FENCED as u64,
        });
        work.step(Step::UpdateFence { fence });
        work.step(Step::EndEncoder);
        work.step(Step::WaitForFence { fence });
        work.step(Step::CopyBufferToBuffer {
            from: between,
            from_offset: 0,
            to: into,
            to_offset: 0,
            length: FENCED as u64,
        });
        work.step(Step::Commit);
        work.step(Step::ReadBuffer {
            buffer: into,
            offset: 0,
            length: FENCED,
        });
        work
    },
    sites: |done| {
        vec![
            bytes_site(
                "through-the-fence",
                done.reads.first().cloned().unwrap_or_default(),
            ),
            statuses_site(done.statuses.clone()),
        ]
    },
    parameters: || b"updateFence on encoder 0; waitForFence on encoder 1".to_vec(),
};

/// The case of `copyFromTexture:toTexture:`.
pub fn whole_texture_copy() -> BlitEncoderCommands {
    BlitEncoderCommands {
        row: &WHOLE_TEXTURE,
    }
}

/// The case of the slice-and-level-count copy.
pub fn texture_slice_counts() -> BlitEncoderCommands {
    BlitEncoderCommands { row: &SLICE_COUNTS }
}

/// The case of the two copies out of a cube.
pub fn whole_cube_copies() -> BlitEncoderCommands {
    BlitEncoderCommands { row: &WHOLE_CUBE }
}

/// The case of slices copied onto others of their own texture.
pub fn slices_onto_later_ones() -> BlitEncoderCommands {
    BlitEncoderCommands { row: &SLICES_ONTO }
}

/// The case of fills one behind another in one encoder.
pub fn fills_in_a_row() -> BlitEncoderCommands {
    BlitEncoderCommands {
        row: &FILLS_IN_A_ROW,
    }
}

/// The case of a copy of no slices and of no levels.
pub fn texture_counts_of_none() -> BlitEncoderCommands {
    BlitEncoderCommands {
        row: &COUNTS_OF_NONE,
    }
}

/// The case of `generateMipmapsForTexture:`.
pub fn generated_mipmaps() -> BlitEncoderCommands {
    BlitEncoderCommands {
        row: &GENERATED_MIPMAPS,
    }
}

/// [`generated_mipmaps`] over textures of several slices and planes.
pub fn generated_slice_mipmaps() -> BlitEncoderCommands {
    BlitEncoderCommands {
        row: &GENERATED_SLICE_MIPMAPS,
    }
}

/// [`generated_mipmaps`] over the texture's sRGB view.
pub fn generated_srgb_view_mipmaps() -> BlitEncoderCommands {
    BlitEncoderCommands {
        row: &GENERATED_SRGB_VIEW_MIPMAPS,
    }
}

/// The case of `generateMipmapsForTexture:` over a `BGR10_XR` texture, its upload's round trip
/// first.
pub fn generated_xr_mipmaps() -> BlitEncoderCommands {
    BlitEncoderCommands {
        row: &GENERATED_BGR10_XR_MIPMAPS,
    }
}

/// [`generated_xr_mipmaps`] over a `BGRA10_XR` texture.
pub fn generated_xra_mipmaps() -> BlitEncoderCommands {
    BlitEncoderCommands {
        row: &GENERATED_BGRA10_XR_MIPMAPS,
    }
}

/// The case of the four layout hints.
pub fn optimized_contents() -> BlitEncoderCommands {
    BlitEncoderCommands {
        row: &OPTIMIZED_CONTENTS,
    }
}

/// The case of `synchronizeResource:`.
pub fn synchronized_managed_buffer() -> BlitEncoderCommands {
    BlitEncoderCommands {
        row: &SYNCHRONIZED_BUFFER,
    }
}

/// The case of `synchronizeTexture:slice:level:`.
pub fn synchronized_managed_texture() -> BlitEncoderCommands {
    BlitEncoderCommands {
        row: &SYNCHRONIZED_TEXTURE,
    }
}

/// The case of the two un-optioned copy selectors.
pub fn unoptioned_copies() -> BlitEncoderCommands {
    BlitEncoderCommands { row: &UNOPTIONED }
}

/// The case of a fence between two of a command buffer's encoders.
pub fn fenced_encoders() -> BlitEncoderCommands {
    BlitEncoderCommands {
        row: &FENCED_ENCODERS,
    }
}

/// Every case of the family, in the order the report lists them.
pub fn all() -> Vec<Box<dyn Case>> {
    vec![
        Box::new(whole_texture_copy()),
        Box::new(texture_slice_counts()),
        Box::new(whole_cube_copies()),
        Box::new(texture_counts_of_none()),
        Box::new(generated_mipmaps()),
        Box::new(generated_slice_mipmaps()),
        Box::new(generated_srgb_view_mipmaps()),
        Box::new(generated_xr_mipmaps()),
        Box::new(generated_xra_mipmaps()),
        Box::new(optimized_contents()),
        Box::new(synchronized_managed_buffer()),
        Box::new(synchronized_managed_texture()),
        Box::new(unoptioned_copies()),
        Box::new(fenced_encoders()),
        Box::new(slices_onto_later_ones()),
        Box::new(fills_in_a_row()),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// Every row of the family, for the guards that read each one.
    const EVERY_ROW: [&Row; 16] = [
        &WHOLE_TEXTURE,
        &SLICES_ONTO,
        &FILLS_IN_A_ROW,
        &SLICE_COUNTS,
        &WHOLE_CUBE,
        &COUNTS_OF_NONE,
        &GENERATED_MIPMAPS,
        &GENERATED_SLICE_MIPMAPS,
        &GENERATED_SRGB_VIEW_MIPMAPS,
        &GENERATED_BGR10_XR_MIPMAPS,
        &GENERATED_BGRA10_XR_MIPMAPS,
        &OPTIMIZED_CONTENTS,
        &SYNCHRONIZED_BUFFER,
        &SYNCHRONIZED_TEXTURE,
        &UNOPTIONED,
        &FENCED_ENCODERS,
    ];

    /// The cases name distinct recordings, and `all` holds every row.
    #[test]
    fn the_cases_are_distinct_and_complete() {
        let named: BTreeSet<&str> = all().iter().map(|case| case.name()).collect();
        assert_eq!(named.len(), all().len());
        assert_eq!(named.len(), EVERY_ROW.len());
        let rows: BTreeSet<&str> = EVERY_ROW.iter().map(|row| row.case).collect();
        assert_eq!(rows, named);
    }

    /// Every case states its inputs, and every program answers at least one read, so no case can
    /// record an answer nothing read.
    #[test]
    fn every_case_states_its_inputs_and_reads_something() {
        for case in all() {
            let inputs = case
                .inputs()
                .unwrap_or_else(|why| panic!("{}: {why}", case.name()));
            assert!(!inputs.is_empty(), "{}", case.name());
        }
        for row in EVERY_ROW {
            assert!((row.program)().reads() > 0, "{}", row.case);
        }
    }

    /// Assert that `origin` plus `size` lies inside `extent` on every axis, naming the step.
    fn inside(case: &str, step: usize, origin: &[u64; 3], size: &[u64; 3], extent: &[u64; 3]) {
        for (axis, ((from, span), bound)) in origin
            .iter()
            .zip(size.iter())
            .zip(extent.iter())
            .enumerate()
        {
            assert!(
                from + span <= *bound,
                "{case}: step {step} reaches {} of {bound} on axis {axis}",
                from + span
            );
        }
    }

    /// Every texture region every program names lies inside its texture's level and slice, and
    /// every buffer range inside its buffer, so no program can hand a device an out-of-bounds
    /// transfer.
    ///
    /// The counts of none are the exception the row is about: a count of 0 names slices and levels
    /// that exist and copies nothing.
    #[test]
    fn every_region_lies_inside_its_texture() {
        for row in EVERY_ROW {
            let work = (row.program)();
            let spec = |at: usize| match &work.resources[at] {
                Resource::Texture { spec } => *spec,
                other => panic!("{}: resource {at} is {other:?}, not a texture", row.case),
            };
            let buffer_length = |at: usize| match &work.resources[at] {
                Resource::Buffer { bytes } => bytes.len() as u64,
                Resource::UnwrittenBuffer { length, .. } => *length,
                other => panic!("{}: resource {at} is {other:?}, not a buffer", row.case),
            };
            // A level's extent, which every region of it must fit inside.
            let level_extent = |at: usize, level: u64| {
                let spec = spec(at);
                assert!(level < spec.levels, "{}: level {level}", row.case);
                [
                    (spec.width >> level).max(1),
                    (spec.height >> level).max(1),
                    (spec.depth >> level).max(1),
                ]
            };
            for (at, step) in work.steps.iter().enumerate() {
                match step {
                    Step::CopyBufferToTexture {
                        buffer,
                        offset,
                        bytes_per_row,
                        size,
                        texture,
                        slice,
                        level,
                        origin,
                        ..
                    }
                    | Step::CopyBufferToTextureWithoutOptions {
                        buffer,
                        offset,
                        bytes_per_row,
                        size,
                        texture,
                        slice,
                        level,
                        origin,
                        ..
                    } => {
                        let extent = level_extent(*texture, *level);
                        assert!(*slice < spec(*texture).faces(), "{}: step {at}", row.case);
                        inside(row.case, at, origin, size, &extent);
                        assert!(
                            offset + bytes_per_row * size[1] <= buffer_length(*buffer),
                            "{}: step {at} reads past its buffer",
                            row.case
                        );
                    }
                    Step::CopyTextureToBuffer {
                        texture,
                        slice,
                        level,
                        origin,
                        size,
                        buffer,
                        offset,
                        bytes_per_row,
                        ..
                    }
                    | Step::CopyTextureToBufferWithoutOptions {
                        texture,
                        slice,
                        level,
                        origin,
                        size,
                        buffer,
                        offset,
                        bytes_per_row,
                        ..
                    } => {
                        let extent = level_extent(*texture, *level);
                        assert!(*slice < spec(*texture).faces(), "{}: step {at}", row.case);
                        inside(row.case, at, origin, size, &extent);
                        assert!(
                            offset + bytes_per_row * size[1] <= buffer_length(*buffer),
                            "{}: step {at} writes past its buffer",
                            row.case
                        );
                    }
                    Step::CopyTextureSlices {
                        from,
                        from_slice,
                        from_level,
                        to,
                        to_slice,
                        to_level,
                        slice_count,
                        level_count,
                    } => {
                        if *slice_count == 0 || *level_count == 0 {
                            continue;
                        }
                        for (at_texture, slice, level) in [
                            (*from, *from_slice, *from_level),
                            (*to, *to_slice, *to_level),
                        ] {
                            let spec = spec(at_texture);
                            assert!(
                                slice + slice_count <= spec.faces()
                                    && level + level_count <= spec.levels,
                                "{}: step {at} runs past its texture",
                                row.case
                            );
                        }
                    }
                    Step::SynchronizeTexture {
                        texture,
                        slice,
                        level,
                    } => {
                        let spec = spec(*texture);
                        assert!(
                            *slice < spec.faces() && *level < spec.levels,
                            "{}: step {at} names a slice or level past its texture",
                            row.case
                        );
                    }
                    Step::OptimizeForGpuAccess { texture, at: named }
                    | Step::OptimizeForCpuAccess { texture, at: named } => {
                        if let Some((slice, level)) = named {
                            let spec = spec(*texture);
                            assert!(
                                *slice < spec.faces() && *level < spec.levels,
                                "{}: step {at} names a slice or level past its texture",
                                row.case
                            );
                        }
                    }
                    Step::GetBytes {
                        texture,
                        level,
                        slice,
                        region,
                        bytes_per_row,
                        length,
                        ..
                    } => {
                        let extent = level_extent(*texture, *level);
                        assert!(*slice < spec(*texture).faces(), "{}: step {at}", row.case);
                        inside(row.case, at, &region.origin, &region.size, &extent);
                        assert!(
                            bytes_per_row * region.size[1] <= *length as u64,
                            "{}: step {at} reads into fewer bytes than its pitch needs",
                            row.case
                        );
                    }
                    Step::FillBuffer {
                        buffer,
                        offset,
                        length,
                        ..
                    } => assert!(
                        offset + length <= buffer_length(*buffer),
                        "{}: step {at} fills past its buffer",
                        row.case
                    ),
                    Step::CopyBufferToBuffer {
                        from,
                        from_offset,
                        to,
                        to_offset,
                        length,
                    } => {
                        assert!(
                            from_offset + length <= buffer_length(*from)
                                && to_offset + length <= buffer_length(*to),
                            "{}: step {at} copies past a buffer",
                            row.case
                        );
                    }
                    Step::ReadBuffer {
                        buffer,
                        offset,
                        length,
                    } => assert!(
                        offset + *length as u64 <= buffer_length(*buffer),
                        "{}: step {at} reads past its buffer",
                        row.case
                    ),
                    _ => {}
                }
            }
        }
    }

    /// A read-back slot is wider than the widest region any case copies into one, so each slot
    /// really holds padding after its region rather than running into the next.
    ///
    /// Without this the guard bytes would be a decoration: a slot exactly as wide as its region
    /// compares the same bytes twice and says nothing about a copy that ran long.
    #[test]
    fn every_slot_is_wider_than_the_region_it_holds() {
        let widest = array_regions(ARRAY_SLICES)
            .into_iter()
            .map(|(_, _, _, bytes)| bytes)
            .chain(mip_regions().into_iter().map(|(_, bytes)| bytes))
            .max()
            .expect("the families name regions");
        assert!(
            widest < SLOT as u64,
            "a region of {widest} bytes does not fit a slot of {SLOT} with padding left over"
        );
        assert_eq!(
            read_back(1).len(),
            LEAD + SLOT,
            "the read-back's lead-in is what gives the first slot its guard before the region"
        );
    }

    /// The array source's offsets tile its buffer exactly: each region starts where the one before
    /// it ended, and the last ends at the buffer's length.
    ///
    /// This is what makes the copies' offsets a statement rather than an arithmetic accident; it
    /// fails if a level's size or the region order ever moves.
    #[test]
    fn the_array_source_tiles_its_buffer() {
        let regions = array_regions(ARRAY_SLICES);
        let mut at = 0u64;
        for (index, (_, _, _, bytes)) in regions.iter().enumerate() {
            assert_eq!(array_offset(ARRAY_SLICES, index), at, "region {index}");
            at += bytes;
        }
        assert_eq!(at as usize, array_source(ARRAY_SLICES, None).len());
        assert_eq!(
            regions.len() as u64,
            ARRAY_SLICES * ARRAY_LEVELS,
            "every slice names every level"
        );
    }

    /// The bytes a committed recording holds at `site`.
    fn recorded(case: &dyn Case, site: &str) -> Vec<u8> {
        let recording = crate::recording::read(case.name())
            .unwrap_or_else(|why| panic!("{}: {why}", case.name()));
        let answer = recording
            .answers
            .first()
            .expect("the recording holds an answer");
        let outcome = answer
            .outcomes
            .first()
            .expect("the answer holds an outcome");
        let node = outcome
            .transcript
            .root
            .child(site)
            .unwrap_or_else(|| panic!("{}: the recording holds no {site}", case.name()));
        match &node.observed.value {
            Value::Bytes(bytes) => bytes.clone(),
            other => panic!("{site}: the recording holds {}", other.kind()),
        }
    }

    /// A read-back of the array textures in which region `at` holds `bytes[at]`, guard elsewhere:
    /// what a case's own statement of the copy says Metal must have produced.
    fn expected_array(per_region: impl Fn(usize) -> Vec<u8>) -> Vec<u8> {
        let mut want = read_back(array_regions(ARRAY_SLICES).len());
        for (at, (_, _, _, size)) in array_regions(ARRAY_SLICES).into_iter().enumerate() {
            let from = slot_at(at) as usize;
            let bytes = per_region(at);
            assert_eq!(bytes.len(), size as usize, "region {at}");
            want[from..from + size as usize].copy_from_slice(&bytes);
        }
        want
    }

    /// The region `at` of an [`array_source`] buffer.
    fn source_region(at: usize) -> Vec<u8> {
        let (_, _, _, size) = array_regions(ARRAY_SLICES)[at];
        let from = array_offset(ARRAY_SLICES, at) as usize;
        array_source(ARRAY_SLICES, None)[from..from + size as usize].to_vec()
    }

    /// **Metal pairs every level and every slice** for `copyFromTexture:toTexture:` between two
    /// textures of one shape, and leaves the source as it was — and the guard around each region
    /// of the read-back is untouched.
    ///
    /// This is the cross-check the case exists for: the selector names no region, so what it
    /// copies is Metal's own rule and nothing in this tree stated it before.
    #[test]
    fn metals_whole_texture_copy_moved_every_level_and_slice() {
        let case = whole_texture_copy();
        assert_eq!(
            recorded(&case, "destination"),
            expected_array(source_region)
        );
        assert_eq!(recorded(&case, "source"), expected_array(source_region));
    }

    /// The slice-and-level-count copy moved **only** the levels and slices its counts name: level
    /// 0 of both slices still reads what the case wrote into it.
    #[test]
    fn metals_slice_counts_moved_the_levels_the_counts_name() {
        let (_, from_level, _, levels) = COUNTS;
        let moved = |at: usize| {
            let (_, level, _, size) = array_regions(ARRAY_SLICES)[at];
            if level >= from_level && level < from_level + levels {
                source_region(at)
            } else {
                vec![BEFORE; size as usize]
            }
        };
        assert_eq!(
            recorded(&texture_slice_counts(), "destination"),
            expected_array(moved)
        );
        // And the case really does leave a level out, or the assertion above would be the
        // whole-texture copy's under another name.
        assert!(
            array_regions(ARRAY_SLICES)
                .iter()
                .any(|(_, level, _, _)| *level < from_level || *level >= from_level + levels),
            "the counts cover every level, so the row says nothing the whole-texture copy does not"
        );
    }

    /// The four layout hints changed no byte: every region reads what the case copied in, inside
    /// the same command buffer the hints were encoded in.
    #[test]
    fn metals_layout_hints_changed_no_byte() {
        assert_eq!(
            recorded(&optimized_contents(), "after-the-hints"),
            expected_array(source_region)
        );
    }

    /// `synchronizeResource:` made the GPU's fill visible to the host, and the bytes outside the
    /// fill are the ones the case wrote before it.
    #[test]
    fn metals_synchronized_buffer_holds_the_fill_and_its_padding() {
        let (offset, length, value) = MANAGED_FILL;
        let mut want = vec![GUARD; MANAGED as usize];
        want[offset as usize..(offset + length) as usize].fill(value);
        assert_eq!(recorded(&synchronized_managed_buffer(), "contents"), want);
    }

    /// `synchronizeTexture:slice:level:` made the texels visible to `getBytes:`, each row at the
    /// pitch the case read at — and **the bytes between the rows and after the last one stayed
    /// the guard**, which is the half a read into zeroed memory could not answer.
    #[test]
    fn metals_synchronized_texture_left_the_padding_alone() {
        let row = (MANAGED_WIDTH * ARRAY_TEXEL) as usize;
        let pitch = MANAGED_PITCH as usize;
        let texels = counting(row * MANAGED_WIDTH as usize);
        let mut want = vec![GUARD; pitch * MANAGED_WIDTH as usize];
        for at in 0..MANAGED_WIDTH as usize {
            want[at * pitch..at * pitch + row].copy_from_slice(&texels[at * row..(at + 1) * row]);
        }
        assert_eq!(recorded(&synchronized_managed_texture(), "get-bytes"), want);
        assert!(pitch > row, "the read pitch is no wider than a row");
    }

    /// Metal's two copy selectors — the one that takes an `MTLBlitOption` and the one that does
    /// not — moved the same bytes into their own slots, each slot's guard intact.
    ///
    /// This is the whole claim the un-optioned case can make, and it is Metal's to keep: our own
    /// leg reaches one method for both selectors, so a difference here would be Metal's.
    #[test]
    fn metals_two_copy_selectors_moved_the_same_bytes() {
        let bytes = recorded(&unoptioned_copies(), "both-selectors");
        let row = (ARRAY_WIDTH * ARRAY_TEXEL) as usize;
        let texels = row * ARRAY_WIDTH as usize;
        let mut want = read_back(2);
        for slot in 0..2 {
            let from = slot_at(slot) as usize;
            want[from..from + texels].copy_from_slice(&counting(texels));
        }
        assert_eq!(bytes, want);
    }

    /// `generateMipmapsForTexture:` wrote every level under level 0 — none of them still reads the
    /// byte the case put there — and left level 0 exactly as the case wrote it.
    ///
    /// The filtered values themselves are Metal's, held by the recording rather than restated
    /// here: an arithmetic of our own beside them would be a second implementation to keep in
    /// step, and the recording is the oracle.
    #[test]
    fn metals_mipmaps_wrote_every_level_under_the_top() {
        let bytes = recorded(&generated_mipmaps(), "levels");
        let regions = mip_regions();
        let level0 = regions[0].1 as usize;
        assert_eq!(
            &bytes[LEAD..LEAD + level0],
            counting(level0).as_slice(),
            "the filter moved level 0"
        );
        for (at, (_, size)) in regions.iter().enumerate().skip(1) {
            let from = slot_at(at) as usize;
            let level = &bytes[from..from + *size as usize];
            assert!(
                level.iter().any(|byte| *byte != BEFORE),
                "level {at} still reads the byte the case wrote, so the filter wrote nothing"
            );
            assert_eq!(
                &bytes[from + *size as usize..from + SLOT],
                vec![GUARD; SLOT - *size as usize].as_slice(),
                "level {at}'s guard moved"
            );
        }
    }

    /// The untouched-array fact is a fact: it holds of a read-back in which every region reads
    /// [`BEFORE`] and the guard is intact, and fails when one byte of either moves.
    ///
    /// Stated both ways because a predicate only ever checked on the passing side is a predicate
    /// that could be `true`.
    #[test]
    fn the_untouched_fact_fails_on_a_byte_that_moved() {
        let mut bytes = read_back(array_regions(ARRAY_SLICES).len());
        for (at, (_, _, _, size)) in array_regions(ARRAY_SLICES).into_iter().enumerate() {
            let from = slot_at(at) as usize;
            bytes[from..from + size as usize].fill(BEFORE);
        }
        assert!(untouched_array(&bytes));
        for moved in [0usize, LEAD, LEAD + 1, bytes.len() - 1] {
            let mut other = bytes.clone();
            other[moved] ^= 0xff;
            assert!(
                !untouched_array(&other),
                "a byte moved at {moved} and the fact still held"
            );
        }
        assert!(
            !untouched_array(&bytes[..bytes.len() - 1]),
            "a short read still held the fact"
        );
    }
}
