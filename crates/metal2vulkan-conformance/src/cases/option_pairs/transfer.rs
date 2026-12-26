//! The copies of `option-pairs-transfer.tsv`.
//!
//! A row makes one copy (`copy`): of a buffer into a texture, of a texture into a buffer, of a
//! texture into another, or of a texture into another whose levels `generateMipmapsForTexture:` then
//! makes. What it reads held `STALE` before the row's own work and holds `GIVEN` at the copy; what it
//! writes held `OLD`.

use super::render::{attachment_place, shows_copied, shows_host, CLEAR};
use super::{
    bytes_of, flat, target, uint_at, upload, words_of, Class, Copied, Flow, Row, Table, Target,
    Wanted, Words, PITCH, SIDE, SIZE,
};
use crate::case::{Abort, Handle};
use crate::degradation::Degradation;
use crate::function_facts::ConstantValue;
use crate::render::{
    BlitStep, BufferRows, ColorState, Dispatch, PassColor, PassDepth, PassStencil, ReadAt,
    RenderPass, RenderPipelineSpec, RenderStep, RenderWork, ScissorBox, StageFunction,
    StepResource, TargetSpec, TexelPlace,
};
use crate::scene::{Bench, Scene};
use crate::transcript::Element;
use crate::values::LoadAction;
use metal2vulkan::metal::state::{DepthStencilDescriptor, StencilDescriptor};
use metal2vulkan::metal::{CompareFunction, PixelFormat, StencilOperation};
use std::sync::LazyLock;

pub(super) static TABLE: LazyLock<Table> =
    LazyLock::new(|| Table::read(include_str!("../../../option-pairs-transfer.tsv")));

/// What the rows announce: those of a compressed format, then a copy into a depth texture and one of a
/// shared exponent.
const NOTES: [Degradation; 3] = [
    Degradation::CompressedTexelDecode,
    Degradation::RestrictedDepthUpload,
    Degradation::SharedExponentKept,
];

/// A case for each kind of copy.
pub(super) fn all() -> Vec<Scene> {
    vec![
        Scene::new("option-pairs-transfer-into", of_copy::<0>).announcing(NOTES.split_at(1).0),
        Scene::new("option-pairs-transfer-out", of_copy::<1>).announcing(NOTES.split_at(1).0),
        Scene::new("option-pairs-transfer-across", of_copy::<2>).announcing(&NOTES),
        Scene::new("option-pairs-transfer-mipmaps", of_copy::<3>),
    ]
}

fn of_copy<const AT: usize>(b: &mut Bench<'_>) {
    for row in TABLE.rows_of("copy", AT) {
        b.row(&row.name(), |b| copied(b, &row));
    }
}

const FIXTURE: &str = "forms/option_pairs_transfer";
/// The words the patterns take: of what the copy reads and what that held first, of what the copy
/// writes over, and of what another copy of its encoder writes there first.
const GIVEN: u32 = 211;
const STALE: u32 = 5;
const OLD: u32 = 31;
const FIRST: u32 = 47;
/// Of the corner a pass draws over what the copy wrote.
const BEHIND: u32 = 7;
/// The bytes ahead of a padded copy's rows.
const AHEAD: u64 = 256;

/// The bytes a buffer's side of the row's copy takes.
struct Rows {
    /// Where the first of [`SIDE`] rows of [`SIDE`] texels lies, and the bytes from each to the next.
    first: u64,
    pitch: u32,
    /// The buffer's bytes.
    length: u64,
}

impl Rows {
    fn of(row: &Row<'_>, class: &Class) -> Self {
        let own = SIDE * class.texel();
        let (first, pitch) = match row.is("region", "padded") {
            true => (AHEAD, 2 * own),
            false => (0, own),
        };
        let length = first + u64::from(pitch * SIDE);
        Self {
            first,
            pitch,
            length,
        }
    }

    /// The bytes of the buffer whose texels stand for `word`.
    fn pattern(&self, class: &Class, word: u32) -> Vec<u8> {
        let mut bytes = vec![0; self.first as usize];
        bytes.extend(class.pattern(0, word, self.pitch));
        bytes
    }

    /// The copy's side at the texel `origin`.
    fn at(&self, class: &Class, buffer: Handle, origin: [u32; 2]) -> BufferRows {
        let down = self.pitch * (origin[1] / class.block());
        BufferRows {
            buffer,
            offset: self.first + u64::from(down + origin[0] * class.texel()),
            row_pitch: self.pitch,
        }
    }
}

/// One side of a copy.
enum Side {
    Texels(Box<Target>),
    Bytes(Words),
}

/// The functions' constants for texels of `class`, of a plane of a volume or of none.
fn constants(class: &Class, plane: Option<u32>) -> [ConstantValue; 3] {
    let [volume, at] = super::reading(plane);
    [volume, at, uint_at(10, class.grain)]
}

/// The end of the name of the fixture's functions for texels of `class`.
fn kind(class: &Class) -> &'static str {
    match class.format {
        PixelFormat::Depth32Float => "_depth",
        _ if class.whole() => "_uint",
        _ => "",
    }
}

/// The pass that writes the texels of `word` to `place` of `texture`: a target cleared first, or the
/// two texels of each side in the corner of one loaded.
fn filling(
    b: &mut Bench<'_>,
    class: &Class,
    samples: u32,
    (texture, place): (Handle, ReadAt),
    (word, corner): (u32, bool),
) -> Result<RenderPass, Abort> {
    let load = match corner {
        true => LoadAction::Load,
        false => LoadAction::Clear,
    };
    let place = attachment_place(place, false);
    let depth = class.format == PixelFormat::Depth32Float;
    let (stencil, combined) = (class.stencil(), class.format != PixelFormat::Stencil8);
    let mut pass = RenderPass::clearing(Vec::new());
    let mut colors = Vec::new();
    let mut state = DepthStencilDescriptor::default();
    if depth || (stencil && combined) {
        let mut attached = PassDepth::cleared(texture, 0.0).placed(place);
        attached.load = load;
        pass = pass.with_depth(attached);
        state.depth_compare_function = CompareFunction::Always;
        state.depth_write_enabled = depth;
    }
    if stencil {
        let mut attached = PassStencil::cleared(texture, 0).placed(place);
        attached.load = load;
        pass = pass.with_stencil(attached);
        let mut face = StencilDescriptor::default();
        face.stencil_compare_function = CompareFunction::Always;
        face.depth_stencil_pass_operation = StencilOperation::Replace;
        state.front_face_stencil = face;
        state.back_face_stencil = face;
    }
    if !(depth || stencil) {
        let mut attached = PassColor::cleared(texture, CLEAR).placed(place);
        attached.load = load;
        pass = RenderPass::clearing(vec![attached]);
        colors.push(Some(ColorState::new(class.format)));
    }
    let each = if samples == 1 { "" } else { "_each" };
    let entry = match (depth || stencil, class.whole()) {
        (true, _) => "pick_kept",
        (_, true) => "pick_uint",
        _ => "pick_float",
    };
    let entry = format!("{entry}{each}");
    let constants = constants(class, None);
    let held = |held: bool| held.then_some(class.format);
    let spec = RenderPipelineSpec::of(
        StageFunction::named("pick_whole"),
        Some(StageFunction::named(&entry).specialized(&constants)),
        &colors,
    )
    .multisampled(samples)
    .depth_stencil(held(depth || (stencil && combined)), held(stencil));
    let mut steps = vec![RenderStep::Pipeline(b.pipeline(FIXTURE, &spec)?)];
    if depth || stencil {
        steps.push(RenderStep::DepthStencilState(b.depth_state(&state)?));
    }
    if stencil {
        steps.push(RenderStep::StencilReference(0xff));
    }
    if corner {
        steps.push(RenderStep::Scissor(ScissorBox::new(0, 0, 2, 2)));
    }
    steps.push(RenderStep::FragmentBytes {
        bytes: bytes_of(&[word]),
        index: 0,
    });
    steps.push(RenderStep::triangle());
    Ok(pass.drawing(steps))
}

/// Puts the texels of `word` into `target` by `by`: `host`, `copy`, `kernel` or `pass`.
fn texels_written(
    b: &mut Bench<'_>,
    flow: &mut Flow,
    target: &Target,
    samples: u32,
    (by, word): (&str, u32),
) -> Result<(), Abort> {
    let class = &target.class;
    let at = target.parts[0];
    match (by, target.over) {
        ("host", Some(buffer)) => flow.put(RenderWork::ModifyBuffer {
            buffer,
            offset: 0,
            bytes: class.pattern(0, word, PITCH),
        }),
        ("host", None) => flow.put(RenderWork::ReplaceSlice {
            texture: target.texture,
            at,
            size: SIZE,
            row_pitch: SIDE * class.texel(),
            bytes: class.pattern(0, word, SIDE * class.texel()),
        }),
        ("copy", _) => {
            let step = upload(b, class, word, (target.texture, at))?;
            flow.blit(vec![step]);
        }
        ("kernel", _) => {
            let entry = format!("pick_fill{}", kind(class));
            let constants = constants(class, target.plane(0));
            let fill = Dispatch {
                pipeline: b.kernel_with(FIXTURE, &entry, &constants)?,
                buffers: vec![(b.words(&[word])?, 0)],
                textures: vec![target.read[0]],
                grid: [SIDE, SIDE, 1],
                threads: [SIDE, SIDE, 1],
            };
            flow.dispatch(fill);
        }
        _ => {
            let of = (target.attached, target.place);
            flow.pass(filling(b, class, samples, of, (word, false))?);
        }
    }
    Ok(())
}

/// Puts `bytes` into `buffer` by `by`.
fn bytes_written(
    b: &mut Bench<'_>,
    flow: &mut Flow,
    buffer: Handle,
    (by, bytes): (&str, Vec<u8>),
) -> Result<(), Abort> {
    if by == "host" {
        flow.put(RenderWork::ModifyBuffer {
            buffer,
            offset: 0,
            bytes,
        });
        return Ok(());
    }
    let words = bytes.len() as u32 / 4;
    let from = b.buffer(&bytes)?;
    match by {
        "copy" => flow.blit(vec![BlitStep::Bytes {
            from,
            from_offset: 0,
            into: buffer,
            into_offset: 0,
            length: bytes.len() as u64,
        }]),
        "kernel" => {
            let moved = moved(b, (from, buffer), words)?;
            flow.dispatch(moved);
        }
        _ => {
            let colors = [Some(ColorState::new(PixelFormat::RGBA8Unorm))];
            let spec = RenderPipelineSpec::new("pick_whole", "pick_stored", &colors);
            let beside = b.target(&TargetSpec::plain(PixelFormat::RGBA8Unorm, SIZE))?;
            let color = PassColor::cleared(beside, CLEAR);
            flow.pass(RenderPass::clearing(vec![color]).drawing(vec![
                RenderStep::Pipeline(b.pipeline(FIXTURE, &spec)?),
                RenderStep::fragment_buffer(from, 0),
                RenderStep::fragment_buffer(buffer, 1),
                RenderStep::FragmentBytes {
                    bytes: bytes_of(&[words]),
                    index: 2,
                },
                RenderStep::triangle(),
            ]));
        }
    }
    Ok(())
}

/// The dispatch that copies `words` words from the first buffer into the second.
fn moved(b: &mut Bench<'_>, (from, into): (Handle, Handle), words: u32) -> Result<Dispatch, Abort> {
    Ok(Dispatch {
        pipeline: b.kernel_with(FIXTURE, "pick_moved", &[])?,
        buffers: vec![(from, 0), (into, 0)],
        textures: Vec::new(),
        grid: [words, 1, 1],
        threads: [64, 1, 1],
    })
}

/// The dispatch that reads `texture`, or the plane `plane` of it, into the words of `into`.
fn read_by_kernel(
    b: &mut Bench<'_>,
    class: &Class,
    samples: u32,
    (texture, plane): (Handle, Option<u32>),
    (into, side): (Handle, u32),
) -> Result<Dispatch, Abort> {
    let each = if samples == 1 { "" } else { "_each" };
    let entry = format!("pick_read{}{each}", kind(class));
    let grid = [side, side, 1];
    Ok(Dispatch {
        pipeline: b.kernel_with(FIXTURE, &entry, &constants(class, plane))?,
        buffers: vec![(into, 0)],
        textures: vec![texture],
        grid,
        threads: grid,
    })
}

/// The copy of [`SIDE`] texels of each side of `at` of `texture`, or of the `side` it has, into a
/// buffer of its own.
fn copied_out(
    b: &mut Bench<'_>,
    name: &str,
    class: &Class,
    (texture, place): (Handle, TexelPlace),
    side: u32,
) -> Result<(BlitStep, Copied), Abort> {
    let row_pitch = side * class.texel();
    let buffer = b.zeroed((row_pitch * side) as usize)?;
    let step = BlitStep::Out {
        from: texture,
        from_place: place,
        size: [side; 2],
        into: BufferRows {
            buffer,
            offset: 0,
            row_pitch,
        },
        plane: class.plane(),
    };
    let copied = Copied {
        name: name.to_owned(),
        buffer,
        size: [side; 2],
        element: class.element,
        lanes: class.lanes,
    };
    Ok((step, copied))
}

/// A row's texture in `memory`, by the row's `place` and `view` of it.
fn texels(
    b: &mut Bench<'_>,
    row: &Row<'_>,
    [memory, place, view]: [&str; 3],
    written: bool,
) -> Result<Target, Abort> {
    let mut class = Class::named(row.of("format"));
    let mipmaps = row.is("copy", "mipmaps");
    if mipmaps {
        class.grain = 4;
    }
    let levels = if mipmaps && place.starts_with("target") {
        3
    } else {
        1
    };
    let rendered = class.format != PixelFormat::BC1RGBA;
    target(
        b,
        Wanted {
            class,
            memory: row.of(memory),
            place: row.of(place),
            view: row.of(view),
            samples: samples(row),
            levels,
            rendered,
            written,
            fenced: row.is("fence", "fenced"),
            sibling: false,
        },
    )
}

fn samples(row: &Row<'_>) -> u32 {
    match row.is("samples", "one") {
        true => 1,
        false => 4,
    }
}

pub(super) fn copied(b: &mut Bench<'_>, row: &Row<'_>) -> Result<(), Abort> {
    let fenced = row.is("fence", "fenced");
    let samples = samples(row);
    let class = Class::named(row.of("format"));
    let rows = Rows::of(row, &class);
    let plain = Class::named("uint32");
    let (before, after) = (row.of("before"), row.of("after"));

    // What the copy reads and what it writes.
    let from = match row.is("copy", "into") {
        true => Side::Bytes(words_of(b, row.of("from"), rows.length, fenced)?),
        false => {
            let made = texels(b, row, ["from", "source", "sourceview"], before == "kernel")?;
            Side::Texels(Box::new(made))
        }
    };
    let into = match row.is("copy", "out") {
        true => Side::Bytes(words_of(b, row.of("to"), rows.length, fenced)?),
        false => {
            let made = texels(b, row, ["to", "target", "targetview"], false)?;
            Side::Texels(Box::new(made))
        }
    };

    // What lies in both before the row's own work, an encoder each: where a heap's resources lie
    // over each other, the order is what counts.
    let mut ready = Flow::new(b, fenced)?;
    let first = if samples == 1 { "copy" } else { "pass" };
    for (side, word) in [(&from, STALE), (&into, OLD)] {
        match side {
            Side::Texels(target) => {
                if let Some(alias) = target.alias {
                    let step = upload(b, &plain, STALE, (alias, ReadAt::BASE))?;
                    ready.blit(vec![step]);
                }
                texels_written(b, &mut ready, target, samples, (first, word))?;
            }
            Side::Bytes(words) => {
                for (buffer, word) in [(words.alias, STALE), (Some(words.buffer), word)] {
                    if let Some(buffer) = buffer {
                        let bytes = rows.pattern(&class, word);
                        bytes_written(b, &mut ready, buffer, ("copy", bytes))?;
                    }
                }
            }
        }
    }
    ready.run(b)?;

    // What writes the texels or the bytes the copy reads, its own encoder where `since` puts it
    // there.
    let mut flow = Flow::new(b, fenced)?;
    let mut steps = Vec::new();
    match &from {
        _ if row.is("since", "same") => steps.push(match &from {
            Side::Texels(target) => {
                upload(b, &target.class, GIVEN, (target.texture, target.parts[0]))?
            }
            Side::Bytes(words) => BlitStep::Bytes {
                from: b.buffer(&rows.pattern(&class, GIVEN))?,
                from_offset: 0,
                into: words.buffer,
                into_offset: 0,
                length: rows.length,
            },
        }),
        Side::Texels(target) => {
            texels_written(b, &mut flow, target, samples, (before, GIVEN))?;
        }
        Side::Bytes(words) => {
            let bytes = rows.pattern(&class, GIVEN);
            bytes_written(b, &mut flow, words.buffer, (before, bytes))?;
        }
    }
    if !row.is("since", "same") {
        flow.relation(row.of("since"));
    }

    // The copy, and what stands beside it in its encoder.
    let (size, [out, home]) = match row.is("region", "part") {
        true => ([4, 4], [[4, 0], [0, 4]]),
        false => (SIZE, [[0, 0]; 2]),
    };
    let place = |target: &Target, origin| TexelPlace {
        at: target.place,
        origin,
    };
    let spare = [b.words(&[GIVEN; 16])?, b.zeroed(64)?];
    match (row.of("beside"), &into) {
        ("twice", Side::Texels(target)) if samples == 1 => {
            let of = (target.attached, target.place);
            steps.push(upload(b, &target.class, FIRST, of)?);
        }
        ("twice", Side::Texels(target)) => {
            // The samples of a texture another pass wrote.
            let spec = TargetSpec::read(class.format, SIZE).multisampled(samples);
            let other = b.target(&spec)?;
            let of = (other, ReadAt::BASE);
            let pass = filling(b, &class, samples, of, (FIRST, false))?;
            b.render(&[RenderWork::Pass(pass)])?;
            steps.push(BlitStep::Across {
                from: other,
                from_place: TexelPlace::first(ReadAt::BASE),
                size: SIZE,
                into: target.attached,
                into_place: place(target, [0, 0]),
            });
        }
        ("twice", Side::Bytes(words)) => steps.push(BlitStep::Bytes {
            from: b.buffer(&rows.pattern(&class, FIRST))?,
            from_offset: 0,
            into: words.buffer,
            into_offset: 0,
            length: rows.length,
        }),
        ("apart", _) => steps.push(BlitStep::Bytes {
            from: spare[0],
            from_offset: 0,
            into: spare[1],
            into_offset: 0,
            length: 64,
        }),
        _ => {}
    }
    steps.push(match (&from, &into) {
        (Side::Bytes(words), Side::Texels(target)) => BlitStep::In {
            from: rows.at(&class, words.buffer, out),
            size,
            into: target.attached,
            into_place: place(target, home),
            plane: class.plane(),
        },
        (Side::Texels(target), Side::Bytes(words)) => BlitStep::Out {
            from: target.attached,
            from_place: place(target, out),
            size,
            into: rows.at(&class, words.buffer, home),
            plane: class.plane(),
        },
        (Side::Texels(from), Side::Texels(into)) => BlitStep::Across {
            from: from.attached,
            from_place: place(from, out),
            size,
            into: into.attached,
            into_place: place(into, home),
        },
        (Side::Bytes(_), Side::Bytes(_)) => unreachable!("a texture is one side of each copy"),
    });
    let mut shown = Vec::new();
    let mut each = None;
    let mut answer = None;
    match (&into, row.is("beside", "chained")) {
        (Side::Texels(target), true) if samples == 1 => {
            let of = (target.attached, place(target, [0, 0]));
            let (step, copied) = copied_out(b, "chained", &class, of, SIDE)?;
            steps.push(step);
            shown.push(copied);
        }
        (Side::Texels(target), true) => {
            let mut spec = TargetSpec::read(class.format, SIZE).multisampled(samples);
            spec.pixel_format_view = class.read() != class.format;
            let other = b.target(&spec)?;
            steps.push(BlitStep::Across {
                from: target.attached,
                from_place: place(target, [0, 0]),
                size: SIZE,
                into: other,
                into_place: TexelPlace::first(ReadAt::BASE),
            });
            each = Some(match class.read() == class.format {
                true => other,
                false => flat(b, (other, class.read()), samples, ReadAt::BASE, 1)?,
            });
        }
        (Side::Bytes(words), true) => {
            let other = b.zeroed(rows.length as usize)?;
            steps.push(BlitStep::Bytes {
                from: words.buffer,
                from_offset: 0,
                into: other,
                into_offset: 0,
                length: rows.length,
            });
            answer = Some(("chained", other));
        }
        _ => {}
    }
    if let (true, Side::Texels(target)) = (row.is("copy", "mipmaps"), &into) {
        steps.push(BlitStep::Mipmaps(target.attached));
    }

    // What reads what the copy wrote, a copy in its own encoder where `until` puts it there.
    let mut read = None;
    let same = row.is("until", "same");
    let mut behind = Vec::new();
    // A generated level where the row makes them.
    let level = u32::from(row.is("copy", "mipmaps"));
    let side = SIDE >> level;
    match &into {
        Side::Texels(target) if after == "copy" => {
            let mut at = target.parts[0];
            at.level += level;
            let of = (target.texture, TexelPlace::first(at));
            let (step, copied) = copied_out(b, "target", &class, of, side)?;
            behind.push(step);
            shown.push(copied);
        }
        Side::Bytes(words) if after == "copy" => {
            let other = b.zeroed(rows.length as usize)?;
            behind.push(BlitStep::Bytes {
                from: words.buffer,
                from_offset: 0,
                into: other,
                into_offset: 0,
                length: rows.length,
            });
            read = Some(other);
        }
        _ => {}
    }
    if same {
        steps.append(&mut behind);
    }
    flow.blit(steps);
    if !same {
        flow.relation(row.of("until"));
    }
    if !behind.is_empty() {
        flow.blit(behind);
    }
    match &into {
        Side::Texels(target) => {
            read_texels(b, &mut flow, row, target, (level, &mut shown))?;
        }
        Side::Bytes(words) => match after {
            "host" => {
                if words.managed {
                    let resource = StepResource::Buffer(words.buffer);
                    flow.blit(vec![BlitStep::Synchronize(resource)]);
                }
                read = Some(words.buffer);
            }
            "kernel" => {
                let other = b.zeroed(rows.length as usize)?;
                let words = moved(b, (words.buffer, other), rows.length as u32 / 4)?;
                flow.dispatch(words);
                read = Some(other);
            }
            _ => {}
        },
    }
    if let Some(texture) = each {
        let into = b.zeroed(1024)?;
        let dispatch = read_by_kernel(b, &class, samples, (texture, None), (into, SIDE))?;
        flow.dispatch(dispatch);
        shown.push(words_shown("chained", into, samples));
    }
    // The levels no reader of the row's took.
    if let (1, Side::Texels(target)) = (level, &into) {
        let mut steps = Vec::new();
        for (name, level) in [("level-0", 0), ("level-2", 2)] {
            let mut at = target.parts[0];
            at.level = level;
            let of = (target.texture, TexelPlace::first(at));
            let (step, copied) = copied_out(b, name, &class, of, SIDE >> level)?;
            steps.push(step);
            shown.push(copied);
        }
        flow.blit(steps);
    }
    flow.run(b)?;

    for (name, buffer) in read
        .map(|buffer| ("target", buffer))
        .into_iter()
        .chain(answer)
    {
        let bytes = b.read(buffer, rows.length as usize)?;
        b.shows(name, bytes, Element::U32, rows.pitch / 4);
    }
    if let (Side::Texels(target), "host") = (&into, after) {
        shows_host_texels(b, target, level)?;
    }
    shows_copied(b, &class, shown, [SIDE, 4 * SIDE])?;
    if row.is("beside", "apart") {
        let bytes = b.read(spare[1], 64)?;
        b.shows("beside", bytes, Element::U32, 16);
    }
    Ok(())
}

/// The words a kernel read of 64 texels, `samples` each.
fn words_shown(name: &str, buffer: Handle, samples: u32) -> Copied {
    Copied {
        name: name.to_owned(),
        buffer,
        size: [SIDE, SIDE * samples],
        element: Element::U32,
        lanes: 1,
    }
}

/// What reads level `level` of `target` behind the copy, by the row's `after`, but for a copy.
fn read_texels(
    b: &mut Bench<'_>,
    flow: &mut Flow,
    row: &Row<'_>,
    target: &Target,
    (level, shown): (u32, &mut Vec<Copied>),
) -> Result<(), Abort> {
    let class = &target.class;
    let samples = samples(row);
    let mut at = target.parts[0];
    at.level += level;
    let view = match level {
        0 => target.read[0],
        _ => flat(b, (target.texture, class.read()), samples, at, 1)?,
    };
    match row.of("after") {
        "host" if target.managed => {
            let resource = StepResource::Texture(target.texture);
            flow.blit(vec![BlitStep::Synchronize(resource)]);
        }
        "kernel" => {
            let into = b.zeroed(1024)?;
            let of = (view, target.plane(0));
            let dispatch = read_by_kernel(b, class, samples, of, (into, SIDE >> level))?;
            flow.dispatch(dispatch);
            shown.push(words_shown("target", into, samples));
        }
        "sampled" => {
            let entry = format!("pick_sampled{}", kind(class));
            let constants = constants(class, target.plane(0));
            let colors = [Some(ColorState::new(PixelFormat::RGBA8Unorm))];
            let spec = RenderPipelineSpec::of(
                StageFunction::named("pick_whole"),
                Some(StageFunction::named(&entry).specialized(&constants)),
                &colors,
            );
            let pipeline = b.pipeline(FIXTURE, &spec)?;
            let answer = b.target(&TargetSpec::plain(PixelFormat::RGBA8Unorm, SIZE))?;
            let color = PassColor::cleared(answer, CLEAR);
            flow.pass(RenderPass::clearing(vec![color]).drawing(vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::FragmentTexture {
                    texture: view,
                    index: 0,
                },
                RenderStep::triangle(),
            ]));
            let of = (answer, TexelPlace::first(ReadAt::BASE));
            let (step, copied) = copied_out(b, "target", &Class::named("rgba8"), of, SIDE)?;
            flow.blit(vec![step]);
            shown.push(copied);
        }
        "loaded" => {
            let mut place = target.place;
            place.level += level;
            let of = (target.attached, place);
            flow.pass(filling(b, class, samples, of, (BEHIND, true))?);
            let of = (target.texture, TexelPlace::first(at));
            let (step, copied) = copied_out(b, "target", class, of, SIDE >> level)?;
            flow.blit(vec![step]);
            shown.push(copied);
        }
        _ => {}
    }
    Ok(())
}

/// Emit what the host reads of level `level` of `target`.
fn shows_host_texels(b: &mut Bench<'_>, target: &Target, level: u32) -> Result<(), Abort> {
    if level == 0 {
        return shows_host(b, target, SIZE);
    }
    let class = &target.class;
    let mut at = target.parts[0];
    at.level += level;
    let size = [SIDE >> level; 2];
    let bytes = b.host_slice((target.texture, at), size, size[0] * class.texel())?;
    b.shows(
        "target",
        class.channels(bytes),
        class.element,
        size[0] * class.lanes,
    );
    Ok(())
}
