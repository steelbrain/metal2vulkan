//! What a 32-bit depth holds, and how a depth test takes it, where a copy brought in what no pass
//! writes: a depth below 0 or above 1, an infinity and a NaN.
//!
//! - `depth-copied-in-past-its-range-read-back`: the bits a blit from a buffer and a copy between two
//!   textures leave, and those of a pass that loads and stores.
//! - `depth-copied-in-past-its-range-tested`: each of the eight compare functions, a rectangle at 0, at
//!   0.5 and at 1 against each value.
//! - `depth-copied-in-past-its-range-written-over`: what such a value is after a draw that tests less,
//!   or greater, and writes.
//!
//! One column of the depth holds each value (`COPIED`, `DRAWN`). Every reference is exact and
//! every edge lies between pixels, so no answer rests on how a GPU rounds.
//!
//! What a pass makes of a negative depth or a NaN is left out: three GPUs, three answers. An Apple M3
//! Max orders a depth test by the bits without the sign, and so tests -1 as 1 and a NaN as greater
//! than any number, and a pass that writes depth stores them so; an AMD GPU of an Intel Mac has -0.0
//! below 0 and a NaN past the infinity of its sign; an Intel GPU of an Intel Mac compares as IEEE 754
//! does, where a NaN passes `NotEqual` and `Always` alone (docs/PRECISION-NOTES.md,
//! `metal2vulkan-degrade-restricted-depth-upload`). A copy keeps their bits, and the first case
//! holds that.
//!
//! The copy into the depth is where a device may differ: RADV's and ANV's hold the nearest value of 0
//! to 1, or 0 for a NaN, and NVIDIA's driver holds what Metal does. So each element of a column whose
//! value lies outside 0 to 1 takes the answer that value alone gives beside Metal's, and no other
//! (`otherwise`), and every element of the other columns is Metal's. A denormal is left out too, and
//! -0.0 where the bits are shown: a device may drop either in a copy
//! (`metal2vulkan-degrade-depth-denormals`). The second case holds -0.0: two of the three GPUs test it
//! as 0, whether a copy dropped the sign or not, and each test at 0 takes the third's answer too.
//!
//! # Why this family is safe
//!
//! Each command is a blit or a rectangle over targets of 16 by 24 pixels.

use super::frame_steps::{depth_state, CORNERS};
use super::surface_composites::FIXTURE;
use crate::allowance::{Allowance, Justification, Loosening};
use crate::case::{Abort, Handle};
use crate::degradation::Degradation;
use crate::render::{
    ColorState, PassColor, PassDepth, Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep,
    RenderWork, ScissorBox, TargetSpec, ViewportRect,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::{Element, Value};
use crate::values::LoadAction;
use metal2vulkan::metal::{CompareFunction, PixelFormat, PrimitiveType};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    const NOTES: &[Degradation] = &[Degradation::RestrictedDepthUpload];
    vec![
        Scene::new("depth-copied-in-past-its-range-read-back", read_back)
            .announcing(NOTES)
            .or(read_back_otherwise),
        Scene::new("depth-copied-in-past-its-range-tested", tested)
            .announcing(NOTES)
            .or(tested_otherwise),
        Scene::new("depth-copied-in-past-its-range-written-over", written_over)
            .announcing(NOTES)
            .or(written_over_otherwise),
    ]
}

/// The bits of each column's depth where copies alone move it: 0, the smallest normal value of either
/// sign, 0.5, the last below 1, 1, the first above it, 2, -0.5, -1, a large value of either sign, both
/// infinities and a quiet NaN of either sign.
const COPIED: [u32; 16] = [
    0x0000_0000,
    0x0080_0000,
    0x8080_0000,
    0x3f00_0000,
    0x3f7f_ffff,
    0x3f80_0000,
    0x3f80_0001,
    0x4000_0000,
    0xbf00_0000,
    0xbf80_0000,
    0x7149_f2ca,
    0xf149_f2ca,
    0x7f80_0000,
    0xff80_0000,
    0x7fc0_0000,
    0xffc0_0000,
];
/// Those where a pass loads it: 0, the smallest normal value, 0.125, 0.25, 0.5 and its neighbours,
/// 0.75, the last below 1, 1, the first above it, 2, 3, a large value, the largest and infinity.
const DRAWN: [u32; 16] = [
    0x0000_0000,
    0x0080_0000,
    0x3e00_0000,
    0x3e80_0000,
    0x3eff_ffff,
    0x3f00_0000,
    0x3f00_0001,
    0x3f40_0000,
    0x3f7f_ffff,
    0x3f80_0000,
    0x3f80_0001,
    0x4000_0000,
    0x4040_0000,
    0x7149_f2ca,
    0x7f7f_ffff,
    0x7f80_0000,
];
/// Those the tests meet: `DRAWN`, with -0.0 in the place of 3.
const TESTED: [u32; 16] = {
    let mut values = DRAWN;
    values[12] = 0x8000_0000;
    values
};
const COMPARES: [CompareFunction; 8] = [
    CompareFunction::Never,
    CompareFunction::Less,
    CompareFunction::Equal,
    CompareFunction::LessEqual,
    CompareFunction::Greater,
    CompareFunction::NotEqual,
    CompareFunction::GreaterEqual,
    CompareFunction::Always,
];
/// What the rectangles lie at.
const DEPTHS: [f64; 3] = [0.0, 0.5, 1.0];
/// A row for each compare function and depth.
const SIDES: [u32; 2] = [COPIED.len() as u32, 24];
const COLOR: PixelFormat = PixelFormat::RGBA8Unorm;
const DEPTH: PixelFormat = PixelFormat::Depth32Float;

/// The depth texture.
struct Held {
    texture: Handle,
}

impl Held {
    /// A new one, and the blit that writes `values` into its columns.
    fn new(b: &mut Bench<'_>, values: [u32; 16]) -> Result<(Self, RenderWork), Abort> {
        let texture = b.target(&TargetSpec::read(DEPTH, SIDES))?;
        let texels = values.repeat(SIDES[1] as usize);
        let from = b.words(&texels)?;
        let upload = RenderWork::WriteTexture {
            from,
            offset: 0,
            row_pitch: 4 * SIDES[0],
            size: SIDES,
            texture,
        };
        Ok((Self { texture }, upload))
    }

    fn copied_out(&self, b: &mut Bench<'_>) -> Result<(RenderWork, Handle), Abort> {
        let into = b.zeroed((4 * SIDES[0] * SIDES[1]) as usize)?;
        let copy = RenderWork::ReadTexture {
            texture: self.texture,
            into,
            offset: 0,
            row_pitch: 4 * SIDES[0],
            size: SIDES,
            plane: Plane::Whole,
            at: ReadAt::BASE,
        };
        Ok((copy, into))
    }

    /// The attachment that loads it.
    fn loaded(&self) -> PassDepth {
        let mut depth = PassDepth::cleared(self.texture, 1.0);
        depth.load = LoadAction::Load;
        depth
    }
}

/// Emit the bits `from` holds.
fn shows_bits(b: &mut Bench<'_>, name: &str, from: Handle) -> Result<(), Abort> {
    let bytes = b.read(from, (4 * SIDES[0] * SIDES[1]) as usize)?;
    b.shows(name, bytes, Element::U32, SIDES[0]);
    Ok(())
}

/// The steps that draw a rectangle at `depth` over the rows from `row` on, `rows` of them.
fn rectangle(depth: f64, row: usize, rows: u32) -> [RenderStep; 3] {
    let mut viewport = ViewportRect::new([0.0, 0.0], SIDES.map(f64::from));
    viewport.depth = [depth, 1.0];
    [
        RenderStep::Viewport(viewport),
        RenderStep::Scissor(ScissorBox::new(0, row as u64, SIDES[0].into(), rows.into())),
        draw(PrimitiveType::Triangle, 6),
    ]
}

/// The steps ahead of the rectangles.
fn ahead(b: &mut Bench<'_>) -> Result<Vec<RenderStep>, Abort> {
    let colors = [Some(ColorState::new(COLOR))];
    let spec =
        RenderPipelineSpec::new("tob_rect", "tob_solid", &colors).depth_stencil(Some(DEPTH), None);
    Ok(vec![
        RenderStep::Pipeline(b.pipeline(FIXTURE, &spec)?),
        RenderStep::vertex_buffer(b.floats(&CORNERS)?, 0),
        RenderStep::fragment_buffer(b.floats(&[1.0, 1.0, 0.0, 1.0])?, 0),
    ])
}

/// A cleared colour target, and the pass over it and the depth that draws `steps`.
fn pass(
    b: &mut Bench<'_>,
    held: &Held,
    steps: Vec<RenderStep>,
) -> Result<(RenderWork, Handle), Abort> {
    let target = b.target(&TargetSpec::read(COLOR, SIDES))?;
    let color = PassColor::cleared(target, [0.0, 0.0, 1.0, 1.0]);
    let pass = RenderPass::clearing(vec![color]).with_depth(held.loaded());
    Ok((RenderWork::Pass(pass.drawing(steps)), target))
}

fn read_back(b: &mut Bench<'_>) {
    b.row("copied", |b| {
        let (held, upload) = Held::new(b, COPIED)?;
        let (copy, blitted) = held.copied_out(b)?;
        let other = Held {
            texture: b.target(&TargetSpec::read(DEPTH, SIDES))?,
        };
        let across = RenderWork::CopyTexture {
            from: held.texture,
            from_origin: [0, 0],
            size: SIDES,
            into: other.texture,
            into_origin: [0, 0],
        };
        let (copy_other, copied) = other.copied_out(b)?;
        b.render(&[upload, copy, across, copy_other])?;
        shows_bits(b, "blitted", blitted)?;
        shows_bits(b, "copied-to-another", copied)
    });
    b.row("loaded-and-stored", |b| {
        let (held, upload) = Held::new(b, DRAWN)?;
        // The draw's test passes nowhere.
        let mut steps = ahead(b)?;
        steps.push(RenderStep::DepthStencilState(depth_state(
            b,
            CompareFunction::Never,
            true,
        )?));
        steps.extend(rectangle(0.5, 0, SIDES[1]));
        let (drawn, _) = pass(b, &held, steps)?;
        let (copy, loaded) = held.copied_out(b)?;
        b.render(&[upload, drawn, copy])?;
        shows_bits(b, "depth", loaded)
    });
}

fn tested(b: &mut Bench<'_>) {
    b.row("each-value", |b| {
        let (held, upload) = Held::new(b, TESTED)?;
        let mut steps = ahead(b)?;
        for (row, (compare, depth)) in tests().enumerate() {
            steps.push(RenderStep::DepthStencilState(depth_state(
                b, compare, false,
            )?));
            steps.extend(rectangle(depth, row, 1));
        }
        let (drawn, target) = pass(b, &held, steps)?;
        b.render(&[upload, drawn])?;
        b.shows_texels("passed", target, SIDES, Element::U8, 4)
    });
}

/// Each compare function at each depth, a row of the target each.
fn tests() -> impl Iterator<Item = (CompareFunction, f64)> {
    COMPARES
        .into_iter()
        .flat_map(|compare| DEPTHS.map(|depth| (compare, depth)))
}

const OVERS: [(&str, CompareFunction); 3] = [
    ("less", CompareFunction::Less),
    ("greater", CompareFunction::Greater),
    ("not-equal", CompareFunction::NotEqual),
];

/// The rows each depth covers where a draw writes.
const BAND: usize = 8;

fn written_over(b: &mut Bench<'_>) {
    for (name, compare) in OVERS {
        b.row(name, |b| {
            let (held, upload) = Held::new(b, DRAWN)?;
            let mut steps = ahead(b)?;
            steps.push(RenderStep::DepthStencilState(depth_state(
                b, compare, true,
            )?));
            for (at, depth) in DEPTHS.into_iter().enumerate() {
                steps.extend(rectangle(depth, BAND * at, BAND as u32));
            }
            let (drawn, target) = pass(b, &held, steps)?;
            let (copy, left) = held.copied_out(b)?;
            b.render(&[upload, drawn, copy])?;
            b.shows_texels("passed", target, SIDES, Element::U8, 4)?;
            shows_bits(b, "depth", left)
        });
    }
}

/// What a device may hold in place of the depth of these bits, under
/// [`Degradation::RestrictedDepthUpload`].
fn otherwise(bits: u32) -> Option<u32> {
    let value = f32::from_bits(bits);
    if value > 1.0 {
        Some(1.0_f32.to_bits())
    } else if value >= 0.0 {
        None
    } else {
        Some(0)
    }
}

/// Whether a fragment at `depth` passes against the depth of the bits `held`.
fn passes(compare: CompareFunction, depth: f64, held: u32) -> bool {
    let held = f64::from(f32::from_bits(held));
    match compare {
        CompareFunction::Never => false,
        CompareFunction::Less => depth < held,
        CompareFunction::Equal => depth == held,
        CompareFunction::LessEqual => depth <= held,
        CompareFunction::Greater => depth > held,
        CompareFunction::NotEqual => depth != held,
        CompareFunction::GreaterEqual => depth >= held,
        _ => true,
    }
}

/// The allowance of one element of `site`, where `other` is not Metal's `value`.
fn element(site: &str, offset: usize, value: u32, other: u32) -> Option<Allowance> {
    (other != value).then(|| {
        Allowance::new(
            format!("case/{site}/{offset}"),
            Loosening::AnyOf(vec![Value::Uint(u64::from(other))]),
            Justification::notice(Degradation::RestrictedDepthUpload),
        )
    })
}

/// The allowances of a site that shows the bits of `values` themselves.
fn bits_otherwise(site: &str, values: [u32; 16]) -> Vec<Allowance> {
    let texels = values.repeat(SIDES[1] as usize).into_iter().enumerate();
    texels
        .filter_map(|(at, bits)| element(site, 4 * at, bits, otherwise(bits)?))
        .collect()
}

/// The allowances of the texel at `column` and `row` of a site that shows which fragments passed
/// against the depth `held`, or `other` in its place.
fn passed_otherwise(
    site: &str,
    (column, row): (usize, usize),
    (compare, depth): (CompareFunction, f64),
    (held, other): (u32, Option<u32>),
) -> Vec<Allowance> {
    let Some(other) = other else {
        return Vec::new();
    };
    let color = |held| {
        if passes(compare, depth, held) {
            [255, 255, 0]
        } else {
            [0, 0, 255]
        }
    };
    let texel = 4 * (row * COPIED.len() + column);
    std::iter::zip(color(held), color(other))
        .enumerate()
        .filter_map(|(lane, (metal, other))| element(site, texel + lane, metal, other))
        .collect()
}

fn read_back_otherwise() -> Vec<Allowance> {
    let mut every = bits_otherwise("copied/blitted", COPIED);
    every.extend(bits_otherwise("copied/copied-to-another", COPIED));
    every.extend(bits_otherwise("loaded-and-stored/depth", DRAWN));
    every
}

fn tested_otherwise() -> Vec<Allowance> {
    let mut every = Vec::new();
    for (row, test) in tests().enumerate() {
        for (column, held) in TESTED.into_iter().enumerate() {
            let other = match held {
                // -0.0. Three GPUs, three answers to a compare with an odd stored depth: an M3 Max
                // drops the sign and an Intel GPU of an Intel Mac compares by value, so both have it
                // equal 0; an AMD GPU of an Intel Mac has it below 0, as -1 is.
                0x8000_0000 => Some((-1.0_f32).to_bits()),
                _ => otherwise(held),
            };
            every.extend(passed_otherwise(
                "each-value/passed",
                (column, row),
                test,
                (held, other),
            ));
        }
    }
    every
}

fn written_over_otherwise() -> Vec<Allowance> {
    let mut every = Vec::new();
    for (name, compare) in OVERS {
        for row in 0..SIDES[1] as usize {
            let depth = DEPTHS[row / BAND];
            for (column, held) in DRAWN.into_iter().enumerate() {
                every.extend(passed_otherwise(
                    &format!("{name}/passed"),
                    (column, row),
                    (compare, depth),
                    (held, otherwise(held)),
                ));
                let Some(other) = otherwise(held) else {
                    continue;
                };
                let left = |held| match passes(compare, depth, held) {
                    true => (depth as f32).to_bits(),
                    false => held,
                };
                every.extend(element(
                    &format!("{name}/depth"),
                    4 * (row * COPIED.len() + column),
                    left(held),
                    left(other),
                ));
            }
        }
    }
    every
}
