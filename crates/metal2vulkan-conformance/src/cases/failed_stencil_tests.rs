//! `failed-stencil-tests-beside-a-fetch` and the same over an `RGB9E5Float` target: two draws of one
//! pass over two colour targets, the second of which fails its stencil test where the first stands.
//!
//! The test passes where the stencil is not the reference, both draws' reference is 1, the clear
//! value 0, and a fragment that passes leaves the reference. So where the two rectangles meet, no
//! fragment of the second draw changes a target. The rows join what may move the test behind the
//! fragment function or run that function for each sample: a read of the first target, a write of a
//! buffer, four samples, and lines in place of triangles, each line over whole pixels.
//!
//! A row reads each sample of both targets and of the stencil by a kernel, the resolved targets, and
//! the words the fragments wrote: a fragment that fails may still have written its word.
//!
//! Metal answers what its documents say in every row but those with four samples, the read and the
//! write. The stencil holds 1 in each sample there, so the first draw wrote it whole, and the first
//! target keeps the first draw's colour, yet the second target takes the second draw's in every sample
//! a fragment covers but its first (`kept_by_the_test`).
//!
//! # Why this family is safe
//!
//! Each row is one pass of two draws over targets of 8 by 8 texels, and kernels of a thread a texel.

use crate::allowance::{Allowance, Justification, Loosening};
use crate::case::Abort;
use crate::degradation::Degradation;
use crate::function_facts::ConstantValue;
use crate::render::{
    ColorState, PassColor, PassStencil, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    StageFunction, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::{Element, FloatWidth, Value};
use crate::values::StoreAction;
use metal2vulkan::metal::state::{DepthStencilDescriptor, StencilDescriptor};
use metal2vulkan::metal::{CompareFunction, PixelFormat, PrimitiveType, StencilOperation};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    const NOTES: [Degradation; 3] = [
        Degradation::DeviceFragmentRuns,
        Degradation::UnorderedFetchWithinDraw,
        Degradation::SharedExponentKept,
    ];
    vec![
        Scene::new("failed-stencil-tests-beside-a-fetch", |b| {
            rows(b, PixelFormat::RGBA8Unorm)
        })
        .announcing(NOTES.split_at(2).0)
        .or(kept_by_the_test),
        Scene::new("failed-stencil-tests-beside-a-fetch-of-rgb9e5", |b| {
            rows(b, PixelFormat::RGB9E5Float)
        })
        .announcing(&NOTES)
        .or(kept_by_the_test),
    ]
}

const FIXTURE: &str = "forms/failed_stencil_tests";
const SIDE: u32 = 8;
const SIZE: [u32; 2] = [SIDE; 2];
/// What both colour targets begin as.
const CLEAR: [f64; 4] = [0.0, 0.0, 1.0, 0.0];
/// The first pixel of each draw's rectangle, then the first past it.
const DRAWS: [[u32; 4]; 2] = [[0, 0, 4, 8], [2, 2, 6, 8]];

/// The entry of `docs/ACCEPTED-DIFFERENCES.md` that says where Metal keeps a failing fragment's
/// colour.
const FAILING: &str = "a-fragment-that-fails-its-stencil-test-changes-no-color-attachment";

/// The first draw's red and green in the second target where the draws meet, at each place Metal holds
/// the failing draw's or, resolved, a part of it.
fn kept_by_the_test() -> Vec<Allowance> {
    let mut every = Vec::new();
    let mut texel = |shape, target, at: u32| {
        for (lane, held) in [1.0_f32, 0.0].into_iter().enumerate() {
            let held = Value::Float {
                bits: u64::from(held.to_bits()),
                width: FloatWidth::Single,
            };
            let offset = at as usize * 16 + lane * 4;
            every.push(Allowance::new(
                format!("case/4-samples/{shape}/fetching-and-writing/{target}/{offset}"),
                Loosening::AnyOf(vec![held]),
                Justification::AcceptedDifference(FAILING.to_owned()),
            ));
        }
    };
    let [[_, _, right, _], [left, top, _, bottom]] = DRAWS;
    for shape in ["triangles", "lines"] {
        for (y, x) in (top..bottom).flat_map(|y| (left..right).map(move |x| (y, x))) {
            // Two of the texels lie on the edge of the draw's two triangles: a fragment of each has its
            // first sample there.
            let two = shape == "triangles" && matches!((x, y), (3, 5) | (2, 7));
            let at = y * SIDE + x;
            for sample in 1 + u32::from(two)..4 {
                texel(shape, "second", at * 4 + sample);
            }
            texel(shape, "second-resolved", at);
        }
    }
    every
}

fn rows(b: &mut Bench<'_>, format: PixelFormat) {
    for samples in [1, 4] {
        for primitive in [PrimitiveType::Triangle, PrimitiveType::Line] {
            for fetches in [false, true] {
                for writes in [false, true] {
                    let shape = match primitive {
                        PrimitiveType::Line => "lines",
                        _ => "triangles",
                    };
                    let fragment = match fetches {
                        true => "fetching",
                        false => "plain",
                    };
                    let beside = if writes { "-and-writing" } else { "" };
                    let name = format!("{samples}-samples/{shape}/{fragment}{beside}");
                    b.row(&name, |b| {
                        row(b, format, (samples, primitive), (fetches, writes))
                    });
                }
            }
        }
    }
}

/// The corners of `rectangle`: two triangles, or a line through the middle of each row of pixels.
fn corners([left, top, right, bottom]: [u32; 4], primitive: PrimitiveType) -> Vec<[f32; 2]> {
    let [left, top, right, bottom] = [left, top, right, bottom].map(|edge| edge as f32);
    match primitive {
        PrimitiveType::Line => (0..(bottom - top) as u32)
            .map(|row| top + row as f32 + 0.5)
            .flat_map(|y| [[left, y], [right, y]])
            .collect(),
        _ => vec![
            [left, top],
            [right, top],
            [left, bottom],
            [right, top],
            [right, bottom],
            [left, bottom],
        ],
    }
}

fn row(
    b: &mut Bench<'_>,
    format: PixelFormat,
    (samples, primitive): (u32, PrimitiveType),
    (fetches, writes): (bool, bool),
) -> Result<(), Abort> {
    let formats = [format, PixelFormat::RGBA8Unorm];
    let mut targets = Vec::new();
    for format in formats {
        targets.push(b.target(&TargetSpec::read(format, SIZE).multisampled(samples))?);
    }
    let stencil = TargetSpec::read(PixelFormat::Stencil8, SIZE).multisampled(samples);
    let stencil = b.target(&stencil)?;
    let mut resolved = Vec::new();
    if samples > 1 {
        for format in formats {
            resolved.push(b.target(&TargetSpec::read(format, SIZE))?);
        }
    }

    let constants = [ConstantValue::bool_at(0, writes)];
    let fragment = if fetches { "fst_fetching" } else { "fst_plain" };
    let colors = formats.map(|format| Some(ColorState::new(format)));
    let spec = RenderPipelineSpec::of(
        StageFunction::named("fst_corner"),
        Some(StageFunction::named(fragment).specialized(&constants)),
        &colors,
    );
    let spec = spec
        .multisampled(samples)
        .depth_stencil(None, Some(PixelFormat::Stencil8));
    let pipeline = b.pipeline(FIXTURE, &spec)?;
    let mut face = StencilDescriptor::default();
    face.stencil_compare_function = CompareFunction::NotEqual;
    face.depth_stencil_pass_operation = StencilOperation::Replace;
    let mut state = DepthStencilDescriptor::default();
    state.front_face_stencil = face;
    state.back_face_stencil = face;
    let state = b.depth_state(&state)?;
    let written = b.zeroed(2 * 4 * (SIDE * SIDE) as usize)?;

    let mut steps = vec![
        RenderStep::Pipeline(pipeline),
        RenderStep::DepthStencilState(state),
        RenderStep::StencilReference(1),
    ];
    if writes {
        steps.push(RenderStep::fragment_buffer(written, 0));
    }
    for (number, rectangle) in DRAWS.into_iter().enumerate() {
        let corners = corners(rectangle, primitive);
        steps.extend([
            RenderStep::vertex_buffer(b.floats(&corners.concat())?, 0),
            RenderStep::vertex_buffer(b.words(&[number as u32])?, 1),
            draw(primitive, corners.len() as u32),
        ]);
    }
    let kept = targets.iter().enumerate().map(|(at, target)| {
        let color = PassColor::cleared(*target, CLEAR);
        match resolved.get(at) {
            Some(resolved) => {
                (color.resolving(*resolved)).stored(StoreAction::StoreAndMultisampleResolve)
            }
            None => color,
        }
    });
    let pass = RenderPass::clearing(kept.collect())
        .with_stencil(PassStencil::cleared(stencil, 0).stored(StoreAction::Store))
        .drawing(steps);
    b.render(&[RenderWork::Pass(pass)])?;

    let one = samples == 1;
    let texels = (SIDE * SIDE * samples) as usize;
    let read = if one { "fst_texels" } else { "fst_samples" };
    for (name, target) in ["first", "second"].into_iter().zip(targets) {
        let held = b.read_by((FIXTURE, read), target, SIZE, 16 * texels)?;
        b.shows(name, held, Element::F32, 4 * SIDE * samples);
    }
    let read = if one {
        "fst_stencil"
    } else {
        "fst_stencil_samples"
    };
    let held = b.read_by((FIXTURE, read), stencil, SIZE, 4 * texels)?;
    b.shows("stencil", held, Element::U32, SIDE * samples);
    for (name, target) in ["first-resolved", "second-resolved"]
        .into_iter()
        .zip(resolved)
    {
        let held = b.read_by(
            (FIXTURE, "fst_texels"),
            target,
            SIZE,
            16 * (SIDE * SIDE) as usize,
        )?;
        b.shows(name, held, Element::F32, 4 * SIDE);
    }
    if writes {
        let held = b.read(written, 2 * 4 * (SIDE * SIDE) as usize)?;
        b.shows("written", held, Element::U32, SIDE);
    }
    Ok(())
}
