//! Fragment functions that write memory, discard, return a depth or a sample mask, or declare early
//! tests, beside each outcome of the depth and stencil tests: which of their effects remain.
//!
//! - `fragments-that-store-beside-their-tests`: a target of one sample, its depth and stencil read
//!   whole.
//! - `samples-that-store-beside-their-tests`: four samples, resolved.
//!
//! A pass lays a nearer depth over its right half and a stencil value over its lower half, then
//! draws the function over the whole of it once. Two draws behind it colour the pixels whose depth is
//! the draw's and those whose stencil its passing raised. The count of the function's runs (of
//! four samples, whether it ran), of the samples that passed and every texel are compared.
//!
//! Every colour is a whole number of quarters, every depth is exact and a triangle covers the whole
//! target, so no answer rests on how a GPU rounds.
//!
//! # Why this family is safe
//!
//! Each row is one pass of five triangles over a target of 16 by 8 texels.

use super::frame_steps::adding;
use crate::case::{Abort, Handle};
use crate::degradation::Degradation;
use crate::render::{
    ColorState, PassColor, PassDepth, PassStencil, Plane, ReadAt, RenderPass, RenderPipelineSpec,
    RenderStep, RenderWork, ScissorBox, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::{Element, Value};
use crate::values::VisibilityResultMode;
use metal2vulkan::metal::state::DepthStencilDescriptor;
use metal2vulkan::metal::{CompareFunction, PixelFormat, PrimitiveType, StencilOperation};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("fragments-that-store-beside-their-tests", |b| tested(b, 1))
            .announcing(&[Degradation::HalfOutputPrecision]),
        Scene::new("samples-that-store-beside-their-tests", |b| tested(b, 4)).announcing(&[
            Degradation::DeviceFragmentRuns,
            Degradation::HalfOutputPrecision,
        ]),
    ]
}

const DRAWS: &str = "smw_writers";
const COLOR: PixelFormat = PixelFormat::RGBA16Float;
const BOTH: PixelFormat = PixelFormat::Depth32FloatStencil8;
const SIZE: [u32; 2] = [16, 8];
const WHOLE: ScissorBox = ScissorBox::new(0, 0, 16, 8);

const ONE: u16 = 0x3c00;
/// The depth of the triangle of the function that is asked, and the depth it returns.
const AT: f32 = 0.5;
const RETURNED: f32 = 0.125;

/// What one draw sets: the function, the state, the reference, its depth, its colour and its box.
struct Layer {
    fragment: &'static str,
    state: DepthStencilDescriptor,
    depth: f32,
    color: [u16; 4],
    over: ScissorBox,
}

/// A state of the depth test `depth`, and of the stencil test and its three operations.
fn state(
    (depth, writes): (CompareFunction, bool),
    stencil: CompareFunction,
    [fails, hidden, passes]: [StencilOperation; 3],
) -> DepthStencilDescriptor {
    let mut state = DepthStencilDescriptor::default();
    state.depth_compare_function = depth;
    state.depth_write_enabled = writes;
    for face in [&mut state.front_face_stencil, &mut state.back_face_stencil] {
        face.stencil_compare_function = stencil;
        face.stencil_failure_operation = fails;
        face.depth_failure_operation = hidden;
        face.depth_stencil_pass_operation = passes;
    }
    state
}

const KEEP: [StencilOperation; 3] = [StencilOperation::Keep; 3];

fn tested(b: &mut Bench<'_>, samples: u32) {
    for (function, fragment) in [
        ("plain", "smw_plain"),
        ("discards", "smw_discard"),
        ("discards-and-stores", "smw_store"),
        ("stores-after-early-tests", "smw_early"),
        ("returns-a-depth", "smw_depth"),
        ("returns-a-mask", "smw_mask"),
    ] {
        for (test, depth) in [
            ("less", (CompareFunction::Less, true)),
            ("less-unwritten", (CompareFunction::Less, false)),
            ("greater", (CompareFunction::Greater, true)),
            ("always", (CompareFunction::Always, true)),
            ("never", (CompareFunction::Never, true)),
        ] {
            for (stencil, compare) in [
                ("no-stencil", CompareFunction::Always),
                ("stencil-equal", CompareFunction::Equal),
            ] {
                b.row(&format!("{function}/{test}/{stencil}"), |b| {
                    let operations = [
                        StencilOperation::Invert,
                        StencilOperation::Zero,
                        StencilOperation::IncrementClamp,
                    ];
                    let asked = Layer {
                        fragment,
                        state: state(depth, compare, operations),
                        depth: AT,
                        color: [ONE, 0, 0, ONE],
                        over: WHOLE,
                    };
                    row(b, asked, samples)
                });
            }
        }
    }
}

fn row(b: &mut Bench<'_>, asked: Layer, samples: u32) -> Result<(), Abort> {
    let of_samples = |spec: TargetSpec| match samples {
        1 => spec,
        _ => spec.multisampled(samples),
    };
    let target = b.target(&TargetSpec::read(COLOR, SIZE))?;
    let tests = b.target(&of_samples(TargetSpec::read(BOTH, SIZE)))?;
    let color = match samples {
        1 => PassColor::cleared(target, [0.0; 4]),
        _ => {
            let held = b.target(&of_samples(TargetSpec::plain(COLOR, SIZE)))?;
            PassColor::cleared(held, [0.0; 4]).resolving(target)
        }
    };
    let always = (CompareFunction::Always, false);
    let replace = [StencilOperation::Replace; 3];
    let returned = match asked.fragment {
        "smw_depth" => RETURNED,
        _ => AT,
    };
    let layers = [
        Layer {
            fragment: "smw_plain",
            state: state(
                (CompareFunction::Always, true),
                CompareFunction::Always,
                KEEP,
            ),
            depth: 0.25,
            color: [0; 4],
            over: ScissorBox::new(8, 0, 8, 8),
        },
        Layer {
            fragment: "smw_plain",
            state: state(always, CompareFunction::Always, replace),
            depth: 0.25,
            color: [0; 4],
            over: ScissorBox::new(0, 4, 16, 4),
        },
        asked,
        // The pixels whose depth is what the draw leaves, and those whose stencil it raised to 2.
        Layer {
            fragment: "smw_plain",
            state: state(
                (CompareFunction::Equal, false),
                CompareFunction::Always,
                KEEP,
            ),
            depth: returned,
            color: [0, ONE, 0, 0],
            over: WHOLE,
        },
        Layer {
            fragment: "smw_plain",
            state: state(always, CompareFunction::Equal, KEEP),
            depth: 0.25,
            color: [0, 0, ONE, 0],
            over: WHOLE,
        },
    ];
    let colors = [Some(adding(ColorState::new(COLOR)))];
    let runs = b.zeroed(16)?;
    let passed = b.zeroed(16)?;
    let mut steps = Vec::new();
    // Set again only where it changes: Metal's validation reports a value set twice.
    let mut set = (None, None);
    for (at, layer) in layers.iter().enumerate() {
        let spec = RenderPipelineSpec::new("smw_full", layer.fragment, &colors)
            .multisampled(samples)
            .depth_stencil(Some(BOTH), Some(BOTH));
        let color = b.buffer(&layer.color.map(u16::to_le_bytes).concat())?;
        let second: Option<Handle> = match layer.fragment {
            "smw_store" | "smw_early" => Some(runs),
            "smw_depth" => Some(b.floats(&[RETURNED])?),
            // Samples 0 and 2 of four, or the one there is.
            "smw_mask" => Some(b.words(&[0b0101])?),
            _ => None,
        };
        steps.extend([
            RenderStep::Pipeline(b.pipeline(DRAWS, &spec)?),
            RenderStep::DepthStencilState(b.depth_state(&layer.state)?),
            RenderStep::vertex_buffer(b.floats(&[layer.depth])?, 0),
            RenderStep::fragment_buffer(color, 0),
        ]);
        let reference = match at {
            4 => 2,
            _ => 1,
        };
        if set.0.replace(reference) != Some(reference) {
            steps.push(RenderStep::StencilReference(reference));
        }
        if set.1.replace(layer.over) != Some(layer.over) {
            steps.push(RenderStep::Scissor(layer.over));
        }
        steps.extend(second.map(|buffer| RenderStep::fragment_buffer(buffer, 1)));
        let counting = |mode| RenderStep::VisibilityResultMode { mode, offset: 0 };
        let triangle = draw(PrimitiveType::Triangle, 3);
        match at {
            2 => steps.extend([
                counting(VisibilityResultMode::Counting),
                triangle,
                counting(VisibilityResultMode::Disabled),
            ]),
            _ => steps.push(triangle),
        }
    }
    let pass = RenderPass::clearing(vec![color])
        .with_depth(PassDepth::cleared(tests, 1.0))
        .with_stencil(PassStencil::cleared(tests, 0))
        .counting_into(passed);
    b.render(&[RenderWork::Pass(pass.drawing(steps))])?;
    b.shows_texels("target", target, SIZE, Element::F16, 4)?;
    if samples == 1 {
        for (name, plane, element) in [
            ("depth", Plane::Depth, Element::F32),
            ("stencil", Plane::Stencil, Element::U8),
        ] {
            let texels = b.texels_at(tests, (ReadAt::BASE, plane), SIZE, element, 1)?;
            b.shows(name, texels, element, SIZE[0]);
        }
    }
    // How often a fragment runs over four samples is the device's.
    let held = b.read(runs, 4)?;
    match samples {
        1 => b.shows("runs", held, Element::U32, 1),
        _ => b.shows_value("ran", Value::Bool(held != [0; 4])),
    }
    let held = b.read(passed, 8)?;
    b.shows("passed", held, Element::U64, 1);
    Ok(())
}
