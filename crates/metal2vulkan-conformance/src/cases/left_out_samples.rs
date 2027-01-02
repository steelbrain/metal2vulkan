//! Whether a sample that a fragment leaves out still takes the depth and stencil tests.
//!
//! - `tests-of-samples-left-out`: a fragment function leaves samples out by its alpha (alpha to
//!   coverage), by the sample mask it writes or by a discard; plainly, beside a depth it writes, and
//!   with `[[early_fragment_tests]]`; at one sample and at four. Each pixel is one draw over a stencil of
//!   16 and a depth of 0.5, whose stencil test fails, whose depth test fails, or whose tests both pass,
//!   with a stencil operation of its own for each: 17, 15 or 239 behind the draw says which ran, and 16
//!   that none did. Beside it stand the depth and the red each sample holds.
//!
//! A depth output of another side of the test than the primitive's own depth tells which of the two is
//! tested.
//!
//! On an M3 Max a sample left out by its alpha or by the mask runs a stencil operation where the
//! function writes a depth. Apple's documents do not say what such a sample does; Vulkan's say that it
//! does nothing, which is the one other answer taken (docs/ACCEPTED-DIFFERENCES.md).
//!
//! Nothing here can fault a GPU: draws of one triangle over 48 pixels, no loop.

use super::sample_words::SampleWords;
use crate::allowance::{Allowance, Justification, Loosening};
use crate::case::{Abort, Handle};
use crate::render::{
    ColorState, PassColor, PassDepth, PassStencil, Plane, ReadAt, RenderPass, RenderPipelineSpec,
    RenderStep, RenderWork, ScissorBox, TargetSpec,
};
use crate::scene::{Bench, Scene};
use crate::transcript::{Element, Value};
use metal2vulkan::metal::state::{DepthStencilDescriptor, StencilDescriptor};
use metal2vulkan::metal::{CompareFunction, PixelFormat, PrimitiveType, StencilOperation};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![Scene::new("tests-of-samples-left-out", tests).or(as_vulkan_leaves_them)]
}

const FIXTURE: &str = "shader_programs/left_out_samples";
const COLOR: PixelFormat = PixelFormat::RGBA8Unorm;
const DEPTH: PixelFormat = PixelFormat::Depth32FloatStencil8;
/// The most draws of a row, a pixel each.
const ACROSS: u32 = 48;
const KEPT: u32 = 16;

/// A fragment function: its name, and whether it writes a depth, writes a sample mask, and discards.
type Fragment = (&'static str, bool, bool, bool);

const FRAGMENTS: [Fragment; 8] = [
    ("plain", false, false, false),
    ("deep", true, false, false),
    ("masked", false, true, false),
    ("deep_masked", true, true, false),
    ("discarding", false, false, true),
    ("deep_discarding", true, false, true),
    ("early", false, false, false),
    ("early_discarding", false, false, true),
];

/// One draw.
struct Turn {
    by_alpha: bool,
    alpha: f32,
    mask: u32,
    discards: bool,
    /// The stencil test passes.
    stands: bool,
    /// The primitive's depth, and the one the fragment function writes.
    z: f32,
    depth: f32,
}

impl Turn {
    fn words(&self, (_, deep, masked, discarding): Fragment) -> String {
        let mut words = match self.by_alpha {
            true => format!("alpha {} to coverage", self.alpha),
            false => "alpha kept".to_owned(),
        };
        if masked {
            words += &format!(", mask {}", self.mask);
        }
        if discarding {
            words += if self.discards {
                ", discarded"
            } else {
                ", not discarded"
            };
        }
        words += &format!(", z {}", self.z);
        if deep {
            words += &format!(", writes {}", self.depth);
        }
        words + if self.stands { "" } else { ", stencil fails" }
    }
}

/// The draws of a row.
fn turns((_, deep, masked, discarding): Fragment) -> Vec<Turn> {
    let depths: &[[f32; 2]] = match deep {
        true => &[[0.25, 0.25], [0.75, 0.75], [0.25, 0.75], [0.75, 0.25]],
        false => &[[0.25, 0.25], [0.75, 0.75]],
    };
    let mut turns = Vec::new();
    for (by_alpha, alpha) in [(false, 0.0), (true, 0.0), (true, 1.0)] {
        for &mask in if masked {
            &[0, 0b0101, 0b1111][..]
        } else {
            &[0b1111]
        } {
            for &discards in if discarding {
                &[false, true][..]
            } else {
                &[false]
            } {
                let tests =
                    (depths.iter().map(|depths| (true, depths))).chain([(false, &depths[0])]);
                turns.extend(tests.map(|(stands, &[z, depth])| Turn {
                    by_alpha,
                    alpha,
                    mask,
                    discards,
                    stands,
                    z,
                    depth,
                }));
            }
        }
    }
    turns
}

/// What a sample holds behind a draw.
fn sample([stencil, red]: [u32; 2], depth: f32) -> String {
    format!("stencil {stencil}, depth {depth}, red {red}")
}

/// The site of a row.
fn name(fragment: Fragment, samples: u32) -> String {
    format!("{}-of-{samples}", fragment.0)
}

/// The accepted difference for [`as_vulkan_leaves_them`].
const LEFT_OUT: &str = "a-sample-a-fragment-leaves-out-touches-neither-depth-nor-stencil";

/// The draws an M3 Max answers in a way of its own, each with the answer in which a sample left out
/// takes no test, or none after the early ones.
fn as_vulkan_leaves_them() -> Vec<Allowance> {
    let mut all = Vec::new();
    for samples in [1, 4] {
        for fragment in FRAGMENTS {
            let (function, deep, masked, _) = fragment;
            let early = function == "early_discarding";
            for turn in turns(fragment) {
                let left_out = |at: u32| {
                    (masked && turn.mask >> at & 1 == 0) || (turn.by_alpha && turn.alpha == 0.0)
                };
                let depth = if deep { turn.depth } else { turn.z };
                let passes = turn.stands && depth < 0.5;
                let differs = deep || (early && passes);
                if turn.discards || !differs || !(0..samples).any(left_out) {
                    continue;
                }
                let each = (0..samples).map(|at| match (left_out(at), passes) {
                    (true, _) if deep => sample([KEPT, 0], 0.5),
                    (true, _) => sample([!KEPT & 0xff, 0], depth),
                    (false, true) => sample([!KEPT & 0xff, 255], depth),
                    (false, false) if turn.stands => sample([KEPT - 1, 0], 0.5),
                    (false, false) => sample([KEPT + 1, 0], 0.5),
                });
                all.push(Allowance::new(
                    format!("case/{}/{}", name(fragment, samples), turn.words(fragment)),
                    Loosening::AnyOf(vec![Value::Lines(each.collect())]),
                    Justification::accepted(LEFT_OUT),
                ));
            }
        }
    }
    all
}

/// The state whose stencil test passes or fails, and whose depth test passes below what is kept.
fn state(stands: bool) -> DepthStencilDescriptor {
    let mut face = StencilDescriptor::default();
    face.stencil_compare_function = match stands {
        true => CompareFunction::Always,
        false => CompareFunction::Never,
    };
    face.stencil_failure_operation = StencilOperation::IncrementClamp;
    face.depth_failure_operation = StencilOperation::DecrementClamp;
    face.depth_stencil_pass_operation = StencilOperation::Invert;
    let mut state = DepthStencilDescriptor::default();
    state.depth_compare_function = CompareFunction::Less;
    state.depth_write_enabled = true;
    state.front_face_stencil = face;
    state.back_face_stencil = face;
    state
}

fn tests(b: &mut Bench<'_>) {
    for samples in [1, 4] {
        for fragment in FRAGMENTS {
            b.row(&name(fragment, samples), |b| row(b, fragment, samples));
        }
    }
}

fn row(b: &mut Bench<'_>, fragment: Fragment, samples: u32) -> Result<(), Abort> {
    let turns = turns(fragment);
    let colors = [Some(ColorState::new(COLOR))];
    let mut pipeline = |by_alpha| {
        let mut spec = RenderPipelineSpec::new("cover_at", fragment.0, &colors)
            .depth_stencil(Some(DEPTH), Some(DEPTH))
            .multisampled(samples);
        spec.alpha_to_coverage = by_alpha;
        b.pipeline(FIXTURE, &spec)
    };
    let pipelines = [pipeline(false)?, pipeline(true)?];
    let states = [b.depth_state(&state(false))?, b.depth_state(&state(true))?];
    let mut target = |format| {
        b.target(&match samples {
            1 => TargetSpec::plain(format, [ACROSS, 1]),
            _ => TargetSpec::read(format, [ACROSS, 1])
                .viewed()
                .multisampled(samples),
        })
    };
    let (color, depth) = (target(COLOR)?, target(DEPTH)?);
    let mut steps = Vec::new();
    let mut set = [None; 2];
    for (at, turn) in turns.iter().enumerate() {
        if set[0].replace(turn.by_alpha) != Some(turn.by_alpha) {
            let pipeline = pipelines[usize::from(turn.by_alpha)];
            steps.push(RenderStep::Pipeline(pipeline));
        }
        if set[1].replace(turn.stands) != Some(turn.stands) {
            let state = states[usize::from(turn.stands)];
            steps.push(RenderStep::DepthStencilState(state));
        }
        let mut how = Vec::new();
        how.extend(turn.alpha.to_le_bytes());
        how.extend(turn.depth.to_le_bytes());
        how.extend(turn.mask.to_le_bytes());
        how.extend(u32::from(turn.discards).to_le_bytes());
        steps.extend([
            RenderStep::Scissor(ScissorBox::new(at as u64, 0, 1, 1)),
            RenderStep::VertexBytes {
                bytes: turn.z.to_le_bytes().to_vec(),
                index: 0,
            },
            RenderStep::FragmentBytes {
                bytes: how,
                index: 0,
            },
            RenderStep::Draw {
                primitive: PrimitiveType::Triangle,
                first: 0,
                count: 3,
                instances: 1,
            },
        ]);
    }
    b.render(&[RenderWork::Pass(
        RenderPass::clearing(vec![PassColor::cleared(color, [0.0; 4])])
            .with_depth(PassDepth::cleared(depth, 0.5))
            .with_stencil(PassStencil::cleared(depth, KEPT))
            .drawing(steps),
    )])?;
    let colors = read(b, color, (Plane::Whole, Element::U8, 4), samples)?;
    let depths = read(b, depth, (Plane::Depth, Element::F32, 1), samples)?;
    let stencils = read(b, depth, (Plane::Stencil, Element::U8, 1), samples)?;
    for (at, turn) in turns.iter().enumerate() {
        let each = (at * samples as usize..).take(samples as usize);
        let each = each.map(|at| {
            let depth = depths[4 * at..4 * at + 4].try_into();
            let depth = f32::from_le_bytes(depth.expect("four bytes"));
            let codes = [stencils[at], colors[4 * at]].map(u32::from);
            sample(codes, depth)
        });
        b.shows_value(&turn.words(fragment), Value::Lines(each.collect()));
    }
    Ok(())
}

/// The bytes of each sample of `plane` of `target`.
fn read(
    b: &mut Bench<'_>,
    target: Handle,
    (plane, element, lanes): (Plane, Element, u32),
    samples: u32,
) -> Result<Vec<u8>, Abort> {
    if samples == 1 {
        return b.texels_at(target, (ReadAt::BASE, plane), [ACROSS, 1], element, lanes);
    }
    let width = (element.size() * lanes) as usize;
    let reader = SampleWords::of(b, target, (plane, width))?;
    reader.read(b, [ACROSS, 1], samples)
}
