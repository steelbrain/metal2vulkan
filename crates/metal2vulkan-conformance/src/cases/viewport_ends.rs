//! The depth a primitive below a viewport's near plane or past its far one stores, and the one its
//! fragment function reads.
//!
//! - `depths-past-both-ends-of-a-viewport`: nine depth ranges, three of them reversed, in both depth clip
//!   modes, for `Depth32Float` and `Depth16Unorm`. Each pixel is a draw of its own at one clip-space z:
//!   far below the near plane, just below it, on it, inside, on the far plane, just past it and far past
//!   it. Those seven are drawn by a plain fragment function, by one that has a discard and takes none, by
//!   one that writes a sample mask of all, and under alpha to coverage with an alpha of 1, each under
//!   `Always` and under `Less`; and by one that writes a depth, over primitives inside and outside. At
//!   `crossing` one triangle passes through both planes. A pixel shows the depth stored and the
//!   `[[position]].z` its fragment read, or that nothing was drawn.
//!
//! The flat depths are eighths of a range between quarters, shown to five digits. The crossing ones are
//! interpolated, by each device in its own small steps, and shown in hundredths, away from any half. A
//! 16-bit depth shows no more than thousandths.
//!
//! Metal documents that `MTLDepthClipModeClamp` clamps such a depth to the viewport's. An M3 Max does so
//! only for a fragment function that covers every sample: behind one with a discard, one that writes a
//! sample mask, or under alpha to coverage, it tests and stores the depth as it is, cut to 0 and 1. The
//! documented answer is taken beside that one (docs/ACCEPTED-DIFFERENCES.md).
//!
//! Nothing here can fault a GPU: draws of one triangle over 80 pixels, no loop.

use crate::allowance::{Allowance, Justification, Loosening};
use crate::case::Abort;
use crate::render::{
    ColorState, PassColor, PassDepth, Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep,
    RenderWork, ScissorBox, TargetSpec, ViewportRect,
};
use crate::scene::{Bench, Scene};
use crate::transcript::{Element, Value};
use metal2vulkan::metal::state::DepthStencilDescriptor;
use metal2vulkan::metal::{CompareFunction, DepthClipMode, PixelFormat, PrimitiveType};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![Scene::new("depths-past-both-ends-of-a-viewport", depths).or(clamped_as_documented)]
}

const FIXTURE: &str = "shader_programs/viewport_ends";
const COLOR: PixelFormat = PixelFormat::RGBA32Float;
/// The pixels of the targets, which are one row: a draw each up to [`CROSSING`], then the triangle that
/// crosses both planes.
const ACROSS: u32 = 80;
const CROSSING: u32 = 64;
/// What the colour is cleared to, which no `[[position]].z` of a row is, and the depth.
const NO_FRAGMENT: f64 = -9.0;
const CLEAR: f64 = 1.0;

const FORMATS: [(&str, PixelFormat); 2] = [
    ("depth32", PixelFormat::Depth32Float),
    ("depth16", PixelFormat::Depth16Unorm),
];

/// The viewports' near and far planes.
const RANGES: [[f64; 2]; 9] = [
    [0.0, 1.0],
    [0.0, 0.25],
    [0.0, 0.75],
    [0.25, 0.75],
    [0.25, 1.0],
    [0.75, 1.0],
    [1.0, 0.0],
    [0.75, 0.25],
    [1.0, 0.25],
];

/// The clip-space z of the draws of a pixel each.
const FLAT: [f32; 7] = [-1.0, -0.125, 0.0, 0.5, 1.0, 1.125, 2.0];
/// The z and the depth its fragment function writes, of the draws of one that writes one.
const WRITTEN: [(f32, f32); 7] = [
    (0.5, -0.5),
    (0.5, 0.125),
    (0.5, 0.5),
    (0.5, 0.875),
    (0.5, 1.5),
    (-0.125, 0.5),
    (1.125, 0.5),
];
/// The fragment functions of the flat draws, with alpha to coverage or without.
const DRAWN_BY: [(&str, &str, bool); 4] = [
    ("plain", "reads_its_depth", false),
    ("with-a-discard", "may_discard", false),
    ("with-a-sample-mask", "writes_a_mask", false),
    ("by-alpha", "reads_its_depth", true),
];

/// The accepted difference for [`clamped_as_documented`].
const CLAMPED: &str = "mtldepthclipmodeclamp-clamps-every-depth-to-the-viewport-s";

/// The draws whose depth an M3 Max does not clamp, each with the documented answer.
fn clamped_as_documented() -> Vec<Allowance> {
    let mut all = Vec::new();
    for (name, _) in FORMATS {
        for range in RANGES {
            let [near, far] = range;
            for (by, compare) in DRAWN_BY[1..]
                .iter()
                .flat_map(|(by, ..)| ["always", "less"].map(|compare| (by, compare)))
            {
                for z in FLAT {
                    let kept = if z < 0.0 { near } else { far };
                    // Cut to 0 and 1, a depth past either is the clamped one already.
                    if (0.0..=1.0).contains(&z) || kept == 0.0 || kept == 1.0 {
                        continue;
                    }
                    let read = near + f64::from(z) * (far - near);
                    let site = format!(
                        "case/{}/{by}-{compare}, z {z}",
                        row_name(name, range, DepthClipMode::Clamp)
                    );
                    let line = format!("stored {kept}, read {read}");
                    all.push(Allowance::new(
                        site,
                        Loosening::AnyOf(vec![Value::Lines(vec![line])]),
                        Justification::accepted(CLAMPED),
                    ));
                }
            }
        }
    }
    all
}

/// The site of a row.
fn row_name(format: &str, [near, far]: [f64; 2], clip: DepthClipMode) -> String {
    format!("{format}-from-{near}-to-{far}-{clip:?}")
}

/// The setters and the draw of a triangle over `viewport`, cut to the pixels from `at` on.
fn triangle(
    (at, pixels): (u32, u32),
    z: [f32; 2],
    depth: Option<f32>,
) -> impl Iterator<Item = RenderStep> {
    let written = depth.map(|depth| RenderStep::FragmentBytes {
        bytes: depth.to_le_bytes().to_vec(),
        index: 0,
    });
    let steps = [
        RenderStep::Scissor(ScissorBox::new(at.into(), 0, pixels.into(), 1)),
        RenderStep::VertexBytes {
            bytes: z.iter().flat_map(|z| z.to_le_bytes()).collect(),
            index: 0,
        },
    ];
    let draw = RenderStep::Draw {
        primitive: PrimitiveType::Triangle,
        first: 0,
        count: 3,
        instances: 1,
    };
    steps.into_iter().chain(written).chain([draw])
}

/// `value` to one part in `parts`.
fn rounded(value: f32, parts: f64) -> String {
    // `+ 0.0` makes a negative zero positive.
    format!("{}", (f64::from(value) * parts).round() / parts + 0.0)
}

fn depths(b: &mut Bench<'_>) {
    for (name, format) in FORMATS {
        for range in RANGES {
            for clip in [DepthClipMode::Clip, DepthClipMode::Clamp] {
                b.row(&row_name(name, range, clip), |b| {
                    row(b, format, range, clip)
                });
            }
        }
    }
}

fn row(
    b: &mut Bench<'_>,
    format: PixelFormat,
    range: [f64; 2],
    clip: DepthClipMode,
) -> Result<(), Abort> {
    let color = b.target(&TargetSpec::plain(COLOR, [ACROSS, 1]))?;
    let depth = b.target(&TargetSpec::plain(format, [ACROSS, 1]))?;
    let colors = [Some(ColorState::new(COLOR))];
    let mut pipeline = |fragment, by_alpha| {
        let mut spec = RenderPipelineSpec::new("cover_from_to", fragment, &colors)
            .depth_stencil(Some(format), None);
        spec.alpha_to_coverage = by_alpha;
        b.pipeline(FIXTURE, &spec)
    };
    let mut drawn_by = Vec::new();
    for (name, fragment, by_alpha) in DRAWN_BY {
        drawn_by.push((name, pipeline(fragment, by_alpha)?));
    }
    let writes = pipeline("writes_its_depth", false)?;
    let mut state = |compare| {
        let mut state = DepthStencilDescriptor::default();
        state.depth_compare_function = compare;
        state.depth_write_enabled = true;
        b.depth_state(&state)
    };
    let states = [
        ("always", state(CompareFunction::Always)?),
        ("less", state(CompareFunction::Less)?),
    ];
    let viewport = |x: u32, width: u32| {
        let mut viewport = ViewportRect::new([x.into(), 0.0], [width.into(), 1.0]);
        viewport.depth = range;
        RenderStep::Viewport(viewport)
    };
    let mut steps = vec![viewport(0, CROSSING)];
    if clip == DepthClipMode::Clamp {
        steps.push(RenderStep::DepthClip(clip));
    }
    // Each group's name and its draws' words, in the order of the pixels.
    let mut groups: Vec<(String, Vec<String>)> = Vec::new();
    let mut at = 0;
    for (compare, state) in states {
        steps.push(RenderStep::DepthStencilState(state));
        for (name, pipeline) in &drawn_by {
            steps.push(RenderStep::Pipeline(*pipeline));
            for z in FLAT {
                steps.extend(triangle((at, 1), [z; 2], Some(0.0)));
                at += 1;
            }
            let words = FLAT.iter().map(|z| format!("z {z}"));
            groups.push((format!("{name}-{compare}"), words.collect()));
        }
        if compare == "always" {
            steps.push(RenderStep::Pipeline(writes));
            for (z, written) in WRITTEN {
                steps.extend(triangle((at, 1), [z; 2], Some(written)));
                at += 1;
            }
            let words = WRITTEN
                .iter()
                .map(|(z, depth)| format!("z {z}, writes {depth}"));
            groups.push(("depth-output-always".to_owned(), words.collect()));
        }
    }
    assert!(at <= CROSSING, "a pixel a draw");
    let rest = ACROSS - CROSSING;
    steps.extend([
        viewport(CROSSING, rest),
        RenderStep::DepthStencilState(states[0].1),
        RenderStep::Pipeline(drawn_by[0].1),
    ]);
    steps.extend(triangle((CROSSING, rest), [-1.0, 2.0], None));
    b.render(&[RenderWork::Pass(
        RenderPass::clearing(vec![PassColor::cleared(color, [NO_FRAGMENT; 4])])
            .with_depth(PassDepth::cleared(depth, CLEAR))
            .drawing(steps),
    )])?;
    let read = floats(&b.texels(color, [ACROSS, 1], Element::F32, 4)?);
    let place = (ReadAt::BASE, Plane::Whole);
    let whole = format == PixelFormat::Depth32Float;
    let element = if whole { Element::F32 } else { Element::U16 };
    let stored = b.texels_at(depth, place, [ACROSS, 1], element, 1)?;
    let stored: Vec<f32> = if whole {
        floats(&stored)
    } else {
        let codes = stored.as_chunks::<2>().0.iter();
        (codes.map(|code| f32::from(u16::from_le_bytes(*code)) / 65535.0)).collect()
    };
    let words = |at: usize, parts: f64| {
        let read = read[4 * at];
        if f64::from(read) == NO_FRAGMENT {
            return "nothing drawn".to_owned();
        }
        // A code of 16 bits holds four digits.
        let kept = rounded(stored[at], if whole { parts } else { parts.min(1e3) });
        format!("stored {kept}, read {}", rounded(read, parts))
    };
    let mut at = 0;
    for (name, draws) in groups {
        for draw in draws {
            b.shows_value(
                &format!("{name}, {draw}"),
                Value::Lines(vec![words(at, 1e5)]),
            );
            at += 1;
        }
    }
    let crossing = (CROSSING..ACROSS).map(|at| words(at as usize, 1e2));
    b.shows_value("crossing", Value::Lines(crossing.collect()));
    Ok(())
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    let words = bytes.as_chunks::<4>().0.iter();
    words.map(|word| f32::from_le_bytes(*word)).collect()
}
