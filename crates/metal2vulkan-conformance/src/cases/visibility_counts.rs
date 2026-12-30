//! `visibility-counts-*`: which samples a `Counting` visibility result counts, where its word lies,
//! and what later work of the same command buffer reads there.
//!
//! - `visibility-counts-fragment-fates`: a draw cut by a scissor or a viewport, culled, discarded by
//!   its fragments, clipped by depth or clamped to it, failing its stencil test, of three
//!   instances, under a mask that writes no colour, of a depth-only pipeline, and in a pass without
//!   attachments: the count is of the samples that pass the tests and are not discarded, whatever
//!   the pass keeps of them.
//! - `visibility-counts-many-draws`: one mode over draws of several pipelines, scissors, primitive
//!   types and forms (plain, indexed, indirect and instanced) holds their sum, and a mode set again
//!   at another offset starts from 0.
//! - `visibility-counts-offsets`: 32 modes of one pass, each at its own word; and the words at the
//!   ends of a 64 KiB buffer, the last at 65528, the largest offset every Metal GPU takes, with
//!   every word beside them left as it was.
//! - `visibility-counts-side-by-side`: 257 modes of one pass at words that follow each other, and 21 of
//!   which the last leaves a word out; each word holds its own mode's count and the words between
//!   and beside them what they held.
//! - `visibility-counts-read-by-the-gpu`: in the command buffer that counted them, a blit copies a
//!   result, a kernel reads it, and a later pass's indirect draw takes it as its instance count: a
//!   box that passed no sample draws nothing.
//! - `visibility-counts-layers`: a draw into three slices of a layered pass counts every slice's
//!   samples in one word.
//! - `visibility-counts-beside-disabled`: what the words hold behind a pass that sets one mode and is
//!   uncounted for the rest: `Disabled` said at a word an older pass counted into, at the pass's own,
//!   at one nothing counted into, once or twice, behind the mode or ahead of it, with a draw behind it
//!   or none; draws ahead of the first mode; and a pass that says `Disabled` alone. Each under `Reset` and under
//!   `Accumulate`, `Counting` and `Boolean`, in the older pass's command buffer and in the next.
//!
//! No case here sets an offset past its buffer or a mode in a pass without one: Metal's documents
//! give those no answer, and the GPU would write outside the buffer.
//!
//! Every edge lies between pixels' centres, so every device covers the same samples. Nothing here
//! can fault a GPU: 8 by 8 targets, every buffer access inside its buffer, and no shader loops.

use crate::case::{Abort, Handle};
use crate::render::{
    ColorState, Dispatch, PassColor, PassDepth, PassStencil, RenderPass, RenderPipelineSpec,
    RenderStep, RenderWork, ScissorBox, StageFunction, TargetShape, TargetSpec, ViewportRect,
};
use crate::scene::{Bench, Scene};
use crate::transcript::{Element, Value};
use crate::values::{VisibilityResultMode, VisibilityResultType};
use metal2vulkan::metal::state::DepthStencilDescriptor;
use metal2vulkan::metal::{
    ColorWriteMask, CompareFunction, CullMode, DepthClipMode, IndexType, PixelFormat,
    PrimitiveTopologyClass, PrimitiveType, Winding,
};

/// Every case of the family.
pub fn all() -> [Scene; 7] {
    [
        Scene::new("visibility-counts-fragment-fates", fates),
        Scene::new("visibility-counts-many-draws", many_draws),
        Scene::new("visibility-counts-offsets", offsets),
        // Row: none, core Metal
        Scene::new("visibility-counts-side-by-side", side_by_side),
        Scene::new("visibility-counts-read-by-the-gpu", read_by_the_gpu),
        Scene::new("visibility-counts-layers", layers),
        Scene::new("visibility-counts-beside-disabled", beside_disabled),
    ]
}

/// The fixture of the fullscreen triangle, counter-clockwise, and of a quad over the middle 4 by 4
/// pixels, both at the depth vertex buffer 0 holds, in white.
const STATE: &str = "rt6_render_state";
const FULL: &str = "rt6_full";
const MIDDLE: &str = "rt6_small";
const WHITE: &str = "rt6_white";

/// The fixture whose fragments are kept by a word for each pixel of a 4 by 4 tile.
const DISCARDS: &str = "fragment_discarded_effects";

const SIDE: u32 = 8;
const SIZE: [u32; 2] = [SIDE, SIDE];
const COLOR: PixelFormat = PixelFormat::RGBA8Unorm;

/// `setVisibilityResultMode:` of `Counting` at `offset`.
fn counting(offset: u64) -> RenderStep {
    RenderStep::VisibilityResultMode {
        mode: VisibilityResultMode::Counting,
        offset,
    }
}

/// `setVisibilityResultMode:` of `Disabled`.
fn uncounted() -> RenderStep {
    RenderStep::VisibilityResultMode {
        mode: VisibilityResultMode::Disabled,
        offset: 0,
    }
}

/// The fullscreen triangle, `instances` times.
fn triangles(instances: u32) -> RenderStep {
    RenderStep::Draw {
        primitive: PrimitiveType::Triangle,
        first: 0,
        count: 3,
        instances,
    }
}

/// A pass over a fresh colour target that counts into `counts`.
fn pass(b: &mut Bench<'_>, counts: Handle, steps: Vec<RenderStep>) -> Result<RenderWork, Abort> {
    let target = b.target(&TargetSpec::plain(COLOR, SIZE))?;
    Ok(RenderWork::Pass(
        RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])])
            .counting_into(counts)
            .drawing(steps),
    ))
}

/// The state that draws `vertex` in white, and the steps that bind it with its depth `z`.
fn white(b: &mut Bench<'_>, vertex: &str, z: f32) -> Result<Vec<RenderStep>, Abort> {
    let colors = [Some(ColorState::new(COLOR))];
    let pipeline = b.pipeline(STATE, &RenderPipelineSpec::new(vertex, WHITE, &colors))?;
    let depth = b.floats(&[z, 0.0])?;
    Ok(vec![
        RenderStep::Pipeline(pipeline),
        RenderStep::vertex_buffer(depth, 0),
    ])
}

/// Emit the first `words` 64-bit words of `counts`.
fn shows_counts(b: &mut Bench<'_>, counts: Handle, words: u32) -> Result<(), Abort> {
    let held = b.read(counts, 8 * words as usize)?;
    b.shows("samples", held, Element::U64, words);
    Ok(())
}

// ---- What becomes of a fragment ------------------------------------------------------------------

/// Two draws of the fullscreen triangle in one pass, each under a mode of its own and after the
/// steps the row gives it.
fn two_draws(
    b: &mut Bench<'_>,
    z: f32,
    [first, second]: [Vec<RenderStep>; 2],
) -> Result<(), Abort> {
    let counts = b.zeroed(16)?;
    let mut steps = white(b, FULL, z)?;
    for (offset, before) in [(0, first), (8, second)] {
        steps.push(counting(offset));
        steps.extend(before);
        steps.push(triangles(1));
    }
    let work = pass(b, counts, steps)?;
    b.render(&[work])?;
    shows_counts(b, counts, 2)
}

fn fates(b: &mut Bench<'_>) {
    b.row("scissored", |b| {
        let cut =
            |x, y, width, height| vec![RenderStep::Scissor(ScissorBox::new(x, y, width, height))];
        two_draws(b, 0.5, [cut(1, 2, 5, 3), cut(7, 7, 1, 1)])
    });
    b.row("in-a-viewport", |b| {
        let shown = |origin, size| vec![RenderStep::Viewport(ViewportRect::new(origin, size))];
        two_draws(
            b,
            0.5,
            [shown([4.0, 4.0], [4.0, 4.0]), shown([0.0, 2.0], [8.0, 1.0])],
        )
    });
    b.row("culled", |b| {
        let culled = |mode| {
            vec![
                RenderStep::FrontFacing(Winding::CounterClockwise),
                RenderStep::Cull(mode),
            ]
        };
        two_draws(b, 0.5, [culled(CullMode::Front), culled(CullMode::Back)])
    });
    b.row("outside-the-depth-range", |b| {
        let clip = |mode| vec![RenderStep::DepthClip(mode)];
        two_draws(
            b,
            1.5,
            [clip(DepthClipMode::Clip), clip(DepthClipMode::Clamp)],
        )
    });
    b.row("of-three-instances", |b| {
        let counts = b.zeroed(8)?;
        let mut steps = white(b, FULL, 0.5)?;
        steps.extend([counting(0), triangles(3)]);
        let work = pass(b, counts, steps)?;
        b.render(&[work])?;
        shows_counts(b, counts, 1)
    });
    b.row("no-colour-written", |b| {
        let counts = b.zeroed(8)?;
        let colors = [Some(ColorState::new(COLOR).masked(ColorWriteMask::NONE))];
        let pipeline = b.pipeline(STATE, &RenderPipelineSpec::new(FULL, WHITE, &colors))?;
        let depth = b.floats(&[0.5, 0.0])?;
        let steps = vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::vertex_buffer(depth, 0),
            counting(0),
            triangles(1),
        ];
        let work = pass(b, counts, steps)?;
        b.render(&[work])?;
        shows_counts(b, counts, 1)
    });
    b.row("failing-the-stencil-test", |b| {
        let counts = b.zeroed(16)?;
        let mut state = DepthStencilDescriptor::default();
        state.front_face_stencil.stencil_compare_function = CompareFunction::Equal;
        state.back_face_stencil.stencil_compare_function = CompareFunction::Equal;
        let state = b.depth_state(&state)?;
        let format = PixelFormat::Stencil8;
        let colors = [Some(ColorState::new(COLOR))];
        let mut spec = RenderPipelineSpec::new(FULL, WHITE, &colors);
        spec.stencil_format = Some(format);
        let pipeline = b.pipeline(STATE, &spec)?;
        let depth = b.floats(&[0.5, 0.0])?;
        let stencil = b.target(&TargetSpec::plain(format, SIZE))?;
        let target = b.target(&TargetSpec::plain(COLOR, SIZE))?;
        let steps = vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::vertex_buffer(depth, 0),
            RenderStep::DepthStencilState(state),
            counting(0),
            RenderStep::StencilReference(1),
            triangles(1),
            counting(8),
            RenderStep::StencilReference(2),
            triangles(1),
        ];
        b.render(&[RenderWork::Pass(
            RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])])
                .with_stencil(PassStencil::cleared(stencil, 1))
                .counting_into(counts)
                .drawing(steps),
        )])?;
        shows_counts(b, counts, 2)
    });
    // The second draw lies behind the first one's depth.
    b.row("with-no-fragment-function", |b| {
        let counts = b.zeroed(16)?;
        let mut state = DepthStencilDescriptor::default();
        state.depth_compare_function = CompareFunction::Less;
        state.depth_write_enabled = true;
        let state = b.depth_state(&state)?;
        let format = PixelFormat::Depth32Float;
        let mut spec = RenderPipelineSpec::of(StageFunction::named(FULL), None, &[]);
        spec.depth_format = Some(format);
        let pipeline = b.pipeline(STATE, &spec)?;
        let near = b.floats(&[0.25, 0.0])?;
        let far = b.floats(&[0.75, 0.0])?;
        let held = b.target(&TargetSpec::plain(format, SIZE))?;
        let steps = vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::DepthStencilState(state),
            counting(0),
            RenderStep::Scissor(ScissorBox::new(0, 0, 8, 5)),
            RenderStep::vertex_buffer(near, 0),
            triangles(1),
            counting(8),
            RenderStep::Scissor(ScissorBox::new(0, 0, 8, 8)),
            RenderStep::vertex_buffer(far, 0),
            triangles(1),
        ];
        b.render(&[RenderWork::Pass(
            RenderPass::clearing(Vec::new())
                .with_depth(PassDepth::cleared(held, 1.0))
                .counting_into(counts)
                .drawing(steps),
        )])?;
        shows_counts(b, counts, 2)
    });
    // Five of each 4 by 4 tile's pixels are kept, then none.
    let kept: [u32; 16] = [1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0];
    for (name, attached) in [("discarded", true), ("discarded-with-no-attachment", false)] {
        b.row(name, |b| {
            let counts = b.zeroed(16)?;
            let format = PixelFormat::RGBA32Uint;
            let colors = [Some(ColorState::new(format))];
            let colors = if attached { &colors[..] } else { &[] };
            let spec = RenderPipelineSpec::new("fde_vertex", "fde_before", colors);
            let pipeline = b.pipeline(DISCARDS, &spec)?;
            let keep = b.words(&kept)?;
            let none = b.words(&[0; 16])?;
            // Two words a pixel, 16 pixels a row.
            let out = b.zeroed((8 * 16 * SIDE) as usize)?;
            let steps = vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::fragment_buffer(out, 1),
                counting(0),
                RenderStep::fragment_buffer(keep, 0),
                triangles(1),
                counting(8),
                RenderStep::fragment_buffer(none, 0),
                triangles(1),
            ];
            let open = if attached {
                let target = b.target(&TargetSpec::plain(format, SIZE))?;
                RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])])
            } else {
                RenderPass::sized(SIZE)
            };
            b.render(&[RenderWork::Pass(open.counting_into(counts).drawing(steps))])?;
            shows_counts(b, counts, 2)
        });
    }
}

// ---- One mode over many draws --------------------------------------------------------------------

fn many_draws(b: &mut Bench<'_>) {
    b.row("one-mode", |b| {
        let counts = b.zeroed(16)?;
        let full = white(b, FULL, 0.5)?;
        let middle = white(b, MIDDLE, 0.5)?;
        let quad = b.words(&[0x0001_0000, 0x0002_0002, 0x0003_0001])?;
        // Two instances of three vertices, from the first of each.
        let arguments = b.words(&[3, 2, 0, 0])?;
        let scissor = |width, height| RenderStep::Scissor(ScissorBox::new(0, 0, width, height));
        let mut steps = vec![counting(0)];
        steps.extend(full.clone());
        steps.extend([triangles(1), scissor(5, 3), triangles(1), scissor(8, 8)]);
        steps.extend(middle);
        steps.extend([
            RenderStep::DrawPlain {
                primitive: PrimitiveType::TriangleStrip,
                first: 0,
                count: 4,
            },
            RenderStep::DrawIndexedPlain {
                primitive: PrimitiveType::Triangle,
                count: 6,
                index_type: IndexType::UInt16,
                indices: quad,
                offset: 0,
            },
        ]);
        steps.extend(full);
        steps.extend([
            RenderStep::DrawIndirect {
                primitive: PrimitiveType::Triangle,
                arguments,
                offset: 0,
            },
            // The word at 8 holds the draws after it alone, and none of the uncounted one.
            counting(8),
            scissor(3, 2),
            triangles(2),
            uncounted(),
            triangles(1),
        ]);
        let work = pass(b, counts, steps)?;
        b.render(&[work])?;
        shows_counts(b, counts, 2)
    });
}

// ---- Where a word lies ---------------------------------------------------------------------------

/// The bytes of the largest buffer, and the byte it holds before the pass.
const LARGE: usize = 64 << 10;
const BEFORE: u8 = 0xaa;

fn offsets(b: &mut Bench<'_>) {
    b.row("thirty-two-modes", |b| {
        const MODES: u64 = 32;
        let counts = b.buffer(&[BEFORE; 8 * MODES as usize + 8])?;
        let mut steps = white(b, FULL, 0.5)?;
        for at in 0..MODES {
            // From the last word down, each of a number of samples of its own.
            steps.extend([
                counting(8 * (MODES - 1 - at)),
                RenderStep::Scissor(ScissorBox::new(0, 0, 1 + at % 8, 1 + at / 8)),
                triangles(1),
            ]);
        }
        let work = pass(b, counts, steps)?;
        b.render(&[work])?;
        shows_counts(b, counts, MODES as u32 + 1)
    });
    b.row("the-ends-of-64-kib", |b| {
        let counts = b.buffer(&[BEFORE; LARGE])?;
        let mut steps = white(b, FULL, 0.5)?;
        let places = [65528u64, 32768, 32760, 0];
        for (at, offset) in places.into_iter().enumerate() {
            steps.extend([
                counting(offset),
                RenderStep::Scissor(ScissorBox::new(0, 0, 1 + at as u64, 1)),
                triangles(1),
            ]);
        }
        let work = pass(b, counts, steps)?;
        b.render(&[work])?;
        let held = b.read(counts, LARGE)?;
        let words: Vec<u8> = (places.iter())
            .flat_map(|&at| held[at as usize..at as usize + 8].to_vec())
            .collect();
        b.shows("samples", words, Element::U64, 1);
        let beside = (held.as_chunks::<8>().0.iter().enumerate())
            .filter(|(at, _)| !places.contains(&(8 * *at as u64)))
            .all(|(_, word)| *word == [BEFORE; 8]);
        b.shows_value("every-other-word-is-as-it-was", Value::Bool(beside));
        Ok(())
    });
}

/// The words of the buffer of [`side_by_side`]'s passes.
const WORDS: u32 = 260;

fn side_by_side(b: &mut Bench<'_>) {
    let whole: Vec<u64> = (1..=257).collect();
    let with_a_gap: Vec<u64> = (0..20).chain([21]).collect();
    for (name, places) in [("257-words", whole), ("a-word-left-out", with_a_gap)] {
        b.row(name, |b| {
            let counts = b.buffer(&[BEFORE; 8 * WORDS as usize])?;
            let mut steps = white(b, FULL, 0.5)?;
            // One, two and three times the target's samples, in turn.
            for (place, instances) in places.iter().zip((1..=3).cycle()) {
                steps.extend([counting(8 * place), triangles(instances)]);
            }
            let work = pass(b, counts, steps)?;
            b.render(&[work])?;
            shows_counts(b, counts, WORDS)
        });
    }
}

// ---- The words as later work reads them ----------------------------------------------------------

fn read_by_the_gpu(b: &mut Bench<'_>) {
    // The box: two pixels that pass, or a draw culled whole.
    for (name, cull) in [
        ("a-box-seen", CullMode::Back),
        ("a-box-hidden", CullMode::Front),
    ] {
        b.row(name, |b| {
            // The arguments of an indirect draw start at the second word: three vertices, the
            // count's low half as the instances, and its high half and a zero as the starts.
            let results = b.words(&[7, 3, 9, 9, 0, 0])?;
            let after = b.zeroed(8)?;
            let copied = b.zeroed(8)?;
            let read = b.zeroed(8)?;
            let factors = b.words(&[10, 1])?;
            let kernel = b.kernel("api_probes", "apr_words")?;
            let mut steps = white(b, FULL, 0.5)?;
            let mut drawn = steps.clone();
            steps.extend([
                RenderStep::FrontFacing(Winding::CounterClockwise),
                RenderStep::Cull(cull),
                RenderStep::Scissor(ScissorBox::new(3, 3, 2, 1)),
                counting(8),
                triangles(1),
            ]);
            drawn.extend([
                counting(0),
                RenderStep::DrawIndirect {
                    primitive: PrimitiveType::Triangle,
                    arguments: results,
                    offset: 4,
                },
            ]);
            let counted = pass(b, results, steps)?;
            let drawn = pass(b, after, drawn)?;
            b.render(&[
                counted,
                RenderWork::CopyBuffer {
                    from: results,
                    from_offset: 8,
                    into: copied,
                    into_offset: 0,
                    length: 8,
                },
                RenderWork::Dispatch(Dispatch {
                    pipeline: kernel,
                    buffers: vec![(read, 0), (results, 8), (factors, 0)],
                    textures: Vec::new(),
                    grid: [2, 1, 1],
                    threads: [2, 1, 1],
                }),
                drawn,
            ])?;
            for (site, buffer, element) in [
                ("copied", copied, Element::U64),
                ("read-by-a-kernel", read, Element::U32),
                ("drawn-by-the-count", after, Element::U64),
            ] {
                let held = b.read(buffer, 8)?;
                b.shows(site, held, element, 8 / element.size());
            }
            Ok(())
        });
    }
}

// ---- Layers --------------------------------------------------------------------------------------

fn layers(b: &mut Bench<'_>) {
    const LAYERS: u32 = 3;
    b.row("four-instances-over-three-slices", |b| {
        let format = PixelFormat::R32Uint;
        let colors = [Some(ColorState::new(format))];
        let mut spec =
            RenderPipelineSpec::new("rt6_layered_vertex", "rt6_layered_fragment", &colors);
        spec.input_primitive_topology = PrimitiveTopologyClass::Triangle;
        let pipeline = b.pipeline("rt6_layered", &spec)?;
        let named = b.words(&[0, 2, 2, 1])?;
        let target =
            b.target(&TargetSpec::plain(format, SIZE).shaped(TargetShape::array(LAYERS)))?;
        let counts = b.zeroed(16)?;
        let steps = vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::vertex_buffer(named, 0),
            counting(0),
            triangles(4),
            counting(8),
            RenderStep::Scissor(ScissorBox::new(0, 0, 5, 3)),
            triangles(3),
        ];
        b.render(&[RenderWork::Pass(
            RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])])
                .layered(LAYERS)
                .counting_into(counts)
                .drawing(steps),
        )])?;
        shows_counts(b, counts, 2)
    });
}

// ---- Beside draws that count nothing -------------------------------------------------------------

/// What a pass does, whose mode lies at word 2.
#[derive(Clone, Copy, Debug)]
enum Does {
    /// The mode, at word 2.
    Mode,
    /// `Disabled` at this word.
    Disabled(u64),
    /// The fullscreen triangle.
    Draw,
}

/// The passes, by what they do.
const PASSES: [(&str, &[Does]); 15] = {
    use Does::{Disabled, Draw, Mode};
    [
        (
            "disabled-at-an-older-word",
            &[Mode, Draw, Disabled(0), Draw],
        ),
        (
            "disabled-at-the-other-older-word",
            &[Mode, Draw, Disabled(1), Draw],
        ),
        ("disabled-at-its-own-word", &[Mode, Draw, Disabled(2), Draw]),
        ("disabled-at-another-word", &[Mode, Draw, Disabled(3), Draw]),
        ("disabled-behind-the-last-draw", &[Mode, Draw, Disabled(0)]),
        (
            "disabled-at-another-word-behind-the-last-draw",
            &[Mode, Draw, Disabled(3)],
        ),
        (
            "disabled-twice-and-drawn-each-time",
            &[Mode, Draw, Disabled(0), Draw, Disabled(0), Draw],
        ),
        (
            "disabled-twice-and-drawn-once-behind-both",
            &[Mode, Draw, Disabled(0), Disabled(0), Draw],
        ),
        (
            "disabled-twice-and-drawn-once-between",
            &[Mode, Draw, Disabled(0), Draw, Disabled(0)],
        ),
        (
            "disabled-at-both-older-words",
            &[Mode, Draw, Disabled(0), Draw, Disabled(1), Draw],
        ),
        ("disabled-ahead-of-the-mode", &[Disabled(1), Mode, Draw]),
        (
            "disabled-and-drawn-ahead-of-the-mode",
            &[Disabled(1), Draw, Mode, Draw],
        ),
        ("drawn-ahead-of-the-mode", &[Draw, Mode, Draw]),
        ("disabled-alone", &[Disabled(0)]),
        ("disabled-alone-and-drawn", &[Draw, Disabled(1), Draw]),
    ]
};

/// The words of the buffer, and what the program writes in the first.
const HELD: u64 = 5;
const FIRST: u64 = 100;

fn beside_disabled(b: &mut Bench<'_>) {
    use VisibilityResultMode::{Boolean, Counting, Disabled};
    use VisibilityResultType::{Accumulate, Reset};
    let ways = [
        ("reset-counting", Reset, Counting, false),
        ("reset-counting-in-the-next", Reset, Counting, true),
        ("reset-boolean", Reset, Boolean, false),
        ("accumulate-counting", Accumulate, Counting, false),
        ("accumulate-boolean", Accumulate, Boolean, false),
    ];
    for (way, kind, mode, apart) in ways {
        for (name, does) in PASSES {
            b.row(&format!("{way}/{name}"), |b| {
                let filled = (FIRST..FIRST + HELD).flat_map(u64::to_le_bytes);
                let counts = b.buffer(&filled.collect::<Vec<u8>>())?;
                let sets = |mode, word| RenderStep::VisibilityResultMode {
                    mode,
                    offset: 8 * word,
                };
                let bound = white(b, FULL, 0.5)?;
                let mut older = bound.clone();
                older.extend([sets(mode, 0), triangles(1), sets(mode, 1), triangles(2)]);
                // Metal's validation layer refuses a binding that no draw reads.
                let draws = does.iter().any(|does| matches!(does, Does::Draw));
                let mut steps = if draws { bound } else { Vec::new() };
                steps.extend(does.iter().map(|does| match *does {
                    Does::Mode => sets(mode, 2),
                    Does::Disabled(word) => sets(Disabled, word),
                    Does::Draw => triangles(1),
                }));
                let mut passes = Vec::new();
                for steps in [older, steps] {
                    let target = b.target(&TargetSpec::plain(COLOR, SIZE))?;
                    passes.push(RenderWork::Pass(
                        RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])])
                            .counting_into(counts)
                            .typed(kind)
                            .drawing(steps),
                    ));
                }
                match apart {
                    true => passes.chunks(1).try_for_each(|pass| b.render(pass))?,
                    false => b.render(&passes)?,
                }
                let held = b.read(counts, 8 * HELD as usize)?;
                let words = held.as_chunks::<8>().0.iter().copied();
                // A `Boolean` mode writes any word but 0 where a sample passed.
                let lines = words.map(u64::from_le_bytes).enumerate().map(|(at, word)| {
                    match (mode, at, word) {
                        (Boolean, 0..=2, 1..) => format!("{at}: not 0"),
                        _ => format!("{at}: {word}"),
                    }
                });
                b.shows_value("words", Value::Lines(lines.collect()));
                Ok(())
            });
        }
    }
}
