//! Where a simdgroup sum before a discard of whole quads counts from.
//!
//! The owned fixture `fragment_discard_hoist` draws Metal's fullscreen triangle over an 8 by 4
//! `RGBA32Sint` target cleared to -7, keeps the quad of pixels `(0..2, 0..2)` and discards every
//! other quad whole. Each kept thread writes
//! `(before > after, after - kept, (before - after) & 3, before < after)` from its simdgroup's lane
//! counts before and after the discard: four numbers that hold however a device packs quads into
//! simdgroups, so `(0, 0, 0, 0)` means the sum counted the survivors alone — Metal's compiler moved
//! it past the discard — and `(1, 0, 0, 0)` means it also counted the dropped quads that share the
//! simdgroup.
//!
//! Which pixels share a fragment simdgroup is the device's (`fragment-simdgroup-grouping`), which
//! Metal permits. The M3 Max's 32-lane simdgroup holds the 8 by 4 target's dropped quads beside
//! the kept one; a device whose fragment subgroup holds the kept quad alone has no dropped quad to
//! count, so the shapes whose sum Metal counts the dropped quads in read `(0, 0, 0, 0)` there.
//! Measured on x86-64 lavapipe (Mesa, LLVM 23.1.4): under its default 256-bit vectors its fragment
//! subgroups are 8 lanes, two quads, and the counted shapes answer Metal's `(1, 0, 0, 0)`; forced
//! to 128-bit vectors (`LP_NATIVE_VECTOR_WIDTH=128`, the width arm64 lavapipe runs) they are 4
//! lanes, one quad, and `counted_dependent`, `counted_store` and `counted_atomic` read 0 in the
//! first word of each kept texel and nothing else. The note derives no tolerance, so those sites
//! are `known-gaps-rt.tsv` rows scoped to the width.
//!
//! Thirteen fragment functions, one row each: the shapes measured for where Metal's compiler places
//! the sum. Record mode runs every one of them on native Metal, so the recording holds Metal's own
//! target, and a two-valued table is a cross-check this module's tests apply to the recorded
//! targets.
//!
//! A row's site is the whole target under a layout whose row is a row of texels and whose element
//! is one 32-bit signed word, so a diff names the pixel and the channel: "row 1, index 0" of the
//! kept quad is the answer, and a texel outside the kept quad that is not the clear value is a draw
//! that kept a quad it should have discarded. The clear value is part of the answer and compares
//! like any other word.
//!
//! Each row binds what its shape names: two of them read the one sampled texture (`hoisted_sample`,
//! `hoisted_texture_read`), which holds one texel of zeros.
//!
//! `unoptimized-discard-quad-sum-placement` draws the same functions out of the library the compiler
//! makes of them without optimization. A choice such as `a || b` is then two branches, whose placement
//! by Metal's compiler the module does not know in general.
//!
//! Nothing here can fault a GPU: one render pass a row, one triangle, one 8 by 4 target, and the
//! fixture's one loop is bounded by a buffer word the case sets to 0.

use crate::allowance::Allowance;
use crate::case::{
    call, drawn_or_refused, made, Abort, Case, Handle, Input, MetalSource, SamplerSpec, Side,
    TextureRole, TextureSpec,
};
use crate::degradation::Degradation;
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::render::{
    ColorState, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    StageFunction, TargetSpec,
};
use crate::transcript::{Aspect, ByteLayout, Element, Gaps, Node, Observed, Sites, Value};
use metal2vulkan::metal::PixelFormat;

/// The vertex function: Metal's fullscreen triangle.
const VERTEX: &str = "discard_hoist_full";

/// The target's extent in texels.
const WIDTH: u32 = 8;
const HEIGHT: u32 = 4;

/// The target's format: four 32-bit signed words a texel, so what the fragment function returns is
/// read back as the numbers it returned.
const FORMAT: PixelFormat = PixelFormat::RGBA32Sint;

/// Bytes one row of the target takes.
const ROW_PITCH: u32 = WIDTH * 16;

/// Bytes one row's whole target takes, which is its slice of the read-back buffer.
const TARGET_BYTES: u32 = HEIGHT * ROW_PITCH;

/// Every channel of the clear value. A texel outside the kept quad holds this, so "the draw
/// discarded that quad whole" is a compared fact.
const CLEAR: i32 = -7;

/// The quads the draw keeps: bit `(y / 2) * 4 + x / 2`, which is the quad of pixels
/// `(0..2, 0..2)` alone.
const KEPT_QUADS: u32 = 1;

/// Whether the quad of pixel `(x, y)` is kept.
fn kept(x: u32, y: u32) -> bool {
    (KEPT_QUADS >> ((y / 2) * 4 + x / 2)) & 1 != 0
}

/// The texels of the kept quads.
fn kept_texels() -> impl Iterator<Item = (u32, u32)> {
    (0..HEIGHT)
        .flat_map(|y| (0..WIDTH).map(move |x| (x, y)))
        .filter(|&(x, y)| kept(x, y))
}

/// The thirteen fragment functions, in order.
const SHAPES: [&str; 13] = [
    "hoisted_known",
    "counted_dependent",
    "hoisted_const",
    "hoisted_device_read",
    "hoisted_written_read",
    "hoisted_sample",
    "hoisted_texture_read",
    "hoisted_loop",
    "hoisted_call",
    "counted_call_use",
    "hoisted_nested",
    "counted_store",
    "counted_atomic",
];

/// The scratch buffers, texture and sampler a shape's function names beside the mask and the zero:
/// Metal's validation refuses a draw that binds another.
fn named(shape: &str) -> (&'static [usize], bool, bool) {
    match shape {
        "hoisted_device_read" => (&[2], false, false),
        "hoisted_written_read" | "counted_call_use" | "counted_store" => (&[3], false, false),
        "counted_atomic" => (&[4], false, false),
        "hoisted_sample" => (&[], true, true),
        "hoisted_texture_read" => (&[], true, false),
        _ => (&[], false, false),
    }
}

/// The fragment buffers the shapes bind, at indices 0 up: the kept-quad mask, the zero the
/// fixture's conditions read, and three scratch buffers the storing and atomic shapes write.
fn fragment_buffers() -> Vec<Vec<u8>> {
    vec![
        KEPT_QUADS.to_le_bytes().to_vec(),
        0i32.to_le_bytes().to_vec(),
        vec![0; 256],
        vec![0; 1024],
        vec![0; 64],
    ]
}

/// The sampled texture's spec: one `RGBA32Float` texel the host writes with zeros.
fn sampled_spec() -> TextureSpec {
    TextureSpec::new(PixelFormat::RGBA32Float, [1, 1], 16, TextureRole::Read)
}

/// The sampled texture's bytes.
fn sampled_texels() -> Vec<u8> {
    vec![0; 16]
}

/// The one colour attachment every shape's pipeline writes.
const COLORS: [Option<ColorState>; 1] = [Some(ColorState::new(FORMAT))];

/// The target every row draws into: private, since the blit reads it back.
fn target_spec() -> TargetSpec {
    TargetSpec::read(FORMAT, [WIDTH, HEIGHT])
}

/// The pipeline every shape's row creates: the one vertex function and the shape's own fragment
/// function, both out of the library the `render_pipeline` call names.
fn pipeline_spec(shape: &str) -> RenderPipelineSpec<'_> {
    RenderPipelineSpec::of(
        StageFunction::named(VERTEX),
        Some(StageFunction::named(shape)),
        &COLORS,
    )
}

/// The layout a row's target is read under: one row of the layout per row of texels, one element
/// per channel, so a diff names the pixel and the channel.
fn layout() -> ByteLayout {
    ByteLayout::image(
        Aspect::Color,
        [WIDTH, HEIGHT],
        Element::I32,
        WIDTH * 4,
        ROW_PITCH,
        Gaps::Compared,
    )
}

/// The case.
pub struct DiscardHoist {
    name: &'static str,
    /// The fixture every function of the case lives in.
    fixture: &'static str,
    /// The shapes whose placement by Metal's compiler the module does not know: it keeps the sum
    /// ahead of the discard and announces `quads-counted-before-discard`.
    noted: &'static [&'static str],
}

/// The cases the suite holds.
pub fn all() -> Vec<DiscardHoist> {
    vec![
        DiscardHoist {
            name: "discard-quad-sum-placement",
            fixture: "fragment_discard_hoist",
            noted: &["counted_call_use", "hoisted_nested"],
        },
        DiscardHoist {
            name: "unoptimized-discard-quad-sum-placement",
            fixture: "shader_programs/fragment_discard_hoist_o0",
            noted: &[
                "hoisted_const",
                "hoisted_device_read",
                "hoisted_written_read",
                "hoisted_sample",
                "hoisted_texture_read",
                "hoisted_nested",
                "counted_call_use",
            ],
        },
    ]
}

impl DiscardHoist {
    /// The case's fixture.
    fn fixture(&self) -> Fixture {
        Fixture {
            name: self.fixture,
            entry: VERTEX,
        }
    }
}

impl Case for DiscardHoist {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // The shapes whose placement by Metal's compiler is not known are the ones where the
        // module keeps the sum ahead of the discard and says so. The allowance lets the first word
        // of those rows' kept texels, whether the sum counted a dropped quad, be either answer
        // and nothing else, and it fails if the notice did not fire, so a row that stops needing it
        // drops its line.
        SHAPES
            .iter()
            .filter(|shape| self.noted.contains(shape))
            .flat_map(|shape| {
                kept_texels().map(move |(x, y)| {
                    Allowance::new(
                        format!("case/{shape}/texels/{}", layout().at(0, y, 4 * x)),
                        crate::allowance::Loosening::AnyOf(vec![Value::Int(0), Value::Int(1)]),
                        crate::allowance::Justification::notice(
                            Degradation::QuadsCountedBeforeDiscard,
                        ),
                    )
                })
            })
            // Two more kinds our side announces, declared so the notices site stays readable: a
            // device may split a fragment quad at a clipped edge where Metal keeps it whole
            // (`quads-split-by-clipping`, on every device), and lavapipe groups a fragment
            // simdgroup its own way (`fragment-simdgroup-grouping`). Declarations only: the
            // grouping's note derives no tolerance, so a sum it moves stays divergent, a ledger
            // row (the module doc).
            .chain(
                [
                    Degradation::QuadsCountedBeforeDiscard,
                    Degradation::QuadsSplitByClipping,
                    Degradation::FragmentSimdgroupGrouping,
                ]
                .into_iter()
                .map(|kind| crate::replay::notice_allowance(kind.code())),
            )
            // And the runtime's note of a sample through a runtime sampler slot, which every
            // shape's sample records under the identity domains (`pixel_sampler_scaling_notice`).
            .chain(std::iter::once(
                crate::replay::pixel_sampler_scaling_notice(),
            ))
            .collect()
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = Vec::new();
        for entry in std::iter::once(VERTEX).chain(SHAPES) {
            shaders.extend(self.fixture().shaders(&[entry])?);
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let fixture = self.fixture();
        let mut inputs = fixture.inputs()?;
        inputs.extend([
            Input::bytes("target", &target_spec().words()),
            Input::bytes(
                "pipelines",
                &SHAPES
                    .iter()
                    .flat_map(|shape| pipeline_spec(shape).words())
                    .collect::<Vec<u8>>(),
            ),
            Input::bytes("texture:sampled", &sampled_texels()),
            Input::bytes("sampler", &SamplerSpec::new().words()),
        ]);
        for (index, bytes) in fragment_buffers().iter().enumerate() {
            inputs.push(Input::bytes(format!("buffer:{index}"), bytes));
        }
        // The clear value is part of the answer: a texel outside the kept quad holds it, and the
        // comparison would read a clear that moved as the draw keeping a quad it should have
        // discarded.
        inputs.push(Input::bytes("clear", &CLEAR.to_le_bytes()));
        inputs.push(Input::bytes("shapes", SHAPES.join(",").as_bytes()));
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = self.fixture().library(side, sites, "library")?;
        // One target for every row: each pass clears it, and the pieces of one command buffer run
        // in the order the case lists them, so a row sees only its own draw.
        let target = made(sites, "target", side.target(&target_spec()))?;
        let sampled = made(
            sites,
            "texture/sampled",
            side.texture_2d_in_role(&sampled_spec(), &sampled_texels()),
        )?;
        let sampler = made(sites, "sampler", side.sampler(&SamplerSpec::new()))?;
        let buffers: Vec<Handle> = fragment_buffers()
            .iter()
            .enumerate()
            .map(|(index, bytes)| made(sites, &format!("buffer/{index}"), side.buffer(bytes)))
            .collect::<Result<Vec<Handle>, Abort>>()?;
        let read_back = made(
            sites,
            "buffer/read-back",
            side.zeroed_buffer(SHAPES.len() * TARGET_BYTES as usize),
        )?;

        // All thirteen rows in one command buffer: a pass and a blit each, the blits writing one
        // slice of the read-back buffer apiece, so the case costs one commit and one wait.
        let mut pipelines = Vec::with_capacity(SHAPES.len());
        for shape in SHAPES {
            pipelines.push(made(
                sites,
                &format!("{shape}/pipeline"),
                side.render_pipeline(library, &pipeline_spec(shape)),
            )?);
        }
        let mut work = Vec::with_capacity(SHAPES.len() * 2);
        for (at, (pipeline, shape)) in pipelines.iter().zip(SHAPES).enumerate() {
            let (scratch, texture, sampled_by) = named(shape);
            let mut steps = vec![RenderStep::Pipeline(*pipeline)];
            for (index, buffer) in buffers.iter().enumerate() {
                if index > 1 && !scratch.contains(&index) {
                    continue;
                }
                steps.push(RenderStep::FragmentBuffer {
                    buffer: *buffer,
                    offset: 0,
                    index: index as u32,
                });
            }
            if texture {
                steps.push(RenderStep::FragmentTexture {
                    texture: sampled,
                    index: 0,
                });
            }
            if sampled_by {
                steps.push(RenderStep::FragmentSampler { sampler, index: 0 });
            }
            steps.push(RenderStep::triangle());
            work.push(RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(target, [f64::from(CLEAR); 4])])
                    .drawing(steps),
            ));
            work.push(RenderWork::ReadTexture {
                texture: target,
                into: read_back,
                offset: at as u64 * u64::from(TARGET_BYTES),
                row_pitch: ROW_PITCH,
                size: [WIDTH, HEIGHT],
                plane: Plane::Whole,
                at: ReadAt::BASE,
            });
        }
        let outcome = call(sites, "render", side.render(&work), |outcome| {
            outcome.status.clone()
        })?;
        let bytes = call(
            sites,
            "read-back",
            side.read_buffer(read_back, 0, SHAPES.len() * TARGET_BYTES as usize),
            |_| Value::Absent,
        )?;

        for (at, shape) in SHAPES.iter().enumerate() {
            let first = at * TARGET_BYTES as usize;
            let target_bytes = bytes[first..first + TARGET_BYTES as usize].to_vec();
            let row = Node::branch(*shape, Vec::new()).with(Node::leaf(
                "texels",
                Observed::bytes(target_bytes, layout()),
            ));
            // A row whose pass or read our side refused has no texels: Metal's encoder calls
            // answer nothing, so the refusal is the row's answer and compares as one.
            let refused = (outcome.refusal(2 * at)).or_else(|| outcome.refusal(2 * at + 1));
            sites.push(drawn_or_refused(row, refused));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// What a kept thread's simdgroup counted ahead of the discard.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Answer {
        /// `(0, 0, 0, 0)`: the lanes that survive the discard alone, so the sum moved past it.
        Survivors,
        /// `(1, 0, 0, 0)`: the dropped quads that share the simdgroup too.
        DroppedQuads,
    }

    /// Metal's answer for each shape, checked against the recording, never to stand in for it.
    const TABLE_ANSWERS: [(&str, Answer); 13] = [
        ("hoisted_known", Answer::Survivors),
        ("counted_dependent", Answer::DroppedQuads),
        ("hoisted_const", Answer::Survivors),
        ("hoisted_device_read", Answer::Survivors),
        ("hoisted_written_read", Answer::Survivors),
        ("hoisted_sample", Answer::Survivors),
        ("hoisted_texture_read", Answer::Survivors),
        ("hoisted_loop", Answer::Survivors),
        ("hoisted_call", Answer::Survivors),
        ("counted_call_use", Answer::DroppedQuads),
        ("hoisted_nested", Answer::Survivors),
        ("counted_store", Answer::DroppedQuads),
        ("counted_atomic", Answer::DroppedQuads),
    ];

    /// The answer a target's bytes hold: the kept quad's four texels agree on one, and every other
    /// texel holds the clear value. `Err` names a texel outside both.
    fn answer(bytes: &[u8]) -> Result<Answer, String> {
        let mut found: Option<Answer> = None;
        for (at, texel) in bytes.chunks(16).enumerate() {
            let (x, y) = (at as u32 % WIDTH, at as u32 / WIDTH);
            let word = |channel: usize| {
                i32::from_le_bytes([
                    texel[4 * channel],
                    texel[4 * channel + 1],
                    texel[4 * channel + 2],
                    texel[4 * channel + 3],
                ])
            };
            let words = [word(0), word(1), word(2), word(3)];
            let here = match words {
                [0, 0, 0, 0] if kept(x, y) => Answer::Survivors,
                [1, 0, 0, 0] if kept(x, y) => Answer::DroppedQuads,
                [CLEAR, CLEAR, CLEAR, CLEAR] if !kept(x, y) => continue,
                _ => return Err(format!("({x}, {y}) holds {words:?}")),
            };
            if found.is_some_and(|held| held != here) {
                return Err(format!(
                    "({x}, {y}) answers {here:?}, another kept texel {found:?}"
                ));
            }
            found = Some(here);
        }
        found.ok_or_else(|| "no kept texel was written".to_owned())
    }

    /// The case's bookkeeping holds: each shape names a distinct site, the layout covers the
    /// target exactly, and the kept quad is four texels of the 32.
    #[test]
    fn the_shapes_and_the_layout_agree_with_the_target() {
        let named: BTreeSet<&str> = SHAPES.iter().copied().collect();
        assert_eq!(named.len(), SHAPES.len());
        assert_eq!(layout().extent(), (HEIGHT * ROW_PITCH) as usize);
        let kept_texels = kept_texels().count();
        assert_eq!(kept_texels, 4);
        // Every shape the allowance names is a shape the case runs: an allowance over a site no
        // row emits would be an excuse nothing holds to account.
        for shape in all().iter().flat_map(|case| case.noted) {
            assert!(SHAPES.contains(shape), "{shape}");
        }
    }

    /// Every target Metal recorded answers as the table says Metal answers, shape for
    /// shape, and every texel outside the kept quad holds the clear value.
    ///
    /// The table is two-valued, the case carries Metal's targets, and this says whether the two
    /// agree. It reads the recording,
    /// so it runs where there is no GPU.
    #[test]
    fn metal_s_recorded_targets_answer_as_the_table() {
        let case = &all()[0];
        let recording = crate::recording::read(case.name()).unwrap_or_else(|e| panic!("{e}"));
        let mut checked = 0usize;
        let mut differ = Vec::new();
        for recorded in &recording.answers {
            for outcome in &recorded.outcomes {
                for (shape, expected) in TABLE_ANSWERS {
                    let Some(Value::Bytes(bytes)) = outcome
                        .transcript
                        .root
                        .child(shape)
                        .and_then(|node| node.child("texels"))
                        .map(|node| &node.observed.value)
                    else {
                        continue;
                    };
                    checked += 1;
                    match answer(bytes) {
                        Ok(got) if got == expected => {}
                        Ok(got) => {
                            differ.push(format!("{shape}: Metal {got:?}, the table {expected:?}"))
                        }
                        Err(why) => differ.push(format!("{shape}: {why}")),
                    }
                }
            }
        }
        assert!(checked > 0, "the recording holds no shape");
        for line in differ.iter().take(20) {
            println!("DISCARD-HOIST-DIFFERS: {line}");
        }
        assert!(
            differ.is_empty(),
            "{} of {checked} recorded targets differ from the table",
            differ.len()
        );
    }
}
