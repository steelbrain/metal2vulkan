//! What Metal writes into a pass's visibility-result buffer when the draws a mode counts read the
//! colour attachment they draw into.
//!
//! `fragment_fetch`'s `fetch_ordered` reads `[[color(0)]]` and returns half of it, and every draw
//! is the fullscreen triangle over an 8 by 8 `RGBA8Unorm` target, so each draw passes 64 samples.
//! Metal counts every draw of a mode in its word, whatever the draws read. A device that reads the
//! attachment through the attachment feedback loop rather than through its tile orders each
//! fetching draw that follows another draw of the pass after it, by a barrier inside the
//! rendering, around which the mode's query is split, or, through a copy, by ending the rendering,
//! so a mode's count there spans several queries (`metal2vulkan-runtime`'s `crate::visibility`):
//! the question this case puts is whether the word still holds the whole count.
//!
//! One pass, one command buffer: `Counting` at 0 over three draws, `Boolean` at 8 over two,
//! `Counting` at 16 set with no draw, and `Counting` at 24 over one. The words are read after the
//! command buffer. A `Boolean` word compares as zero or nonzero alone: the M3 Max writes 1 where a
//! sample passed, Metal documents a nonzero word, and the runtime writes the count (`docs/API.md`'s
//! accepted difference that a `Boolean` result is the count).
//!
//! Nothing here can fault a GPU: one render pass of six triangles over an 8 by 8 target, and no
//! loop in either fixture.

use crate::allowance::{Allowance, Justification, Loosening};
use crate::case::{made, Abort, Case, Failure, Handle, Input, MetalSource, Side};
use crate::degradation::Degradation;
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::render::{
    ColorState, PassColor, RenderPass, RenderPipelineSpec, RenderStep, RenderWork, StageFunction,
    TargetSpec,
};
use crate::transcript::{ByteLayout, Digest, Element, Node, Observed, Sites, Value};
use crate::values::{VisibilityResultMode, VisibilityResultType};
use metal2vulkan::metal::PixelFormat;

/// The fixture the vertex function comes from, and the function: Metal's fullscreen triangle at a
/// depth its vertex buffer holds.
const VERTEX_FIXTURE: &str = "rt6_resolves";
const VERTEX: &str = "rt6_resolve_full";

/// The fixture the fragment function comes from, and the function: half of what it reads from
/// colour 0.
const FETCH_FIXTURE: &str = "fragment_fetch";
const FRAGMENT: &str = "fetch_ordered";

/// The depth the triangle is drawn at.
const Z: f32 = 0.5;

/// The target: an 8 by 8 `RGBA8Unorm` render target a shader also reads, whose 64 pixels are the
/// samples a draw passes.
const SIDE: u32 = 8;
const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;

/// What the pass clears the target to.
const CLEAR: [f64; 4] = [0.25, 0.5, 0.75, 1.0];

/// The byte the visibility buffer starts as, so a word Metal never wrote reads as itself.
const UNWRITTEN: u8 = 0xaa;

/// The words the visibility buffer holds.
const WORDS: usize = 4;

/// The slug of `docs/API.md`'s accepted difference that a `Boolean` result is the count of samples
/// that passed.
const BOOLEAN_COUNT: &str = "a-boolean-visibility-result-is-the-count-of-samples-that-passed";

/// What the pass encodes after its pipeline and vertex buffer: each mode and its draws.
const MODES: [(VisibilityResultMode, u64, usize); 4] = [
    (VisibilityResultMode::Counting, 0, 3),
    (VisibilityResultMode::Boolean, 8, 2),
    (VisibilityResultMode::Counting, 16, 0),
    (VisibilityResultMode::Counting, 24, 1),
];

/// The case.
pub struct VisibilityFetches;

/// The suite's one case of the family.
pub fn all() -> Vec<VisibilityFetches> {
    vec![VisibilityFetches]
}

/// The fixture `name` under the entry point `entry`.
fn fixture(name: &'static str, entry: &'static str) -> Fixture {
    Fixture { name, entry }
}

impl VisibilityFetches {
    /// The target: private, a render target a shader reads.
    fn target_spec(&self) -> TargetSpec {
        TargetSpec::read(FORMAT, [SIDE, SIDE])
    }

    /// The pipeline's one attachment, with Metal's defaults.
    fn colors(&self) -> [Option<ColorState>; 1] {
        [Some(ColorState::new(FORMAT))]
    }

    /// The pipeline: the fullscreen triangle and `fetch_ordered`, whose stages come from two
    /// libraries.
    fn pipeline<'a>(
        &self,
        fetch: Handle,
        colors: &'a [Option<ColorState>],
    ) -> RenderPipelineSpec<'a> {
        RenderPipelineSpec::of(
            StageFunction::named(VERTEX),
            Some(StageFunction::of(fetch, FRAGMENT)),
            colors,
        )
    }

    /// The pass, exactly as it is encoded: read by both the run and the input fingerprint, which
    /// takes none of the handles.
    fn pass(&self, target: Handle, pipeline: Handle, z: Handle, visibility: Handle) -> RenderPass {
        let mut steps = vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::vertex_buffer(z, 0),
        ];
        for (mode, offset, draws) in MODES {
            steps.push(RenderStep::VisibilityResultMode { mode, offset });
            for _ in 0..draws {
                steps.push(RenderStep::triangle());
            }
        }
        RenderPass::clearing(vec![PassColor::cleared(target, CLEAR)])
            .drawing(steps)
            .counting_into(visibility)
            .typed(VisibilityResultType::Reset)
    }
}

impl Case for VisibilityFetches {
    fn name(&self) -> &'static str {
        "visibility-across-fetches"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    /// The `Boolean` word compares as nonzero alone (`BOOLEAN_COUNT`). A venue without the pixel
    /// interlock reads the attachment ordered between draws alone and announces
    /// `unordered-fetch-within-draw`; each draw is one fullscreen triangle, which overlaps itself
    /// nowhere, and the words do not depend on what a draw read.
    fn allowances(&self) -> Vec<Allowance> {
        let mut allowances = vec![crate::replay::notice_allowance(
            Degradation::UnorderedFetchWithinDraw.code(),
        )];
        for (mode, offset, _) in MODES {
            if mode == VisibilityResultMode::Boolean {
                allowances.push(Allowance::new(
                    format!("case/pass-0/words/{offset}"),
                    Loosening::Nonzero,
                    Justification::AcceptedDifference(BOOLEAN_COUNT.to_owned()),
                ));
            }
        }
        allowances
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = Vec::new();
        for (name, entry) in [(VERTEX_FIXTURE, VERTEX), (FETCH_FIXTURE, FRAGMENT)] {
            for extension in [RUNTIME_TEXT, METAL_TEXT] {
                shaders.push(ShaderRef {
                    fixture: format!("{name}{extension}"),
                    entry: entry.to_owned(),
                    source_sha256: crate::sha256_hex(
                        fixture(name, entry).text(extension)?.as_bytes(),
                    ),
                });
            }
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = Vec::new();
        for (label, name, entry) in [
            ("vertex", VERTEX_FIXTURE, VERTEX),
            ("fetch", FETCH_FIXTURE, FRAGMENT),
        ] {
            let held = fixture(name, entry);
            inputs.push(Input {
                name: format!("{label}:air"),
                digest: Digest::sha256(held.text(RUNTIME_TEXT)?.as_bytes()),
            });
            inputs.push(Input {
                name: format!("{label}:air-typed"),
                digest: Digest::sha256(held.text(METAL_TEXT)?.as_bytes()),
            });
        }
        let colors = self.colors();
        let none = Handle(0);
        inputs.extend([
            Input::bytes("target", &self.target_spec().words()),
            // The handle a stage names never reaches the fingerprint, so the fetch library's
            // number here only names the spec whose words these are.
            Input::bytes("pipeline", &self.pipeline(Handle(1), &colors).words()),
            Input::bytes("buffer:z", &Z.to_le_bytes()),
            Input::bytes("visibility", &[UNWRITTEN; 8 * WORDS]),
            Input::bytes("pass", &self.pass(none, none, none, none).words()),
        ]);
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let not_read = |at: &str, why: String| Abort {
            at: at.to_owned(),
            failure: Failure::named("FixtureNotRead", why),
        };
        let vertex_source = fixture(VERTEX_FIXTURE, VERTEX)
            .loaded()
            .map_err(|why| not_read("library/vertex", why))?;
        let vertex_library = made(
            sites,
            "library/vertex",
            side.library(&vertex_source.source()),
        )?;
        let fetch_source = fixture(FETCH_FIXTURE, FRAGMENT)
            .loaded()
            .map_err(|why| not_read("library/fetch", why))?;
        let fetch_library = made(sites, "library/fetch", side.library(&fetch_source.source()))?;
        let colors = self.colors();
        let pipeline = made(
            sites,
            "pipeline",
            side.render_pipeline(vertex_library, &self.pipeline(fetch_library, &colors)),
        )?;
        let z = made(sites, "buffer/z", side.buffer(&Z.to_le_bytes()))?;
        let visibility = made(sites, "visibility", side.buffer(&[UNWRITTEN; 8 * WORDS]))?;
        let target = made(sites, "target", side.target(&self.target_spec()))?;
        let work = [RenderWork::Pass(self.pass(target, pipeline, z, visibility))];

        let at = "pass-0";
        let outcome = side.render(&work).map_err(|failure| Abort {
            at: format!("{at}/render"),
            failure,
        })?;
        let mut node = Node::branch(at, Vec::new());
        let mut calls = Node::branch("calls", Vec::new());
        for (piece, refused) in outcome.refused.iter().enumerate() {
            calls = calls.with(Node::leaf(
                format!("{piece}-render"),
                Observed::value(match refused {
                    Some(failure) => failure.recorded(),
                    None => Value::ok(Value::Absent),
                }),
            ));
        }
        node = node.with(calls);
        if let Some((piece, failure)) = (outcome.refused.iter().enumerate())
            .find_map(|(piece, refused)| refused.as_ref().map(|f| (piece, f)))
        {
            sites.push(node);
            return Err(Abort {
                at: format!("{at}/calls/{piece}-render"),
                failure: failure.clone(),
            });
        }
        node = node.with(Node::leaf(
            "status",
            Observed::value(Value::ok(outcome.status.clone())),
        ));
        node = node.with(Node::leaf(
            "command-buffer-error",
            Observed::value(match &outcome.error {
                Some(error) => Value::Variant {
                    name: "Some".to_owned(),
                    payload: Box::new(error.clone()),
                },
                None => Value::unit_variant("None"),
            }),
        ));
        let length = 8 * WORDS;
        let words = side
            .read_buffer(visibility, 0, length)
            .map_err(|failure| Abort {
                at: format!("{at}/words"),
                failure,
            })?;
        node = node.with(Node::leaf(
            "words",
            Observed::bytes(words, ByteLayout::buffer(0, length as u64, Element::U64)),
        ));
        sites.push(node);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recording::Recording;

    /// Metal's words on the M3 Max: every draw of a mode counted in its word, 64 samples a draw,
    /// the `Boolean` word nonzero, a mode with no draw 0.
    #[test]
    fn metal_counts_every_fetching_draw_in_its_mode_s_word() {
        let name = VisibilityFetches.name();
        let recording: Recording = crate::recording::read(name)
            .unwrap_or_else(|why| panic!("{name}: no recording ({why})"));
        let answer = (recording.answers.first()).unwrap_or_else(|| panic!("{name}: no answer"));
        assert_eq!(answer.outcomes.len(), 1, "{name}: more than one outcome");
        let root = &answer.outcomes[0].transcript.root;
        let node = (root.child("pass-0"))
            .and_then(|pass| pass.child("words"))
            .unwrap_or_else(|| panic!("{name}: no words"));
        let Value::Bytes(bytes) = &node.observed.value else {
            panic!("{name}: the words hold no bytes");
        };
        let words: Vec<u64> = (bytes.as_chunks::<8>().0.iter())
            .map(|word| u64::from_le_bytes(*word))
            .collect();
        let samples = u64::from(SIDE * SIDE);
        assert_eq!(words.len(), WORDS, "{name}: the words");
        assert_eq!(
            [words[0], words[2], words[3]],
            [3 * samples, 0, samples],
            "{name}: the counted words"
        );
        assert_ne!(words[1], 0, "{name}: the Boolean word");
    }

    /// The pass sets each mode once, at offsets 8 bytes apart inside the buffer, and the one
    /// `Boolean` mode is the one loosened word.
    #[test]
    fn the_case_s_bookkeeping_holds() {
        let offsets: Vec<u64> = MODES.iter().map(|&(_, offset, _)| offset).collect();
        assert_eq!(offsets, [0, 8, 16, 24]);
        assert!(offsets.iter().all(|&offset| offset < 8 * WORDS as u64));
        let loosened: Vec<String> = (VisibilityFetches.allowances().iter())
            .filter(|allowance| allowance.loosening == Loosening::Nonzero)
            .map(|allowance| allowance.path.clone())
            .collect();
        assert_eq!(loosened, ["case/pass-0/words/8"]);
    }
}
