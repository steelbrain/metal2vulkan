//! Which channels of a texel a draw under a color write mask changes.
//!
//! `writeMask` is ordinary Metal state and Metal honours every shape of it, so the suite asks the
//! question at the three shapes that tell a mask that is read from one that is ignored: **no**
//! channel, **some** of them, and **all** of them.
//!
//! The family exists because a side that drops the mask draws every channel, and the tile-store
//! family (`snorm_tile_store`), which asks for a mask of no channel, then reads as our
//! implementation refusing a legal Metal state. The runtime side forwards the field in
//! `rt_side::fields::color_descriptor`, as the Metal side sets it. One case of a mask of no channel
//! is therefore not enough: a mask of *some* channels goes through the same field, and a fix for
//! one that left the other broken would be half a fix.
//!
//! So each case loads a target whose every texel holds four **different** bytes, draws the
//! fixture's fullscreen triangle of white over all of it under one mask, and reads the texels
//! back. White writes `0xff`, so a channel the mask keeps reads as its own prefill byte and a
//! channel the mask writes reads as `0xff`: the four channels are told apart by value, and a mask
//! applied to the wrong channel fails rather than passing by coincidence.
//!
//! `RGBA8Unorm` is the format because its codes survive Metal's tile store unchanged, so **the
//! texels are exact on every device** and no case loosens them. That is the point of the format
//! choice: the tile-store family's masked draw can only be compared under a notice, and a mask is
//! too ordinary a piece of state to be checked only where a notice is in the way.
//!
//! No site is loosened: the device's own float-to-normalized conversion is a native note the suite
//! declares for every case ([`crate::replay::NATIVE_NOTES`]), and it changes no texel here, because
//! white converts to `0xff` either way.
//!
//! The mask of every channel is the control. Without it a side that quietly stopped drawing at all
//! would pass both of the other two, and the family would prove nothing.
//!
//! # `MTLColorWriteMaskUnspecialized`, and why it is not a placeholder here
//!
//! The fourth and fifth cases are `MTLColorWriteMaskUnspecialized` (`0x10`), which MTL4 defines as
//! the placeholder for a mask a render command specializes later. A **classic**
//! `MTLRenderPipelineDescriptor` takes it and draws, measured in a throwaway probe on this Apple
//! M3 Max, macOS 27.0.1:
//!
//! - a pipeline whose `writeMask` is `0x10` stores **every** channel, and so does one whose mask is
//!   `0x18` or `0x1f`. So the bit **dominates** the four channel bits rather than being ignored:
//!   ignoring it would leave `0x10` as a mask of no channel, which stores nothing, and
//!   `0x10 | Red` as red alone;
//! - Metal's setter keeps five bits and no more — `0x20` reads back as `0x0`, `0x30` as `0x10` and
//!   `0xffffffff` as `0x1f` — so there is no sixth bit to ask about.
//!
//! Each of the two cases is therefore told from the answer the bit-dropped mask would give, which
//! is the whole reason both are here rather than one: `write-mask-unspecialized` differs from
//! `write-mask-none`'s answer and `write-mask-unspecialized-and-red` from a mask of red alone. What
//! neither can be told from is `write-mask-all`, because every channel is every channel — that
//! agreement is **by construction** and is asserted as such below rather than left to look like a
//! coincidence.
//!
//! Our side refused this mask until this round (`metal2vulkan::metal::state::color_write_mask`
//! answered a `PlaceholderEnumValue` descriptor error), which is a refusal where Metal draws, so
//! the two cases are what hold the fix.
//!
//! # A kept alpha, written or masked off
//!
//! The last three cases draw through a blend, `SourceAlpha` and `One` in color and `Zero` and `One`
//! in alpha, which stores the alpha it read: into `RGBA8Unorm` under a mask of every channel, the
//! same under a mask without alpha, and into `RGBA8Unorm_sRGB`, whose alpha is linear, under a mask
//! of every channel. Metal stores the same texels for the first two, and the runtime makes the first
//! as the second, so that a driver compiles one fragment shader for both. Each texel of the target
//! starts with an alpha of its own, sixteen codes from 0 to 255, so a blend that changes one is seen.
//!
//! Nothing here can fault a GPU: one 4 by 4 target a case, one triangle, no loop.

use crate::case::{Abort, Case, Failure, Input, MetalSource, Side};
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::render::{
    Blend, ColorState, PassColor, RenderPass, RenderPipelineSpec, RenderStep, TargetSpec,
};
use crate::transcript::{Aspect, ByteLayout, Element, Gaps, Node, Observed, Sites, Value};
use metal2vulkan::metal::{BlendFactor, BlendOperation, ColorWriteMask, PixelFormat};

/// The owned fixture whose vertex function is Metal's fullscreen triangle at the depth a vertex
/// buffer holds, and whose fragment function returns white. The tile-store family's fixture.
const FIXTURE: &str = "rt6_resolves";
const VERTEX: &str = "rt6_resolve_full";
const FRAGMENT: &str = "rt6_resolve_white";

/// The target's side.
const SIDE: u32 = 4;

/// The format every case but the sRGB one renders, whose codes Metal's tile store leaves alone, so
/// every field of every case is exact. The sRGB one's too: white stores `0xff` and alpha is linear.
const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;

/// The depth the draw takes, which its vertex buffer holds as one `float`.
const DEPTH: f32 = 0.5;

/// The bytes of one texel the host writes before the pass: four **different** codes, one a
/// channel, so a channel is told from another by value.
const PREFILL: [u8; 4] = [0x11, 0x22, 0x33, 0x44];

/// The blend that adds the source's color and stores the alpha it read.
const KEPT_ALPHA: Blend = Blend::separate(
    (
        BlendFactor::SourceAlpha,
        BlendFactor::One,
        BlendOperation::Add,
    ),
    (BlendFactor::Zero, BlendFactor::One, BlendOperation::Add),
);

/// Every channel but alpha.
const COLOR: ColorWriteMask = ColorWriteMask::RED
    .union(ColorWriteMask::GREEN)
    .union(ColorWriteMask::BLUE);

/// What one case asks about: a write mask, and the name its recording takes.
#[derive(Clone, Copy)]
struct Subject {
    name: &'static str,
    mask: ColorWriteMask,
    format: PixelFormat,
    /// Its blend keeps the alpha it read ([`KEPT_ALPHA`]); off where false.
    kept_alpha: bool,
}

impl Subject {
    /// A draw into [`FORMAT`] with blending off.
    const fn masked(name: &'static str, mask: ColorWriteMask) -> Self {
        Self {
            name,
            mask,
            format: FORMAT,
            kept_alpha: false,
        }
    }

    /// A draw through [`KEPT_ALPHA`].
    const fn kept_alpha(name: &'static str, mask: ColorWriteMask, format: PixelFormat) -> Self {
        Self {
            name,
            mask,
            format,
            kept_alpha: true,
        }
    }

    /// The bytes of the `SIDE` by `SIDE` target before the draw: [`PREFILL`] in every texel, and
    /// for a kept alpha a code of its own in each texel's alpha, 17 apart.
    fn filled(&self) -> Vec<u8> {
        let mut bytes = PREFILL.repeat((SIDE * SIDE) as usize);
        if self.kept_alpha {
            for (texel, code) in bytes
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip((0..=u8::MAX).step_by(17))
            {
                texel[3] = code;
            }
        }
        bytes
    }
}

/// The three shapes of a mask that tell one that is read from one that is ignored, the placeholder
/// bit, and a blend that keeps the alpha it read.
const SUBJECTS: &[Subject] = &[
    Subject::masked("write-mask-none", ColorWriteMask::NONE),
    Subject::masked(
        "write-mask-red-alpha",
        ColorWriteMask::RED.union(ColorWriteMask::ALPHA),
    ),
    Subject::masked("write-mask-all", ColorWriteMask::ALL),
    Subject::masked("write-mask-unspecialized", ColorWriteMask::UNSPECIALIZED),
    Subject::masked(
        "write-mask-unspecialized-and-red",
        ColorWriteMask::UNSPECIALIZED.union(ColorWriteMask::RED),
    ),
    Subject::kept_alpha("write-mask-kept-alpha", ColorWriteMask::ALL, FORMAT),
    Subject::kept_alpha("write-mask-kept-alpha-masked-off", COLOR, FORMAT),
    Subject::kept_alpha(
        "write-mask-kept-alpha-srgb",
        ColorWriteMask::ALL,
        PixelFormat::RGBA8UnormSRGB,
    ),
];

/// One case of the family.
pub struct ColorWriteMaskCase {
    subject: Subject,
}

/// Every case of the family, in the order the report lists them.
pub fn all() -> Vec<ColorWriteMaskCase> {
    SUBJECTS
        .iter()
        .map(|subject| ColorWriteMaskCase { subject: *subject })
        .collect()
}

/// The layout the target's whole level 0 is read under: one element a channel, so a diff names the
/// row and the channel inside it rather than a byte offset.
fn target_layout() -> ByteLayout {
    let row_pitch = 4 * SIDE;
    ByteLayout::image(
        Aspect::Color,
        [SIDE, SIDE],
        Element::U8,
        row_pitch,
        row_pitch,
        Gaps::Compared,
    )
}

impl ColorWriteMaskCase {
    /// The fixture the case runs.
    fn fixture(&self) -> Fixture {
        Fixture::new(FIXTURE)
    }

    /// The pipeline the case makes: the fullscreen triangle and white into the case's format under
    /// its own write mask and blend.
    fn pipeline_spec<'a>(&self, colors: &'a [Option<ColorState>]) -> RenderPipelineSpec<'a> {
        RenderPipelineSpec::new(VERTEX, FRAGMENT, colors)
    }

    /// The one color state the pipeline holds.
    fn color_state(&self) -> [Option<ColorState>; 1] {
        let state = ColorState::new(self.subject.format).masked(self.subject.mask);
        [Some(match self.subject.kept_alpha {
            true => state.blended(KEPT_ALPHA),
            false => state,
        })]
    }
}

impl Case for ColorWriteMaskCase {
    fn name(&self) -> &'static str {
        self.subject.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let fixture = self.fixture();
        fixture.shaders(&[&format!("{VERTEX}+{FRAGMENT}")])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let fixture = self.fixture();
        let colors = self.color_state();
        let target = TargetSpec::plain(self.subject.format, [SIDE, SIDE]).shared();
        let mut inputs = fixture.inputs()?;
        inputs.extend([
            Input::bytes("render-pipeline", &self.pipeline_spec(&colors).words()),
            Input::bytes("target", &target.words()),
            Input::bytes("texels", &self.subject.filled()),
            Input::bytes("buffer:0", &DEPTH.to_le_bytes()),
        ]);
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let stop = |at: String, failure: Failure| Abort { at, failure };
        let library = self.fixture().library(side, sites, "library")?;
        let colors = self.color_state();
        let state = crate::case::made(
            sites,
            "render-pipeline",
            side.render_pipeline(library, &self.pipeline_spec(&colors)),
        )?;
        let target = crate::case::made(
            sites,
            "target",
            side.target(&TargetSpec::plain(self.subject.format, [SIDE, SIDE]).shared()),
        )?;
        let depth = crate::case::made(sites, "buffer:0", side.buffer(&DEPTH.to_le_bytes()))?;
        crate::case::call(
            sites,
            "wrote-texels",
            side.replace_region(target, [SIDE, SIDE], 4 * SIDE, &self.subject.filled()),
            |_| Value::Absent,
        )?;
        let steps = vec![
            RenderStep::Pipeline(state),
            RenderStep::vertex_buffer(depth, 0),
            RenderStep::triangle(),
        ];
        let outcome = side
            .render(&[crate::render::RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::loaded(target)]).drawing(steps),
            )])
            .map_err(|failure| stop("drawn/pass".to_owned(), failure))?;
        let mut calls = Node::branch("calls", Vec::new());
        for (index, refused) in outcome.refused.iter().enumerate() {
            calls = calls.with(Node::leaf(
                format!("{index}-render"),
                Observed::value(match refused {
                    Some(failure) => failure.recorded(),
                    None => Value::ok(Value::Absent),
                }),
            ));
        }
        let mut node = Node::branch("drawn", Vec::new()).with(calls);
        if let Some(failure) = outcome.refused.iter().flatten().next() {
            sites.push(node);
            return Err(Abort {
                at: "drawn/calls/0-render".to_owned(),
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
        node = node.with(Node::leaf(
            "texels",
            Observed::bytes(
                side.read_texture(target, [SIDE, SIDE], 4 * SIDE)
                    .map_err(|failure| stop("drawn/texels".to_owned(), failure))?,
                target_layout(),
            ),
        ));
        sites.push(node);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    //! What Metal's answer must be, stated channel by channel and checked against the recordings.
    //!
    //! The rule is Metal's own and needs no measurement to state: a channel the mask names takes
    //! the fragment's white (`0xff`), and a channel it does not keeps its prefill byte. The test is
    //! here because a recording that disagrees means either the mask is not Metal state or the
    //! recording was taken with a different pipeline, and the test says which case.

    use super::*;
    use crate::recording::only_outcome;
    use crate::transcript::Transcript;

    /// The texel Metal leaves under `mask`: `0xff` in each channel it names, the prefill byte in
    /// each it does not.
    fn expected(mask: ColorWriteMask) -> [u8; 4] {
        // Measured: the placeholder bit dominates the four channel bits and stores every channel,
        // so a mask holding it is every channel whatever else it names.
        if mask.contains(ColorWriteMask::UNSPECIALIZED) {
            return [0xff; 4];
        }
        let bits = [
            ColorWriteMask::RED,
            ColorWriteMask::GREEN,
            ColorWriteMask::BLUE,
            ColorWriteMask::ALPHA,
        ];
        let mut texel = PREFILL;
        for (channel, bit) in texel.iter_mut().zip(bits) {
            if mask.contains(bit) {
                *channel = 0xff;
            }
        }
        texel
    }

    /// The bytes the site at `path` of `transcript` holds.
    fn bytes(transcript: &Transcript, path: &str) -> Vec<u8> {
        let mut node = &transcript.root;
        for name in path.trim_start_matches("case/").split('/') {
            node = node
                .child(name)
                .unwrap_or_else(|| panic!("no site {path} (stopped at {name})"));
        }
        let Value::Bytes(bytes) = &node.observed.value else {
            panic!("{path} holds no bytes");
        };
        bytes.clone()
    }

    /// Metal wrote exactly the channels each mask names and kept the others, in every texel.
    #[test]
    fn metal_wrote_exactly_the_channels_each_mask_names() {
        for subject in SUBJECTS.iter().filter(|subject| !subject.kept_alpha) {
            let recorded = only_outcome(subject.name);
            assert_eq!(
                bytes(&recorded, "case/drawn/texels"),
                expected(subject.mask).repeat((SIDE * SIDE) as usize),
                "{}",
                subject.name
            );
        }
    }

    /// Metal wrote white in the color of a draw whose blend keeps the alpha it read and left each
    /// texel's alpha as it was, with the alpha channel written as without it.
    #[test]
    fn metal_keeps_each_alpha_its_blend_stores_again() {
        for subject in SUBJECTS.iter().filter(|subject| subject.kept_alpha) {
            let recorded = only_outcome(subject.name);
            let mut want = subject.filled();
            for texel in want.as_chunks_mut::<4>().0 {
                texel[..3].fill(0xff);
            }
            assert_eq!(
                bytes(&recorded, "case/drawn/texels"),
                want,
                "{}",
                subject.name
            );
        }
    }

    /// The three channel masks are three shapes a mask can have and each is a different answer, so
    /// none of those cases can be passed by the answer another expects.
    ///
    /// The two placeholder cases are **not** in that set, and this test says why rather than
    /// quietly excluding them: each stores every channel, so each agrees with `write-mask-all` by
    /// construction. What tells them apart from a mask whose placeholder bit was dropped is the
    /// next test.
    #[test]
    fn the_three_channel_masks_ask_three_different_questions() {
        let channel: Vec<[u8; 4]> = SUBJECTS
            .iter()
            .filter(|s| !s.kept_alpha && !s.mask.contains(ColorWriteMask::UNSPECIALIZED))
            .map(|s| expected(s.mask))
            .collect();
        assert_eq!(channel.len(), 3);
        for (i, a) in channel.iter().enumerate() {
            for b in &channel[i + 1..] {
                assert_ne!(a, b, "two masks expect the same texel");
            }
        }
        // And none of them is the prefill-and-white confusion: the unmasked case writes every
        // channel, the masked-off case writes none.
        assert_eq!(expected(ColorWriteMask::NONE), PREFILL);
        assert_eq!(expected(ColorWriteMask::ALL), [0xff; 4]);
    }

    /// Each placeholder case stores something the **bit-dropped** mask would not, which is what
    /// makes the pair non-vacuous, and Metal's own recording says so.
    ///
    /// `0x10` with the bit dropped is a mask of no channel, which keeps the prefill; `0x10 | Red`
    /// with it dropped is red alone. Both recordings hold every channel written instead.
    #[test]
    fn metal_reads_the_placeholder_bit_as_every_channel_and_not_as_nothing() {
        let dropped = |mask: ColorWriteMask| mask.intersection(ColorWriteMask::ALL);
        for (name, mask) in [
            ("write-mask-unspecialized", ColorWriteMask::UNSPECIALIZED),
            (
                "write-mask-unspecialized-and-red",
                ColorWriteMask::UNSPECIALIZED.union(ColorWriteMask::RED),
            ),
        ] {
            let recorded = only_outcome(name);
            let texels = bytes(&recorded, "case/drawn/texels");
            assert_eq!(
                texels,
                [0xffu8; 4].repeat((SIDE * SIDE) as usize),
                "{name}: Metal did not store every channel"
            );
            // The answer the bit-dropped mask would have given is a different image, so the case
            // cannot pass for a side that dropped the bit.
            let without = expected(dropped(mask));
            assert_ne!(
                without, [0xff; 4],
                "{name}: the bit-dropped mask stores every channel too, so the case asks nothing"
            );
        }
    }

    /// No case of the family loosens a texel or declares a notice.
    ///
    /// This is the family's whole tolerance story in one assertion. A case that ever loosened the
    /// texels would fail here, which is the field the family exists to compare.
    #[test]
    fn nothing_is_loosened() {
        for case in all() {
            assert!(case.allowances().is_empty(), "{}", case.name());
            assert_eq!(case.metal_source(), MetalSource::Run);
            case.shaders().unwrap();
            let inputs = case.inputs().unwrap();
            assert!(
                inputs.iter().any(|input| input.name == "render-pipeline"),
                "{}: no render pipeline in its inputs",
                case.name()
            );
        }
    }

    /// Every case fingerprints its own pipeline, so a recording cannot be read for the wrong mask —
    /// the two placeholder cases included, whose stored texels agree.
    #[test]
    fn each_mask_fingerprints_its_own_pipeline() {
        let words: Vec<Vec<u8>> = all()
            .iter()
            .map(|case| {
                let colors = case.color_state();
                case.pipeline_spec(&colors).words()
            })
            .collect();
        for (i, a) in words.iter().enumerate() {
            for b in &words[i + 1..] {
                assert_ne!(a, b, "two masks fingerprint the same pipeline");
            }
        }
    }
}
