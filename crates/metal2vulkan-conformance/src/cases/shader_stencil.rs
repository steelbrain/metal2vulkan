//! What a fragment function's `[[stencil]]` output leaves in the stencil attachment.
//!
//! Metal takes the output's low 8 bits as **both faces' stencil reference** for the fragment,
//! replacing whatever `setStencilReferenceValue:` set, and then runs the encoder's depth/stencil
//! state against it. The question the family asks is whether a device hands the shader's value to
//! its fixed-function stencil test the way Metal does, under a state whose two faces disagree and
//! whose masks are not all ones.
//!
//! The pass, as the probe drew it: a 4 by 1 `Stencil8` target whose stencil starts at `0x40`, the
//! encoder's stencil reference `0x99`, and three draws of the fullscreen triangle:
//!
//! 1. `stx_stencil`'s `stx_stencil_by_pixel`, which returns word `x` of a buffer, under both faces
//!    `Always` and `Replace`: the stencil becomes each pixel's output.
//! 2. A pipeline **without a fragment function**, under both faces `Always` and `IncrementClamp`:
//!    every pixel's stencil goes up by one. The draw carries no output, so what it increments is
//!    what draw 1 wrote, which is how the case shows the output reached the real stencil buffer
//!    rather than a value the test alone saw.
//! 3. `stx_stencil_by_pixel` again with other words, under a **front** face of `Never` beside a
//!    **back** face of `Equal` with read mask `0x0f`, write mask `0xf0`, failure `Invert` and pass
//!    `Zero`. Metal's fullscreen triangle is back-facing under the default winding, so this draw
//!    takes the back face; a device that took the front face would leave draw 2's stencil
//!    untouched, which the recorded bytes tell apart from Metal's answer in every pixel.
//!
//! Two rows, differing only in how the stencil starts: `stencil-output` clears the attachment to
//! `0x40` as the pass opens, and `stencil-output-loaded` has an earlier pass of the same command
//! buffer clear it and store, then loads it. The second row is the one that shows the output
//! tested against a stencil the pass did not itself clear.
//!
//! The expectation is **computed, not copied**: the module's `metal_rule` test applies
//! Metal's own stencil rules — compare under the read mask, pick the failure or pass operation,
//! write the result under the write mask — to the three draws, and checks the answer against a
//! table measured on an Apple M4 under macOS 27.0.1. Record mode measures the same pass on the
//! oracle; the rule is what says whether the two agree for a reason.
//!
//! # The counted row
//!
//! `stencil-output-counted` asks what a pass's visibility result counts of a draw whose fragment
//! function writes `[[stencil]]`. Each of its three shapes is a pass of its own, in a command
//! buffer of its own, over a fresh 8 by 8 attachment whose stencil is cleared to `0x40`, and a
//! visibility buffer of one word that starts as `0xaa` bytes, so a word Metal never wrote reads as
//! itself. The vertex function places each vertex where buffer 0 holds it: Metal's fullscreen
//! triangle at depth 0.25, then the same triangle at 0.75. The output is `stx_stencil_by_pixel`
//! over 64 words, `0x41` up to `0x80`, each a value no clear and no reference states. Every output
//! draw is under both faces `Always` and `Replace`, so the output decides no test and the stencil
//! after it is the output:
//!
//! - `counted`, `Counting`, over a `Stencil8` attachment alone: the front triangle through the
//!   output, then through the pipeline without a fragment function under Metal's default state,
//!   which keeps the stencil. Each passes 64 samples, so the word is 128.
//! - `overlap`, `Counting`, over one `Depth32Float_Stencil8` attachment, its depth cleared to 1:
//!   **one** draw of both triangles, the back one second, under depth `Less` with depth writes
//!   on. Each fragment is tested against the depth the draw's earlier fragments wrote, so the back
//!   triangle passes nothing and the word is 64; 128 would say the two triangles were tested
//!   apart. Both triangles write the same output at a pixel, so the stencil the overlap leaves is
//!   defined either way.
//! - `boolean`, `Boolean`, over a `Stencil8` attachment alone: the front triangle through the
//!   output. The word compares as zero or nonzero (`docs/API.md`'s accepted difference that a
//!   `Boolean` result is the count).
//!
//! The two `Stencil8` shapes read their stencil back too, which is the output. The overlap shape's
//! stencil is not read: a combined texture's stencil reaches a buffer only through
//! `MTLBlitOptionStencilFromDepthStencil`, which the runtime's side does not answer. Its attachment
//! is combined because separate depth and stencil textures need a pipeline of two formats, which
//! the runtime refuses on every device before any draw.
//!
//! Metal on an Apple M3 Max under macOS 27.0.1 answered exactly that, record job m3-max-99288: 128,
//! 64 and 1 in the three words, three runs of one outcome, its API validation layer silent, and
//! the two stencils read back the 64 outputs.
//!
//! Nothing here can fault a GPU: two render passes of three triangles each over a 4 by 1 target
//! and one blit of four bytes for the first two rows, three passes of at most two triangles over an
//! 8 by 8 target and two blits of 64 bytes for the counted row, and no loop in any fixture.

use crate::allowance::{Allowance, Justification, Loosening};
use crate::case::{call, made, Abort, Case, Failure, Handle, Input, MetalSource, Side};
use crate::degradation::Degradation;
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::render::{
    PassDepth, PassStencil, Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    StageFunction, TargetSpec,
};
use crate::transcript::{
    Aspect, ByteLayout, Digest, Element, Gaps, Node, Observed, Region, Sites, Value,
};
use crate::values::{LoadAction, VisibilityResultMode};
use metal2vulkan::metal::state::{DepthStencilDescriptor, StencilDescriptor};
use metal2vulkan::metal::{CompareFunction, PixelFormat, PrimitiveType, StencilOperation};

/// The fixture the vertex function comes from: Metal's fullscreen triangle at a depth its vertex
/// buffer holds.
const VERTEX_FIXTURE: &str = "rt6_resolves";
const VERTEX: &str = "rt6_resolve_full";

/// The depth the triangle takes, which its vertex buffer holds as one `float`. The pass attaches
/// no depth, so any finite depth inside the clip volume draws the same; 0.5 is the probe's.
const Z: f32 = 0.5;

/// The fixture the `[[stencil]]` output comes from.
const STENCIL_FIXTURE: &str = "stx_stencil";
const FRAGMENT: &str = "stx_stencil_by_pixel";

/// The target's width; it is one pixel high.
const WIDTH: u32 = 4;

/// The target's format: one 8-bit stencil value a texel, which a blit reads back as itself.
const FORMAT: PixelFormat = PixelFormat::Stencil8;

/// The stencil the attachment starts at.
const CLEARED: u32 = 0x40;

/// The first draw's `[[stencil]]` outputs, by pixel.
const FIRST: [u32; 4] = [0x10, 0x50, 0x3f, 0x40];

/// The third draw's `[[stencil]]` outputs, by pixel.
const THIRD: [u32; 4] = [0x11, 0x00, 0x50, 0x41];

/// The encoder's stencil reference, which each fragment's output replaces. It is deliberately a
/// value no draw's rule would produce, so a device that used the encoder's reference instead of
/// the output is told apart from Metal in every pixel.
const REFERENCE: u32 = 0x99;

/// The buffer the fragment function reads its width from, at fragment buffer index 1.
fn width_bytes() -> Vec<u8> {
    WIDTH.to_le_bytes().to_vec()
}

/// A draw's outputs as the bytes of its fragment buffer 0.
fn output_bytes(outputs: [u32; 4]) -> Vec<u8> {
    outputs.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// The target: a private `Stencil8` render target a shader may also read.
fn target_spec() -> TargetSpec {
    TargetSpec::read(FORMAT, [WIDTH, 1])
}

/// One face of a depth/stencil state: its compare function, failure and pass operations, the depth
/// failure operation `Keep` (the pass attaches no depth, so nothing can fail it) and all mask bits.
fn face(
    compare: CompareFunction,
    failure: StencilOperation,
    pass: StencilOperation,
) -> StencilDescriptor {
    let mut descriptor = StencilDescriptor::default();
    descriptor.stencil_compare_function = compare;
    descriptor.stencil_failure_operation = failure;
    descriptor.depth_stencil_pass_operation = pass;
    descriptor
}

/// The three draws' states, in order: both faces `Always` and `Replace`; both `Always` and
/// `IncrementClamp`; and a front face of `Never` beside a back face of `Equal` with read mask
/// `0x0f`, write mask `0xf0`, failure `Invert` and pass `Zero`.
fn states() -> [DepthStencilDescriptor; 3] {
    use CompareFunction as C;
    use StencilOperation as O;
    let state = |front: StencilDescriptor, back: StencilDescriptor| {
        let mut descriptor = DepthStencilDescriptor::default();
        descriptor.front_face_stencil = front;
        descriptor.back_face_stencil = back;
        descriptor
    };
    let replace = face(C::Always, O::Keep, O::Replace);
    let increment = face(C::Always, O::Keep, O::IncrementClamp);
    let mut equal = face(C::Equal, O::Invert, O::Zero);
    equal.read_mask = 0x0f;
    equal.write_mask = 0xf0;
    [
        state(replace, replace),
        state(increment, increment),
        state(face(C::Never, O::Keep, O::Keep), equal),
    ]
}

/// The pipeline of the fullscreen triangle and the `[[stencil]]` output, over the stencil
/// attachment's format and no colour attachment.
fn output_pipeline(stencil: Handle) -> RenderPipelineSpec<'static> {
    RenderPipelineSpec::of(
        StageFunction::named(VERTEX),
        Some(StageFunction::of(stencil, FRAGMENT)),
        &[],
    )
    .depth_stencil(None, Some(FORMAT))
}

/// The pipeline of the fullscreen triangle **without a fragment function**, which is how a draw
/// that only steps the stencil is stated.
fn plain_pipeline() -> RenderPipelineSpec<'static> {
    RenderPipelineSpec::of(StageFunction::named(VERTEX), None, &[])
        .depth_stencil(None, Some(FORMAT))
}

/// The layout the target is read under: one row of one-byte elements, so a diff names the pixel.
fn layout() -> ByteLayout {
    ByteLayout {
        region: Region::Texture {
            level: 0,
            slice: 0,
            aspect: Aspect::Stencil,
            sample: 0,
            origin: [0, 0, 0],
            size: [WIDTH, 1, 1],
        },
        element: Element::U8,
        row_offset: 0,
        row_elements: WIDTH,
        row_pitch: WIDTH,
        rows: 1,
        image_pitch: WIDTH,
        images: 1,
        gaps: Gaps::Compared,
    }
}

/// How a row's stencil attachment starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Start {
    /// The pass clears the attachment itself as it opens.
    Cleared,
    /// An earlier pass of the same command buffer clears it and stores; this one loads it.
    Loaded,
}

/// One row: the pass under one way of starting the stencil.
pub struct ShaderStencil {
    name: &'static str,
    start: Start,
}

/// The suite's two rows.
pub fn all() -> Vec<ShaderStencil> {
    vec![
        ShaderStencil {
            name: "stencil-output",
            start: Start::Cleared,
        },
        ShaderStencil {
            name: "stencil-output-loaded",
            start: Start::Loaded,
        },
    ]
}

/// The fixture `name` under the entry point `entry`.
fn fixture(name: &'static str, entry: &'static str) -> Fixture {
    Fixture { name, entry }
}

impl ShaderStencil {
    /// The stencil attachment of the row's drawing pass.
    fn attachment(&self, target: Handle) -> PassStencil {
        match self.start {
            Start::Cleared => PassStencil::cleared(target, CLEARED),
            // Built from the cleared attachment with the load action changed, rather than stated
            // field by field: the two rows then differ in their load action alone by construction,
            // and a field added to `PassStencil` by another family reaches both rows instead of
            // failing to compile here.
            Start::Loaded => {
                let mut stencil = PassStencil::cleared(target, CLEARED);
                stencil.load = LoadAction::Load;
                stencil
            }
        }
    }
}

impl Case for ShaderStencil {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = Vec::new();
        for (name, entry) in [(VERTEX_FIXTURE, VERTEX), (STENCIL_FIXTURE, FRAGMENT)] {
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
            ("fragment", STENCIL_FIXTURE, FRAGMENT),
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
        inputs.extend([
            Input::bytes("target", &target_spec().words()),
            // A handle the pipeline's fragment stage names never reaches the fingerprint, so a
            // stage of another library fingerprints by its entry alone; stating handle 1 here is
            // only to name the spec whose words these are.
            Input::bytes("pipeline:output", &output_pipeline(Handle(1)).words()),
            Input::bytes("pipeline:plain", &plain_pipeline().words()),
            Input::bytes("buffer:z", &Z.to_le_bytes()),
            Input::bytes("buffer:width", &width_bytes()),
            Input::bytes("buffer:first", &output_bytes(FIRST)),
            Input::bytes("buffer:third", &output_bytes(THIRD)),
            Input::bytes("reference", &REFERENCE.to_le_bytes()),
            Input::bytes("clear", &CLEARED.to_le_bytes()),
        ]);
        // The three states are the question the case asks, so each field of each face is an input.
        for (at, state) in states().iter().enumerate() {
            inputs.push(Input::bytes(format!("state:{at}"), &state_words(state)));
        }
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
        let stencil_source = fixture(STENCIL_FIXTURE, FRAGMENT)
            .loaded()
            .map_err(|why| not_read("library/stencil", why))?;
        let stencil_library = made(
            sites,
            "library/stencil",
            side.library(&stencil_source.source()),
        )?;

        let target = made(sites, "target", side.target(&target_spec()))?;
        let output = made(
            sites,
            "pipeline/output",
            side.render_pipeline(vertex_library, &output_pipeline(stencil_library)),
        )?;
        let plain = made(
            sites,
            "pipeline/plain",
            side.render_pipeline(vertex_library, &plain_pipeline()),
        )?;
        let mut held_states = Vec::with_capacity(3);
        for (at, state) in states().iter().enumerate() {
            held_states.push(made(
                sites,
                &format!("state/{at}"),
                side.depth_stencil_state(state),
            )?);
        }

        let z = made(sites, "buffer/z", side.buffer(&Z.to_le_bytes()))?;
        let width = made(sites, "buffer/width", side.buffer(&width_bytes()))?;
        let first = made(sites, "buffer/first", side.buffer(&output_bytes(FIRST)))?;
        let third = made(sites, "buffer/third", side.buffer(&output_bytes(THIRD)))?;
        let read_back = made(
            sites,
            "buffer/read-back",
            side.zeroed_buffer(WIDTH as usize),
        )?;

        // The three draws, each under its own state: the output binding `first`, the plain pipeline
        // binding nothing of its own, the output binding `third`.
        let mut steps = vec![
            RenderStep::vertex_buffer(z, 0),
            RenderStep::StencilReference(REFERENCE),
            RenderStep::fragment_buffer(width, 1),
        ];
        for (pipeline, state, bound) in [
            (output, held_states[0], Some(first)),
            (plain, held_states[1], None),
            (output, held_states[2], Some(third)),
        ] {
            steps.push(RenderStep::Pipeline(pipeline));
            steps.push(RenderStep::DepthStencilState(state));
            if let Some(buffer) = bound {
                steps.push(RenderStep::fragment_buffer(buffer, 0));
            }
            steps.push(RenderStep::triangle());
        }

        let mut work = Vec::new();
        // The loaded row's earlier pass: it clears the attachment and stores, encoding no draw, so
        // the drawing pass tests against a stencil it did not clear itself.
        if self.start == Start::Loaded {
            work.push(RenderWork::Pass(
                RenderPass::clearing(Vec::new())
                    .with_stencil(PassStencil::cleared(target, CLEARED)),
            ));
        }
        work.push(RenderWork::Pass(
            RenderPass::clearing(Vec::new())
                .with_stencil(self.attachment(target))
                .drawing(steps),
        ));
        work.push(RenderWork::ReadTexture {
            texture: target,
            into: read_back,
            offset: 0,
            row_pitch: WIDTH,
            size: [WIDTH, 1],
            plane: Plane::Whole,
            at: ReadAt::BASE,
        });

        let outcome = call(sites, "render", side.render(&work), |outcome| {
            outcome.status.clone()
        })?;
        let mut program = Node::branch("program", Vec::new()).with(Node::leaf(
            "status",
            Observed::value(outcome.status.clone()),
        ));
        for (piece, refused) in work.iter().zip(&outcome.refused) {
            if let Some(failure) = refused {
                program = program.with(Node::leaf(
                    piece.call(),
                    Observed::value(failure.recorded()),
                ));
            }
        }
        if let Some(error) = &outcome.error {
            program = program.with(Node::leaf("error", Observed::value(error.clone())));
        }
        sites.push(program);

        let bytes = call(
            sites,
            "read-back",
            side.read_buffer(read_back, 0, WIDTH as usize),
            |_| Value::Absent,
        )?;
        sites.push(Node::leaf("stencil", Observed::bytes(bytes, layout())));
        Ok(())
    }
}

/// A depth/stencil descriptor's fields as the bytes a case's input fingerprint covers: the depth
/// compare and write, then each face's compare, three operations and two masks.
fn state_words(state: &DepthStencilDescriptor) -> Vec<u8> {
    let mut bytes = state.depth_compare_function.as_raw().to_le_bytes().to_vec();
    bytes.push(u8::from(state.depth_write_enabled));
    for face in [&state.front_face_stencil, &state.back_face_stencil] {
        bytes.extend(face.stencil_compare_function.as_raw().to_le_bytes());
        bytes.extend(face.stencil_failure_operation.as_raw().to_le_bytes());
        bytes.extend(face.depth_failure_operation.as_raw().to_le_bytes());
        bytes.extend(face.depth_stencil_pass_operation.as_raw().to_le_bytes());
        bytes.extend(face.read_mask.to_le_bytes());
        bytes.extend(face.write_mask.to_le_bytes());
    }
    bytes
}

/// The fixture the counted row's vertex function comes from.
const POSITIONS_FIXTURE: &str = "cfb_sample_depth";

/// `cfb_depth_vertex`: the `float4` buffer 0 holds for the vertex, its depth included.
const POSITIONS_VERTEX: &str = "cfb_depth_vertex";

/// The side of the counted row's attachments: a draw that covers them passes 64 samples at 1x.
const SIDE: u32 = 8;

/// The overlap shape's attachment: one combined texture the pass attaches as its depth and as its
/// stencil, so the pipeline states one format for both. Separate `Depth32Float` and `Stencil8`
/// textures would be the other way to give a pass both, and the runtime refuses the pipeline of
/// two formats on every device (`RenderPipelineKind::DepthStencilFormats`), before any draw.
const DEPTH_STENCIL: PixelFormat = PixelFormat::Depth32FloatStencil8;

/// The depth the overlap shape's attachment is cleared to: both triangles lie in front of it.
const CLEARED_DEPTH: f64 = 1.0;

/// The front triangle's depth.
const FRONT_Z: f32 = 0.25;

/// The back triangle's depth: behind the front one, in front of the clear.
const BACK_Z: f32 = 0.75;

/// The byte every visibility word starts as, so a word Metal never wrote reads as itself.
const UNWRITTEN: u8 = 0xaa;

/// The bytes of one visibility word.
const WORD: usize = 8;

/// The slug of `docs/API.md`'s accepted difference that a `Boolean` result is the count of samples
/// that passed.
const BOOLEAN_COUNT: &str = "a-boolean-visibility-result-is-the-count-of-samples-that-passed";

/// The six vertices buffer 0 holds: Metal's fullscreen triangle, (-1, -1), (3, -1), (-1, 3), at
/// [`FRONT_Z`], then the same triangle at [`BACK_Z`].
fn positions() -> [[f32; 4]; 6] {
    let corners = [[-1.0, -1.0], [3.0, -1.0], [-1.0, 3.0]];
    let mut held = [[0.0; 4]; 6];
    for (triangle, z) in [FRONT_Z, BACK_Z].into_iter().enumerate() {
        for (corner, [x, y]) in corners.into_iter().enumerate() {
            held[3 * triangle + corner] = [x, y, z, 1.0];
        }
    }
    held
}

/// [`positions`] as the bytes of buffer 0.
fn position_bytes() -> Vec<u8> {
    positions()
        .iter()
        .flatten()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// The counted row's `[[stencil]]` outputs, by pixel `y * 8 + x`: `0x41` up to `0x80`, each a
/// value neither the clear ([`CLEARED`]) nor the encoder's reference ([`REFERENCE`]) states.
fn counted_outputs() -> Vec<u32> {
    (0..SIDE * SIDE).map(|pixel| 0x41 + pixel).collect()
}

/// [`counted_outputs`] as the bytes of fragment buffer 0.
fn counted_output_bytes() -> Vec<u8> {
    counted_outputs()
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect()
}

/// The row width `stx_stencil_by_pixel` reads at fragment buffer 1.
fn side_bytes() -> Vec<u8> {
    SIDE.to_le_bytes().to_vec()
}

/// What a counted shape's pass attaches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Attachment {
    /// A `Stencil8` texture as the stencil attachment, and no depth: the stencil reads back by a
    /// plain blit, as the other rows' does.
    Stencil,
    /// One [`DEPTH_STENCIL`] texture as both the depth and the stencil attachment. Its stencil is
    /// not read back: a combined texture's stencil reaches a buffer only through
    /// `MTLBlitOptionStencilFromDepthStencil`, which the runtime's side answers `Unavailable`, so
    /// reading it would hold a refusal of its own in the case on every venue.
    DepthStencil,
}

impl Attachment {
    /// The attachment's texture: a plain 8 by 8 render target.
    fn spec(self) -> TargetSpec {
        match self {
            Attachment::Stencil => TargetSpec::plain(FORMAT, [SIDE, SIDE]),
            Attachment::DepthStencil => TargetSpec::plain(DEPTH_STENCIL, [SIDE, SIDE]),
        }
    }

    /// The depth and stencil formats a pipeline drawn into the attachment states.
    fn formats(self) -> (Option<PixelFormat>, PixelFormat) {
        match self {
            Attachment::Stencil => (None, FORMAT),
            Attachment::DepthStencil => (Some(DEPTH_STENCIL), DEPTH_STENCIL),
        }
    }

    /// The name the attachment's pipelines and texture take in the case's sites and inputs.
    fn name(self) -> &'static str {
        match self {
            Attachment::Stencil => "stencil",
            Attachment::DepthStencil => "depth-stencil",
        }
    }
}

/// The layout the counted row's stencil is read under: eight rows of eight one-byte elements, so
/// a diff names the pixel.
fn counted_layout() -> ByteLayout {
    ByteLayout {
        region: Region::Texture {
            level: 0,
            slice: 0,
            aspect: Aspect::Stencil,
            sample: 0,
            origin: [0, 0, 0],
            size: [SIDE, SIDE, 1],
        },
        element: Element::U8,
        row_offset: 0,
        row_elements: SIDE,
        row_pitch: SIDE,
        rows: SIDE,
        image_pitch: SIDE * SIDE,
        images: 1,
        gaps: Gaps::Compared,
    }
}

/// A depth/stencil state of the counted row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CountedState {
    /// Both faces `Always` and `Replace`, depth `Always` and not written: the output becomes the
    /// stencil and decides no test.
    Replace,
    /// Metal's default state: every test passes and nothing is written.
    Kept,
    /// [`CountedState::Replace`]'s faces under depth `Less`, with depth writes on.
    DepthLess,
}

/// The counted row's states, in the order the case makes them.
const COUNTED_STATES: [CountedState; 3] = [
    CountedState::Replace,
    CountedState::Kept,
    CountedState::DepthLess,
];

impl CountedState {
    /// Where the state is in [`COUNTED_STATES`], and so which of the case's states it is.
    fn index(self) -> usize {
        match self {
            CountedState::Replace => 0,
            CountedState::Kept => 1,
            CountedState::DepthLess => 2,
        }
    }

    /// The descriptor the state is made from.
    fn descriptor(self) -> DepthStencilDescriptor {
        let mut descriptor = DepthStencilDescriptor::default();
        let replace = face(
            CompareFunction::Always,
            StencilOperation::Keep,
            StencilOperation::Replace,
        );
        match self {
            CountedState::Kept => {}
            CountedState::Replace => {
                descriptor.front_face_stencil = replace;
                descriptor.back_face_stencil = replace;
            }
            CountedState::DepthLess => {
                descriptor.front_face_stencil = replace;
                descriptor.back_face_stencil = replace;
                descriptor.depth_compare_function = CompareFunction::Less;
                descriptor.depth_write_enabled = true;
            }
        }
        descriptor
    }
}

/// Which pipeline a counted draw goes through.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Through {
    /// The pipeline whose fragment function writes `[[stencil]]`.
    Output,
    /// The pipeline without a fragment function.
    Plain,
}

/// The counted row's pipelines, in the order the case makes them: each draw's pipeline and the
/// attachment its pass has.
const COUNTED_PIPELINES: [(Through, Attachment); 3] = [
    (Through::Output, Attachment::Stencil),
    (Through::Plain, Attachment::Stencil),
    (Through::Output, Attachment::DepthStencil),
];

/// Where `(through, attachment)` is in [`COUNTED_PIPELINES`], or `None` for a pipeline the case
/// does not make.
fn pipeline_index(through: Through, attachment: Attachment) -> Option<usize> {
    COUNTED_PIPELINES
        .iter()
        .position(|held| *held == (through, attachment))
}

/// The site and input name of the pipeline `(through, attachment)`.
fn pipeline_name(through: Through, attachment: Attachment) -> String {
    let stage = match through {
        Through::Output => "output",
        Through::Plain => "plain",
    };
    format!("{stage}/{}", attachment.name())
}

/// The counted row's pipeline `through` over `attachment`'s formats and no colour attachment: the
/// vertex function of the positions library, and the `[[stencil]]` output of `stencil`'s, or no
/// fragment function.
fn counted_pipeline(
    through: Through,
    attachment: Attachment,
    stencil: Handle,
) -> RenderPipelineSpec<'static> {
    let fragment = match through {
        Through::Output => Some(StageFunction::of(stencil, FRAGMENT)),
        Through::Plain => None,
    };
    let (depth, stencil_format) = attachment.formats();
    RenderPipelineSpec::of(StageFunction::named(POSITIONS_VERTEX), fragment, &[])
        .depth_stencil(depth, Some(stencil_format))
}

/// One draw of a counted shape: from vertex 0, `vertices` of [`positions`], so 3 is the front
/// triangle alone and 6 both triangles in one draw.
#[derive(Clone, Copy, Debug)]
struct CountedDraw {
    through: Through,
    state: CountedState,
    vertices: u32,
}

/// One shape of the counted row: a pass of its own over `attachment` that sets `mode` at offset 0
/// and then draws `draws`.
struct CountedShape {
    /// The site the shape's answer is emitted under.
    name: &'static str,
    attachment: Attachment,
    mode: VisibilityResultMode,
    draws: &'static [CountedDraw],
}

/// The counted row's shapes, in the order it runs them.
const COUNTED_SHAPES: &[CountedShape] = &[
    // The front triangle through the output, then through the pipeline without a fragment
    // function under Metal's default state: 64 samples each, 128 in the word.
    CountedShape {
        name: "counted",
        attachment: Attachment::Stencil,
        mode: VisibilityResultMode::Counting,
        draws: &[
            CountedDraw {
                through: Through::Output,
                state: CountedState::Replace,
                vertices: 3,
            },
            CountedDraw {
                through: Through::Plain,
                state: CountedState::Kept,
                vertices: 3,
            },
        ],
    },
    // One draw of both triangles, the back one second, under depth `Less` with writes on: 64
    // where each fragment is tested against the depth the draw's earlier fragments wrote.
    CountedShape {
        name: "overlap",
        attachment: Attachment::DepthStencil,
        mode: VisibilityResultMode::Counting,
        draws: &[CountedDraw {
            through: Through::Output,
            state: CountedState::DepthLess,
            vertices: 6,
        }],
    },
    // The front triangle through the output, as a `Boolean` result.
    CountedShape {
        name: "boolean",
        attachment: Attachment::Stencil,
        mode: VisibilityResultMode::Boolean,
        draws: &[CountedDraw {
            through: Through::Output,
            state: CountedState::Replace,
            vertices: 3,
        }],
    },
];

/// The handles one counted shape's pass names: the case's pipelines, states and buffers, and the
/// shape's own attachment and visibility buffer.
#[derive(Clone, Copy)]
struct CountedHandles {
    pipelines: [Handle; 3],
    states: [Handle; 3],
    positions: Handle,
    side: Handle,
    outputs: Handle,
    target: Handle,
    visibility: Handle,
}

impl CountedHandles {
    /// Handles for the input fingerprint, which keys nothing of a handle.
    fn fingerprint() -> Self {
        let any = Handle(0);
        Self {
            pipelines: [any; 3],
            states: [any; 3],
            positions: any,
            side: any,
            outputs: any,
            target: any,
            visibility: any,
        }
    }
}

/// The pass of `shape`: its attachment cleared, the encoder's reference set, the buffers bound,
/// the mode set at offset 0, then each draw under its pipeline and state.
///
/// One function, read by the run and by the input fingerprint, so the pass a recording was keyed
/// by is the pass the run encodes. A draw through a pipeline the case does not make is an error
/// here, which the bookkeeping test holds no shape to.
fn counted_pass(shape: &CountedShape, held: &CountedHandles) -> Result<RenderPass, String> {
    let mut steps = vec![
        RenderStep::vertex_buffer(held.positions, 0),
        RenderStep::StencilReference(REFERENCE),
        RenderStep::fragment_buffer(held.outputs, 0),
        RenderStep::fragment_buffer(held.side, 1),
        RenderStep::VisibilityResultMode {
            mode: shape.mode,
            offset: 0,
        },
    ];
    for draw in shape.draws {
        let CountedDraw {
            through,
            state,
            vertices,
        } = *draw;
        let pipeline = pipeline_index(through, shape.attachment).ok_or_else(|| {
            format!(
                "{}: no pipeline {}",
                shape.name,
                pipeline_name(through, shape.attachment)
            )
        })?;
        steps.push(RenderStep::Pipeline(held.pipelines[pipeline]));
        steps.push(RenderStep::DepthStencilState(held.states[state.index()]));
        steps.push(RenderStep::Draw {
            primitive: PrimitiveType::Triangle,
            first: 0,
            count: vertices,
            instances: 1,
        });
    }
    let stencil = PassStencil::cleared(held.target, CLEARED);
    let pass = match shape.attachment {
        Attachment::Stencil => RenderPass::clearing(Vec::new()).with_stencil(stencil),
        Attachment::DepthStencil => RenderPass::clearing(Vec::new())
            .with_depth(PassDepth::cleared(held.target, CLEARED_DEPTH))
            .with_stencil(stencil),
    };
    Ok(pass.counting_into(held.visibility).drawing(steps))
}

/// The bytes a shape's input fingerprint covers beside its pass's own words: its attachment, its
/// mode, and each draw's pipeline, state and vertex count, which the pass's words name only by the
/// call.
///
/// [`CountedShape`] and [`CountedDraw`] are this module's own types and are destructured with no
/// `..`, so a field added to either is a compile error here rather than a field the key misses.
fn counted_shape_words(shape: &CountedShape) -> Vec<u8> {
    let CountedShape {
        name: _,
        attachment,
        mode,
        draws,
    } = shape;
    let mut bytes = attachment.spec().words();
    bytes.extend(b"setVisibilityResultModeOffset");
    bytes.extend(mode.raw().to_le_bytes());
    for draw in *draws {
        let CountedDraw {
            through,
            state,
            vertices,
        } = draw;
        bytes.extend(pipeline_name(*through, *attachment).as_bytes());
        bytes.extend((state.index() as u32).to_le_bytes());
        bytes.extend(vertices.to_le_bytes());
    }
    bytes
}

/// `stencil-output-counted`: what a pass's visibility result counts of a draw whose fragment
/// function writes `[[stencil]]` (the module's counted row).
pub struct StencilOutputCounted;

/// The counted row.
pub fn counted() -> StencilOutputCounted {
    StencilOutputCounted
}

impl Case for StencilOutputCounted {
    fn name(&self) -> &'static str {
        "stencil-output-counted"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    /// The `Boolean` shape's word compares as zero or nonzero alone (`BOOLEAN_COUNT`). The case
    /// declares `stencil-output-overlap` ([`Degradation::StencilOutputOverlap`]): a device without
    /// `VK_EXT_shader_stencil_export` draws a `[[stencil]]` draw once per stencil bit and announces
    /// that note for the pipeline, as the RTX 2080, 3090 and 5080 do, their values Metal's. A
    /// declaration loosens the notices site alone; on a device with the extension it fires nowhere
    /// and is counted unfired.
    fn allowances(&self) -> Vec<Allowance> {
        let mut allowances: Vec<Allowance> = COUNTED_SHAPES
            .iter()
            .filter(|shape| shape.mode == VisibilityResultMode::Boolean)
            .map(|shape| {
                Allowance::new(
                    format!("case/{}/words/0", shape.name),
                    Loosening::Nonzero,
                    Justification::AcceptedDifference(BOOLEAN_COUNT.to_owned()),
                )
            })
            .collect();
        allowances.push(crate::replay::notice_allowance(
            Degradation::StencilOutputOverlap.code(),
        ));
        allowances
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = Vec::new();
        for (name, entry) in [
            (POSITIONS_FIXTURE, POSITIONS_VERTEX),
            (STENCIL_FIXTURE, FRAGMENT),
        ] {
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
            ("vertex", POSITIONS_FIXTURE, POSITIONS_VERTEX),
            ("fragment", STENCIL_FIXTURE, FRAGMENT),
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
        // A handle the pipeline's fragment stage names never reaches the fingerprint, as the other
        // rows' key says.
        for (through, attachment) in COUNTED_PIPELINES {
            inputs.push(Input::bytes(
                format!("pipeline:{}", pipeline_name(through, attachment)),
                &counted_pipeline(through, attachment, Handle(1)).words(),
            ));
        }
        inputs.extend([
            Input::bytes("buffer:positions", &position_bytes()),
            Input::bytes("buffer:width", &side_bytes()),
            Input::bytes("buffer:outputs", &counted_output_bytes()),
            Input::bytes("buffer:visibility", &[UNWRITTEN; WORD]),
        ]);
        for state in COUNTED_STATES {
            inputs.push(Input::bytes(
                format!("state:{}", state.index()),
                &state_words(&state.descriptor()),
            ));
        }
        let held = CountedHandles::fingerprint();
        for shape in COUNTED_SHAPES {
            inputs.push(Input::bytes(
                format!("shape:{}", shape.name),
                &counted_shape_words(shape),
            ));
            inputs.push(Input::bytes(
                format!("pass:{}", shape.name),
                &counted_pass(shape, &held)?.words(),
            ));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let not_read = |at: &str, why: String| Abort {
            at: at.to_owned(),
            failure: Failure::named("FixtureNotRead", why),
        };
        let vertex_source = fixture(POSITIONS_FIXTURE, POSITIONS_VERTEX)
            .loaded()
            .map_err(|why| not_read("library/vertex", why))?;
        let vertex_library = made(
            sites,
            "library/vertex",
            side.library(&vertex_source.source()),
        )?;
        let stencil_source = fixture(STENCIL_FIXTURE, FRAGMENT)
            .loaded()
            .map_err(|why| not_read("library/stencil", why))?;
        let stencil_library = made(
            sites,
            "library/stencil",
            side.library(&stencil_source.source()),
        )?;
        let mut pipelines = [Handle(0); 3];
        for (at, (through, attachment)) in COUNTED_PIPELINES.into_iter().enumerate() {
            pipelines[at] = made(
                sites,
                &format!("pipeline/{}", pipeline_name(through, attachment)),
                side.render_pipeline(
                    vertex_library,
                    &counted_pipeline(through, attachment, stencil_library),
                ),
            )?;
        }
        let mut states = [Handle(0); 3];
        for state in COUNTED_STATES {
            states[state.index()] = made(
                sites,
                &format!("state/{}", state.index()),
                side.depth_stencil_state(&state.descriptor()),
            )?;
        }
        let positions = made(sites, "buffer/positions", side.buffer(&position_bytes()))?;
        let width = made(sites, "buffer/width", side.buffer(&side_bytes()))?;
        let outputs = made(
            sites,
            "buffer/outputs",
            side.buffer(&counted_output_bytes()),
        )?;

        let stencil_bytes = (SIDE * SIDE) as usize;
        for shape in COUNTED_SHAPES {
            let at = shape.name;
            let stop = |at: String, failure: Failure| Abort { at, failure };
            let target = made(
                sites,
                &format!("{at}/{}-target", shape.attachment.name()),
                side.target(&shape.attachment.spec()),
            )?;
            let visibility = made(
                sites,
                &format!("{at}/visibility"),
                side.buffer(&[UNWRITTEN; WORD]),
            )?;
            let held = CountedHandles {
                pipelines,
                states,
                positions,
                side: width,
                outputs,
                target,
                visibility,
            };
            let pass = counted_pass(shape, &held)
                .map_err(|why| stop(format!("{at}/pass"), Failure::named("NoPipeline", why)))?;
            let mut work = vec![RenderWork::Pass(pass)];
            // Only a `Stencil8` attachment's stencil is read back (`Attachment::DepthStencil`
            // says why).
            let read_back = match shape.attachment {
                Attachment::Stencil => {
                    let read_back = made(
                        sites,
                        &format!("{at}/read-back"),
                        side.zeroed_buffer(stencil_bytes),
                    )?;
                    work.push(RenderWork::ReadTexture {
                        texture: target,
                        into: read_back,
                        offset: 0,
                        row_pitch: SIDE,
                        size: [SIDE, SIDE],
                        plane: Plane::Whole,
                        at: ReadAt::BASE,
                    });
                    Some(read_back)
                }
                Attachment::DepthStencil => None,
            };
            let outcome = side
                .render(&work)
                .map_err(|failure| stop(format!("{at}/render"), failure))?;
            // Each piece's answer, as the visibility family states its passes': `Ok` where it was
            // encoded, the typed refusal where it was not, so a refusal is read at its own site.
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
            let mut node = Node::branch(at, Vec::new()).with(calls);
            if let Some((piece, failure)) = outcome
                .refused
                .iter()
                .enumerate()
                .find_map(|(piece, refused)| refused.as_ref().map(|f| (piece, f)))
            {
                sites.push(node);
                return Err(stop(format!("{at}/calls/{piece}-render"), failure.clone()));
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
                "words",
                Observed::bytes(
                    side.read_buffer(visibility, 0, WORD)
                        .map_err(|failure| stop(format!("{at}/words"), failure))?,
                    ByteLayout::buffer(0, WORD as u64, Element::U64),
                ),
            ));
            if let Some(read_back) = read_back {
                node = node.with(Node::leaf(
                    "stencil",
                    Observed::bytes(
                        side.read_buffer(read_back, 0, stencil_bytes)
                            .map_err(|failure| stop(format!("{at}/stencil"), failure))?,
                        counted_layout(),
                    ),
                ));
            }
            sites.push(node);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// Metal's stencil after the three draws, by pixel, as measured on an **M4** with macOS
    /// 27.0.1: a cross-check of the rule below and never a stand-in for the recording.
    const M4_STENCIL: [u8; 4] = [0x01, 0xa1, 0x00, 0x01];

    /// Metal's stencil rule for one pixel under one face: the reference and the stored value are
    /// compared under the read mask, the failure or pass operation gives the new value, and only
    /// the write mask's bits of it are stored.
    fn stencil_step(stored: u8, reference: u8, face: &StencilDescriptor) -> u8 {
        let read = face.read_mask as u8;
        let passed = match face.stencil_compare_function {
            CompareFunction::Never => false,
            CompareFunction::Always => true,
            CompareFunction::Equal => (reference & read) == (stored & read),
            CompareFunction::NotEqual => (reference & read) != (stored & read),
            CompareFunction::Less => (reference & read) < (stored & read),
            CompareFunction::LessEqual => (reference & read) <= (stored & read),
            CompareFunction::Greater => (reference & read) > (stored & read),
            CompareFunction::GreaterEqual => (reference & read) >= (stored & read),
            // The rule is stated for every compare function Metal has; a variant added to the
            // enum is a question this helper has not been told the answer to, and saying so is
            // better than guessing one.
            other => panic!("no stencil rule stated for {other:?}"),
        };
        let operation = match passed {
            true => face.depth_stencil_pass_operation,
            false => face.stencil_failure_operation,
        };
        let computed = match operation {
            StencilOperation::Keep => return stored,
            StencilOperation::Zero => 0,
            StencilOperation::Replace => reference,
            StencilOperation::IncrementClamp => stored.saturating_add(1),
            StencilOperation::DecrementClamp => stored.saturating_sub(1),
            StencilOperation::Invert => !stored,
            StencilOperation::IncrementWrap => stored.wrapping_add(1),
            StencilOperation::DecrementWrap => stored.wrapping_sub(1),
            other => panic!("no stencil rule stated for {other:?}"),
        };
        let write = face.write_mask as u8;
        (stored & !write) | (computed & write)
    }

    /// What Metal's rules give for the pass, by pixel, where the fullscreen triangle takes
    /// `back`'s face: the clear, then each draw's reference under its state's face. Draw 2 carries
    /// no `[[stencil]]` output, so its reference is the encoder's.
    fn by_the_rule(back: bool) -> [u8; 4] {
        let states = states();
        let mut stencil = [CLEARED as u8; 4];
        for (at, outputs) in [(0usize, Some(FIRST)), (1, None), (2, Some(THIRD))] {
            let state = &states[at];
            let face = match back {
                true => &state.back_face_stencil,
                false => &state.front_face_stencil,
            };
            for (pixel, value) in stencil.iter_mut().enumerate() {
                let reference = match outputs {
                    Some(outputs) => outputs[pixel] as u8,
                    None => REFERENCE as u8,
                };
                *value = stencil_step(*value, reference, face);
            }
        }
        stencil
    }

    /// Metal's rules, applied to the three draws with the triangle back-facing, give exactly the
    /// bytes measured on Metal on an Apple M4. That is the case's expectation earning its place:
    /// the table is not copied into the case, it is derived, and the derivation agrees with the
    /// measurement.
    #[test]
    fn metal_rule() {
        assert_eq!(by_the_rule(true), M4_STENCIL);
    }

    /// The two faces are genuinely different questions: had the triangle been front-facing, draw 3
    /// would have kept draw 2's stencil, which differs from Metal's answer in every pixel. So the
    /// recorded bytes tell the winding apart rather than passing either way.
    #[test]
    fn the_front_face_would_answer_otherwise() {
        let front = by_the_rule(false);
        assert_eq!(front, [0x11, 0x51, 0x40, 0x41]);
        for pixel in 0..4 {
            assert_ne!(
                front[pixel], M4_STENCIL[pixel],
                "pixel {pixel} answers the same either way"
            );
        }
    }

    /// The encoder's reference is not what any draw's answer uses: replacing every output with it
    /// gives other bytes, so a device that ignored the `[[stencil]]` output and used
    /// `setStencilReferenceValue:` is a divergence the recording catches.
    #[test]
    fn the_encoders_reference_would_answer_otherwise() {
        let states = states();
        let mut stencil = [CLEARED as u8; 4];
        for state in &states {
            for value in stencil.iter_mut() {
                *value = stencil_step(*value, REFERENCE as u8, &state.back_face_stencil);
            }
        }
        assert_ne!(stencil, M4_STENCIL);
    }

    /// The case's bookkeeping holds: two rows of distinct names, the layout covers the four
    /// stencil bytes exactly, and the three states are three different states.
    #[test]
    fn the_cases_bookkeeping_holds() {
        let rows = all();
        assert_eq!(rows.len(), 2);
        let names: BTreeSet<&str> = rows.iter().map(|row| row.name).collect();
        assert_eq!(names.len(), rows.len());
        let layout = layout();
        assert_eq!(
            layout.rows * layout.row_elements * layout.element.size(),
            WIDTH
        );
        let states = states();
        let words: BTreeSet<Vec<u8>> = states.iter().map(state_words).collect();
        assert_eq!(words.len(), states.len());
    }

    /// The two rows ask different questions of the same pass: the cleared row's attachment loads
    /// by `Clear` and the loaded row's by `Load`, so their input fingerprints differ.
    #[test]
    fn the_rows_attachments_differ() {
        let rows = all();
        let target = Handle(0);
        let cleared = rows[0].attachment(target);
        let loaded = rows[1].attachment(target);
        assert_eq!(cleared.load, LoadAction::Clear);
        assert_eq!(loaded.load, LoadAction::Load);
        assert_ne!(cleared.words(), loaded.words());
    }

    /// The counted row's outputs are 64 distinct 8-bit values, none of them the clear or the
    /// encoder's reference, so the stencil read back names the output wherever it landed and a
    /// device that used the reference or kept the clear is told apart in every pixel.
    #[test]
    fn the_counted_outputs_name_themselves() {
        let outputs = counted_outputs();
        assert_eq!(outputs.len(), (SIDE * SIDE) as usize);
        let distinct: BTreeSet<u32> = outputs.iter().copied().collect();
        assert_eq!(distinct.len(), outputs.len());
        for output in &outputs {
            assert!(*output <= 0xff, "{output:#x} is wider than the stencil");
            assert_ne!(*output, CLEARED);
            assert_ne!(*output, REFERENCE);
        }
        let layout = counted_layout();
        assert_eq!(
            layout.rows * layout.row_elements * layout.element.size(),
            SIDE * SIDE
        );
    }

    /// The overlap shape is the question it claims: one draw of both triangles, the front one
    /// first, the back one behind it and both in front of the cleared depth, under a state that
    /// writes depth and passes where the depth is less. So 64 is what testing each fragment
    /// against the draw's earlier fragments gives, and 128 what testing them apart would.
    #[test]
    fn the_overlap_shape_puts_the_back_triangle_second() {
        let held = positions();
        assert!(held[..3].iter().all(|vertex| vertex[2] == FRONT_Z));
        assert!(held[3..].iter().all(|vertex| vertex[2] == BACK_Z));
        assert!(held[0][2] < held[3][2]);
        assert!(f64::from(held[3][2]) < CLEARED_DEPTH);
        // The two triangles cover the same pixels: the same corners, only the depth differs.
        for corner in 0..3 {
            assert_eq!(held[corner][..2], held[3 + corner][..2]);
        }
        let overlap = COUNTED_SHAPES
            .iter()
            .find(|shape| shape.name == "overlap")
            .expect("the overlap shape");
        assert_eq!(overlap.mode, VisibilityResultMode::Counting);
        // One texture holds the depth and the stencil, so the pipeline states one format for both.
        assert_eq!(overlap.attachment, Attachment::DepthStencil);
        assert_eq!(
            overlap.attachment.formats(),
            (Some(DEPTH_STENCIL), DEPTH_STENCIL)
        );
        assert_eq!(overlap.draws.len(), 1);
        assert_eq!(overlap.draws[0].vertices, 6);
        let state = overlap.draws[0].state.descriptor();
        assert_eq!(state.depth_compare_function, CompareFunction::Less);
        assert!(state.depth_write_enabled);
    }

    /// Every output draw of the counted row is under both faces `Always` and `Replace`, so the
    /// output decides no test; the plain draw keeps the stencil; every draw's pipeline is one the
    /// case makes, over its own pass's attachment, and no pipeline states two formats; and the
    /// three states, pipelines, shapes and passes are each different inputs.
    #[test]
    fn the_counted_rows_bookkeeping_holds() {
        for shape in COUNTED_SHAPES {
            for draw in shape.draws {
                assert!(
                    pipeline_index(draw.through, shape.attachment).is_some(),
                    "{}: no pipeline {}",
                    shape.name,
                    pipeline_name(draw.through, shape.attachment)
                );
                let state = draw.state.descriptor();
                for face in [&state.front_face_stencil, &state.back_face_stencil] {
                    let pass = face.depth_stencil_pass_operation;
                    assert_eq!(face.stencil_compare_function, CompareFunction::Always);
                    match draw.through {
                        Through::Output => assert_eq!(pass, StencilOperation::Replace),
                        Through::Plain => assert_eq!(pass, StencilOperation::Keep),
                    }
                }
            }
        }
        let names: BTreeSet<&str> = COUNTED_SHAPES.iter().map(|shape| shape.name).collect();
        assert_eq!(names.len(), COUNTED_SHAPES.len());
        let states: BTreeSet<Vec<u8>> = COUNTED_STATES
            .iter()
            .map(|state| state_words(&state.descriptor()))
            .collect();
        assert_eq!(states.len(), COUNTED_STATES.len());
        for (at, state) in COUNTED_STATES.iter().enumerate() {
            assert_eq!(state.index(), at);
        }
        let mut pipelines = BTreeSet::new();
        for (through, attachment) in COUNTED_PIPELINES {
            let spec = counted_pipeline(through, attachment, Handle(1));
            if let Some(depth) = spec.depth_format {
                assert_eq!(Some(depth), spec.stencil_format);
            }
            pipelines.insert(spec.words());
        }
        assert_eq!(pipelines.len(), COUNTED_PIPELINES.len());
        let held = CountedHandles::fingerprint();
        let keys: BTreeSet<(Vec<u8>, Vec<u8>)> = COUNTED_SHAPES
            .iter()
            .map(|shape| {
                let pass = counted_pass(shape, &held).expect("every draw's pipeline is made");
                (counted_shape_words(shape), pass.words())
            })
            .collect();
        assert_eq!(keys.len(), COUNTED_SHAPES.len());
        // The `Boolean` shape's word alone is loosened, and only to zero or nonzero; the one other
        // allowance is the stencil-output-overlap declaration, which loosens the notices site alone.
        let allowances = counted().allowances();
        assert_eq!(allowances.len(), 2);
        assert_eq!(allowances[0].loosening, Loosening::Nonzero);
        assert_eq!(
            allowances[1],
            crate::replay::notice_allowance(Degradation::StencilOutputOverlap.code())
        );
    }
}
