//! `a-stencil-written-among-counted-draws`: draws whose fragment function writes `[[stencil]]`
//! among others of the same visibility result: after a draw of none, before one, two in a row, and
//! while no result counts. Each is of two rectangles, the second behind the first where they
//! overlap, under a depth test that writes. The counts, the stencil, the depth and a colour that
//! adds one a fragment are read back.
//!
//! `a-target-of-no-read-usage-read`: a texture of render target usage alone read by a
//! dispatch and by two draws of a pass, rendered into again and read once more, in one command
//! buffer, and by two dispatches of one encoder in the next. Metal's validation layer refuses the binding; without it Metal reads the texels.
//!
//! # Why this family is safe
//!
//! Targets of 8 by 8 texels, each read inside, in whole command buffers waited for.

use crate::case::Handle;
use crate::compute_pass::ComputeStep;
use crate::degradation::Degradation;
use crate::render::{
    Blend, ColorState, Dispatch, PassColor, PassDepth, PassStencil, Plane, ReadAt, RenderPass,
    RenderPipelineSpec, RenderStep, RenderWork, ScissorBox, TargetSpec,
};
use crate::scene::{Bench, Scene};
use crate::transcript::Element;
use crate::values::VisibilityResultMode;
use metal2vulkan::metal::state::{DepthStencilDescriptor, StencilDescriptor};
use metal2vulkan::metal::{
    BlendFactor, CompareFunction, PixelFormat, PrimitiveType, StencilOperation,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("a-stencil-written-among-counted-draws", counted)
            .announcing(&[Degradation::StencilOutputOverlap]),
        Scene::new("a-target-of-no-read-usage-read", unasked),
    ]
}

const FIXTURE: &str = "shader_programs/stencils_and_reads";
const SIZE: [u32; 2] = [8, 8];
const ADDED: PixelFormat = PixelFormat::RGBA16Float;
const DEPTH: PixelFormat = PixelFormat::Depth32FloatStencil8;

/// Rectangles, each its corners and its depth: the left three quarters at a half, the right three
/// quarters behind it, the whole at a quarter.
#[rustfmt::skip]
const BOXES: [f32; 24] = [
    -1.0, -1.0, 0.5, 1.0,  0.5, 0.0, 0.0, 0.0,
    -0.5, -1.0, 1.0, 1.0,  0.75, 0.0, 0.0, 0.0,
    -1.0, -1.0, 1.0, 1.0,  0.25, 0.0, 0.0, 0.0,
];

/// `count` rectangles of the vertex buffer bound, from its `first`.
fn boxes(buffer: Handle, first: u64, count: u32) -> [RenderStep; 2] {
    let draw = RenderStep::Draw {
        primitive: PrimitiveType::TriangleStrip,
        first: 0,
        count: 4,
        instances: count,
    };
    let at = RenderStep::VertexBuffer {
        buffer,
        offset: 32 * first,
        index: 0,
    };
    [at, draw]
}

fn counted(b: &mut Bench<'_>) {
    #[derive(Clone, Copy)]
    enum Drawn {
        /// The two rectangles that overlap, their fragments writing a stencil.
        Stencils,
        /// The same, with a colour alone.
        Plain,
        /// The rectangle before both, writing a stencil.
        Nearer,
    }
    use Drawn::{Nearer, Plain, Stencils};
    /// A visibility result's offset, and the draws that count in it.
    type Counted = (u64, &'static [Drawn]);
    let rows: [(&str, &[Counted]); 5] = [
        ("after-a-plain-draw", &[(0, &[Plain, Nearer])]),
        ("before-a-plain-draw", &[(0, &[Stencils, Plain])]),
        ("twice", &[(0, &[Stencils, Nearer])]),
        (
            "between-plain-draws",
            &[(0, &[Plain, Stencils, Nearer, Plain])],
        ),
        (
            "of-two-results",
            &[(0, &[Plain, Stencils]), (8, &[Nearer, Plain])],
        ),
    ];
    let mut face = StencilDescriptor::default();
    face.depth_stencil_pass_operation = StencilOperation::Replace;
    let mut tests = DepthStencilDescriptor::default();
    tests.depth_write_enabled = true;
    (tests.front_face_stencil, tests.back_face_stencil) = (face, face);
    for (name, results) in rows {
        for (compared, compare) in [
            ("less", CompareFunction::Less),
            ("always", CompareFunction::Always),
        ] {
            b.row(&format!("{name}/{compared}"), |b| {
                let one = Blend::added(BlendFactor::One, BlendFactor::One);
                let colors = [Some(ColorState::new(ADDED).blended(one))];
                let mut made = Vec::new();
                for fragment in ["sr_stencil", "sr_plain"] {
                    let spec = RenderPipelineSpec::new("sr_box", fragment, &colors);
                    let spec = spec.depth_stencil(Some(DEPTH), Some(DEPTH));
                    made.push(b.pipeline(FIXTURE, &spec)?);
                }
                tests.depth_compare_function = compare;
                let state = b.depth_state(&tests)?;
                let color = b.target(&TargetSpec::read(ADDED, SIZE))?;
                let depth = b.target(&TargetSpec::read(DEPTH, SIZE))?;
                let counts = b.words(&[7; 4])?;
                let corners = b.floats(&BOXES)?;
                let mut steps = vec![
                    RenderStep::DepthStencilState(state),
                    RenderStep::StencilReference(9),
                ];
                for (offset, draws) in results {
                    steps.push(RenderStep::VisibilityResultMode {
                        mode: VisibilityResultMode::Counting,
                        offset: *offset,
                    });
                    for drawn in *draws {
                        let (pipeline, first, count) = match drawn {
                            Stencils => (made[0], 0, 2),
                            Plain => (made[1], 0, 2),
                            Nearer => (made[0], 2, 1),
                        };
                        steps.push(RenderStep::Pipeline(pipeline));
                        steps.extend(boxes(corners, first, count));
                    }
                }
                let pass = RenderPass::clearing(vec![PassColor::cleared(color, [0.0; 4])])
                    .with_depth(PassDepth::cleared(depth, 1.0))
                    .with_stencil(PassStencil::cleared(depth, 0))
                    .counting_into(counts)
                    .drawing(steps);
                b.render(&[RenderWork::Pass(pass)])?;
                let read = b.read(counts, 16)?;
                b.shows("counts", read, Element::U32, 2);
                b.shows_texels("colour", color, SIZE, Element::F16, 4)?;
                for (plane, name, element) in [
                    (Plane::Depth, "depth", Element::F32),
                    (Plane::Stencil, "stencil", Element::U8),
                ] {
                    let texels = b.texels_at(depth, (ReadAt::BASE, plane), SIZE, element, 1)?;
                    b.shows(name, texels, element, SIZE[0]);
                }
                Ok(())
            });
        }
    }
}

fn unasked(b: &mut Bench<'_>) {
    for (name, format) in [
        ("rgba8unorm", PixelFormat::RGBA8Unorm),
        ("bgra8unorm-srgb", PixelFormat::BGRA8UnormSRGB),
        ("rgba16float", PixelFormat::RGBA16Float),
    ] {
        b.row(name, |b| {
            const TEXELS: u64 = 8 * 8 * 16;
            let source = b.target(&TargetSpec::plain(format, SIZE))?;
            let shown = b.target(&TargetSpec::read(PixelFormat::RGBA32Float, SIZE))?;
            let colors = [Some(ColorState::new(format))];
            let plain = RenderPipelineSpec::new("sr_box", "sr_plain", &colors);
            let plain = b.pipeline(FIXTURE, &plain)?;
            let colors = [Some(ColorState::new(PixelFormat::RGBA32Float))];
            let copy = RenderPipelineSpec::new("sr_box", "sr_copy", &colors);
            let copy = b.pipeline(FIXTURE, &copy)?;
            let kernel = b.kernel(FIXTURE, "sr_read")?;
            let corners = b.floats(&BOXES)?;
            let scales = [b.floats(&[1.0])?, b.floats(&[4.0])?];
            let out = b.zeroed(4 * TEXELS as usize)?;
            let read = |turn: u64, scale: Handle| {
                RenderWork::Dispatch(Dispatch {
                    pipeline: kernel,
                    buffers: vec![(out, turn * TEXELS), (scale, 0)],
                    textures: vec![source],
                    grid: [SIZE[0], SIZE[1], 1],
                    threads: [8, 8, 1],
                })
            };
            let onto = |color: PassColor, first: u64| {
                let mut steps = vec![RenderStep::Pipeline(plain)];
                steps.extend(boxes(corners, first, 1));
                RenderWork::Pass(RenderPass::clearing(vec![color]).drawing(steps))
            };
            let mut sampled = vec![
                RenderStep::Pipeline(copy),
                RenderStep::FragmentTexture {
                    texture: source,
                    index: 0,
                },
            ];
            for x in [0, 4] {
                sampled.push(RenderStep::Scissor(ScissorBox::new(x, 0, 4, 8)));
                sampled.extend(boxes(corners, 2, 1));
            }
            let shows = PassColor::cleared(shown, [9.0; 4]);
            b.render(&[
                onto(PassColor::cleared(source, [0.25, 0.5, 0.75, 1.0]), 0),
                read(0, scales[0]),
                RenderWork::Pass(RenderPass::clearing(vec![shows]).drawing(sampled)),
                onto(PassColor::loaded(source), 1),
                read(1, scales[1]),
            ])?;
            let mut again = vec![
                ComputeStep::Pipeline(kernel),
                ComputeStep::Texture {
                    texture: source,
                    index: 0,
                },
            ];
            for (turn, scale) in (2u64..).zip(scales) {
                for (index, (buffer, offset)) in (0..).zip([(out, turn * TEXELS), (scale, 0)]) {
                    again.push(ComputeStep::Buffer {
                        buffer,
                        offset,
                        index,
                    });
                }
                again.push(ComputeStep::DispatchThreads {
                    grid: [SIZE[0], SIZE[1], 1],
                    threads: [8, 8, 1],
                });
            }
            b.compute(&again)?;
            let read = b.read(out, 4 * TEXELS as usize)?;
            b.shows("by-the-kernel", read, Element::F32, 4 * SIZE[0]);
            b.shows_texels("by-the-draws", shown, SIZE, Element::F32, 4)
        });
    }
}
