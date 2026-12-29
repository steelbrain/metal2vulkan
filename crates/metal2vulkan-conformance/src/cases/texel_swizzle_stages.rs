//! What each stage reads of a texture buffer made with a swizzle, at a texture slot and through an
//! argument buffer, while others that have none are read beside it.
//!
//! A texture buffer's resource ID is all a function knows of one it finds in an argument buffer, so
//! a runtime that keeps the swizzle elsewhere can lose it, or apply one to the texture buffer beside
//! it. The owned fixture `texel_swizzle_stages` reads two texture buffers in every stage, one at
//! texture slot 0 and one that the argument buffer at buffer slot 0 holds:
//!
//! | case | stages |
//! |---|---|
//! | [`HANDLES`] | a kernel; a vertex and a fragment function |
//! | [`MESH`] | an object, a mesh and a fragment function |
//!
//! | row | at the slot | in the argument buffer |
//! |---|---|---|
//! | `alone` | plain | plain |
//! | `beside-a-swizzled-one` | plain | plain |
//! | `held` | plain | `bgr1` |
//! | `bound` | `01ar` | plain |
//! | `held-and-bound` | `01ar` | `bgr1` |
//! | `plain-again` | plain | plain |
//!
//! The first row runs before any texture buffer with a swizzle is made; the second makes one that
//! nothing reads.
//!
//! # Why this family is safe
//!
//! Every texture buffer lies over a buffer of its texels. A read past its width is one Metal defines:
//! zero, and alpha 1 where the format has none (Metal Shading Language Specification, 6.13, Texture
//! Functions). Each is declared to the encoder that reaches it through the argument buffer, a draw is one
//! triangle, and no fixture loops.

use crate::case::{Abort, ArgumentSlot, Case, Handle};
use crate::compute_pass::{ComputeStep, PassResource, USAGE_READ};
use crate::render::{
    ColorState, MeshPipelineSpec, PassColor, RenderPass, RenderPipelineSpec, RenderStep,
    RenderWork, StageFunction, StepResource, TargetSpec,
};
use crate::scene::{Bench, Scene};
use crate::texture::TextureRequest;
use crate::transcript::Element;
use metal2vulkan::metal::{PixelFormat, ResourceUsage, TextureSwizzle, TextureSwizzleChannels};

/// The cases' names.
pub const HANDLES: &str = "texel-swizzles-handles";
pub const MESH: &str = "texel-swizzles-mesh";

/// Every case.
pub fn all() -> Vec<Box<dyn Case>> {
    vec![
        Box::new(Scene::new(HANDLES, handles)),
        Box::new(Scene::new(MESH, mesh)),
    ]
}

const FIXTURE: &str = "texel_swizzle_stages";
/// The texels of each texture buffer, and the threads and the target's rows, which read past them.
const TEXELS: u32 = 4;
const READS: u32 = 6;

/// The swizzle of a texture buffer an argument buffer holds.
const HELD: TextureSwizzleChannels = TextureSwizzleChannels {
    red: TextureSwizzle::Blue,
    green: TextureSwizzle::Green,
    blue: TextureSwizzle::Red,
    alpha: TextureSwizzle::One,
};

/// A texture buffer of [`TEXELS`] texels, texel `i` holding `(first + i, 10 + i, 20 + i, 30 + i)`,
/// read through `swizzle`.
fn texels(b: &mut Bench<'_>, first: f32, swizzle: TextureSwizzleChannels) -> Result<Handle, Abort> {
    let values: Vec<f32> = (0..TEXELS)
        .flat_map(|i| [first, 10.0, 20.0, 30.0].map(|channel| channel + i as f32))
        .collect();
    let buffer = b.floats(&values)?;
    let format = PixelFormat::RGBA32Float.as_raw();
    let bytes = u64::from(TEXELS) * 16;
    b.texture(&TextureRequest::texel_buffer(format, TEXELS, buffer, 0, bytes).swizzled(swizzle))
}

/// Puts each row's texture buffers, the one at the slot and the one in the argument buffer, to
/// `read`.
fn rows(b: &mut Bench<'_>, read: impl Fn(&mut Bench<'_>, Handle, Handle) -> Result<(), Abort>) {
    use TextureSwizzle::{Alpha, One, Red, Zero};
    let (plain, held) = (TextureSwizzleChannels::DEFAULT, HELD);
    let bound = TextureSwizzleChannels::new(Zero, One, Alpha, Red);
    for (row, at_the_slot, in_the_arguments, beside) in [
        ("alone", plain, plain, None),
        ("beside-a-swizzled-one", plain, plain, Some(held)),
        ("held", plain, held, None),
        ("bound", bound, plain, None),
        ("held-and-bound", bound, held, None),
        ("plain-again", plain, plain, None),
    ] {
        b.row(row, |b| {
            let slot = texels(b, 1.0, at_the_slot)?;
            let argument = texels(b, 5.0, in_the_arguments)?;
            if let Some(swizzle) = beside {
                texels(b, 9.0, swizzle)?;
            }
            read(b, slot, argument)
        });
    }
}

fn handles(b: &mut Bench<'_>) {
    rows(b, |b, bound, held| {
        let args = b.arguments(&[ArgumentSlot::Texture(held)])?;
        let pipeline = b.kernel(FIXTURE, "tss_kernel")?;
        let length = 32 * READS as usize;
        let out = b.zeroed(length)?;
        let buffer = |buffer, index| ComputeStep::Buffer {
            buffer,
            offset: 0,
            index,
        };
        b.compute(&[
            ComputeStep::UseResource {
                resource: PassResource::Texture(held),
                usage: USAGE_READ,
            },
            ComputeStep::Pipeline(pipeline),
            buffer(args, 0),
            buffer(out, 1),
            ComputeStep::Texture {
                texture: bound,
                index: 0,
            },
            ComputeStep::DispatchThreads {
                grid: [READS, 1, 1],
                threads: [READS, 1, 1],
            },
        ])?;
        let words = b.read(out, length)?;
        b.shows("kernel", words, Element::F32, 8);
        let colors = [Some(ColorState::new(PixelFormat::RGBA32Float))];
        let spec = RenderPipelineSpec::new("tss_vertex", "tss_fragment", &colors);
        let pipeline = b.pipeline(FIXTURE, &spec)?;
        let steps = vec![
            RenderStep::VertexBuffer {
                buffer: args,
                offset: 0,
                index: 0,
            },
            RenderStep::VertexTexture {
                texture: bound,
                index: 0,
            },
            RenderStep::triangle(),
        ];
        drawn(b, (pipeline, args), (bound, held), 4, steps)
    });
}

fn mesh(b: &mut Bench<'_>) {
    rows(b, mesh_draw);
}

/// The draw of [`MESH`]'s row `held`, for a case that asks it beside what else lives.
pub(super) fn swizzled_mesh_draw(b: &mut Bench<'_>) -> Result<(), Abort> {
    let bound = texels(b, 1.0, TextureSwizzleChannels::DEFAULT)?;
    let held = texels(b, 5.0, HELD)?;
    mesh_draw(b, bound, held)
}

/// The draw of an object, a mesh and a fragment function, each of which reads `bound` at a slot and
/// `held` through an argument buffer.
fn mesh_draw(b: &mut Bench<'_>, bound: Handle, held: Handle) -> Result<(), Abort> {
    let args = b.arguments(&[ArgumentSlot::Texture(held)])?;
    let colors = [ColorState::new(PixelFormat::RGBA32Float)];
    let functions = ["tss_mesh", "tss_mesh_fragment", "tss_object"].map(StageFunction::named);
    let [mesh, fragment, object] = functions;
    let spec = MeshPipelineSpec::new(mesh, fragment, &colors).launched_by(object);
    let pipeline = b.mesh_pipeline_of(FIXTURE, &spec)?;
    let steps = vec![
        RenderStep::ObjectBuffer {
            buffer: args,
            offset: 0,
            index: 0,
        },
        RenderStep::MeshBuffer {
            buffer: args,
            offset: 0,
            index: 0,
        },
        RenderStep::ObjectTexture {
            texture: bound,
            index: 0,
        },
        RenderStep::MeshTexture {
            texture: bound,
            index: 0,
        },
        RenderStep::DrawObjectThreadgroups {
            groups: [1; 3],
            object: [1; 3],
            mesh: [1; 3],
        },
    ];
    drawn(b, (pipeline, args), (bound, held), 6, steps)
}

/// Emit the texels of one draw of `pipeline`, `width` columns of [`READS`] rows, whose steps past the
/// fragment function's bindings are `steps`.
fn drawn(
    b: &mut Bench<'_>,
    (pipeline, args): (Handle, Handle),
    (bound, held): (Handle, Handle),
    width: u32,
    steps: Vec<RenderStep>,
) -> Result<(), Abort> {
    let size = [width, READS];
    let target = b.target(&TargetSpec::plain(PixelFormat::RGBA32Float, size))?;
    let mut all = vec![
        RenderStep::Pipeline(pipeline),
        RenderStep::UseResource {
            resource: StepResource::Texture(held),
            usage: ResourceUsage::READ,
        },
        RenderStep::FragmentBuffer {
            buffer: args,
            offset: 0,
            index: 0,
        },
        RenderStep::FragmentTexture {
            texture: bound,
            index: 0,
        },
    ];
    all.extend(steps);
    let pass = RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]);
    b.render(&[RenderWork::Pass(pass.drawing(all))])?;
    b.shows_texels("drawn", target, size, Element::F32, 4)
}
