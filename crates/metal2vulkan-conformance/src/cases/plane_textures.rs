//! Textures over one plane of a surface, and what the reflection of a tessellated pipeline names.
//!
//! - `surface-plane-two-texel-sizes`: three textures over one plane of a surface, of one, two and four
//!   bytes a texel, each over the same bytes. What a blit or a pass writes through one, the next
//!   encoder of the command buffer reads through the others, by a blit and by a draw.
//! - `surface-resolved-into`: a pass of four samples resolved into a texture over a surface leaves in
//!   it what it leaves in a texture of its own memory, stored beside the samples and in their place,
//!   and a second pass over the first one's samples does.
//! - `patch-vertex-reflection`: a post-tessellation vertex function's control points and patch
//!   attributes are no bindings of the pipeline, and the buffers of its vertex descriptor are.
//!
//! On the runtime's side a buffer stands for the surface, and each texture lies over the buffer
//! ([`PlaneTexels`]). No row shows a byte past the plane's own texels, which is each GPU's own.
//!
//! # Why this family is safe
//!
//! Each command is a blit or a rectangle of at most 16 by 16 pixels, every attachment of a resolving
//! pass is of one size, and the reflection's pipelines draw nothing.

use crate::case::{Abort, Handle};
use crate::render::{
    ColorState, OverBuffer, PassColor, Plane, PlaneTexels, ReadAt, RenderPass, RenderPipelineSpec,
    RenderStep, RenderWork, ScissorBox, StageFunction, TargetSpec, TessellationState,
    VertexAttribute, VertexBufferLayout, VertexLayout, VertexStride,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use crate::values::StoreAction;
use metal2vulkan::metal::{PixelFormat, PrimitiveType, VertexFormat, VertexStepFunction};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("surface-plane-two-texel-sizes", shared_plane),
        Scene::new("surface-resolved-into", resolved),
        Scene::new("patch-vertex-reflection", patch_reflection),
    ]
}

/// The fixture whose rectangle every draw is.
const FIXTURE: &str = "tob_renders";
/// The corners of the whole target.
const WHOLE: [f32; 4] = [-1.0, -1.0, 1.0, 1.0];
/// The bytes from one row of a surface to the next.
const PITCH: u32 = 256;

// ---- Three textures over one plane ---------------------------------------------------------------

/// The plane: 64 by 8 texels of one byte.
pub(super) const PLANE: PlaneTexels = PlaneTexels {
    size: [64, 8],
    texel: 1,
};

/// A texture over the whole plane: its format, its bytes a texel and its name.
pub(super) const SHAPES: [(PixelFormat, u32, &str); 3] = [
    (PixelFormat::R8Unorm, 1, "one-byte"),
    (PixelFormat::RG8Unorm, 2, "two-byte"),
    (PixelFormat::RGBA8Unorm, 4, "four-byte"),
];

/// The extent of the texture of `texel` bytes over [`PLANE`].
pub(super) fn extent(texel: u32) -> [u32; 2] {
    [PLANE.size[0] / texel, PLANE.size[1]]
}

/// The plane's bytes, each its place in the plane times an odd number of `seed`'s.
pub(super) fn bytes(seed: u8) -> Vec<u8> {
    (0..PLANE.size[0] * PLANE.size[1])
        .map(|at| (at as u8).wrapping_mul(2 * seed + 1).wrapping_add(seed))
        .collect()
}

/// The three textures over one surface, whose plane holds `bytes(1)`.
pub(super) fn shapes(b: &mut Bench<'_>) -> Result<[Handle; 3], Abort> {
    let mut rows = vec![0; (PITCH * PLANE.size[1]) as usize];
    for (row, texels) in rows
        .chunks_mut(PITCH as usize)
        .zip(bytes(1).chunks(PLANE.size[0] as usize))
    {
        row[..texels.len()].copy_from_slice(texels);
    }
    let surface = b.buffer(&rows)?;
    let mut made = [Handle(0); 3];
    for (made, (format, texel, _)) in made.iter_mut().zip(SHAPES) {
        let row = u64::from(PLANE.size[0]);
        let over = OverBuffer::new(surface, 0, u64::from(PITCH), row).of_a_surface(PLANE);
        *made = b.target(&TargetSpec::read(format, extent(texel)).over_buffer(over))?;
    }
    Ok(made)
}

/// The blit of `texture`, of `texel` bytes a texel, into `into`.
fn read(texture: Handle, texel: u32, into: Handle) -> RenderWork {
    RenderWork::ReadTexture {
        texture,
        into,
        offset: 0,
        row_pitch: PLANE.size[0],
        size: extent(texel),
        plane: Plane::Whole,
        at: ReadAt::BASE,
    }
}

fn shared_plane(b: &mut Bench<'_>) {
    let length = (PLANE.size[0] * PLANE.size[1]) as usize;
    // What the encoders after `writes` read through each texture, in the writer's command buffer.
    let reads = |b: &mut Bench<'_>, made: [Handle; 3], mut work: Vec<RenderWork>| {
        let mut into = Vec::new();
        for (texture, (_, texel, name)) in made.into_iter().zip(SHAPES) {
            let buffer = b.zeroed(length)?;
            work.push(read(texture, texel, buffer));
            into.push((name, buffer));
        }
        b.render(&work)?;
        for (name, buffer) in into {
            let bytes = b.read(buffer, length)?;
            b.shows(name, bytes, Element::U8, PLANE.size[0]);
        }
        Ok(())
    };
    b.row("as-made", |b| {
        let made = shapes(b)?;
        reads(b, made, Vec::new())
    });
    for (at, (_, texel, name)) in SHAPES.into_iter().enumerate() {
        b.row(&format!("copied-into-the-{name}"), |b| {
            let made = shapes(b)?;
            let copy = RenderWork::WriteTexture {
                from: b.buffer(&bytes(2 + at as u8))?,
                offset: 0,
                row_pitch: PLANE.size[0],
                size: extent(texel),
                texture: made[at],
            };
            reads(b, made, vec![copy])
        });
    }
    for (at, (format, texel, name)) in SHAPES.into_iter().enumerate() {
        b.row(&format!("drawn-into-the-{name}"), |b| {
            let made = shapes(b)?;
            let colors = [Some(ColorState::new(format))];
            let spec = RenderPipelineSpec::new("tob_rect", "tob_solid", &colors);
            let pipeline = b.pipeline(FIXTURE, &spec)?;
            let corners = b.floats(&WHOLE)?;
            let color = b.floats(&[0.2, 0.4, 0.6, 0.8])?;
            let pass = RenderPass::clearing(vec![PassColor::loaded(made[at])]).drawing(vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::vertex_buffer(corners, 0),
                RenderStep::fragment_buffer(color, 0),
                RenderStep::Scissor(ScissorBox::new(
                    (4 / texel).into(),
                    2,
                    (24 / texel).into(),
                    5,
                )),
                draw(PrimitiveType::Triangle, 6),
            ]);
            reads(b, made, vec![RenderWork::Pass(pass)])
        });
    }
    b.row("copied-then-read-by-a-draw", |b| {
        let made = shapes(b)?;
        let (format, texel, _) = SHAPES[2];
        let size = extent(texel);
        let target = b.target(&TargetSpec::plain(format, size))?;
        let colors = [Some(ColorState::new(format))];
        let spec = RenderPipelineSpec::new("tob_rect", "tob_read", &colors);
        let pipeline = b.pipeline(FIXTURE, &spec)?;
        let corners = b.floats(&WHOLE)?;
        let copy = RenderWork::WriteTexture {
            from: b.buffer(&bytes(6))?,
            offset: 0,
            row_pitch: PLANE.size[0],
            size: PLANE.size,
            texture: made[0],
        };
        let clear = PassColor::cleared(target, [0.0; 4]);
        let pass = RenderPass::clearing(vec![clear]).drawing(vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::vertex_buffer(corners, 0),
            RenderStep::FragmentTexture {
                texture: made[2],
                index: 0,
            },
            draw(PrimitiveType::Triangle, 6),
        ]);
        b.render(&[copy, RenderWork::Pass(pass)])?;
        b.shows_texels("drawn", target, size, Element::U8, 4)
    });
}

// ---- A resolve -----------------------------------------------------------------------------------

const RESOLVED: PixelFormat = PixelFormat::BGRA8Unorm;
/// The sides of both textures of the resolving pass.
const SIZE: [u32; 2] = [16, 16];

fn resolved(b: &mut Bench<'_>) {
    let stores = [
        (
            "beside-the-samples",
            StoreAction::StoreAndMultisampleResolve,
        ),
        ("alone", StoreAction::MultisampleResolve),
    ];
    for (memory, surface) in [("a-texture", false), ("a-surface", true)] {
        for (kept, store) in stores {
            b.row(&format!("{memory}/{kept}"), |b| {
                let mut spec = TargetSpec::read(RESOLVED, SIZE);
                if surface {
                    let bytes = b.buffer(&vec![0xa5; (PITCH * SIZE[1]) as usize])?;
                    let plane = PlaneTexels {
                        size: SIZE,
                        texel: 4,
                    };
                    let row = u64::from(4 * SIZE[0]);
                    let over = OverBuffer::new(bytes, 0, u64::from(PITCH), row);
                    spec = spec.over_buffer(over.of_a_surface(plane));
                }
                let into = b.target(&spec)?;
                let samples = b.target(&TargetSpec::plain(RESOLVED, SIZE).multisampled(4))?;
                let colors = [Some(ColorState::new(RESOLVED))];
                let spec = RenderPipelineSpec::new("tob_rect", "tob_solid", &colors);
                let pipeline = b.pipeline(FIXTURE, &spec.multisampled(4))?;
                let corners = b.floats(&WHOLE)?;
                let blue = b.floats(&[0.2, 0.4, 1.0, 0.6])?;
                let red = b.floats(&[1.0, 0.0, 0.8, 0.4])?;
                let pass = |color: PassColor, with: Handle, over: ScissorBox| {
                    RenderWork::Pass(RenderPass::clearing(vec![color]).drawing(vec![
                        RenderStep::Pipeline(pipeline),
                        RenderStep::vertex_buffer(corners, 0),
                        RenderStep::fragment_buffer(with, 0),
                        RenderStep::Scissor(over),
                        draw(PrimitiveType::Triangle, 6),
                    ]))
                };
                let clear = PassColor::cleared(samples, [0.0, 1.0, 0.0, 1.0]);
                let first = clear.resolving(into).stored(store);
                b.render(&[pass(first, blue, ScissorBox::new(2, 1, 9, 12))])?;
                b.shows_texels("first", into, SIZE, Element::U8, 4)?;
                if store == StoreAction::StoreAndMultisampleResolve {
                    let second = PassColor::loaded(samples).resolving(into);
                    b.render(&[pass(second, red, ScissorBox::new(7, 5, 8, 10))])?;
                    b.shows_texels("second", into, SIZE, Element::U8, 4)?;
                }
                Ok(())
            });
        }
    }
}

// ---- A post-tessellation vertex function's reflection --------------------------------------------

/// A layout of buffer `index`, `stride` bytes apart, stepped by `step`.
const fn stepped(index: u32, stride: u32, step: VertexStepFunction) -> VertexBufferLayout {
    VertexBufferLayout {
        index,
        stride: VertexStride::Bytes(stride),
        step,
        rate: 1,
    }
}

fn patch_reflection(b: &mut Bench<'_>) {
    use VertexStepFunction::{PerPatch, PerPatchControlPoint};
    // Buffers 0 and 1 are the descriptor's alone; the function names buffers 4 and 5 of its own.
    b.row("with-buffers-of-its-own", |b| {
        let attributes = [
            VertexAttribute::new(0, VertexFormat::UChar4, 0, 0),
            VertexAttribute::new(1, VertexFormat::Char2, 4, 0),
            VertexAttribute::new(2, VertexFormat::UChar, 0, 1),
            VertexAttribute::new(3, VertexFormat::Char3, 1, 1),
        ];
        let layouts = [stepped(0, 8, PerPatchControlPoint), stepped(1, 4, PerPatch)];
        let spec = RenderPipelineSpec::tessellating(
            StageFunction::named("men2_eight_bit_points"),
            VertexLayout::new(&attributes, &layouts),
            TessellationState::new(),
        );
        b.shows_pipeline_bindings("pipeline", "men2_eight_bit_points", &spec)
    });
    b.row("with-a-fragment-function", |b| {
        let attributes = [
            VertexAttribute::new(0, VertexFormat::Float2, 0, 0),
            VertexAttribute::new(1, VertexFormat::Float4, 0, 1),
        ];
        let layouts = [
            stepped(0, 8, PerPatchControlPoint),
            stepped(1, 16, PerPatch),
        ];
        let colors = [Some(ColorState::new(PixelFormat::RGBA8Unorm))];
        let mut spec = RenderPipelineSpec::new(
            "tess_rendered_patches",
            "tess_rendered_patches_fragment",
            &colors,
        );
        spec.vertex_layout = Some(VertexLayout::new(&attributes, &layouts));
        spec.tessellation = Some(TessellationState::new());
        b.shows_pipeline_bindings("pipeline", "tess_rendered_patches", &spec)
    });
}
