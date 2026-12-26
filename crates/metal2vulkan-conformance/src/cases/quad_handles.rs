//! What a sample with an implicit level reads where the four pixels of a quad each choose their own
//! texture, of an argument buffer and of an array of bound ones, or their own sampler.
//!
//! - `textures-chosen-within-a-quad`: the texel each pixel samples; also where one pixel of each
//!   quad has discarded itself before, and at a triangle's slanted edge, where a quad has one
//!   pixel or three in the triangle.
//! - `samplers-chosen-within-a-quad`: the same, each pixel through its own sampler of an argument
//!   buffer, over one texture or one of its own.
//! - `ways-to-sample-textures-chosen-within-a-quad`: the texel each pixel samples of an argument
//!   buffer's textures with a bias, a constant and one a buffer holds; with the least level its
//!   call clamps to; through an anisotropic sampler; of cubes; and compared, of depth textures.
//!   And of one bound texture with a constant bias past what most devices' samplers add.
//! - `levels-of-textures-chosen-within-a-quad`: the level each pixel's sample takes, by
//!   `calculate_clamped_lod` and `calculate_unclamped_lod`.
//!
//! Every pixel's coordinate is its position times one step, so the four pixels of a quad agree on
//! the derivatives, and each one's level is what those and its own texture's size make: the step
//! is a sixteenth, four texels of the largest texture, two of the next, one and half of one. The
//! levels are then 2, 1, 0 and -1, which no rounding of a device moves to another level. The
//! filters are nearest, but for the anisotropic sampler's, and a texel holds its texture's number
//! and its level, whole numbers of a 32-bit float format, or one depth that tells both.
//!
//! Nothing here can fault a GPU: a triangle into a target of 8 by 8 texels a draw, over textures
//! the case binds whole or, in an argument buffer, names to the encoder.

use crate::case::{Abort, ArgumentSlot, Handle, SamplerSpec};
use crate::degradation::Degradation;
use crate::render::{
    ColorState, PassColor, RenderPass, RenderPipelineSpec, RenderStep, RenderWork, StepResource,
    TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::texture::{TextureRequest, Upload};
use crate::transcript::Element;
use metal2vulkan::metal::{
    PixelFormat, PrimitiveType, RenderStages, ResourceUsage, SamplerMipFilter,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("textures-chosen-within-a-quad", |b| {
            drawn(b, ["fqh_held", "fqh_bound"]);
            for (row, gone) in [("held-first-discarded", 0), ("held-last-discarded", 3)] {
                sized(b, row, |b, name, sides| {
                    let from = Source::Arguments(sides);
                    chosen(b, name, "fqh_vertex", "fqh_held_discard", from, Some(gone));
                });
            }
            sized(b, "held-at-an-edge", |b, name, sides| {
                let from = Source::Arguments(sides);
                chosen(b, name, "fqh_edge_vertex", "fqh_held", from, None);
            });
        }),
        Scene::new("samplers-chosen-within-a-quad", |b| {
            for (row, vertex) in [("whole", "fqh_vertex"), ("at-an-edge", "fqh_edge_vertex")] {
                for (what, fragment) in [
                    ("one-texture", "fqh_held_sampler"),
                    ("four-textures", "fqh_held_both"),
                ] {
                    let from = Source::ArgumentsWithSamplers([64; 4]);
                    chosen(b, &format!("{row}/{what}"), vertex, fragment, from, None);
                }
            }
        })
        .announcing(&[Degradation::ArgumentPixelSamplerScaling]),
        Scene::new("ways-to-sample-textures-chosen-within-a-quad", |b| {
            for (row, fragment, kind) in [
                ("bias", "fqh_held_bias", Kind::Plane),
                ("least-level", "fqh_held_least", Kind::Plane),
                ("anisotropic", "fqh_held_long", Kind::Plane),
                ("cubes", "fqh_held_cube", Kind::Cube),
                ("compared", "fqh_held_compared", Kind::Depth),
            ] {
                sized(b, row, |b, name, sides| {
                    let from = Source::Arguments(sides);
                    let third = (row == "bias").then(|| BIAS.to_bits());
                    chosen_of(b, name, ["fqh_vertex", fragment], (from, kind), third);
                });
            }
            chosen_of(
                b,
                "bias-past-the-limit",
                ["fqh_vertex", "fqh_bound_past"],
                (Source::Table([64; 4]), Kind::Plane),
                None,
            );
        })
        .announcing(&[
            Degradation::GradFromBias,
            Degradation::CappedLodBias,
            Degradation::RestrictedDepthRange,
            Degradation::RestrictedDepthUpload,
        ]),
        Scene::new("levels-of-textures-chosen-within-a-quad", |b| {
            drawn(b, ["fqh_held_level", "fqh_bound_level"]);
        }),
    ]
}

const FIXTURE: &str = "fragment_quad_handles";

/// The textures' and the target's format.
const FORMAT: PixelFormat = PixelFormat::RGBA32Float;

/// The target's width and height.
const SIDE: u32 = 8;

/// What the coordinate gains from a pixel to the next.
const STEP: f32 = 1.0 / 16.0;

/// The bias a buffer holds.
const BIAS: f32 = 2.0;

/// The texture each pixel of a quad chooses: the upper two, then the lower two.
const CHOICES: [(&str, [u32; 4]); 5] = [
    ("alike", [1; 4]),
    ("by-column", [0, 1, 0, 1]),
    ("by-row", [2, 2, 3, 3]),
    ("one-of-its-own", [3, 0, 0, 0]),
    ("each-its-own", [0, 1, 2, 3]),
];

/// What a texture is.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// A plane.
    Plane,
    /// A cube, each face alike.
    Cube,
    /// A plane of depths.
    Depth,
}

/// The texture `number`: `side` texels square with every level, each texel its number and level, or
/// for depths the one depth `fqh_held_compared` tells them by.
fn texture(b: &mut Bench<'_>, kind: Kind, number: u32, side: u32) -> Result<Handle, Abort> {
    let levels = side.ilog2() + 1;
    let bytes: Vec<Vec<u8>> = (0..levels)
        .map(|level| {
            let side = side >> level;
            let texel = match kind {
                Kind::Plane | Kind::Cube => [number, level, 0, 1]
                    .map(|value| (value as f32).to_le_bytes())
                    .concat(),
                Kind::Depth => {
                    let depth = (8 * number + level + 1) as f32 / 64.0;
                    depth.to_le_bytes().to_vec()
                }
            };
            texel.repeat((side * side) as usize)
        })
        .collect();
    let slices = if kind == Kind::Cube { 6 } else { 1 };
    let uploads: Vec<Upload<'_>> = (0..)
        .zip(&bytes)
        .flat_map(|(level, bytes)| (0..slices).map(move |slice| (level, slice, bytes)))
        .map(|(level, slice, bytes)| {
            let side = side >> level;
            let row = bytes.len() as u32 / side;
            Upload {
                level,
                slice,
                ..Upload::level_0([side; 2], row, side, bytes)
            }
        })
        .collect();
    let format = match kind {
        Kind::Plane | Kind::Cube => FORMAT,
        Kind::Depth => PixelFormat::Depth32Float,
    };
    let request = TextureRequest::read_2d(format.as_raw(), side, side);
    let request = match kind {
        Kind::Cube => request.cube(side),
        Kind::Plane | Kind::Depth => request,
    };
    b.texture(&request.levels(levels).loaded(&uploads))
}

/// A row for each of `entries`, one that reads an argument buffer and one that reads bound
/// textures, over textures of one size and of four: a target for each of [`CHOICES`].
fn drawn(b: &mut Bench<'_>, entries: [&'static str; 2]) {
    let [held, bound] = entries;
    sized(b, "held", |b, name, sides| {
        chosen(b, name, "fqh_vertex", held, Source::Arguments(sides), None)
    });
    sized(b, "bound", |b, name, sides| {
        chosen(b, name, "fqh_vertex", bound, Source::Table(sides), None)
    });
}

/// The rows `name` of textures of one size and of four, which `row` draws.
fn sized(b: &mut Bench<'_>, name: &str, row: impl Fn(&mut Bench<'_>, &str, [u32; 4])) {
    for (sizes, sides) in [("one-size", [64; 4]), ("four-sizes", [64, 32, 16, 8])] {
        row(b, &format!("{name}/{sizes}"), sides);
    }
}

/// Where a fragment finds the textures it chooses from, each of the sides given.
#[derive(Clone, Copy)]
enum Source {
    /// The fragment stage's texture table.
    Table([u32; 4]),
    /// An argument buffer.
    Arguments([u32; 4]),
    /// An argument buffer that holds [`ways`] behind the textures.
    ArgumentsWithSamplers([u32; 4]),
}

/// Four samplers that raise a sample's level to 2, 3, 4 and 5: the level each pixel of the quad
/// takes is then its own sampler's.
fn ways() -> [SamplerSpec; 4] {
    let spec = SamplerSpec::new()
        .mipped(SamplerMipFilter::Nearest)
        .for_argument_buffer();
    [2.0, 3.0, 4.0, 5.0].map(|level| spec.clamped_from(level))
}

/// The row `name`: `vertex`'s triangle under `fragment`, a target for each of [`CHOICES`], with
/// the pixel in the place `gone` of a quad discarded where one is named.
fn chosen(
    b: &mut Bench<'_>,
    name: &str,
    vertex: &'static str,
    fragment: &'static str,
    from: Source,
    gone: Option<u32>,
) {
    chosen_of(b, name, [vertex, fragment], (from, Kind::Plane), gone);
}

/// [`chosen`] of textures of `kind`, by the vertex and the fragment function `stages`, whose buffer
/// 3 holds the word `third` where there is one.
fn chosen_of(
    b: &mut Bench<'_>,
    name: &str,
    [vertex, fragment]: [&'static str; 2],
    (from, kind): (Source, Kind),
    third: Option<u32>,
) {
    b.row(name, |b| {
        let colors = [Some(ColorState::new(FORMAT))];
        let spec = RenderPipelineSpec::new(vertex, fragment, &colors);
        let pipeline = b.pipeline(FIXTURE, &spec)?;
        let (Source::Table(sides)
        | Source::Arguments(sides)
        | Source::ArgumentsWithSamplers(sides)) = from;
        let mut textures = Vec::new();
        for (number, side) in (0..).zip(sides) {
            textures.push(texture(b, kind, number, side)?);
        }
        let mut bound = vec![RenderStep::Pipeline(pipeline)];
        if matches!(from, Source::Table(_)) {
            bound.push(RenderStep::FragmentTextures { textures, first: 0 });
        } else {
            // Metal holds no texture for a pass that reaches it through an argument buffer unless
            // the encoder names it: without this the draw is a GPU page fault.
            bound.push(RenderStep::UseResourcesInStages {
                resources: textures
                    .iter()
                    .copied()
                    .map(StepResource::Texture)
                    .collect(),
                usage: ResourceUsage::READ,
                stages: RenderStages::FRAGMENT,
            });
            let mut slots: Vec<ArgumentSlot> =
                textures.into_iter().map(ArgumentSlot::Texture).collect();
            if matches!(from, Source::ArgumentsWithSamplers(_)) {
                for spec in ways() {
                    slots.push(ArgumentSlot::Sampler(b.sampler(&spec)?));
                }
            }
            bound.push(RenderStep::fragment_buffer(b.arguments(&slots)?, 0));
        }
        bound.push(RenderStep::fragment_buffer(b.floats(&[STEP])?, 2));
        if let Some(word) = third {
            bound.push(RenderStep::fragment_buffer(b.words(&[word])?, 3));
        }
        for (name, choice) in CHOICES {
            let target = b.target(&TargetSpec::plain(FORMAT, [SIDE; 2]))?;
            let color = PassColor::cleared(target, [0.0; 4]);
            let mut steps = bound.clone();
            steps.push(RenderStep::fragment_buffer(b.words(&choice)?, 1));
            steps.push(draw(PrimitiveType::Triangle, 3));
            let pass = RenderPass::clearing(vec![color]).drawing(steps);
            b.render(&[RenderWork::Pass(pass)])?;
            b.shows_texels(name, target, [SIDE; 2], Element::F32, 4)?;
        }
        Ok(())
    });
}
