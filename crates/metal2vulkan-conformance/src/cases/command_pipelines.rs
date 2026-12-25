//! Which pipeline states Metal makes with `supportIndirectCommandBuffers`: an indirect command
//! carries buffers alone, so a state whose linked functions read a texture or a sampler argument has
//! no command that could supply one, and Metal answers nil for it.
//!
//! Metal decides it on the **linked** pipeline and not on the functions' declarations. A state is
//! made where the argument is declared and never read, and where the value read reaches only what
//! the linking drops: a varying no fragment input reads, a color the pipeline has no attachment for,
//! a channel the write mask leaves out, a second color no blend names. It is refused where the value
//! reaches a position, a depth, a store, a branch those depend on, or a color a target keeps.
//!
//! Each row makes one state and holds the fact alone, since Metal's refusal and ours name their
//! reasons apart.
//!
//! # Why this family is safe
//!
//! Nothing is drawn or dispatched: every row is a pipeline state's creation, which Metal answers
//! with a state or with nil and an error.

use crate::case::MeshFunctions;
use crate::render::{ColorState, RenderPipelineSpec, StageFunction, VertexLayout};
use crate::scene::{Bench, Scene};
use metal2vulkan::metal::{ColorWriteMask, PixelFormat};

/// Both cases.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("command-pipelines-direct-arguments", direct),
        Scene::new("command-pipelines-linked-arguments", linked),
    ]
}

/// What a render pipeline of a row attaches.
#[derive(Clone, Copy)]
enum Attached {
    /// One `RGBA8Unorm` color.
    Color,
    /// Two.
    TwoColors,
    /// The color under this mask.
    Masked(ColorWriteMask),
    /// `Depth32Float` and no color.
    Depth,
    /// The color and `Depth32Float`.
    ColorAndDepth,
}

impl Attached {
    /// The attachment's part of a row's name.
    fn name(self) -> String {
        match self {
            Self::Color => "color".to_owned(),
            Self::TwoColors => "two-colors".to_owned(),
            Self::Masked(mask) => format!("mask-{}", mask.as_raw()),
            Self::Depth => "depth".to_owned(),
            Self::ColorAndDepth => "color-and-depth".to_owned(),
        }
    }

    /// The color attachments and whether there is a depth attachment.
    fn states(self) -> (Vec<Option<ColorState>>, bool) {
        let color = ColorState::new(PixelFormat::RGBA8Unorm);
        match self {
            Self::Color => (vec![Some(color)], false),
            Self::TwoColors => (vec![Some(color); 2], false),
            Self::Masked(mask) => (vec![Some(color.masked(mask))], false),
            Self::Depth => (Vec::new(), true),
            Self::ColorAndDepth => (vec![Some(color)], true),
        }
    }
}

/// The row of the state of `vertex` and `fragment` over `attached`.
fn rendered(
    b: &mut Bench<'_>,
    fixture: &'static str,
    (vertex, fragment, attached): (&str, &str, Attached),
) {
    b.row(&format!("{vertex}/{fragment}/{}", attached.name()), |b| {
        let (colors, depth) = attached.states();
        let spec = RenderPipelineSpec::new(vertex, fragment, &colors)
            .depth_stencil(depth.then_some(PixelFormat::Depth32Float), None)
            .for_indirect_commands();
        b.whether_made("made", fixture, &spec).map(|_| ())
    });
}

/// The row of the mesh state of `object`, `mesh` and `fragment`, over a depth attachment alone.
fn meshed(
    b: &mut Bench<'_>,
    fixture: &'static str,
    (object, mesh, fragment): (Option<&str>, &str, &str),
) {
    let name = format!("{}/{mesh}/{fragment}", object.unwrap_or("no-object"));
    b.row(&name, |b| {
        // A device without mesh shaders lacks the feature, which the library's functions say first.
        b.library(fixture)?;
        b.shows_whether_made("made", |b| {
            b.mesh_pipeline_for_commands(
                fixture,
                &MeshFunctions {
                    object,
                    mesh,
                    fragment,
                    attachments: 0,
                    depth: true,
                    constants: None,
                },
            )
        })
    });
}

/// The functions of `icb_direct_arguments`: each reads its texture or sampler, or only declares it.
fn direct(b: &mut Bench<'_>) {
    const FIXTURE: &str = "examples/icb_direct_arguments";
    use Attached::{Color, Depth};
    for row in [
        ("plain_vertex", "plain_fragment", Color),
        ("plain_vertex", "unused_arguments_fragment", Color),
        ("plain_vertex", "texture_fragment", Color),
        ("plain_vertex", "sampler_fragment", Color),
        ("texture_vertex", "plain_fragment", Color),
        ("texture_vertex", "texture_fragment", Color),
        ("plain_vertex", "texture_fragment", Depth),
        ("texture_vertex", "plain_fragment", Depth),
    ] {
        rendered(b, FIXTURE, row);
    }
    for row in [
        (None, "plain_mesh", "plain_fragment"),
        (None, "texture_mesh", "plain_fragment"),
        (Some("plain_object"), "plain_mesh", "plain_fragment"),
        (Some("texture_object"), "plain_mesh", "plain_fragment"),
    ] {
        meshed(b, FIXTURE, row);
    }
    for kernel in ["buffer_kernel", "texture_kernel"] {
        b.row(kernel, |b| {
            b.library(FIXTURE)?;
            b.shows_whether_made("made", |b| b.kernel_for_commands(FIXTURE, kernel))
        });
    }
}

/// The functions of `icb_linked_arguments`: each reads its texture, and the rows differ in what the
/// linking keeps of the value.
fn linked(b: &mut Bench<'_>) {
    const FIXTURE: &str = "examples/icb_linked_arguments";
    use Attached::{Color, ColorAndDepth, Depth, Masked, TwoColors};
    const NO_CHANNEL: Attached = Masked(ColorWriteMask::NONE);
    const ALPHA: Attached = Masked(ColorWriteMask::ALPHA);
    // The value is the varying: read, declared alone, or of no input at all; and a second one.
    for vertex in [
        "varying_vertex",
        "sampled_varying_vertex",
        "select_vertex",
        "merged_vertex",
        "dead_branch_vertex",
        "branch_vertex",
        "trip_count_vertex",
        "loop_body_vertex",
        "storing_loop_vertex",
    ] {
        for fragment in ["varying_fragment", "declaring_fragment"] {
            rendered(b, FIXTURE, (vertex, fragment, Color));
        }
    }
    for row in [
        ("varying_vertex", "inputless_fragment", Color),
        ("varying_vertex", "varying_fragment", Depth),
        ("varying_vertex", "branching_fragment", Color),
        ("varying_vertex", "branching_fragment", Depth),
        ("varying_vertex", "varying_first_color_fragment", TwoColors),
        ("other_varying_vertex", "first_varying_fragment", Color),
        // The position, a point's size and a store.
        ("plain_vertex", "varying_fragment", Color),
        ("depth_vertex", "declaring_fragment", Color),
        ("position_only_vertex", "inputless_fragment", Color),
        ("point_size_vertex", "point_fragment", Color),
        ("discarded_vertex", "declaring_fragment", Color),
        ("store_vertex", "declaring_fragment", Color),
        ("guarded_store_vertex", "declaring_fragment", Color),
        ("switch_vertex", "declaring_fragment", Color),
        // A fragment function's own.
        ("plain_vertex", "texel_fragment", Color),
        ("plain_vertex", "texel_fragment", Depth),
        ("plain_vertex", "texel_fragment", NO_CHANNEL),
        ("plain_vertex", "alpha_fragment", Color),
        ("plain_vertex", "alpha_fragment", ALPHA),
        ("plain_vertex", "discarding_fragment", Color),
        ("plain_vertex", "discarding_fragment", Depth),
        ("plain_vertex", "discarding_fragment", NO_CHANNEL),
        ("plain_vertex", "storing_fragment", Color),
        ("plain_vertex", "storing_fragment", Depth),
        ("plain_vertex", "second_color_fragment", Color),
        ("plain_vertex", "second_color_fragment", TwoColors),
        ("plain_vertex", "dual_source_fragment", Color),
        ("plain_vertex", "depth_writing_fragment", ColorAndDepth),
        ("plain_vertex", "mask_fragment", Color),
    ] {
        rendered(b, FIXTURE, row);
    }
    // A function that returns nothing, whose store is all it does.
    for vertex in ["void_store_vertex", "void_plain_vertex"] {
        b.row(vertex, |b| {
            let layout = VertexLayout::new(&[], &[]);
            let spec = RenderPipelineSpec::converting(StageFunction::named(vertex), layout)
                .for_indirect_commands();
            b.whether_made("made", FIXTURE, &spec).map(|_| ())
        });
    }
    for row in [
        (None, "plain_mesh", "mesh_declaring_fragment"),
        (None, "varying_mesh", "mesh_declaring_fragment"),
        (None, "depth_mesh", "mesh_declaring_fragment"),
        (
            Some("plain_object"),
            "payload_mesh",
            "mesh_declaring_fragment",
        ),
        (
            Some("texture_object"),
            "payload_mesh",
            "mesh_declaring_fragment",
        ),
    ] {
        meshed(b, FIXTURE, row);
    }
}
