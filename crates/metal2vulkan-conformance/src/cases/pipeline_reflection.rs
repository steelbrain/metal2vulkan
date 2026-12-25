//! What a render pipeline's reflection says of the arguments of its functions.
//!
//! - `render-pipeline-reflection`: `newRenderPipelineStateWithDescriptor:options:reflection:error:`
//!   with the binding and the buffer type information asked for. A vertex function that takes its
//!   vertices from a vertex descriptor lists the descriptor's buffers beside its own arguments and no
//!   attribute, `[[vertex_id]]` or `[[instance_id]]`; a fragment function's varyings, `[[front_facing]]`
//!   and `[[sample_mask]]` are no bindings either. A buffer of a struct names each member with its
//!   type and offset, one of a struct of textures its texture array, and each binding says which
//!   stages it is of and whether the function reads it.
//!
//! # Why this family is safe
//!
//! Its pipelines draw nothing.

use crate::function_facts::{ConstantAt, ConstantValue};
use crate::render::{
    ColorState, RenderPipelineSpec, StageFunction, VertexAttribute, VertexBufferLayout,
    VertexLayout, VertexStride,
};
use crate::scene::{Bench, Scene};
use metal2vulkan::metal::{DataType, PixelFormat, VertexFormat, VertexStepFunction};

/// The case.
pub fn all() -> Vec<Scene> {
    vec![Scene::new("render-pipeline-reflection", reflected)]
}

/// A layout of buffer `index`, `stride` bytes apart, stepped by `step`.
const fn stepped(index: u32, stride: u32, step: VertexStepFunction) -> VertexBufferLayout {
    VertexBufferLayout {
        index,
        stride: VertexStride::Bytes(stride),
        step,
        rate: 1,
    }
}

fn reflected(b: &mut Bench<'_>) {
    b.row("of-a-vertex-descriptor", |b| {
        // Attributes 2, 3, 5 and 6 are not the function's; buffer 1 is its own.
        let attributes = [
            VertexAttribute::new(0, VertexFormat::Float3, 0, 0),
            VertexAttribute::new(1, VertexFormat::Half2, 12, 0),
            VertexAttribute::new(4, VertexFormat::UShort2, 0, 3),
            VertexAttribute::new(7, VertexFormat::UChar4, 4, 3),
        ];
        let layouts = [
            stepped(0, 16, VertexStepFunction::PerVertex),
            stepped(3, 8, VertexStepFunction::PerInstance),
        ];
        let colors = [
            Some(ColorState::new(PixelFormat::RGBA8Unorm)),
            None,
            Some(ColorState::new(PixelFormat::RGBA16Uint)),
        ];
        let mut spec = RenderPipelineSpec::new("stage_io_vertex", "stage_io_fragment", &colors)
            .depth_stencil(Some(PixelFormat::Depth32Float), None);
        spec.vertex_layout = Some(VertexLayout::new(&attributes, &layouts));
        b.shows_pipeline_bindings("pipeline", "stage_io", &spec)
    });
    let colors = [Some(ColorState::new(PixelFormat::RGBA8Unorm))];
    b.row("of-a-struct-in-both-stages", |b| {
        // The fragment function reads constant 0, a uint, which no pipeline is made without.
        let values = [ConstantValue {
            at: ConstantAt::Index(0),
            data_type: DataType::UInt,
            bytes: vec![0; 4],
        }];
        let mut spec = RenderPipelineSpec::new("zwd_quad", "zwd_panel", &colors);
        spec.fragment = Some(StageFunction::named("zwd_panel").specialized(&values));
        b.shows_pipeline_bindings("pipeline", "zwd_shapes", &spec)
    });
    b.row("of-textures-in-an-argument-buffer", |b| {
        let spec = RenderPipelineSpec::new("nil_vertex", "nil_fragment", &colors);
        b.shows_pipeline_bindings("pipeline", "nil_slots", &spec)
    });
    b.row("of-a-texture-and-a-sampler", |b| {
        let spec = RenderPipelineSpec::new("tob_rect", "tob_sample", &colors);
        b.shows_pipeline_bindings("pipeline", "tob_renders", &spec)
    });
    b.row("of-a-written-texture", |b| {
        let spec = RenderPipelineSpec::new("tob_triangle", "tob_write", &colors);
        b.shows_pipeline_bindings("pipeline", "tob_renders", &spec)
    });
    b.row("of-a-texture-buffer", |b| {
        let spec = RenderPipelineSpec::new("tob_rect", "tob_write_buffer", &colors);
        b.shows_pipeline_bindings("pipeline", "tob_renders", &spec)
    });
}
