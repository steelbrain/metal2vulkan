//! The descriptor of a render pipeline, and what only such a pipeline answers.

use translator::cache::PipelineKey;
use translator::metal::{
    BlendFactor, BlendOperation, ColorWriteMask, Mutability, PixelFormat, PrimitiveTopologyClass,
    TessellationControlPointIndexType, TessellationFactorFormat, TessellationFactorStepFunction,
    TessellationPartitionMode, TextureWriteRoundingMode, VertexFormat, VertexStepFunction, Winding,
};
use translator::pipeline::{
    ColorAttachmentDescriptor, GraphicsState, RenderPipelineDescriptor, StageSource,
    TessellationDescriptor, VertexAttributeDescriptor, VertexBufferLayoutDescriptor,
    VertexDescriptor, VertexInputState, VertexStride,
};

use crate::border::{answer, changed, create, item, seen, slice, take, Sized32};
use crate::budget::{budget_of, M2VBudget};
use crate::compute::{function_of, M2VBufferMutability, M2VFunctionDescriptor};
use crate::device::M2VDevice;
use crate::error::{Fault, M2VError, M2V_NONE};
use crate::numbers::*;
use crate::pipeline::{give, M2VPipeline, Made};

/// A colour attachment of a render pipeline (`MTLRenderPipelineColorAttachmentDescriptor`). Every
/// member counts: `m2v_color_attachment_init` sets Metal's defaults.
///
/// Rust: `pipeline::ColorAttachmentDescriptor`
#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2VColorAttachment {
    /// `M2VPixelFormatInvalid`, 0, for no attachment at the index.
    pub pixel_format: M2VPixelFormat,
    pub blending_enabled: bool,
    pub source_rgb_blend_factor: M2VBlendFactor,
    pub destination_rgb_blend_factor: M2VBlendFactor,
    pub rgb_blend_operation: M2VBlendOperation,
    pub source_alpha_blend_factor: M2VBlendFactor,
    pub destination_alpha_blend_factor: M2VBlendFactor,
    pub alpha_blend_operation: M2VBlendOperation,
    /// Bits of `M2VColorWriteMask`.
    pub write_mask: M2VColorWriteMask,
}

/// Where a vertex attribute lies (`MTLVertexAttributeDescriptor`).
///
/// Rust: `pipeline::VertexAttributeDescriptor`
#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2VVertexAttribute {
    /// `[[attribute(index)]]`.
    pub index: u32,
    pub format: M2VVertexFormat,
    pub offset: u32,
    pub buffer_index: u32,
}

/// How a draw steps through the vertex buffer of an index (`MTLVertexBufferLayoutDescriptor`). Every
/// member counts; Metal's defaults are `M2VVertexStepFunctionPerVertex` and a rate of 1.
///
/// Rust: `pipeline::VertexBufferLayoutDescriptor`
#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2VVertexBufferLayout {
    /// The buffer's index.
    pub index: u32,
    /// Bytes from one element to the next; `M2V_NONE` for `MTLBufferLayoutStrideDynamic`.
    pub stride: u32,
    pub step_function: M2VVertexStepFunction,
    pub step_rate: u32,
}

/// The tessellation members of `MTLRenderPipelineDescriptor`. All zeros are Metal's defaults.
///
/// Rust: `pipeline::TessellationDescriptor`
#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2VTessellationDescriptor {
    pub struct_size: u32,
    pub partition_mode: M2VTessellationPartitionMode,
    /// 0 for Metal's default, 16.
    pub max_tessellation_factor: u32,
    pub factor_scale_enabled: bool,
    pub factor_format: M2VTessellationFactorFormat,
    pub control_point_index_type: M2VTessellationControlPointIndexType,
    pub factor_step_function: M2VTessellationFactorStepFunction,
    pub output_winding_order: M2VWinding,
}

// SAFETY: `repr(C)`, the size first; zeros are numbers and false.
unsafe impl Sized32 for M2VTessellationDescriptor {}

/// A render pipeline (`MTLRenderPipelineDescriptor`). All zeros but `struct_size` and `vertex` are
/// Metal's defaults. A call reads it and what it points to, and keeps nothing of them.
///
/// Rust: `pipeline::RenderPipelineDescriptor`, `pipeline::VertexDescriptor`
#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2VRenderPipelineDescriptor {
    pub struct_size: u32,
    /// `rasterSampleCount`, 0 for Metal's default, 1.
    pub raster_sample_count: u32,
    /// `vertexFunction`.
    pub vertex: *const M2VFunctionDescriptor,
    /// `fragmentFunction`, or `NULL`.
    pub fragment: *const M2VFunctionDescriptor,
    /// `colorAttachments`, the first at index 0; at most 8.
    pub color_attachments: *const M2VColorAttachment,
    pub color_attachment_count: usize,
    /// `depthAttachmentPixelFormat`, 0 for none.
    pub depth_format: M2VPixelFormat,
    /// `stencilAttachmentPixelFormat`, 0 for none.
    pub stencil_format: M2VPixelFormat,
    /// `vertexDescriptor`'s attributes; with no attribute and no layout there is none.
    /// Rust: `pipeline::VertexDescriptor.attributes`, `pipeline::RenderPipelineDescriptor.vertex_descriptor`
    pub vertex_attributes: *const M2VVertexAttribute,
    pub vertex_attribute_count: usize,
    /// Rust: `pipeline::VertexDescriptor.layouts`
    pub vertex_layouts: *const M2VVertexBufferLayout,
    pub vertex_layout_count: usize,
    /// `inputPrimitiveTopology`.
    pub input_primitive_topology: M2VPrimitiveTopologyClass,
    /// `rasterizationEnabled` is `NO`.
    /// Rust: `pipeline::RenderPipelineDescriptor.rasterization_enabled`
    pub rasterization_disabled: bool,
    /// `alphaToCoverageEnabled`.
    pub alpha_to_coverage: bool,
    /// `alphaToOneEnabled`.
    pub alpha_to_one: bool,
    /// `supportIndirectCommandBuffers`.
    pub support_indirect_command_buffers: bool,
    /// `supportAddingVertexBinaryFunctions`.
    pub support_adding_vertex_binary_functions: bool,
    /// `supportAddingFragmentBinaryFunctions`.
    pub support_adding_fragment_binary_functions: bool,
    /// `maxVertexAmplificationCount`, 0 for Metal's default, 1.
    pub max_vertex_amplification_count: u32,
    /// `maxVertexCallStackDepth`, 0 for Metal's default, 1.
    pub max_vertex_call_stack_depth: u32,
    /// `maxFragmentCallStackDepth`, 0 for Metal's default, 1.
    pub max_fragment_call_stack_depth: u32,
    /// `textureWriteRoundingMode`, which Metal does not document: how a half-float attachment is
    /// written. 0 and 1 round toward zero, 2 to the nearest even.
    pub texture_write_rounding_mode: u32,
    /// The tessellation members, or `NULL` for a vertex function that is not a post-tessellation one.
    pub tessellation: *const M2VTessellationDescriptor,
    /// `vertexBuffers`: those of another mutability than the default.
    pub vertex_buffers: *const M2VBufferMutability,
    pub vertex_buffer_count: usize,
    /// `fragmentBuffers`.
    pub fragment_buffers: *const M2VBufferMutability,
    pub fragment_buffer_count: usize,
}

// SAFETY: `repr(C)`, the size first; zeros are numbers, false and null pointers.
unsafe impl Sized32 for M2VRenderPipelineDescriptor {}

/// The fixed state a render pipeline is made with, in Vulkan's numbers; 0 is no format.
///
/// Rust: `pipeline::RenderPipeline.graphics`, `pipeline::GraphicsState`
#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2VGraphicsState {
    pub struct_size: u32,
    /// A `VkPrimitiveTopology`: the list of the descriptor's class, or `PATCH_LIST`. The program
    /// makes the pipeline with the topology of its draw in that class.
    pub topology: u32,
    /// A `VkFormat`.
    pub depth_format: u32,
    /// A `VkFormat`.
    pub stencil_format: u32,
    /// A `VkSampleCountFlagBits`.
    pub rasterization_samples: u32,
    /// The elements of `VkPipelineColorBlendStateCreateInfo::pAttachments`
    /// (`m2v_pipeline_get_color_attachment`).
    /// Rust: `pipeline::GraphicsState.color_attachments`
    pub color_attachment_count: u32,
    /// The attachments the fragment function may write, bit `n` for attachment `n`.
    pub color_outputs: u32,
    /// The dynamic states it is made with (`m2v_pipeline_dynamic_state`).
    /// Rust: `pipeline::GraphicsState.dynamic_states`
    pub dynamic_state_count: u32,
    /// The order Metal's blend colour is set in as the blend constants.
    pub blend_color_order: M2VBlendColorOrder,
    /// `maxVertexAmplificationCount`.
    pub max_vertex_amplification_count: u32,
    /// The sample mask, where `has_sample_mask`.
    pub sample_mask: u32,
    pub has_sample_mask: bool,
    /// `logic_op` is enabled.
    pub logic_op_enabled: bool,
    /// A `VkLogicOp`.
    pub logic_op: u32,
    pub alpha_to_coverage: bool,
    pub alpha_to_one: bool,
    pub rasterizer_discard: bool,
    /// The vertex or fragment function declares the render target's index.
    pub declares_layer: bool,
    /// The vertex function writes memory.
    pub vertex_writes_memory: bool,
    /// The vertex function chooses the viewport.
    pub writes_viewport_index: bool,
    /// The vertex function writes the point's size.
    pub writes_point_size: bool,
    /// The fragment function writes memory.
    pub fragment_writes_memory: bool,
    /// The fragment function reads `[[barycentric_coord]]`.
    pub reads_barycentric_coord: bool,
    /// The fragment function reads an input one vertex decides.
    pub reads_flat_input: bool,
    /// The fragment function reads `[[primitive_id]]`.
    pub reads_primitive_id: bool,
    /// The fragment function interpolates at a sample.
    pub interpolates_at_sample: bool,
    /// The pipeline is a tessellating one; the members below hold.
    /// Rust: `pipeline::GraphicsState.tessellation`, `pipeline::TessellationState`
    pub tessellates: bool,
    /// Rust: `pipeline::TessellationState.domain`
    pub patch_domain: M2VPatchDomain,
    /// `VkPipelineTessellationStateCreateInfo::patchControlPoints`.
    /// Rust: `pipeline::TessellationState.patch_control_points`
    pub patch_control_points: u32,
    /// The control points of a patch the function states, 0 where it states none.
    /// Rust: `pipeline::TessellationState.control_points`
    pub control_points: u32,
    /// Rust: `pipeline::TessellationState.factor_step_function`
    pub factor_step_function: M2VTessellationFactorStepFunction,
    /// Rust: `pipeline::TessellationState.control_point_index_type`
    pub control_point_index_type: M2VTessellationControlPointIndexType,
    /// Where the control stage's push constants begin.
    /// Rust: `pipeline::TessellationState.push_offset`
    pub tessellation_push_offset: u32,
}

// SAFETY: `repr(C)`, the size first; zeros are numbers and false.
unsafe impl Sized32 for M2VGraphicsState {}

/// An attachment of the pipeline's rendering information and blend state.
///
/// Rust: `pipeline::ColorAttachmentState`, `pipeline::BlendState`,
/// `pipeline::GraphicsState::color_blend_attachments`
#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2VColorAttachmentState {
    pub struct_size: u32,
    /// A `VkFormat`, 0 for an attachment that is absent.
    pub format: u32,
    /// A `VkColorComponentFlags`.
    pub write_mask: u32,
    /// It blends; the members below are `VkBlendFactor`s and `VkBlendOp`s.
    /// Rust: `pipeline::ColorAttachmentState.blend`
    pub blend: bool,
    pub src_color: u32,
    pub dst_color: u32,
    pub color_op: u32,
    pub src_alpha: u32,
    pub dst_alpha: u32,
    pub alpha_op: u32,
}

// SAFETY: `repr(C)`, the size first; zeros are numbers and false.
unsafe impl Sized32 for M2VColorAttachmentState {}

/// A vertex buffer binding of the pipeline.
///
/// Rust: `pipeline::VertexBinding`
#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2VVertexBinding {
    pub struct_size: u32,
    pub binding: u32,
    /// The index of the Metal buffer bound there.
    pub buffer_index: u32,
    /// The stride, or `M2V_NONE` where each bind states it.
    pub stride: u32,
    /// A `VkVertexInputRate`.
    pub input_rate: u32,
    /// The rate's divisor.
    pub divisor: u32,
}

// SAFETY: `repr(C)`, the size first; zeros are numbers.
unsafe impl Sized32 for M2VVertexBinding {}

/// A vertex attribute of the pipeline.
///
/// Rust: `pipeline::VertexAttribute`
#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2VVertexInputAttribute {
    pub struct_size: u32,
    pub location: u32,
    pub binding: u32,
    /// A `VkFormat`.
    pub format: u32,
    pub offset: u32,
}

// SAFETY: `repr(C)`, the size first; zeros are numbers.
unsafe impl Sized32 for M2VVertexInputAttribute {}

/// A vertex attribute the vertex shader fetches itself, of a buffer the program binds as any other.
///
/// Rust: `pipeline::PulledAttribute`
#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2VPulledAttribute {
    pub struct_size: u32,
    /// `[[attribute(attribute)]]`.
    pub attribute: u32,
    pub buffer_index: u32,
    pub format: M2VVertexFormat,
    pub offset: u32,
    /// The stride, or `M2V_NONE` where each bind states it.
    pub stride: u32,
    pub step_function: M2VVertexStepFunction,
    pub step_rate: u32,
}

// SAFETY: `repr(C)`, the size first; zeros are numbers.
unsafe impl Sized32 for M2VPulledAttribute {}

/// Writes the attachment of a pixel format with Metal's defaults at `out`: no blending, and every
/// channel written.
///
/// Metal: `MTLRenderPipelineColorAttachmentDescriptor`
/// Rust: `pipeline::ColorAttachmentDescriptor::new`
#[no_mangle]
pub unsafe extern "C" fn m2v_color_attachment_init(
    out: *mut M2VColorAttachment,
    pixel_format: M2VPixelFormat,
) -> M2VStatus {
    let run = || {
        // SAFETY: the caller's structure, by the header.
        let out = unsafe { changed(out, "out") }?;
        let of = ColorAttachmentDescriptor::new(PixelFormat::try_from(pixel_format)?);
        *out = M2VColorAttachment {
            pixel_format,
            blending_enabled: of.blending_enabled,
            source_rgb_blend_factor: of.source_rgb_blend_factor.as_raw(),
            destination_rgb_blend_factor: of.destination_rgb_blend_factor.as_raw(),
            rgb_blend_operation: of.rgb_blend_operation.as_raw(),
            source_alpha_blend_factor: of.source_alpha_blend_factor.as_raw(),
            destination_alpha_blend_factor: of.destination_alpha_blend_factor.as_raw(),
            alpha_blend_operation: of.alpha_blend_operation.as_raw(),
            write_mask: of.write_mask.as_raw(),
        };
        Ok(())
    };
    // SAFETY: no error object is asked for.
    unsafe { answer(std::ptr::null_mut(), run) }
}

/// Translates a render pipeline. Any number of threads may translate with one device at once.
///
/// Metal: `newRenderPipelineStateWithDescriptor:options:reflection:error:`
/// Rust: `device::Device::compile_render_pipeline`
#[no_mangle]
pub unsafe extern "C" fn m2v_device_create_render_pipeline(
    device: *const M2VDevice,
    descriptor: *const M2VRenderPipelineDescriptor,
    budget: *const M2VBudget,
    out: *mut *mut M2VPipeline,
    error: *mut *mut M2VError,
) -> M2VStatus {
    let make = || {
        // SAFETY: the caller's objects and structures, by the header.
        let (budget, device, descriptor) = unsafe {
            (
                budget_of(budget)?,
                seen(device, "device")?,
                descriptor_of(descriptor)?,
            )
        };
        let made = device
            .device
            .compile_render_pipeline(&descriptor, &budget)?;
        Ok(M2VPipeline::render(made))
    };
    // SAFETY: the caller's pointers, by the header.
    unsafe { create(out, error, make) }
}

/// Writes the 32 bytes of the key the pipeline of `descriptor` has at `key`: the name to store its
/// artifact under, and to look for it by. It reads the functions, and so takes a budget, but
/// translates nothing.
///
/// Rust: `device::Device::render_pipeline_key`, `pipeline::RenderPipelineKeys.pipeline`
#[no_mangle]
pub unsafe extern "C" fn m2v_device_get_render_pipeline_key(
    device: *const M2VDevice,
    descriptor: *const M2VRenderPipelineDescriptor,
    budget: *const M2VBudget,
    key: *mut u8,
    error: *mut *mut M2VError,
) -> M2VStatus {
    let run = || {
        // SAFETY: the caller's objects and structures, and 32 bytes, by the header.
        let (budget, device, descriptor, key) = unsafe {
            (
                budget_of(budget)?,
                seen(device, "device")?,
                descriptor_of(descriptor)?,
                changed(key.cast::<[u8; 32]>(), "key")?,
            )
        };
        let keys = device.device.render_pipeline_key(&descriptor, &budget)?;
        *key = *PipelineKey::digest(&keys.pipeline);
        Ok(())
    };
    // SAFETY: the caller's pointer, by the header.
    unsafe { answer(error, run) }
}

/// The graphics state of a render pipeline.
fn graphics(pipeline: &M2VPipeline) -> Result<&GraphicsState, Fault> {
    match &pipeline.made {
        Made::Render(made) => Ok(&made.graphics),
        Made::Compute(_) => Err(Fault::argument("the pipeline is no render pipeline")),
    }
}

/// The vertex input of a render pipeline.
fn vertex_input(pipeline: &M2VPipeline) -> Result<&VertexInputState, Fault> {
    match &pipeline.made {
        Made::Render(made) => Ok(&made.vertex_input),
        Made::Compute(_) => Err(Fault::argument("the pipeline is no render pipeline")),
    }
}

/// Writes the fixed state of a render pipeline at `out`; `M2VStatusInvalidArgument` of another kind.
#[no_mangle]
pub unsafe extern "C" fn m2v_pipeline_get_graphics_state(
    pipeline: *const M2VPipeline,
    out: *mut M2VGraphicsState,
) -> M2VStatus {
    let of = |pipeline: &M2VPipeline| {
        let of = graphics(pipeline)?;
        let format = |format: Option<translator::vk::Format>| {
            format.map_or(0, |format| format.as_raw() as u32)
        };
        let tessellation = of.tessellation.as_ref();
        Ok(M2VGraphicsState {
            struct_size: 0,
            topology: of.topology.as_raw() as u32,
            depth_format: format(of.depth_format),
            stencil_format: format(of.stencil_format),
            rasterization_samples: of.rasterization_samples.as_raw(),
            color_attachment_count: of.color_attachments.len() as u32,
            color_outputs: of.color_outputs,
            dynamic_state_count: of.dynamic_states.len() as u32,
            blend_color_order: blend_color_order(&of.blend_color_order),
            max_vertex_amplification_count: of.max_vertex_amplification_count,
            sample_mask: of.sample_mask.unwrap_or(0),
            has_sample_mask: of.sample_mask.is_some(),
            logic_op_enabled: of.logic_op.is_some(),
            logic_op: of.logic_op.map_or(0, |op| op.as_raw() as u32),
            alpha_to_coverage: of.alpha_to_coverage,
            alpha_to_one: of.alpha_to_one,
            rasterizer_discard: of.rasterizer_discard,
            declares_layer: of.declares_layer,
            vertex_writes_memory: of.vertex_writes_memory,
            writes_viewport_index: of.writes_viewport_index,
            writes_point_size: of.writes_point_size,
            fragment_writes_memory: of.fragment_writes_memory,
            reads_barycentric_coord: of.reads_barycentric_coord,
            reads_flat_input: of.reads_flat_input,
            reads_primitive_id: of.reads_primitive_id,
            interpolates_at_sample: of.interpolates_at_sample,
            tessellates: tessellation.is_some(),
            patch_domain: tessellation.map_or(0, |of| patch_domain(&of.domain)),
            patch_control_points: tessellation.map_or(0, |of| of.patch_control_points),
            control_points: tessellation.map_or(0, |of| of.control_points),
            factor_step_function: tessellation.map_or(0, |of| of.factor_step_function.as_raw()),
            control_point_index_type: tessellation
                .map_or(0, |of| of.control_point_index_type.as_raw()),
            tessellation_push_offset: tessellation.map_or(0, |of| of.push_offset),
        })
    };
    // SAFETY: a pipeline and the caller's structure, by the header.
    unsafe { give(pipeline, out, of) }
}

/// Dynamic state `index` of a render pipeline, a `VkDynamicState`; `M2V_NONE` where there is none.
#[no_mangle]
pub unsafe extern "C" fn m2v_pipeline_dynamic_state(
    pipeline: *const M2VPipeline,
    index: usize,
) -> u32 {
    let of = |pipeline: &M2VPipeline| {
        let state = graphics(pipeline)
            .ok()
            .and_then(|of| of.dynamic_states.get(index));
        state.map_or(M2V_NONE, |state| state.as_raw() as u32)
    };
    // SAFETY: a pipeline, by the header.
    unsafe { crate::border::read(pipeline, M2V_NONE, of) }
}

/// Writes colour attachment `index` at `out`. Past Metal's attachments lie the second planes of the
/// formats that have one.
#[no_mangle]
pub unsafe extern "C" fn m2v_pipeline_get_color_attachment(
    pipeline: *const M2VPipeline,
    index: usize,
    out: *mut M2VColorAttachmentState,
) -> M2VStatus {
    let of = |pipeline: &M2VPipeline| {
        let of = graphics(pipeline)?;
        let attachment = item(&of.color_attachments, index, "attachment")?;
        let blends = of.color_blend_attachments();
        let (write_mask, blend) = *item(&blends, index, "attachment")?;
        let factor = |of: Option<i32>| of.map_or(0, |of| of as u32);
        let blend = blend.as_ref();
        Ok(M2VColorAttachmentState {
            struct_size: 0,
            format: factor(attachment.as_ref().map(|of| of.format.as_raw())),
            write_mask: write_mask.as_raw(),
            blend: blend.is_some(),
            src_color: factor(blend.map(|of| of.src_color.as_raw())),
            dst_color: factor(blend.map(|of| of.dst_color.as_raw())),
            color_op: factor(blend.map(|of| of.color_op.as_raw())),
            src_alpha: factor(blend.map(|of| of.src_alpha.as_raw())),
            dst_alpha: factor(blend.map(|of| of.dst_alpha.as_raw())),
            alpha_op: factor(blend.map(|of| of.alpha_op.as_raw())),
        })
    };
    // SAFETY: a pipeline and the caller's structure, by the header.
    unsafe { give(pipeline, out, of) }
}

/// The stride a program reads: `M2V_NONE` where each bind states it.
fn stride_of(stride: VertexStride) -> u32 {
    match stride {
        VertexStride::Static(stride) => stride,
        VertexStride::PerBind => M2V_NONE,
    }
}

/// Writes vertex binding `index` at `out`; `M2VStatusInvalidArgument` past the last.
///
/// Rust: `pipeline::RenderPipeline.vertex_input`, `pipeline::VertexInputState.bindings`
#[no_mangle]
pub unsafe extern "C" fn m2v_pipeline_get_vertex_binding(
    pipeline: *const M2VPipeline,
    index: usize,
    out: *mut M2VVertexBinding,
) -> M2VStatus {
    let of = |pipeline: &M2VPipeline| {
        let binding = item(&vertex_input(pipeline)?.bindings, index, "binding")?;
        Ok(M2VVertexBinding {
            struct_size: 0,
            binding: binding.binding,
            buffer_index: binding.buffer_index,
            stride: stride_of(binding.stride),
            input_rate: binding.input_rate.as_raw() as u32,
            divisor: binding.divisor,
        })
    };
    // SAFETY: a pipeline and the caller's structure, by the header.
    unsafe { give(pipeline, out, of) }
}

/// Writes vertex attribute `index` at `out`; `M2VStatusInvalidArgument` past the last.
///
/// Rust: `pipeline::VertexInputState.attributes`
#[no_mangle]
pub unsafe extern "C" fn m2v_pipeline_get_vertex_attribute(
    pipeline: *const M2VPipeline,
    index: usize,
    out: *mut M2VVertexInputAttribute,
) -> M2VStatus {
    let of = |pipeline: &M2VPipeline| {
        let attribute = item(&vertex_input(pipeline)?.attributes, index, "attribute")?;
        Ok(M2VVertexInputAttribute {
            struct_size: 0,
            location: attribute.location,
            binding: attribute.binding,
            format: attribute.format.as_raw() as u32,
            offset: attribute.offset,
        })
    };
    // SAFETY: a pipeline and the caller's structure, by the header.
    unsafe { give(pipeline, out, of) }
}

/// Writes fetched attribute `index` at `out`; `M2VStatusInvalidArgument` past the last.
///
/// Rust: `pipeline::VertexInputState.pulled`
#[no_mangle]
pub unsafe extern "C" fn m2v_pipeline_get_pulled_attribute(
    pipeline: *const M2VPipeline,
    index: usize,
    out: *mut M2VPulledAttribute,
) -> M2VStatus {
    let of = |pipeline: &M2VPipeline| {
        let attribute = item(&vertex_input(pipeline)?.pulled, index, "attribute")?;
        Ok(M2VPulledAttribute {
            struct_size: 0,
            attribute: attribute.attribute,
            buffer_index: attribute.buffer_index,
            format: attribute.format.as_raw(),
            offset: attribute.offset,
            stride: stride_of(attribute.stride),
            step_function: attribute.step_function.as_raw(),
            step_rate: attribute.step_rate,
        })
    };
    // SAFETY: a pipeline and the caller's structure, by the header.
    unsafe { give(pipeline, out, of) }
}

/// The Rust form of a colour attachment, `None` of one without a format.
fn color_attachment(of: &M2VColorAttachment) -> Result<Option<ColorAttachmentDescriptor>, Fault> {
    if of.pixel_format == 0 {
        return Ok(None);
    }
    let mut to = ColorAttachmentDescriptor::new(PixelFormat::try_from(of.pixel_format)?);
    to.blending_enabled = of.blending_enabled;
    to.source_rgb_blend_factor = BlendFactor::try_from(of.source_rgb_blend_factor)?;
    to.destination_rgb_blend_factor = BlendFactor::try_from(of.destination_rgb_blend_factor)?;
    to.rgb_blend_operation = BlendOperation::try_from(of.rgb_blend_operation)?;
    to.source_alpha_blend_factor = BlendFactor::try_from(of.source_alpha_blend_factor)?;
    to.destination_alpha_blend_factor = BlendFactor::try_from(of.destination_alpha_blend_factor)?;
    to.alpha_blend_operation = BlendOperation::try_from(of.alpha_blend_operation)?;
    to.write_mask = ColorWriteMask::try_from(of.write_mask)?;
    Ok(Some(to))
}

/// The Rust form of the descriptor at `descriptor`.
///
/// # Safety
///
/// `descriptor` is null or a caller's structure, what it points to null or alive.
unsafe fn descriptor_of(
    descriptor: *const M2VRenderPipelineDescriptor,
) -> Result<RenderPipelineDescriptor, Fault> {
    // SAFETY: by the caller.
    let given = unsafe { take(descriptor, "descriptor") }?;
    // SAFETY: by the caller.
    let vertex = unsafe { function_of(given.vertex, "vertex") }?;
    let mut of = RenderPipelineDescriptor::new(StageSource::Function(vertex));
    if !given.fragment.is_null() {
        // SAFETY: by the caller.
        let fragment = unsafe { function_of(given.fragment, "fragment") }?;
        of.fragment = Some(StageSource::Function(fragment));
    }
    let of_zero = |count: u32| count.max(1);
    of.raster_sample_count = of_zero(given.raster_sample_count);
    of.max_vertex_amplification_count = of_zero(given.max_vertex_amplification_count);
    of.max_vertex_call_stack_depth = of_zero(given.max_vertex_call_stack_depth);
    of.max_fragment_call_stack_depth = of_zero(given.max_fragment_call_stack_depth);
    let format = |format: M2VPixelFormat| match format {
        0 => Ok(None),
        _ => PixelFormat::try_from(format).map(Some),
    };
    of.depth_format = format(given.depth_format)?;
    of.stencil_format = format(given.stencil_format)?;
    of.input_primitive_topology = PrimitiveTopologyClass::try_from(given.input_primitive_topology)?;
    of.rasterization_enabled = !given.rasterization_disabled;
    of.alpha_to_coverage = given.alpha_to_coverage;
    of.alpha_to_one = given.alpha_to_one;
    of.support_indirect_command_buffers = given.support_indirect_command_buffers;
    of.support_adding_vertex_binary_functions = given.support_adding_vertex_binary_functions;
    of.support_adding_fragment_binary_functions = given.support_adding_fragment_binary_functions;
    of.texture_write_rounding_mode =
        TextureWriteRoundingMode::from_raw(u64::from(given.texture_write_rounding_mode))?;
    // SAFETY: by the caller, its arrays.
    let (colors, attributes, layouts, buffers) = unsafe {
        (
            slice(
                given.color_attachments,
                given.color_attachment_count,
                "color_attachments",
            )?,
            slice(
                given.vertex_attributes,
                given.vertex_attribute_count,
                "vertex_attributes",
            )?,
            slice(
                given.vertex_layouts,
                given.vertex_layout_count,
                "vertex_layouts",
            )?,
            [
                slice(
                    given.vertex_buffers,
                    given.vertex_buffer_count,
                    "vertex_buffers",
                )?,
                slice(
                    given.fragment_buffers,
                    given.fragment_buffer_count,
                    "fragment_buffers",
                )?,
            ],
        )
    };
    if colors.len() > of.color_attachments.len() {
        return Err(Fault::argument(format!(
            "{} colour attachments, more than Metal's {}",
            colors.len(),
            of.color_attachments.len()
        )));
    }
    for (to, color) in of.color_attachments.iter_mut().zip(colors) {
        *to = color_attachment(color)?;
    }
    if !(attributes.is_empty() && layouts.is_empty()) {
        let mut vertex = VertexDescriptor::new();
        for attribute in attributes {
            let format = VertexFormat::try_from(attribute.format)?;
            let to =
                VertexAttributeDescriptor::new(format, attribute.offset, attribute.buffer_index);
            vertex.attributes.insert(attribute.index, to);
        }
        for layout in layouts {
            let stride = (layout.stride != M2V_NONE).then_some(layout.stride);
            let mut to = VertexBufferLayoutDescriptor::new(stride);
            to.step_function = VertexStepFunction::try_from(layout.step_function)?;
            to.step_rate = layout.step_rate;
            vertex.layouts.insert(layout.index, to);
        }
        of.vertex_descriptor = Some(vertex);
    }
    for (to, buffers) in [&mut of.vertex_buffers, &mut of.fragment_buffers]
        .into_iter()
        .zip(buffers)
    {
        for buffer in buffers {
            to.insert(buffer.index, Mutability::try_from(buffer.mutability)?);
        }
    }
    if !given.tessellation.is_null() {
        // SAFETY: by the caller.
        let given = unsafe { take(given.tessellation, "tessellation") }?;
        let mut to = TessellationDescriptor::default();
        to.partition_mode = TessellationPartitionMode::try_from(given.partition_mode)?;
        if given.max_tessellation_factor != 0 {
            to.max_tessellation_factor = given.max_tessellation_factor;
        }
        to.factor_scale_enabled = given.factor_scale_enabled;
        to.factor_format = TessellationFactorFormat::try_from(given.factor_format)?;
        to.control_point_index_type =
            TessellationControlPointIndexType::try_from(given.control_point_index_type)?;
        to.factor_step_function =
            TessellationFactorStepFunction::try_from(given.factor_step_function)?;
        to.output_winding_order = Winding::try_from(given.output_winding_order)?;
        of.tessellation = Some(to);
    }
    Ok(of)
}
