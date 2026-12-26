//! The case vocabulary's pipeline descriptors as the translator's types: the fields this side
//! states on the runtime's descriptors, mapped apart from any device so a test can hold their
//! values (`tests::the_runtime_side_states_each_field_as_itself`). Each function takes its
//! description apart without a `..`, so a field it does not read is a compile error.

use crate::case::{Answer, Failure, StageInput, TextureRole};
use crate::render::{
    Blend, ColorState, PrivateState, RenderPipelineSpec, TessellationState, VertexAttribute,
    VertexBufferLayout, VertexLayout, VertexStride,
};
use metal2vulkan::metal::TextureUsage;
use metal2vulkan::pipeline::{
    ColorAttachmentDescriptor, PrivateRenderState, StageInputAttributeDescriptor,
    StageInputDescriptor, StageInputLayoutDescriptor, VertexAttributeDescriptor,
    VertexBufferLayoutDescriptor, VertexDescriptor,
};

/// The usage a texture's role is.
pub(crate) fn usage_of(role: TextureRole) -> TextureUsage {
    match role {
        TextureRole::Read => TextureUsage::SHADER_READ,
        TextureRole::Write => TextureUsage::SHADER_WRITE,
        TextureRole::ReadWrite => TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE,
        TextureRole::RenderTarget => TextureUsage::RENDER_TARGET,
    }
}

/// Every field of a case's [`RenderPipelineSpec`] **except its two stages**, as the runtime side
/// states them on the pipeline descriptor.
///
/// A whole `RenderPipelineDescriptor` cannot be built without a device: its `new` takes a
/// `StageSource`, and neither a `Function` nor a `CompiledFunction` can be made without one. So the
/// stage-independent fields are mapped into this value first and copied onto the descriptor after.
pub(crate) struct PipelineFields {
    pub color_attachments: [Option<ColorAttachmentDescriptor>; 8],
    pub depth_format: Option<metal2vulkan::metal::PixelFormat>,
    pub stencil_format: Option<metal2vulkan::metal::PixelFormat>,
    pub raster_sample_count: u32,
    pub rasterization_enabled: bool,
    pub vertex_descriptor: Option<VertexDescriptor>,
    pub support_indirect_command_buffers: bool,
    /// The tessellation fields, where the case states them.
    pub tessellation: Option<metal2vulkan::pipeline::TessellationDescriptor>,
    pub alpha_to_coverage: bool,
    pub alpha_to_one: bool,
    pub input_primitive_topology: metal2vulkan::metal::PrimitiveTopologyClass,
    pub max_vertex_amplification_count: u32,
    pub private: PrivateRenderState,
}

/// [`PipelineFields`] of `spec`: `Err` where the spec names a colour attachment past the eight a
/// Metal pipeline holds.
pub(crate) fn pipeline_fields(spec: &RenderPipelineSpec<'_>) -> Answer<PipelineFields> {
    let RenderPipelineSpec {
        // The caller's: the stages take the device.
        vertex: _,
        fragment: _,
        linked: _,
        colors,
        depth_format,
        stencil_format,
        samples,
        vertex_layout,
        rasterization,
        // The runtime takes a pipeline's label nowhere.
        label: _,
        support_indirect_command_buffers,
        tessellation,
        alpha_to_coverage,
        alpha_to_one,
        input_primitive_topology,
        private,
        // How Metal's descriptor object is written: the runtime's is a struct.
        assigned_arrays: _,
        amplification,
    } = *spec;
    let mut color_attachments: [Option<ColorAttachmentDescriptor>; 8] = Default::default();
    for (at, color) in colors.iter().enumerate() {
        let Some(color) = color else { continue };
        let attachment = color_attachments
            .get_mut(at)
            .ok_or_else(|| Failure::named("NoSuchAttachment", format!("color {at}")))?;
        *attachment = Some(color_descriptor(color));
    }
    Ok(PipelineFields {
        color_attachments,
        depth_format,
        stencil_format,
        raster_sample_count: samples,
        rasterization_enabled: rasterization,
        vertex_descriptor: vertex_layout.as_ref().map(vertex_descriptor),
        support_indirect_command_buffers,
        tessellation: tessellation.as_ref().map(tessellation_descriptor),
        alpha_to_coverage,
        alpha_to_one,
        input_primitive_topology,
        max_vertex_amplification_count: amplification,
        private: private_state(&private),
    })
}

/// The runtime's private state for `state`: each field Metal's default where no setter is sent.
fn private_state(state: &PrivateState) -> PrivateRenderState {
    let PrivateState {
        sample_mask,
        sample_coverage,
        sample_coverage_invert,
        alpha_test,
        logic_operation,
        open_gl_mode,
        depth_stencil_write_disabled,
        clip_distance_enable_mask,
        point_coord_lower_left,
        point_size_output_vs,
        two_side,
        fragment_depth_compare_clamp_mask,
    } = *state;
    let mut made = PrivateRenderState::new();
    if let Some(mask) = sample_mask {
        made.sample_mask = mask;
    }
    if let Some(bits) = sample_coverage {
        made.sample_coverage = f32::from_bits(bits);
    }
    if let Some(mask) = clip_distance_enable_mask {
        made.clip_distance_enable_mask = mask;
    }
    if let Some(mask) = fragment_depth_compare_clamp_mask {
        made.fragment_depth_compare_clamp_mask = mask;
    }
    if let Some(function) = alpha_test {
        made.alpha_test_enabled = true;
        made.alpha_test_function = function;
    }
    if let Some(operation) = logic_operation {
        made.logic_operation_enabled = true;
        made.logic_operation = operation;
    }
    made.open_gl_mode_enabled = open_gl_mode;
    made.sample_coverage_invert = sample_coverage_invert;
    made.depth_stencil_write_disabled = depth_stencil_write_disabled;
    made.point_coord_lower_left = point_coord_lower_left;
    made.point_size_output_vs = point_size_output_vs;
    made.two_side_enabled = two_side;
    made
}

/// The runtime's `TessellationDescriptor` for `state`: every field the case names, since the
/// vocabulary is Metal's own and there is no second spelling to keep in step.
pub(crate) fn tessellation_descriptor(
    state: &TessellationState,
) -> metal2vulkan::pipeline::TessellationDescriptor {
    let TessellationState {
        max_factor,
        partition,
        factor_format,
        factor_step,
        winding,
        control_point_index_type,
        factor_scale_enabled,
    } = *state;
    let mut descriptor = metal2vulkan::pipeline::TessellationDescriptor::default();
    descriptor.max_tessellation_factor = max_factor;
    descriptor.partition_mode = partition;
    descriptor.factor_format = factor_format;
    descriptor.factor_step_function = factor_step;
    descriptor.output_winding_order = winding;
    descriptor.control_point_index_type = control_point_index_type;
    descriptor.factor_scale_enabled = factor_scale_enabled;
    descriptor
}

/// The runtime's vertex descriptor for `layout`: the same attribute indices, buffer indices and
/// step functions the case states, so both sides fetch the same way.
pub(crate) fn vertex_descriptor(layout: &VertexLayout<'_>) -> VertexDescriptor {
    let mut descriptor = VertexDescriptor::new();
    let VertexLayout {
        attributes,
        layouts,
    } = *layout;
    for attribute in attributes {
        let VertexAttribute {
            index,
            format,
            offset,
            buffer,
        } = *attribute;
        let held = VertexAttributeDescriptor::new(format, offset, buffer);
        descriptor.attributes.insert(index, held);
    }
    for layout in layouts {
        let VertexBufferLayout {
            index,
            stride,
            step,
            rate,
        } = *layout;
        // `None` is the runtime's spelling of `MTLBufferLayoutStrideDynamic`, which is the
        // sentinel the suite's vocabulary states as its own variant.
        let mut held = VertexBufferLayoutDescriptor::new(match stride {
            VertexStride::Bytes(stride) => Some(stride),
            VertexStride::Dynamic => None,
        });
        held.step_function = step;
        held.step_rate = rate;
        descriptor.layouts.insert(index, held);
    }
    descriptor
}

/// The runtime's stage-input descriptor for `stage_input`: the same attribute indices, buffer
/// indices, formats, strides, steps and rates, since the case's vocabulary is Metal's own.
pub(crate) fn stage_input_descriptor(stage_input: &StageInput) -> StageInputDescriptor {
    let mut descriptor = StageInputDescriptor::new();
    for attribute in &stage_input.attributes {
        descriptor.attributes.insert(
            attribute.index,
            StageInputAttributeDescriptor::new(
                attribute.format,
                attribute.offset,
                attribute.buffer_index,
            ),
        );
    }
    for layout in &stage_input.layouts {
        let mut written = StageInputLayoutDescriptor::new(layout.stride);
        written.step_function = layout.step_function;
        written.step_rate = layout.step_rate;
        descriptor.layouts.insert(layout.buffer_index, written);
    }
    descriptor.index_type = stage_input.index_type;
    descriptor.index_buffer_index = stage_input.index_buffer_index;
    descriptor
}

/// The runtime's color attachment descriptor for one the case states: every field of
/// [`ColorState`] reaches it, because the case's vocabulary is Metal's own and the two sides must
/// give the two implementations the same descriptor.
pub(crate) fn color_descriptor(color: &ColorState) -> ColorAttachmentDescriptor {
    let ColorState {
        format,
        write_mask,
        blend,
    } = *color;
    let mut made = ColorAttachmentDescriptor::new(format);
    made.write_mask = write_mask;
    if let Some(blend) = blend {
        let Blend {
            source_rgb,
            destination_rgb,
            rgb,
            source_alpha,
            destination_alpha,
            alpha,
        } = blend;
        made.blending_enabled = true;
        made.source_rgb_blend_factor = source_rgb;
        made.destination_rgb_blend_factor = destination_rgb;
        made.rgb_blend_operation = rgb;
        made.source_alpha_blend_factor = source_alpha;
        made.destination_alpha_blend_factor = destination_alpha;
        made.alpha_blend_operation = alpha;
    }
    made
}
