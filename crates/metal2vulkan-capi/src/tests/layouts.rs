// Written by scripts/capi-header/header.py; do not edit.
// The header's structures, member by member.

layouts! {
    border::M2VString {
        data "data",
        size "size",
    }
    error::M2VLocation {
        struct_size "struct_size",
        kind "kind",
        function "function",
        block "block",
        instruction "instruction",
        argument "argument",
        attachment "attachment",
        color "color",
    }
    budget::M2VBudget {
        struct_size "struct_size",
        nanoseconds "nanoseconds",
        cancel "cancel",
    }
    library::M2VFunctionInfo {
        struct_size "struct_size",
        stage "stage",
        name "name",
        air_hash "air_hash",
        constant_count "constant_count",
    }
    library::M2VFunctionConstant {
        struct_size "struct_size",
        index "index",
        name "name",
        type_ "type",
    }
    device::M2VDeviceProperties {
        struct_size "struct_size",
        argument_buffers_tier "argument_buffers_tier",
        read_write_texture_tier "read_write_texture_tier",
        max_texture_dimension_2d "max_texture_dimension_2d",
        max_threadgroup_memory_length "max_threadgroup_memory_length",
        max_total_threads_per_threadgroup "max_total_threads_per_threadgroup",
        max_threads_per_threadgroup "max_threads_per_threadgroup",
        thread_execution_width "thread_execution_width",
        raster_sample_counts "raster_sample_counts",
        supports_32bit_float_filtering "supports_32bit_float_filtering",
        supports_depth24_stencil8 "supports_depth24_stencil8",
        max_buffer_length "max_buffer_length",
    }
    compute::M2VLinkedFunction {
        list "list",
        group "group",
        function "function",
        constants "constants",
        specialized_name "specialized_name",
        precompiled "precompiled",
    }
    compute::M2VFunctionDescriptor {
        struct_size "struct_size",
        function "function",
        constants "constants",
        linked_functions "linked_functions",
        linked_function_count "linked_function_count",
    }
    compute::M2VBufferMutability {
        index "index",
        mutability "mutability",
    }
    compute::M2VStageInputAttribute {
        index "index",
        format "format",
        offset "offset",
        buffer_index "buffer_index",
    }
    compute::M2VStageInputLayout {
        index "index",
        stride "stride",
        step_function "step_function",
        step_rate "step_rate",
    }
    compute::M2VComputePipelineDescriptor {
        struct_size "struct_size",
        max_total_threads_per_threadgroup "max_total_threads_per_threadgroup",
        kernel "kernel",
        required_threads_per_threadgroup "required_threads_per_threadgroup",
        max_call_stack_depth "max_call_stack_depth",
        threadgroup_size_is_multiple_of_execution_width "threadgroup_size_is_multiple_of_execution_width",
        support_indirect_command_buffers "support_indirect_command_buffers",
        support_adding_binary_functions "support_adding_binary_functions",
        needs_custom_border_color_samplers "needs_custom_border_color_samplers",
        open_cl_mode "open_cl_mode",
        buffers "buffers",
        buffer_count "buffer_count",
        stage_input_attributes "stage_input_attributes",
        stage_input_attribute_count "stage_input_attribute_count",
        stage_input_layouts "stage_input_layouts",
        stage_input_layout_count "stage_input_layout_count",
        stage_input_index_type "stage_input_index_type",
        stage_input_index_buffer_index "stage_input_index_buffer_index",
    }
    pipeline::M2VSlotRef {
        stage "stage",
        slot_class "slot_class",
        index "index",
    }
    pipeline::M2VStageModule {
        struct_size "struct_size",
        stage "stage",
        words "words",
        word_count "word_count",
        entry_point "entry_point",
        flags "flags",
        required_subgroup_size "required_subgroup_size",
        private_bytes "private_bytes",
        constant_data_size "constant_data_size",
        constant_count "constant_count",
        note_count "note_count",
    }
    pipeline::M2VSpecConstant {
        struct_size "struct_size",
        id "id",
        key "key",
        axis "axis",
        index "index",
        stage "stage",
        handles "handles",
        size "size",
        default_value "default_value",
    }
    pipeline::M2VSpecValue {
        id "id",
        value "value",
    }
    pipeline::M2VDescriptorSetLayout {
        struct_size "struct_size",
        set "set",
        flags "flags",
        binding_count "binding_count",
    }
    pipeline::M2VDescriptorBinding {
        struct_size "struct_size",
        binding "binding",
        descriptor_type "descriptor_type",
        count "count",
        stages "stages",
        flags "flags",
        source "source",
        slot "slot",
        level "level",
        index "index",
    }
    pipeline::M2VPushConstantRange {
        struct_size "struct_size",
        stages "stages",
        offset "offset",
        size "size",
    }
    pipeline::M2VPushStage {
        struct_size "struct_size",
        stage "stage",
        offset "offset",
        size "size",
        block_size "block_size",
        tail_word "tail_word",
        field_count "field_count",
    }
    pipeline::M2VPushField {
        struct_size "struct_size",
        kind "kind",
        in_block "in_block",
        offset "offset",
        size "size",
        slot "slot",
        index "index",
        sampled_type "sampled_type",
        sampler_words "sampler_words",
        sampler_compares "sampler_compares",
        sampler_integers "sampler_integers",
    }
    pipeline::M2VSlot {
        struct_size "struct_size",
        slot "slot",
        reads "reads",
        writes "writes",
        buffer_form "buffer_form",
        buffer_kind "buffer_kind",
        attributes_alone "attributes_alone",
        window_bounded "window_bounded",
        window_start "window_start",
        window_size "window_size",
        texture_type "texture_type",
        sampled_type "sampled_type",
        samples "samples",
        compares "compares",
        storage "storage",
        declared_format "declared_format",
        rows "rows",
    }
    pipeline::M2VDependency {
        struct_size "struct_size",
        kind "kind",
        slot "slot",
        stage "stage",
        values "values",
    }
    pipeline::M2VPipelineReach {
        struct_size "struct_size",
        writes_memory "writes_memory",
        reaches_unbound "reaches_unbound",
        reads_unbound "reads_unbound",
        writes_unbound "writes_unbound",
        writes_unbound_textures "writes_unbound_textures",
        unbound_storage_textures "unbound_storage_textures",
        reaches_command_buffers "reaches_command_buffers",
        handle_float_images "handle_float_images",
        handle_float_writes "handle_float_writes",
        handle_texel_reads "handle_texel_reads",
        handle_samplers "handle_samplers",
    }
    pipeline::M2VComputePipelineInfo {
        struct_size "struct_size",
        max_total_threads_per_threadgroup "max_total_threads_per_threadgroup",
        metal_max_total_threads_per_threadgroup "metal_max_total_threads_per_threadgroup",
        thread_execution_width "thread_execution_width",
        static_threadgroup_memory_length "static_threadgroup_memory_length",
        support_indirect_command_buffers "support_indirect_command_buffers",
        buffers_read_only "buffers_read_only",
        buffers_written "buffers_written",
        buffers_reloaded "buffers_reloaded",
        loads_pointers "loads_pointers",
    }
    render::M2VColorAttachment {
        pixel_format "pixel_format",
        blending_enabled "blending_enabled",
        source_rgb_blend_factor "source_rgb_blend_factor",
        destination_rgb_blend_factor "destination_rgb_blend_factor",
        rgb_blend_operation "rgb_blend_operation",
        source_alpha_blend_factor "source_alpha_blend_factor",
        destination_alpha_blend_factor "destination_alpha_blend_factor",
        alpha_blend_operation "alpha_blend_operation",
        write_mask "write_mask",
    }
    render::M2VVertexAttribute {
        index "index",
        format "format",
        offset "offset",
        buffer_index "buffer_index",
    }
    render::M2VVertexBufferLayout {
        index "index",
        stride "stride",
        step_function "step_function",
        step_rate "step_rate",
    }
    render::M2VTessellationDescriptor {
        struct_size "struct_size",
        partition_mode "partition_mode",
        max_tessellation_factor "max_tessellation_factor",
        factor_scale_enabled "factor_scale_enabled",
        factor_format "factor_format",
        control_point_index_type "control_point_index_type",
        factor_step_function "factor_step_function",
        output_winding_order "output_winding_order",
    }
    render::M2VRenderPipelineDescriptor {
        struct_size "struct_size",
        raster_sample_count "raster_sample_count",
        vertex "vertex",
        fragment "fragment",
        color_attachments "color_attachments",
        color_attachment_count "color_attachment_count",
        depth_format "depth_format",
        stencil_format "stencil_format",
        vertex_attributes "vertex_attributes",
        vertex_attribute_count "vertex_attribute_count",
        vertex_layouts "vertex_layouts",
        vertex_layout_count "vertex_layout_count",
        input_primitive_topology "input_primitive_topology",
        rasterization_disabled "rasterization_disabled",
        alpha_to_coverage "alpha_to_coverage",
        alpha_to_one "alpha_to_one",
        support_indirect_command_buffers "support_indirect_command_buffers",
        support_adding_vertex_binary_functions "support_adding_vertex_binary_functions",
        support_adding_fragment_binary_functions "support_adding_fragment_binary_functions",
        max_vertex_amplification_count "max_vertex_amplification_count",
        max_vertex_call_stack_depth "max_vertex_call_stack_depth",
        max_fragment_call_stack_depth "max_fragment_call_stack_depth",
        texture_write_rounding_mode "texture_write_rounding_mode",
        tessellation "tessellation",
        vertex_buffers "vertex_buffers",
        vertex_buffer_count "vertex_buffer_count",
        fragment_buffers "fragment_buffers",
        fragment_buffer_count "fragment_buffer_count",
    }
    render::M2VGraphicsState {
        struct_size "struct_size",
        topology "topology",
        depth_format "depth_format",
        stencil_format "stencil_format",
        rasterization_samples "rasterization_samples",
        color_attachment_count "color_attachment_count",
        color_outputs "color_outputs",
        dynamic_state_count "dynamic_state_count",
        blend_color_order "blend_color_order",
        max_vertex_amplification_count "max_vertex_amplification_count",
        sample_mask "sample_mask",
        has_sample_mask "has_sample_mask",
        logic_op_enabled "logic_op_enabled",
        logic_op "logic_op",
        alpha_to_coverage "alpha_to_coverage",
        alpha_to_one "alpha_to_one",
        rasterizer_discard "rasterizer_discard",
        declares_layer "declares_layer",
        vertex_writes_memory "vertex_writes_memory",
        writes_viewport_index "writes_viewport_index",
        writes_point_size "writes_point_size",
        fragment_writes_memory "fragment_writes_memory",
        reads_barycentric_coord "reads_barycentric_coord",
        reads_flat_input "reads_flat_input",
        reads_primitive_id "reads_primitive_id",
        interpolates_at_sample "interpolates_at_sample",
        tessellates "tessellates",
        patch_domain "patch_domain",
        patch_control_points "patch_control_points",
        control_points "control_points",
        factor_step_function "factor_step_function",
        control_point_index_type "control_point_index_type",
        tessellation_push_offset "tessellation_push_offset",
    }
    render::M2VColorAttachmentState {
        struct_size "struct_size",
        format "format",
        write_mask "write_mask",
        blend "blend",
        src_color "src_color",
        dst_color "dst_color",
        color_op "color_op",
        src_alpha "src_alpha",
        dst_alpha "dst_alpha",
        alpha_op "alpha_op",
    }
    render::M2VVertexBinding {
        struct_size "struct_size",
        binding "binding",
        buffer_index "buffer_index",
        stride "stride",
        input_rate "input_rate",
        divisor "divisor",
    }
    render::M2VVertexInputAttribute {
        struct_size "struct_size",
        location "location",
        binding "binding",
        format "format",
        offset "offset",
    }
    render::M2VPulledAttribute {
        struct_size "struct_size",
        attribute "attribute",
        buffer_index "buffer_index",
        format "format",
        offset "offset",
        stride "stride",
        step_function "step_function",
        step_rate "step_rate",
    }
}
