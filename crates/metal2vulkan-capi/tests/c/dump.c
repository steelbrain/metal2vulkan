/* Everything the C interface says of the libraries on its command line and of their pipelines, one value
 * a line. tests/package/dump.rs writes the same of the Rust interface, and a test compares the two.
 *
 *     dump PROFILE.json LIBRARY...
 */
#include <metal2vulkan.h>

#include <stdio.h>
#include <stdlib.h>

static void number(const char *name, unsigned long long value) { printf("%s %llu\n", name, value); }

static void text(const char *name, M2VString value) {
    printf("%s ", name);
    fwrite(value.data ? value.data : "", 1, value.size, stdout);
    printf("\n");
}

static void bytes(const char *name, const void *data, size_t size) {
    const unsigned char *at = (const unsigned char *)data;
    size_t i;
    printf("%s ", name);
    for (i = 0; i < size; i++) printf("%02x", at[i]);
    printf("\n");
}

static void expect(M2VStatus status) {
    if (status) {
        printf("status %d where the call cannot fail\n", (int)status);
        exit(1);
    }
}

static void *contents(const char *path, size_t *size) {
    FILE *file = fopen(path, "rb");
    void *data;
    if (!file || fseek(file, 0, SEEK_END)) exit(2);
    *size = (size_t)ftell(file);
    data = malloc(*size ? *size : 1);
    rewind(file);
    if (!data || fread(data, 1, *size, file) != *size) exit(2);
    fclose(file);
    return data;
}

static void dump_error(M2VError *error) {
    M2VLocation at;
    size_t i, j;
    text("error", m2v_status_name(m2v_error_status(error)));
    text("error.kind", m2v_error_kind(error));
    text("error.message", m2v_error_message(error));
    text("error.feature", m2v_feature_name(m2v_error_feature(error)));
    text("error.basis", m2v_refusal_basis_name(m2v_error_basis(error)));
    text("error.cause", m2v_error_cause(error));
    text("error.symbol", m2v_error_symbol(error));
    number("error.retry", m2v_error_may_retry(error));
    for (i = 0; i < m2v_error_alternative_count(error); i++) {
        number("error.alternative", i);
        for (j = 0; j < m2v_error_need_count(error, i); j++) {
            text("error.need", m2v_error_need(error, i, j));
        }
    }
    M2V_INIT(&at);
    if (!m2v_error_get_location(error, &at)) {
        number("at.kind", at.kind);
        text("at.function", at.function);
        number("at.block", at.block);
        number("at.instruction", at.instruction);
        number("at.argument", at.argument);
        text("at.attachment", m2v_attachment_name(at.attachment));
        number("at.color", at.color);
    }
    m2v_error_destroy(error);
}

static void dump_slot_ref(const char *name, M2VSlotRef slot) {
    printf("%s ", name);
    fwrite(m2v_stage_name(slot.stage).data, 1, m2v_stage_name(slot.stage).size, stdout);
    printf(" ");
    fwrite(m2v_slot_class_name(slot.slot_class).data, 1, m2v_slot_class_name(slot.slot_class).size, stdout);
    printf(" %u\n", slot.index);
}

static void dump_stage(const M2VPipeline *pipeline, size_t index) {
    M2VStageModule stage;
    M2VSpecValue values[32];
    size_t i, count;
    void *data;
    M2V_INIT(&stage);
    expect(m2v_pipeline_get_stage(pipeline, index, &stage));
    number("stage", stage.stage);
    printf("entry_point %s\n", stage.entry_point);
    number("flags", stage.flags);
    number("required_subgroup_size", stage.required_subgroup_size);
    number("private_bytes", stage.private_bytes);
    printf("words ");
    for (i = 0; i < stage.word_count; i++) printf("%08x", stage.words[i]);
    printf("\n");
    for (i = 0; i < stage.constant_count; i++) {
        M2VSpecConstant constant;
        M2V_INIT(&constant);
        expect(m2v_pipeline_get_stage_constant(pipeline, index, i, &constant));
        number("constant", constant.id);
        text("constant.key", m2v_spec_key_name(constant.key));
        number("constant.axis", constant.axis);
        number("constant.index", constant.index);
        text("constant.stage", m2v_stage_name(constant.stage));
        number("constant.handles", constant.handles);
        number("constant.size", constant.size);
        number("constant.default", constant.default_value);
    }
    for (i = 0; i < stage.note_count; i++) text("note", m2v_pipeline_stage_note(pipeline, index, i));
    number("constant_data_size", stage.constant_data_size);
    data = malloc(stage.constant_data_size + 1);
    expect(m2v_pipeline_copy_constant_data(pipeline, index, 0x100000, data, stage.constant_data_size));
    bytes("constant_data", data, stage.constant_data_size);
    free(data);
    expect(m2v_pipeline_get_threadgroup_constants(pipeline, index, 8, 4, 2, values, 32, &count));
    for (i = 0; i < count; i++) {
        number("threadgroup.id", values[i].id);
        number("threadgroup.value", values[i].value);
    }
}

static void dump_layout(const M2VPipeline *pipeline) {
    size_t i, j;
    for (i = 0; i < m2v_pipeline_set_count(pipeline); i++) {
        M2VDescriptorSetLayout set;
        M2V_INIT(&set);
        expect(m2v_pipeline_get_set(pipeline, i, &set));
        number("set", set.set);
        number("set.flags", set.flags);
        for (j = 0; j < set.binding_count; j++) {
            M2VDescriptorBinding binding;
            M2V_INIT(&binding);
            expect(m2v_pipeline_get_binding(pipeline, i, j, &binding));
            number("binding", binding.binding);
            number("binding.type", binding.descriptor_type);
            number("binding.count", binding.count);
            number("binding.stages", binding.stages);
            number("binding.flags", binding.flags);
            text("binding.source", m2v_binding_source_name(binding.source));
            dump_slot_ref("binding.slot", binding.slot);
            text("binding.level", m2v_acceleration_structure_level_name(binding.level));
            number("binding.index", binding.index);
        }
    }
    for (i = 0; i < m2v_pipeline_push_range_count(pipeline); i++) {
        M2VPushConstantRange range;
        M2V_INIT(&range);
        expect(m2v_pipeline_get_push_range(pipeline, i, &range));
        number("range.stages", range.stages);
        number("range.offset", range.offset);
        number("range.size", range.size);
    }
}

static void dump_push(const M2VPipeline *pipeline) {
    size_t i, j;
    for (i = 0; i < m2v_pipeline_push_stage_count(pipeline); i++) {
        M2VPushStage push;
        M2V_INIT(&push);
        expect(m2v_pipeline_get_push_stage(pipeline, i, &push));
        text("push", m2v_stage_name(push.stage));
        number("push.offset", push.offset);
        number("push.size", push.size);
        number("push.block_size", push.block_size);
        number("push.tail_word", push.tail_word);
        for (j = 0; j < push.field_count; j++) {
            M2VPushField field;
            M2V_INIT(&field);
            expect(m2v_pipeline_get_push_field(pipeline, i, j, &field));
            text("field", m2v_push_field_kind_name(field.kind));
            number("field.in_block", field.in_block);
            number("field.offset", field.offset);
            number("field.size", field.size);
            dump_slot_ref("field.slot", field.slot);
            number("field.index", field.index);
            text("field.sampled", m2v_sampled_type_name(field.sampled_type));
            number("field.sampler", field.sampler_words[0]);
            number("field.sampler", field.sampler_words[1]);
            number("field.compares", field.sampler_compares);
            number("field.integers", field.sampler_integers);
        }
    }
}

static void dump_slots(const M2VPipeline *pipeline) {
    size_t i;
    for (i = 0; i < m2v_pipeline_slot_count(pipeline); i++) {
        M2VSlot slot;
        M2V_INIT(&slot);
        expect(m2v_pipeline_get_slot(pipeline, i, &slot));
        dump_slot_ref("slot", slot.slot);
        number("slot.reads", slot.reads);
        number("slot.writes", slot.writes);
        text("slot.form", m2v_buffer_form_name(slot.buffer_form));
        text("slot.kind", m2v_buffer_kind_name(slot.buffer_kind));
        number("slot.attributes_alone", slot.attributes_alone);
        number("slot.window_bounded", slot.window_bounded);
        printf("slot.window_start %lld\n", (long long)slot.window_start);
        number("slot.window_size", slot.window_size);
        number("slot.texture_type", slot.texture_type);
        text("slot.sampled", m2v_sampled_type_name(slot.sampled_type));
        number("slot.samples", slot.samples);
        number("slot.compares", slot.compares);
        number("slot.storage", slot.storage);
        number("slot.declared_format", slot.declared_format);
        number("slot.rows", slot.rows);
    }
}

static void dump_compute(const M2VPipeline *pipeline) {
    M2VComputePipelineInfo info;
    M2V_INIT(&info);
    expect(m2v_pipeline_get_compute_info(pipeline, &info));
    number("max_threads", info.max_total_threads_per_threadgroup);
    number("metal_max_threads", info.metal_max_total_threads_per_threadgroup);
    number("width", info.thread_execution_width);
    number("static_memory", info.static_threadgroup_memory_length);
    number("indirect", info.support_indirect_command_buffers);
    number("read_only", info.buffers_read_only);
    number("written", info.buffers_written);
    number("reloaded", info.buffers_reloaded);
    number("loads_pointers", info.loads_pointers);
}

static void dump_graphics(const M2VPipeline *pipeline) {
    M2VGraphicsState of;
    M2VVertexBinding binding;
    M2VVertexInputAttribute attribute;
    M2VPulledAttribute pulled;
    size_t i;
    M2V_INIT(&of);
    expect(m2v_pipeline_get_graphics_state(pipeline, &of));
    number("topology", of.topology);
    number("depth_format", of.depth_format);
    number("stencil_format", of.stencil_format);
    number("samples", of.rasterization_samples);
    number("color_outputs", of.color_outputs);
    for (i = 0; i < of.dynamic_state_count; i++) number("dynamic", m2v_pipeline_dynamic_state(pipeline, i));
    text("blend_color_order", m2v_blend_color_order_name(of.blend_color_order));
    number("max_vertex_amplification_count", of.max_vertex_amplification_count);
    number("has_sample_mask", of.has_sample_mask);
    number("sample_mask", of.sample_mask);
    number("logic_op_enabled", of.logic_op_enabled);
    number("logic_op", of.logic_op);
    number("alpha_to_coverage", of.alpha_to_coverage);
    number("alpha_to_one", of.alpha_to_one);
    number("rasterizer_discard", of.rasterizer_discard);
    number("declares_layer", of.declares_layer);
    number("vertex_writes_memory", of.vertex_writes_memory);
    number("writes_viewport_index", of.writes_viewport_index);
    number("writes_point_size", of.writes_point_size);
    number("fragment_writes_memory", of.fragment_writes_memory);
    number("reads_barycentric_coord", of.reads_barycentric_coord);
    number("reads_flat_input", of.reads_flat_input);
    number("reads_primitive_id", of.reads_primitive_id);
    number("interpolates_at_sample", of.interpolates_at_sample);
    number("tessellates", of.tessellates);
    text("patch_domain", m2v_patch_domain_name(of.patch_domain));
    number("patch_control_points", of.patch_control_points);
    number("control_points", of.control_points);
    number("factor_step_function", of.factor_step_function);
    number("control_point_index_type", of.control_point_index_type);
    number("tessellation_push_offset", of.tessellation_push_offset);
    for (i = 0; i < of.color_attachment_count; i++) {
        M2VColorAttachmentState color;
        M2V_INIT(&color);
        expect(m2v_pipeline_get_color_attachment(pipeline, i, &color));
        number("color", color.format);
        number("color.write_mask", color.write_mask);
        number("color.blend", color.blend);
        number("color.src_color", color.src_color);
        number("color.dst_color", color.dst_color);
        number("color.color_op", color.color_op);
        number("color.src_alpha", color.src_alpha);
        number("color.dst_alpha", color.dst_alpha);
        number("color.alpha_op", color.alpha_op);
    }
    M2V_INIT(&binding);
    for (i = 0; !m2v_pipeline_get_vertex_binding(pipeline, i, &binding); i++) {
        number("vertex_binding", binding.binding);
        number("vertex_binding.buffer_index", binding.buffer_index);
        number("vertex_binding.stride", binding.stride);
        number("vertex_binding.input_rate", binding.input_rate);
        number("vertex_binding.divisor", binding.divisor);
    }
    M2V_INIT(&attribute);
    for (i = 0; !m2v_pipeline_get_vertex_attribute(pipeline, i, &attribute); i++) {
        number("vertex_attribute", attribute.location);
        number("vertex_attribute.binding", attribute.binding);
        number("vertex_attribute.format", attribute.format);
        number("vertex_attribute.offset", attribute.offset);
    }
    M2V_INIT(&pulled);
    for (i = 0; !m2v_pipeline_get_pulled_attribute(pipeline, i, &pulled); i++) {
        number("pulled", pulled.attribute);
        number("pulled.buffer_index", pulled.buffer_index);
        number("pulled.format", pulled.format);
        number("pulled.offset", pulled.offset);
        number("pulled.stride", pulled.stride);
        number("pulled.step_function", pulled.step_function);
        number("pulled.step_rate", pulled.step_rate);
    }
}

static void dump_pipeline(const M2VDevice *device, const M2VPipeline *pipeline) {
    M2VPipelineReach reach;
    M2VPipelineKind kind = m2v_pipeline_kind(pipeline);
    M2VBlob *blob = NULL;
    M2VPipeline *again = NULL;
    M2VError *error = NULL;
    uint8_t key[32];
    size_t i;
    number("kind", kind);
    expect(m2v_pipeline_get_key(pipeline, key));
    bytes("key", key, sizeof key);
    for (i = 0; i < m2v_pipeline_stage_count(pipeline); i++) dump_stage(pipeline, i);
    dump_layout(pipeline);
    dump_push(pipeline);
    dump_slots(pipeline);
    for (i = 0; i < m2v_pipeline_dependency_count(pipeline); i++) {
        M2VDependency dependency;
        M2V_INIT(&dependency);
        expect(m2v_pipeline_get_dependency(pipeline, i, &dependency));
        text("dependency", m2v_runtime_fact_kind_name(dependency.kind));
    }
    M2V_INIT(&reach);
    expect(m2v_pipeline_get_reach(pipeline, &reach));
    number("writes_memory", reach.writes_memory);
    number("reaches_unbound", reach.reaches_unbound);
    number("reads_unbound", reach.reads_unbound);
    number("writes_unbound", reach.writes_unbound);
    number("writes_unbound_textures", reach.writes_unbound_textures);
    number("unbound_storage_textures", reach.unbound_storage_textures);
    number("reaches_command_buffers", reach.reaches_command_buffers);
    number("handle_float_images", reach.handle_float_images);
    number("handle_float_writes", reach.handle_float_writes);
    number("handle_texel_reads", reach.handle_texel_reads);
    number("handle_samplers", reach.handle_samplers);
    if (kind == M2VPipelineKindCompute) {
        dump_compute(pipeline);
    } else {
        dump_graphics(pipeline);
    }

    /* The artifact: of its own key it is read, of another it is refused. */
    expect(m2v_pipeline_create_artifact(pipeline, &blob));
    bytes("artifact", m2v_blob_data(blob), m2v_blob_size(blob));
    expect(m2v_device_create_pipeline_from_artifact(device, kind, m2v_blob_data(blob),
                                                    m2v_blob_size(blob), key, &again, &error));
    expect(m2v_pipeline_get_key(again, key));
    bytes("again", key, sizeof key);
    m2v_pipeline_destroy(again);
    key[0] ^= 1;
    if (m2v_device_create_pipeline_from_artifact(device, kind, m2v_blob_data(blob),
                                                 m2v_blob_size(blob), key, &again, &error)) {
        dump_error(error);
    }
    m2v_blob_destroy(blob);
}

/* Translates function `index`, with zeros for its constants where `constants`. */
static void dump_kernel(const M2VDevice *device, const M2VLibrary *library, size_t index, size_t constants) {
    static const uint8_t zeros[16] = {0};
    M2VFunction *function = NULL;
    M2VFunctionConstantValues *values = NULL;
    M2VPipeline *pipeline = NULL;
    M2VError *error = NULL;
    M2VFunctionDescriptor kernel;
    M2VComputePipelineDescriptor descriptor;
    uint8_t key[32];
    size_t i;
    expect(m2v_library_create_function_at(library, index, &function, &error));
    text("kernel", m2v_function_name(function));
    number("specialized", constants != 0);
    M2V_INIT(&kernel);
    kernel.function = function;
    if (constants) {
        expect(m2v_function_constant_values_create(&values));
        for (i = 0; i < constants; i++) {
            M2VFunctionConstant constant;
            size_t size;
            M2V_INIT(&constant);
            expect(m2v_library_get_constant(library, index, i, &constant));
            switch (constant.type) {
                case M2VDataTypeBool: size = 1; break;
                case M2VDataTypeShort:
                case M2VDataTypeUShort:
                case M2VDataTypeHalf: size = 2; break;
                case M2VDataTypeInt:
                case M2VDataTypeUInt:
                case M2VDataTypeFloat: size = 4; break;
                default: continue;
            }
            expect(m2v_function_constant_values_set_with_name(values, zeros, size, constant.type,
                                                              constant.name, &error));
        }
        kernel.constants = values;
    }
    M2V_INIT(&descriptor);
    descriptor.kernel = &kernel;
    expect(m2v_device_get_compute_pipeline_key(device, &descriptor, key, &error));
    bytes("asked", key, sizeof key);
    if (m2v_device_create_compute_pipeline(device, &descriptor, NULL, &pipeline, &error)) {
        dump_error(error);
    } else {
        dump_pipeline(device, pipeline);
    }
    m2v_pipeline_destroy(pipeline);
    m2v_function_constant_values_destroy(values);
    m2v_function_destroy(function);
}

/* Translates vertex function `index` with fragment function `fragment`, or without one: into one blended
 * attachment, under a vertex descriptor of eight attributes of four floats in buffer 10. */
static void dump_render(const M2VDevice *device, const M2VLibrary *library, size_t index, size_t fragment) {
    M2VFunction *functions[2] = {NULL, NULL};
    M2VPipeline *pipeline = NULL;
    M2VError *error = NULL;
    M2VFunctionDescriptor stages[2];
    M2VRenderPipelineDescriptor descriptor;
    M2VColorAttachment color;
    M2VVertexAttribute attributes[8];
    M2VVertexBufferLayout layout;
    uint8_t key[32];
    uint32_t i;
    M2V_INIT(&descriptor);
    expect(m2v_library_create_function_at(library, index, &functions[0], &error));
    M2V_INIT(&stages[0]);
    stages[0].function = functions[0];
    descriptor.vertex = &stages[0];
    text("vertex", m2v_function_name(functions[0]));
    if (fragment != (size_t)-1) {
        expect(m2v_library_create_function_at(library, fragment, &functions[1], &error));
        M2V_INIT(&stages[1]);
        stages[1].function = functions[1];
        descriptor.fragment = &stages[1];
        text("fragment", m2v_function_name(functions[1]));
        expect(m2v_color_attachment_init(&color, M2VPixelFormatBGRA8Unorm));
        color.blending_enabled = true;
        color.source_rgb_blend_factor = M2VBlendFactorSourceAlpha;
        color.destination_rgb_blend_factor = M2VBlendFactorOneMinusSourceAlpha;
        color.write_mask = M2VColorWriteMaskRed | M2VColorWriteMaskAlpha;
        descriptor.color_attachments = &color;
        descriptor.color_attachment_count = 1;
        descriptor.depth_format = M2VPixelFormatDepth32Float;
        descriptor.raster_sample_count = 4;
    } else {
        descriptor.rasterization_disabled = true;
    }
    for (i = 0; i < 8; i++) {
        attributes[i].index = i;
        attributes[i].format = M2VVertexFormatFloat4;
        attributes[i].offset = 16 * i;
        attributes[i].buffer_index = 10;
    }
    layout.index = 10;
    layout.stride = 128;
    layout.step_function = M2VVertexStepFunctionPerVertex;
    layout.step_rate = 1;
    descriptor.vertex_attributes = attributes;
    descriptor.vertex_attribute_count = 8;
    descriptor.vertex_layouts = &layout;
    descriptor.vertex_layout_count = 1;
    if (!m2v_device_get_render_pipeline_key(device, &descriptor, NULL, key, NULL)) {
        bytes("asked", key, sizeof key);
    }
    if (m2v_device_create_render_pipeline(device, &descriptor, NULL, &pipeline, &error)) {
        dump_error(error);
    } else {
        dump_pipeline(device, pipeline);
    }
    m2v_pipeline_destroy(pipeline);
    m2v_function_destroy(functions[1]);
    m2v_function_destroy(functions[0]);
}

static void dump_enables(const char *name, M2VEnableSet *set) {
    size_t i;
    printf("%s\n", name);
    for (i = 0; i < m2v_enable_set_feature_count(set); i++) text("feature", m2v_enable_set_feature(set, i));
    for (i = 0; i < m2v_enable_set_extension_count(set); i++) {
        printf("extension %s\n", m2v_enable_set_extension(set, i));
    }
    m2v_enable_set_destroy(set);
}

static M2VDevice *dump_device(const char *path) {
    M2VDeviceDescription *description = NULL;
    M2VDevice *device = NULL;
    M2VEnableSet *set = NULL;
    M2VDeviceProperties of;
    M2VError *error = NULL;
    M2VString json, none = {NULL, 0};
    uint8_t fingerprint[32];
    void *data = contents(path, &json.size);
    json.data = (const char *)data;
    expect(m2v_device_description_create_from_json(json, none, &description, &error));
    free(data);
    expect(m2v_device_description_create_recommended_enables(description, &set));
    expect(m2v_device_description_set_enabled(description, set, &error));
    dump_enables("recommended", set);
    expect(m2v_device_create(description, &device, &error));
    m2v_device_description_destroy(description);
    expect(m2v_device_create_required_enables(device, &set));
    dump_enables("required", set);
    expect(m2v_device_get_fingerprint(device, fingerprint));
    bytes("fingerprint", fingerprint, sizeof fingerprint);
    M2V_INIT(&of);
    expect(m2v_device_get_properties(device, &of));
    number("argument_buffers_tier", of.argument_buffers_tier);
    number("read_write_texture_tier", of.read_write_texture_tier);
    number("max_texture_dimension_2d", of.max_texture_dimension_2d);
    number("max_threadgroup_memory_length", of.max_threadgroup_memory_length);
    number("max_total_threads_per_threadgroup", of.max_total_threads_per_threadgroup);
    number("max_threads_per_threadgroup.x", of.max_threads_per_threadgroup[0]);
    number("max_threads_per_threadgroup.y", of.max_threads_per_threadgroup[1]);
    number("max_threads_per_threadgroup.z", of.max_threads_per_threadgroup[2]);
    number("thread_execution_width", of.thread_execution_width);
    number("raster_sample_counts", of.raster_sample_counts);
    number("supports_32bit_float_filtering", of.supports_32bit_float_filtering);
    number("supports_depth24_stencil8", of.supports_depth24_stencil8);
    number("max_buffer_length", of.max_buffer_length);
    return device;
}

static void dump_library(const M2VDevice *device, const char *path) {
    M2VLibrary *library = NULL;
    M2VError *error = NULL;
    size_t size, i, j, fragment = (size_t)-1;
    void *data = contents(path, &size);
    M2VStatus status = m2v_library_create(data, size, &library, &error);
    free(data);
    printf("library\n");
    if (status) {
        dump_error(error);
        return;
    }
    text("type", m2v_library_type_name(m2v_library_type(library)));
    /* Each vertex function is drawn with the library's first fragment function. */
    for (i = m2v_library_function_count(library); i-- > 0;) {
        M2VFunctionInfo info;
        M2V_INIT(&info);
        expect(m2v_library_get_function_info(library, i, &info));
        if (info.stage == M2VFunctionStageFragment) fragment = i;
    }
    for (i = 0; i < m2v_library_function_count(library); i++) {
        M2VFunctionInfo info;
        M2V_INIT(&info);
        expect(m2v_library_get_function_info(library, i, &info));
        text("function", info.name);
        text("function.stage", m2v_function_stage_name(info.stage));
        bytes("function.air_hash", info.air_hash, sizeof info.air_hash);
        for (j = 0; j < info.constant_count; j++) {
            M2VFunctionConstant constant;
            M2V_INIT(&constant);
            expect(m2v_library_get_constant(library, i, j, &constant));
            text("function.constant", constant.name);
            number("function.constant.index", constant.index);
            number("function.constant.type", constant.type);
        }
        if (info.stage == M2VFunctionStageKernel) {
            dump_kernel(device, library, i, 0);
            if (info.constant_count) dump_kernel(device, library, i, info.constant_count);
        } else if (info.stage == M2VFunctionStageVertex) {
            dump_render(device, library, i, fragment);
        }
    }
    m2v_library_destroy(library);
}

int main(int argc, char **argv) {
    M2VDevice *device;
    int i;
    if (argc < 3) return 2;
    number("version", m2v_version());
    number("semantics", m2v_semantics_version());
    number("artifact_format", m2v_artifact_format_version());
    device = dump_device(argv[1]);
    for (i = 2; i < argc; i++) dump_library(device, argv[i]);
    m2v_device_destroy(device);
    return 0;
}
