/* Written by scripts/capi-header/header.py; do not edit.
 *
 * Every function with NULL for every pointer and 0 for every number: the ones that answer a status
 * say M2VStatusInvalidArgument, and the others their empty value. */
#include <metal2vulkan.h>

#include <stdio.h>

static int wrong = 0;

static void expect(int holds, const char *function) {
    if (!holds) {
        printf("%s\n", function);
        wrong = 1;
    }
}

int main(void) {
    M2VString none = {NULL, 0};
    expect(m2v_error_status(NULL) == M2VStatusInvalidArgument,
           "m2v_error_status");
    expect(m2v_error_message(NULL).size == 0, "m2v_error_message");
    expect(m2v_error_kind(NULL).size == 0, "m2v_error_kind");
    expect(!m2v_error_may_retry(NULL), "m2v_error_may_retry");
    expect(!m2v_error_feature(NULL), "m2v_error_feature");
    expect(m2v_error_cause(NULL).size == 0, "m2v_error_cause");
    expect(m2v_error_symbol(NULL).size == 0, "m2v_error_symbol");
    expect(!m2v_error_basis(NULL), "m2v_error_basis");
    expect(!m2v_error_alternative_count(NULL), "m2v_error_alternative_count");
    expect(!m2v_error_need_count(NULL, 0), "m2v_error_need_count");
    expect(m2v_error_need(NULL, 0, 0).size == 0, "m2v_error_need");
    expect(m2v_error_get_location(NULL, NULL) == M2VStatusInvalidArgument,
           "m2v_error_get_location");
    m2v_error_destroy(NULL);
    expect(m2v_cancel_token_create(NULL) == M2VStatusInvalidArgument,
           "m2v_cancel_token_create");
    m2v_cancel_token_cancel(NULL);
    expect(!m2v_cancel_token_is_cancelled(NULL), "m2v_cancel_token_is_cancelled");
    m2v_cancel_token_destroy(NULL);
    expect(m2v_library_create(NULL, 0, NULL, NULL) == M2VStatusInvalidArgument,
           "m2v_library_create");
    m2v_library_destroy(NULL);
    expect(!m2v_library_type(NULL), "m2v_library_type");
    expect(!m2v_library_function_count(NULL), "m2v_library_function_count");
    expect(m2v_library_get_function_info(NULL, 0, NULL) == M2VStatusInvalidArgument,
           "m2v_library_get_function_info");
    expect(m2v_library_get_constant(NULL, 0, 0, NULL) == M2VStatusInvalidArgument,
           "m2v_library_get_constant");
    expect(m2v_library_create_function(NULL, none, NULL, NULL) == M2VStatusInvalidArgument,
           "m2v_library_create_function");
    expect(m2v_library_create_function_at(NULL, 0, NULL, NULL) == M2VStatusInvalidArgument,
           "m2v_library_create_function_at");
    expect(m2v_function_name(NULL).size == 0, "m2v_function_name");
    expect(!m2v_function_stage(NULL), "m2v_function_stage");
    m2v_function_destroy(NULL);
    expect(m2v_function_constant_values_create(NULL) == M2VStatusInvalidArgument,
           "m2v_function_constant_values_create");
    expect(m2v_function_constant_values_set_at_index(NULL, NULL, 0, 0, 0, NULL) == M2VStatusInvalidArgument,
           "m2v_function_constant_values_set_at_index");
    expect(m2v_function_constant_values_set_with_name(NULL, NULL, 0, 0, none, NULL) == M2VStatusInvalidArgument,
           "m2v_function_constant_values_set_with_name");
    m2v_function_constant_values_destroy(NULL);
    expect(m2v_device_description_create_from_json(none, none, NULL, NULL) == M2VStatusInvalidArgument,
           "m2v_device_description_create_from_json");
    expect(m2v_device_description_create_from_vulkan(NULL, NULL, NULL, 0, NULL, NULL) == M2VStatusInvalidArgument,
           "m2v_device_description_create_from_vulkan");
    expect(m2v_device_description_set_enabled(NULL, NULL, NULL) == M2VStatusInvalidArgument,
           "m2v_device_description_set_enabled");
    expect(m2v_device_description_set_driver_fault(NULL, 0, false) == M2VStatusInvalidArgument,
           "m2v_device_description_set_driver_fault");
    m2v_device_description_destroy(NULL);
    expect(m2v_device_description_create_recommended_enables(NULL, NULL) == M2VStatusInvalidArgument,
           "m2v_device_description_create_recommended_enables");
    expect(m2v_enable_set_create(NULL) == M2VStatusInvalidArgument,
           "m2v_enable_set_create");
    expect(m2v_enable_set_add_feature(NULL, none, NULL) == M2VStatusInvalidArgument,
           "m2v_enable_set_add_feature");
    expect(m2v_enable_set_add_extension(NULL, none, NULL) == M2VStatusInvalidArgument,
           "m2v_enable_set_add_extension");
    expect(!m2v_enable_set_feature_count(NULL), "m2v_enable_set_feature_count");
    expect(m2v_enable_set_feature(NULL, 0).size == 0, "m2v_enable_set_feature");
    expect(!m2v_enable_set_extension_count(NULL), "m2v_enable_set_extension_count");
    expect(!m2v_enable_set_extension(NULL, 0), "m2v_enable_set_extension");
    m2v_enable_set_destroy(NULL);
    expect(m2v_device_create(NULL, NULL, NULL) == M2VStatusInvalidArgument,
           "m2v_device_create");
    expect(m2v_device_get_properties(NULL, NULL) == M2VStatusInvalidArgument,
           "m2v_device_get_properties");
    expect(m2v_device_create_required_enables(NULL, NULL) == M2VStatusInvalidArgument,
           "m2v_device_create_required_enables");
    expect(m2v_device_get_fingerprint(NULL, NULL) == M2VStatusInvalidArgument,
           "m2v_device_get_fingerprint");
    m2v_device_destroy(NULL);
    expect(m2v_device_create_compute_pipeline(NULL, NULL, NULL, NULL, NULL) == M2VStatusInvalidArgument,
           "m2v_device_create_compute_pipeline");
    expect(m2v_device_get_compute_pipeline_key(NULL, NULL, NULL, NULL) == M2VStatusInvalidArgument,
           "m2v_device_get_compute_pipeline_key");
    expect(!m2v_pipeline_kind(NULL), "m2v_pipeline_kind");
    expect(!m2v_pipeline_stage_count(NULL), "m2v_pipeline_stage_count");
    expect(m2v_pipeline_get_stage(NULL, 0, NULL) == M2VStatusInvalidArgument,
           "m2v_pipeline_get_stage");
    expect(m2v_pipeline_get_stage_constant(NULL, 0, 0, NULL) == M2VStatusInvalidArgument,
           "m2v_pipeline_get_stage_constant");
    expect(m2v_pipeline_stage_note(NULL, 0, 0).size == 0, "m2v_pipeline_stage_note");
    expect(m2v_pipeline_copy_constant_data(NULL, 0, 0, NULL, 0) == M2VStatusInvalidArgument,
           "m2v_pipeline_copy_constant_data");
    expect(!m2v_pipeline_set_count(NULL), "m2v_pipeline_set_count");
    expect(m2v_pipeline_get_set(NULL, 0, NULL) == M2VStatusInvalidArgument,
           "m2v_pipeline_get_set");
    expect(m2v_pipeline_get_binding(NULL, 0, 0, NULL) == M2VStatusInvalidArgument,
           "m2v_pipeline_get_binding");
    expect(!m2v_pipeline_push_range_count(NULL), "m2v_pipeline_push_range_count");
    expect(m2v_pipeline_get_push_range(NULL, 0, NULL) == M2VStatusInvalidArgument,
           "m2v_pipeline_get_push_range");
    expect(!m2v_pipeline_push_stage_count(NULL), "m2v_pipeline_push_stage_count");
    expect(m2v_pipeline_get_push_stage(NULL, 0, NULL) == M2VStatusInvalidArgument,
           "m2v_pipeline_get_push_stage");
    expect(m2v_pipeline_get_push_field(NULL, 0, 0, NULL) == M2VStatusInvalidArgument,
           "m2v_pipeline_get_push_field");
    expect(!m2v_pipeline_slot_count(NULL), "m2v_pipeline_slot_count");
    expect(m2v_pipeline_get_slot(NULL, 0, NULL) == M2VStatusInvalidArgument,
           "m2v_pipeline_get_slot");
    expect(!m2v_pipeline_dependency_count(NULL), "m2v_pipeline_dependency_count");
    expect(m2v_pipeline_get_dependency(NULL, 0, NULL) == M2VStatusInvalidArgument,
           "m2v_pipeline_get_dependency");
    expect(m2v_pipeline_get_reach(NULL, NULL) == M2VStatusInvalidArgument,
           "m2v_pipeline_get_reach");
    expect(m2v_pipeline_get_compute_info(NULL, NULL) == M2VStatusInvalidArgument,
           "m2v_pipeline_get_compute_info");
    m2v_pipeline_destroy(NULL);
    expect(m2v_pipeline_get_threadgroup_constants(NULL, 0, 0, 0, 0, NULL, 0, NULL) == M2VStatusInvalidArgument,
           "m2v_pipeline_get_threadgroup_constants");
    expect(m2v_specialize(NULL, 0, NULL, 0, NULL, NULL) == M2VStatusInvalidArgument,
           "m2v_specialize");
    expect(m2v_get_dispatch_region(NULL, NULL, NULL, false, NULL) == M2VStatusInvalidArgument,
           "m2v_get_dispatch_region");
    expect(m2v_color_attachment_init(NULL, 0) == M2VStatusInvalidArgument,
           "m2v_color_attachment_init");
    expect(m2v_device_create_render_pipeline(NULL, NULL, NULL, NULL, NULL) == M2VStatusInvalidArgument,
           "m2v_device_create_render_pipeline");
    expect(m2v_device_get_render_pipeline_key(NULL, NULL, NULL, NULL, NULL) == M2VStatusInvalidArgument,
           "m2v_device_get_render_pipeline_key");
    expect(m2v_pipeline_get_graphics_state(NULL, NULL) == M2VStatusInvalidArgument,
           "m2v_pipeline_get_graphics_state");
    expect(m2v_pipeline_dynamic_state(NULL, 0) == M2V_NONE, "m2v_pipeline_dynamic_state");
    expect(m2v_pipeline_get_color_attachment(NULL, 0, NULL) == M2VStatusInvalidArgument,
           "m2v_pipeline_get_color_attachment");
    expect(m2v_pipeline_get_vertex_binding(NULL, 0, NULL) == M2VStatusInvalidArgument,
           "m2v_pipeline_get_vertex_binding");
    expect(m2v_pipeline_get_vertex_attribute(NULL, 0, NULL) == M2VStatusInvalidArgument,
           "m2v_pipeline_get_vertex_attribute");
    expect(m2v_pipeline_get_pulled_attribute(NULL, 0, NULL) == M2VStatusInvalidArgument,
           "m2v_pipeline_get_pulled_attribute");
    expect(!m2v_blob_data(NULL), "m2v_blob_data");
    expect(!m2v_blob_size(NULL), "m2v_blob_size");
    m2v_blob_destroy(NULL);
    expect(m2v_pipeline_get_key(NULL, NULL) == M2VStatusInvalidArgument,
           "m2v_pipeline_get_key");
    expect(m2v_pipeline_create_artifact(NULL, NULL) == M2VStatusInvalidArgument,
           "m2v_pipeline_create_artifact");
    expect(m2v_device_create_pipeline_from_artifact(NULL, 0, NULL, 0, NULL, NULL, NULL) == M2VStatusInvalidArgument,
           "m2v_device_create_pipeline_from_artifact");
    return wrong;
}
/* 92 functions. */
