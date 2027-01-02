/*
 * Translates a kernel of a metallib or of an AIR module and prints what a Vulkan program makes of it:
 * the size of its SPIR-V, its entry point, the specialization constants it is given for a threadgroup
 * of 8 by 8 threads, its descriptor sets and the values it pushes.
 *
 *     compute LIBRARY FUNCTION PROFILE.json
 *
 * PROFILE.json describes the device, as `vulkaninfo --json` writes it. A program that has a VkInstance
 * calls m2v_device_description_create_from_vulkan in its place.
 */
#include <metal2vulkan.h>

#include <stdio.h>
#include <stdlib.h>

/* Prints why a call failed. */
static int failed(M2VError *error) {
    M2VString words = m2v_error_message(error);
    fprintf(stderr, "%.*s\n", (int)words.size, words.data);
    m2v_error_destroy(error);
    return 1;
}

/* The bytes of a file, NULL where it cannot be read. */
static void *contents(const char *path, size_t *size) {
    FILE *file = fopen(path, "rb");
    char *bytes = NULL;
    size_t room = 0, got = 0;
    *size = 0;
    if (!file) return NULL;
    do {
        *size += got;
        if (*size == room) {
            char *more = (char *)realloc(bytes, room = room * 2 + 65536);
            if (!more) break;
            bytes = more;
        }
        got = fread(bytes + *size, 1, room - *size, file);
    } while (got);
    fclose(file);
    return bytes;
}

static void print(const M2VPipeline *pipeline) {
    M2VStageModule stage;
    M2VSpecValue values[16];
    size_t count, i, j;

    M2V_INIT(&stage);
    m2v_pipeline_get_stage(pipeline, 0, &stage);
    printf("%zu words of SPIR-V, entry point %s\n", stage.word_count, stage.entry_point);

    /* What the threadgroup decides, for m2v_specialize, whose words the shader module is made of. */
    if (!m2v_pipeline_get_threadgroup_constants(pipeline, 0, 8, 8, 1, values, 16, &count)) {
        for (i = 0; i < count; i++) {
            printf("SpecId %u = %u\n", values[i].id, (unsigned)values[i].value);
        }
    }
    for (i = 0; i < m2v_pipeline_set_count(pipeline); i++) {
        M2VDescriptorSetLayout set;
        M2V_INIT(&set);
        m2v_pipeline_get_set(pipeline, i, &set);
        for (j = 0; j < set.binding_count; j++) {
            M2VDescriptorBinding binding;
            M2V_INIT(&binding);
            m2v_pipeline_get_binding(pipeline, i, j, &binding);
            printf("set %u binding %u: VkDescriptorType %u, %u of them\n", set.set, binding.binding,
                   binding.descriptor_type, binding.count);
        }
    }
    for (i = 0; i < m2v_pipeline_push_stage_count(pipeline); i++) {
        M2VPushStage push;
        M2V_INIT(&push);
        m2v_pipeline_get_push_stage(pipeline, i, &push);
        for (j = 0; j < push.field_count; j++) {
            M2VPushField field;
            M2VString name;
            M2V_INIT(&field);
            m2v_pipeline_get_push_field(pipeline, i, j, &field);
            name = m2v_push_field_kind_name(field.kind);
            printf("%s %u: %u bytes, %.*s", field.in_block ? "block" : "push", field.offset,
                   field.size, (int)name.size, name.data);
            if (field.slot.slot_class == M2VSlotClassBuffer) {
                printf(" of [[buffer(%u)]]", field.slot.index);
            }
            printf("\n");
        }
    }
}

int main(int argc, char **argv) {
    M2VError *error = NULL;
    M2VDeviceDescription *description = NULL;
    M2VDevice *device = NULL;
    M2VLibrary *library = NULL;
    M2VFunction *function = NULL;
    M2VPipeline *pipeline = NULL;
    M2VString profile, none = {NULL, 0};
    M2VFunctionDescriptor kernel;
    M2VComputePipelineDescriptor descriptor;
    void *air, *json;
    size_t air_size, json_size;
    int result = 0;

    if (argc != 4) {
        fprintf(stderr, "usage: %s LIBRARY FUNCTION PROFILE.json\n", argv[0]);
        return 2;
    }
    air = contents(argv[1], &air_size);
    json = contents(argv[3], &json_size);
    profile.data = (const char *)json;
    profile.size = json_size;

    M2V_INIT(&kernel);
    M2V_INIT(&descriptor);
    descriptor.kernel = &kernel;
    if (m2v_device_description_create_from_json(profile, none, &description, &error) ||
        m2v_device_create(description, &device, &error) ||
        m2v_library_create(air, air_size, &library, &error) ||
        m2v_library_create_function(library, m2v_string(argv[2]), &function, &error)) {
        result = failed(error);
    } else {
        kernel.function = function;
        if (m2v_device_create_compute_pipeline(device, &descriptor, NULL, &pipeline, &error)) {
            result = failed(error);
        } else {
            print(pipeline);
        }
    }
    m2v_pipeline_destroy(pipeline);
    m2v_function_destroy(function);
    m2v_library_destroy(library);
    m2v_device_destroy(device);
    m2v_device_description_destroy(description);
    free(json);
    free(air);
    return result;
}
