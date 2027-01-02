/* One call of each way a C program is refused, in the order of M2VStatus, and odd orders of destruction.
 *
 *     refusals PROFILE.json LIBRARY KERNEL NEEDS_LIBRARY NEEDS_KERNEL
 *
 * KERNEL translates; NEEDS_KERNEL takes stage input and is refused without its descriptor. Unsupported
 * is among what tests/c/dump.c compares; M2VStatusInternal, Panic and LimitExceeded, which no small
 * input gives, the crate's own tests hold.
 */
#include <metal2vulkan.h>

#include <stdio.h>
#include <stdlib.h>

static int wrong = 0;

/* `error` is where the call wrote its error object, or NULL. C may read the arguments in any order, so the
 * object itself is read here. */
static void expect(const char *what, M2VStatus got, M2VStatus wanted, M2VError **error) {
    M2VString name = m2v_status_name(got);
    M2VError *of = error ? *error : NULL;
    int told = !error || (got ? m2v_error_status(of) == got && m2v_error_message(of).size > 0 : !of);
    if (got != wanted || !told) {
        printf("%s: %.*s%s\n", what, (int)name.size, name.data, told ? "" : ", and its error says another");
        wrong = 1;
    }
    if (error) {
        m2v_error_destroy(of);
        *error = NULL;
    }
}

static void *contents(const char *path, size_t *size) {
    FILE *file = fopen(path, "rb");
    void *data;
    if (!file || fseek(file, 0, SEEK_END)) exit(2);
    *size = (size_t)ftell(file);
    data = malloc(*size + 1);
    rewind(file);
    if (!data || fread(data, 1, *size, file) != *size) exit(2);
    fclose(file);
    return data;
}

static M2VFunction *function_of(const char *path, const char *name) {
    M2VLibrary *library = NULL;
    M2VFunction *function = NULL;
    size_t size;
    void *data = contents(path, &size);
    expect("a library", m2v_library_create(data, size, &library, NULL), M2VStatusOK, NULL);
    free(data);
    expect("a function", m2v_library_create_function(library, m2v_string(name), &function, NULL), M2VStatusOK, NULL);
    /* The function outlives its library. */
    m2v_library_destroy(library);
    return function;
}

int main(int argc, char **argv) {
    static const char garbage[64] = "no library, no artifact and no profile";
    static const char cut[] = {(char)0xc3, 0};
    M2VDeviceDescription *description = NULL;
    M2VDevice *device = NULL;
    M2VFunction *function, *needs;
    M2VPipeline *pipeline = NULL, *untouched = NULL;
    M2VCancelToken *token = NULL;
    M2VFunctionConstantValues *values = NULL;
    M2VError *error = NULL;
    M2VLibrary *library = NULL;
    M2VFunctionDescriptor kernel;
    M2VComputePipelineDescriptor descriptor;
    M2VBudget budget;
    M2VStageModule stage;
    M2VString json;
    void *data;
    int i;

    if (argc != 6) return 2;
    json.data = (const char *)(data = contents(argv[1], &json.size));
    expect("a profile", m2v_device_description_create_from_json(json, m2v_string(NULL), &description, &error),
           M2VStatusOK, &error);
    expect("a profile it has not",
           m2v_device_description_create_from_json(json, m2v_string("no such profile"), &description, &error),
           M2VStatusInvalidDescriptor, &error);
    free(data);
    expect("a device", m2v_device_create(description, &device, &error), M2VStatusOK, &error);
    m2v_device_description_destroy(description);
    function = function_of(argv[2], argv[3]);
    needs = function_of(argv[4], argv[5]);

    expect("garbage for a library", m2v_library_create(garbage, sizeof garbage, &library, &error),
           M2VStatusInvalidInput, &error);
    expect("an empty library", m2v_library_create(garbage, 0, &library, &error), M2VStatusInvalidInput, &error);
    data = contents(argv[2], &json.size);
    expect("a library once more", m2v_library_create(data, json.size, &library, &error), M2VStatusOK, &error);
    free(data);
    expect("a name it has not", m2v_library_create_function(library, m2v_string("none"), &needs, &error),
           M2VStatusInvalidDescriptor, &error);
    expect("an index it has not", m2v_library_create_function_at(library, 1000000, &needs, &error),
           M2VStatusInvalidArgument, &error);
    expect("a name that is no UTF-8", m2v_library_create_function(library, m2v_string(cut), &needs, &error),
           M2VStatusInvalidArgument, &error);

    M2V_INIT(&kernel);
    M2V_INIT(&descriptor);
    expect("no kernel", m2v_device_create_compute_pipeline(device, &descriptor, NULL, &pipeline, &error),
           M2VStatusInvalidArgument, &error);
    descriptor.kernel = &kernel;
    kernel.function = needs;
    expect("stage input without a descriptor",
           m2v_device_create_compute_pipeline(device, &descriptor, NULL, &pipeline, &error), M2VStatusNeedsInput,
           &error);
    kernel.function = function;

    /* A size of no version, and a newer program's member this library does not know. */
    descriptor.struct_size = 4;
    expect("a size too small", m2v_device_create_compute_pipeline(device, &descriptor, NULL, &pipeline, &error),
           M2VStatusInvalidArgument, &error);
    {
        struct {
            M2VComputePipelineDescriptor known;
            uint64_t newer;
        } wide;
        memset(&wide, 0, sizeof wide);
        wide.known = descriptor;
        wide.known.struct_size = (uint32_t)sizeof wide;
        wide.newer = 1;
        expect("a member of a later version",
               m2v_device_create_compute_pipeline(device, &wide.known, NULL, &pipeline, &error),
               M2VStatusInvalidArgument, &error);
        wide.newer = 0;
        expect("a later version's zeros",
               m2v_device_create_compute_pipeline(device, &wide.known, NULL, &pipeline, &error), M2VStatusOK, &error);
    }
    descriptor.struct_size = (uint32_t)sizeof descriptor;

    M2V_INIT(&budget);
    budget.nanoseconds = 1;
    expect("no time", m2v_device_create_compute_pipeline(device, &descriptor, &budget, &untouched, &error),
           M2VStatusBudget, &error);
    expect("a token", m2v_cancel_token_create(&token), M2VStatusOK, NULL);
    m2v_cancel_token_cancel(token);
    budget.nanoseconds = UINT64_MAX;
    budget.cancel = token;
    expect("a cancelled token", m2v_device_create_compute_pipeline(device, &descriptor, &budget, &untouched, &error),
           M2VStatusCancelled, &error);
    m2v_cancel_token_destroy(token);

    expect("values", m2v_function_constant_values_create(&values), M2VStatusOK, NULL);
    expect("a type of none",
           m2v_function_constant_values_set_at_index(values, garbage, 4, 0xffffffffu, 0, &error),
           M2VStatusInvalidDescriptor, &error);
    m2v_function_constant_values_destroy(values);

    expect("garbage for an artifact",
           m2v_device_create_pipeline_from_artifact(device, M2VPipelineKindCompute, garbage, sizeof garbage, NULL,
                                                    &untouched, &error),
           M2VStatusInvalidArtifact, &error);
    expect("a kind of no pipeline",
           m2v_device_create_pipeline_from_artifact(device, 77, garbage, sizeof garbage, NULL, &untouched, &error),
           M2VStatusInvalidArgument, &error);

    /* What a failure does not write, and what the pipeline keeps when all it was made of is gone. */
    if (untouched) {
        printf("a failure wrote a pipeline\n");
        wrong = 1;
    }
    m2v_device_destroy(device);
    m2v_library_destroy(library);
    m2v_function_destroy(needs);
    m2v_function_destroy(function);
    M2V_INIT(&stage);
    expect("a stage", m2v_pipeline_get_stage(pipeline, 0, &stage), M2VStatusOK, NULL);
    for (i = 0; i < 2; i++) {
        expect("a stage it has not", m2v_pipeline_get_stage(pipeline, 1 + (size_t)i, &stage),
               M2VStatusInvalidArgument, NULL);
    }
    if (!stage.words || stage.words[0] != 0x07230203u || stage.struct_size != sizeof stage) {
        printf("no SPIR-V\n");
        wrong = 1;
    }
    m2v_pipeline_destroy(pipeline);
    return wrong;
}
