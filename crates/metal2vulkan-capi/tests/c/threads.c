/* Two threads translate with one device and one function; a third cancels one of them.
 *
 *     threads PROFILE.json LIBRARY KERNEL
 */
#define _POSIX_C_SOURCE 200809L
#include <metal2vulkan.h>

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct Work {
    const M2VDevice *device;
    const M2VFunction *function;
    /* Of the one that is cancelled. */
    const M2VCancelToken *token;
    pthread_mutex_t lock;
    pthread_cond_t started;
    int translated;
    /* The first pipeline's key, and how many were made before the end. */
    uint8_t key[32];
    M2VStatus end;
    int wrong;
} Work;

static void *translate(void *argument) {
    Work *work = (Work *)argument;
    M2VFunctionDescriptor kernel;
    M2VComputePipelineDescriptor descriptor;
    M2VBudget budget;
    int i;
    M2V_INIT(&kernel);
    M2V_INIT(&descriptor);
    M2V_INIT(&budget);
    kernel.function = work->function;
    descriptor.kernel = &kernel;
    budget.cancel = work->token;
    /* With a token until it is cancelled, else a few times. */
    for (i = 0; work->token || i < 8; i++) {
        M2VPipeline *pipeline = NULL;
        M2VError *error = NULL;
        uint8_t key[32];
        M2VStatus status = m2v_device_create_compute_pipeline(work->device, &descriptor, &budget, &pipeline, &error);
        if (status) {
            work->end = m2v_error_status(error);
            m2v_error_destroy(error);
            break;
        }
        m2v_pipeline_get_key(pipeline, key);
        m2v_pipeline_destroy(pipeline);
        pthread_mutex_lock(&work->lock);
        if (!work->translated++) memcpy(work->key, key, sizeof key);
        if (memcmp(work->key, key, sizeof key)) work->wrong = 1;
        pthread_cond_signal(&work->started);
        pthread_mutex_unlock(&work->lock);
    }
    return NULL;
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

int main(int argc, char **argv) {
    M2VDeviceDescription *description = NULL;
    M2VDevice *device = NULL;
    M2VLibrary *library = NULL;
    M2VFunction *function = NULL;
    M2VCancelToken *token = NULL;
    M2VString json;
    pthread_t threads[2];
    Work works[2];
    size_t size;
    void *data;
    int i, wrong;
    if (argc != 4) return 2;
    json.data = (const char *)(data = contents(argv[1], &json.size));
    if (m2v_device_description_create_from_json(json, m2v_string(NULL), &description, NULL)) return 3;
    free(data);
    data = contents(argv[2], &size);
    if (m2v_device_create(description, &device, NULL) || m2v_library_create(data, size, &library, NULL) ||
        m2v_library_create_function(library, m2v_string(argv[3]), &function, NULL) ||
        m2v_cancel_token_create(&token)) {
        return 3;
    }
    free(data);
    memset(works, 0, sizeof works);
    for (i = 0; i < 2; i++) {
        works[i].device = device;
        works[i].function = function;
        works[i].token = i ? token : NULL;
        pthread_mutex_init(&works[i].lock, NULL);
        pthread_cond_init(&works[i].started, NULL);
        if (pthread_create(&threads[i], NULL, translate, &works[i])) return 4;
    }
    pthread_mutex_lock(&works[1].lock);
    while (!works[1].translated) pthread_cond_wait(&works[1].started, &works[1].lock);
    pthread_mutex_unlock(&works[1].lock);
    m2v_cancel_token_cancel(token);
    for (i = 0; i < 2; i++) pthread_join(threads[i], NULL);
    wrong = works[0].wrong || works[1].wrong || works[0].translated != 8 || works[0].end != M2VStatusOK ||
            works[1].end != M2VStatusCancelled || memcmp(works[0].key, works[1].key, sizeof works[0].key);
    if (wrong) {
        printf("%d translations, then status %d; %d, then %d\n", works[0].translated, (int)works[0].end,
               works[1].translated, (int)works[1].end);
    }
    for (i = 0; i < 2; i++) {
        pthread_cond_destroy(&works[i].started);
        pthread_mutex_destroy(&works[i].lock);
    }
    m2v_cancel_token_destroy(token);
    m2v_function_destroy(function);
    m2v_library_destroy(library);
    m2v_device_destroy(device);
    m2v_device_description_destroy(description);
    return wrong;
}
