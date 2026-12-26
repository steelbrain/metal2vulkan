// Owned fixture: what an object function left in a payload of eight words. Each of the first eight
// threads of the one mesh threadgroup copies a word into its buffer 0; nothing is drawn. The payload
// is `mesh_object_memory`'s. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct ObjectMemoryPayload {
    uint words[8];
};

struct PayloadWordsVertex {
    float4 position [[position]];
};

using PayloadWordsMesh = metal::mesh<PayloadWordsVertex, void, 3, 1, topology::triangle>;

[[mesh, max_total_threads_per_threadgroup(8)]]
void mesh_payload_words(PayloadWordsMesh out,
                        const object_data ObjectMemoryPayload& payload [[payload]],
                        device uint* words [[buffer(0)]],
                        uint tid [[thread_index_in_threadgroup]]) {
    words[tid & 7u] = payload.words[tid & 7u];
    if (tid == 0) {
        out.set_primitive_count(0);
    }
}
