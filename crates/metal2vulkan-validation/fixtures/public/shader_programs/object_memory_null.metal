// Owned fixture: an object function whose threadgroup memory a pointer may lie in or be null, beside
// memory of its own. Each of 32 threads writes its own words of both arguments, which fill 512 and
// 1024 bytes, and of the array, then one word more through the pointer where it has one; behind a
// barrier it adds up every word its neighbour wrote, and the first eight threads hand the 32 sums to
// the mesh function in the payload `forms/mesh_payload_words` reads. No loop. Written for this
// repository.
#include <metal_stdlib>
using namespace metal;

struct ObjectMemoryPayload {
    uint words[8];
};

[[object, max_total_threads_per_threadgroup(32)]]
void object_memory_null(object_data ObjectMemoryPayload &payload [[payload]],
                        mesh_grid_properties grid,
                        const device uint *input [[buffer(0)]],
                        uint tid [[thread_index_in_threadgroup]],
                        threadgroup uint *first [[threadgroup(0)]],
                        threadgroup uint4 *second [[threadgroup(1)]]) {
    threadgroup uint own[64];
    threadgroup uint sums[32];
    uint x = input[tid];
    first[4 * tid] = x;
    first[4 * tid + 1] = x + 1;
    first[4 * tid + 2] = x + 2;
    first[4 * tid + 3] = x + 3;
    second[2 * tid] = uint4(x, 5, tid, 7);
    second[2 * tid + 1] = uint4(11, x, 13, tid);
    own[2 * tid] = x * 3;
    own[2 * tid + 1] = x * 5;
    threadgroup uint *may = x & 1 ? first + 4 * tid + (x >> 1 & 3) : nullptr;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (may) {
        *may += 1000;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n = tid ^ 1;
    uint4 pair = second[2 * n] * uint4(2, 3, 5, 7) + second[2 * n + 1] * uint4(11, 13, 17, 19);
    sums[tid] = first[4 * n] + 23 * first[4 * n + 1] + 29 * first[4 * n + 2] +
                31 * first[4 * n + 3] + pair.x + pair.y + pair.z + pair.w + 37 * own[2 * n] +
                41 * own[2 * n + 1] + (may == nullptr ? 100000 : 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 8) {
        payload.words[tid] = sums[tid] + 3 * sums[tid + 8] + 5 * sums[tid + 16] +
                             7 * sums[tid + 24];
    }
    if (tid == 0) {
        grid.set_threadgroups_per_grid(uint3(1, 1, 1));
    }
}
