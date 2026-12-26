// Owned fixture: draws whose vertex functions read fifteen buffers, or twenty with as many in the
// fragment function, and kernels that add over their SIMD group beside 32 KiB of threadgroup memory.
// Read by the conformance suite's `forms_some_devices_refuse` family. Written for this repository;
// no third-party source.
// Loop-free.
#include <metal_stdlib>
using namespace metal;

struct Corner {
    float4 position [[position]];
    uint of_vertex [[flat]];
};

#define FIFTEEN(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) \
                   X(10) X(11) X(12) X(13) X(14)
#define TWENTY(X) FIFTEEN(X) X(15) X(16) X(17) X(18) X(19)
#define BOUND(n) , device const uint *b##n [[buffer(n)]]
#define FOLDED(n) all = 31u * all + b##n[0];

// The strip of a column of the viewport that the first buffer's second word names, of four.
vertex Corner mb_column(uint vid [[vertex_id]] TWENTY(BOUND)) {
    uint all = 1;
    TWENTY(FOLDED)
    Corner out;
    float x = float(b0[1] + (vid & 1u)) / 2.0f - 1.0f;
    out.position = float4(x, vid & 2u ? -1.0f : 1.0f, 0.0f, 1.0f);
    out.of_vertex = all;
    return out;
}

vertex Corner mb_column_of_fifteen(uint vid [[vertex_id]] FIFTEEN(BOUND)) {
    uint all = 1;
    FIFTEEN(FOLDED)
    Corner out;
    float x = float(b0[1] + (vid & 1u)) / 2.0f - 1.0f;
    out.position = float4(x, vid & 2u ? -1.0f : 1.0f, 0.0f, 1.0f);
    out.of_vertex = all;
    return out;
}

fragment uint2 mb_flat(Corner in [[stage_in]]) {
    return uint2(in.of_vertex, 3);
}

fragment uint2 mb_words(Corner in [[stage_in]] TWENTY(BOUND)) {
    uint all = 7;
    TWENTY(FOLDED)
    return uint2(in.of_vertex, all);
}

// The sum of its SIMD group's indices, the group's size, and a word of the next thread's.
kernel void mb_summed(device uint3 *out [[buffer(0)]],
                      uint i [[thread_index_in_threadgroup]], uint at [[thread_position_in_grid]],
                      uint count [[threads_per_threadgroup]],
                      uint lanes [[threads_per_simdgroup]]) {
    threadgroup uint held[8192];
    held[i * 8192 / count] = 5 * at + 1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[at] = uint3(simd_sum(i + 1), lanes, held[(i + 1) % count * 8192 / count]);
}

// The same sums, where an argument holds the last 16 of the 32 KiB.
kernel void mb_summed_beside(device uint3 *out [[buffer(0)]],
                             threadgroup uint *beside [[threadgroup(0)]],
                             uint i [[thread_index_in_threadgroup]],
                             uint at [[thread_position_in_grid]],
                             uint count [[threads_per_threadgroup]]) {
    threadgroup uint held[8188];
    held[i * 8188 / count] = 5 * at + 1;
    beside[i & 3] = i & 3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[at] = uint3(simd_sum(i + 1), beside[at & 3], held[(i + 1) % count * 8188 / count]);
}
