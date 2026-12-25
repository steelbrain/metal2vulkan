// Owned fixture: an object function with two threadgroup memory arguments and a threadgroup
// variable, whose encoder gives the arguments' lengths (`setObjectThreadgroupMemoryLength:atIndex:`)
// and whose inline words say how many of each it may use. Every thread stores its share of the
// words of each argument, the values its own threadgroup's; behind a threadgroup barrier, each
// thread adds up the share another thread stored, and behind the next, thread 0 writes the
// threadgroup's record: both sums, the last word of the first argument and the variable's. It
// launches one mesh threadgroup with the record as its payload, whose square of the threadgroup's
// column the fragment function fills with it. Run at 16 threads an object threadgroup; each loop is
// bounded by the argument's words, at most 4096.
#include <metal_stdlib>
using namespace metal;

constant uint THREADS = 16;

struct LengthsUse {
    uint first;   // words of the first argument
    uint second;  // words of the second
    uint record;  // the first record the draw writes
    uint row;     // the row of the target the draw fills
};

struct LengthsPayload {
    uint4 record;
    uint column;
    uint row;
};

[[object, max_total_threads_per_threadgroup(16)]]
void mol_object(object_data LengthsPayload& payload [[payload]],
                mesh_grid_properties grid,
                constant LengthsUse& use [[buffer(0)]],
                device uint4* out [[buffer(1)]],
                threadgroup uint* first [[threadgroup(0)]],
                threadgroup uint* second [[threadgroup(1)]],
                uint tid [[thread_index_in_threadgroup]],
                uint3 group [[threadgroup_position_in_grid]]) {
    threadgroup uint sums[THREADS][2];
    uint seed = (use.record + group.x + 1) * 0x10001;
    uint words = min(use.first, 4096u), others = min(use.second, 4096u);
    for (uint at = tid; at < words; at += THREADS) {
        first[at] = seed ^ (at * 7);
    }
    for (uint at = tid; at < others; at += THREADS) {
        second[at] = seed + at * 13;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint from = (tid + 5) % THREADS;
    uint a = 0, b = 0;
    for (uint at = from; at < words; at += THREADS) {
        a += first[at] * (at + 1);
    }
    for (uint at = from; at < others; at += THREADS) {
        b += second[at] * (at + 3);
    }
    sums[tid][0] = a;
    sums[tid][1] = b;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint4 record = uint4(0, 0, first[words - 1], second[others - 1]);
        for (uint at = 0; at < THREADS; at++) {
            record.xy += uint2(sums[at][0], sums[at][1]);
        }
        out[use.record + group.x] = record;
        payload.record = record;
        payload.column = group.x;
        payload.row = use.row;
        grid.set_threadgroups_per_grid(uint3(1, 1, 1));
    }
}

struct LengthsVertex {
    float4 position [[position]];
    uint4 record [[flat]];
};

using LengthsMesh = metal::mesh<LengthsVertex, void, 4, 2, topology::triangle>;

// The two triangles of the pixel (column, row) of a target of 8 by 8.
[[mesh]] void mol_mesh(LengthsMesh out,
                       const object_data LengthsPayload& payload [[payload]],
                       uint tid [[thread_index_in_threadgroup]]) {
    if (tid != 0) {
        return;
    }
    for (uint at = 0; at < 4; at++) {
        float2 corner = float2(payload.column + (at & 1), payload.row + (at >> 1));
        LengthsVertex v;
        v.position = float4(corner.x / 4 - 1, 1 - corner.y / 4, 0.5, 1);
        v.record = payload.record;
        out.set_vertex(at, v);
    }
    const uint corners[6] = {0, 1, 2, 2, 1, 3};
    for (uint at = 0; at < 6; at++) {
        out.set_index(at, corners[at]);
    }
    out.set_primitive_count(2);
}

fragment uint4 mol_fragment(LengthsVertex in [[stage_in]]) {
    return in.record;
}
