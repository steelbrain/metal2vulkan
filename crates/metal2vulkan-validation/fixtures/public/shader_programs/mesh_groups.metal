// Owned fixture: SIMD-group and quad-group functions of an object and a mesh function. Read by the
// conformance suite's `mesh_simd_groups` case. Written for this repository; no third-party source.
// Loop-free.
#include <metal_stdlib>
using namespace metal;

struct Corner {
    float4 position [[position]];
};

using Drawn = metal::mesh<Corner, void, 3, 1, topology::triangle>;

struct Passed {
    uint seven;
};

// Eight words of thread `t`: its SIMD group's sum, exclusive prefix sum, greatest value, ballot of
// the odd threads and the value five lanes away, and its quad's sum, diagonal value and lane 2.
static void put(device uint *out, uint t) {
    uint value = t * 7 + 3;
    out[0] = simd_sum(value);
    out[1] = simd_prefix_exclusive_sum(value);
    out[2] = simd_max(value ^ 0x55);
    out[3] = uint(static_cast<simd_vote::vote_t>(simd_ballot((t & 1) != 0)));
    out[4] = simd_shuffle_xor(value, 5);
    out[5] = quad_sum(value);
    out[6] = quad_shuffle_xor(value, 3);
    out[7] = quad_broadcast(value, 2);
}

// Threadgroup `g` of the grid writes from word `g * 1024`, and launches one mesh threadgroup.
[[object]] void mg_object(object_data Passed &passed [[payload]], mesh_grid_properties grid,
                          uint t [[thread_index_in_threadgroup]],
                          uint3 g [[threadgroup_position_in_grid]],
                          device uint *out [[buffer(0)]]) {
    put(out + g.x * 1024 + t * 8, t);
    if (t == 0) {
        passed.seven = 7;
        grid.set_threadgroups_per_grid(uint3(1, 1, 1));
    }
}

// The threads write from word 2048, each its words plus the payload's; nothing is drawn.
[[mesh]] void mg_mesh(Drawn drawn, const object_data Passed &passed [[payload]],
                      uint t [[thread_index_in_threadgroup]], device uint *out [[buffer(0)]]) {
    put(out + 2048 + t * 8, t + passed.seven);
    if (t == 0) {
        drawn.set_primitive_count(0);
    }
}

fragment uint4 mg_fragment(Corner in [[stage_in]]) {
    return uint4(1);
}
