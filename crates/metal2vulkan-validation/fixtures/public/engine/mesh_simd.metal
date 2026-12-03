// Owned fixture: SIMD-group and quad-group functions in object and mesh functions, whose
// threadgroups run at their pipeline's stated maximum with the threads past a draw's threadgroup
// not live. Each thread of an object or mesh threadgroup writes one record of four words at
// `base + thread_index_in_threadgroup`, `base` its threadgroup's linear index times 64: the sum of
// its simdgroup's thread indices, their exclusive prefix sum, the low word of the ballot of the odd
// ones, and the index three lanes away in its simdgroup. A quad-only object function writes the
// index one quad lane away, quad lane 2's index, and the quad's sum. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct SimdVertex {
    float4 position [[position]];
};

using SimdMesh = metal::mesh<SimdVertex, void, 3, 1, topology::triangle>;

struct SimdPayload {
    uint groups;
};

static uint4 simd_record(uint tid) {
    simd_vote::vote_t odd = static_cast<simd_vote::vote_t>(simd_ballot((tid & 1u) != 0));
    return uint4(simd_sum(tid), simd_prefix_exclusive_sum(tid), uint(odd & 0xffffffffu),
                 simd_shuffle_xor(tid, 3u));
}

// Each thread writes its record; thread 0 launches `ctl.x` mesh threadgroups.
[[object]] void mesh_simd_object(object_data SimdPayload& payload [[payload]],
                                 mesh_grid_properties grid,
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint3 group [[threadgroup_position_in_grid]],
                                 uint3 groups [[threadgroups_per_grid]],
                                 constant uint4& ctl [[buffer(0)]],
                                 device uint4* out [[buffer(1)]]) {
    uint linear = group.x + groups.x * (group.y + groups.y * group.z);
    out[linear * 64 + tid] = simd_record(tid);
    if (tid == 0) {
        payload.groups = ctl.x;
        grid.set_threadgroups_per_grid(uint3(ctl.x, 1, 1));
    }
}

// Each thread writes its quads' record.
[[object]] void mesh_simd_quads_object(object_data SimdPayload& payload [[payload]],
                                       mesh_grid_properties grid,
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint3 group [[threadgroup_position_in_grid]],
                                       uint3 groups [[threadgroups_per_grid]],
                                       constant uint4& ctl [[buffer(0)]],
                                       device uint4* out [[buffer(1)]]) {
    uint linear = group.x + groups.x * (group.y + groups.y * group.z);
    out[linear * 64 + tid] =
        uint4(quad_shuffle_xor(tid, 1u), quad_broadcast(tid, 2u), quad_sum(tid), 0);
    if (tid == 0) {
        payload.groups = ctl.x;
        grid.set_threadgroups_per_grid(uint3(ctl.x, 1, 1));
    }
}

// Each thread writes its record past the object threadgroups' at `ctl.y`; nothing is drawn.
[[mesh]] void mesh_simd_mesh(SimdMesh out_mesh,
                             const object_data SimdPayload& payload [[payload]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint3 group [[threadgroup_position_in_grid]],
                             constant uint4& ctl [[buffer(0)]],
                             device uint4* out [[buffer(1)]]) {
    out[ctl.y + group.x * 64 + tid] = simd_record(tid) + uint4(0, 0, 0, payload.groups << 16);
    if (tid == 0) {
        out_mesh.set_primitive_count(0);
    }
}

fragment float4 mesh_simd_fragment(SimdVertex in [[stage_in]]) {
    return in.position;
}
