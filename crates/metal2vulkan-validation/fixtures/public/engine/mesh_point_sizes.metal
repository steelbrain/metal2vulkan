// Owned fixture: a mesh function that emits two points over a 16 by 16 target, for the conformance
// suite's `mesh-point-sizes`: the first at the place and of the size buffer 0 gives, the second
// 1 pixel wide at the centre of pixel (12, 12). The fragment function writes 1 to an RGBA32Uint
// attachment. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct SizedPoint {
    float4 position [[position]];
    float size [[point_size]];
};

// The place `p`, in pixels of the target.
static float4 sized_place(float2 p) {
    return float4(p.x / 8.0 - 1.0, 1.0 - p.y / 8.0, 0.5, 1.0);
}

[[mesh]] void mesh_point_sizes(metal::mesh<SizedPoint, void, 2, 2, topology::point> out,
                               constant float3 &first [[buffer(0)]],
                               uint tid [[thread_index_in_threadgroup]]) {
    SizedPoint v;
    v.position = sized_place(tid == 0 ? first.xy : float2(12.5, 12.5));
    v.size = tid == 0 ? first.z : 1.0;
    out.set_vertex(tid, v);
    out.set_index(tid, tid);
    if (tid == 0) {
        out.set_primitive_count(2);
    }
}

fragment uint4 mesh_point_sizes_fragment() {
    return uint4(1);
}
