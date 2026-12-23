// Owned fixture: mesh functions that emit one triangle over a whole 16 by 16 target, two horizontal
// lines through pixel centres, or four points at pixel centres, each at depth 0.5, for the
// conformance suite's `mesh-depth-bias`. The fragment function writes 1 to an RGBA32Uint
// attachment, so a pixel a primitive drew is known whatever its depth. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct BiasVertex {
    float4 position [[position]];
};

struct BiasPoint {
    float4 position [[position]];
    float size [[point_size]];
};

// The centre of pixel `p` of the target, at depth 0.5.
static float4 bias_centre(float2 p) {
    return float4((p.x + 0.5) / 8.0 - 1.0, 1.0 - (p.y + 0.5) / 8.0, 0.5, 1.0);
}

[[mesh]] void mesh_depth_bias_triangle(
    metal::mesh<BiasVertex, void, 3, 1, topology::triangle> out,
    uint tid [[thread_index_in_threadgroup]]) {
    if (tid < 3) {
        BiasVertex v;
        v.position = float4(tid == 1 ? 3.0 : -1.0, tid == 2 ? 3.0 : -1.0, 0.5, 1.0);
        out.set_vertex(tid, v);
        out.set_index(tid, tid);
    }
    if (tid == 0) {
        out.set_primitive_count(1);
    }
}

[[mesh]] void mesh_depth_bias_line(metal::mesh<BiasVertex, void, 4, 2, topology::line> out,
                                   uint tid [[thread_index_in_threadgroup]]) {
    BiasVertex v;
    v.position = bias_centre(float2(tid % 2 ? 13.0 : 2.0, tid < 2 ? 4.0 : 11.0));
    out.set_vertex(tid, v);
    out.set_index(tid, tid);
    if (tid == 0) {
        out.set_primitive_count(2);
    }
}

[[mesh]] void mesh_depth_bias_point(metal::mesh<BiasPoint, void, 4, 4, topology::point> out,
                                    uint tid [[thread_index_in_threadgroup]]) {
    BiasPoint v;
    v.position = bias_centre(float2(tid % 2 ? 12.0 : 3.0, tid < 2 ? 3.0 : 12.0));
    v.size = 1.0;
    out.set_vertex(tid, v);
    out.set_index(tid, tid);
    if (tid == 0) {
        out.set_primitive_count(4);
    }
}

fragment uint4 mesh_depth_bias_fragment() {
    return uint4(1);
}
