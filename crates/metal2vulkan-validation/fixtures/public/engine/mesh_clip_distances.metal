// Owned fixture: a mesh function that emits one triangle over the whole target with two clip
// distances, for the conformance suite's `mesh-clip-distances`: the first is a vertex's clip-space
// x plus buffer 0's x, the second its y plus buffer 0's y, so each keeps the pixels on one side of
// a line. The fragment function writes 1 to an RGBA32Uint attachment. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct ClippedVertex {
    float4 position [[position]];
    float clip [[clip_distance]] [2];
};

[[mesh]] void mesh_clip_distances(metal::mesh<ClippedVertex, void, 3, 1, topology::triangle> out,
                                  constant float2 &planes [[buffer(0)]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    ClippedVertex v;
    v.position = float4(tid == 1 ? 3.0 : -1.0, tid == 2 ? 3.0 : -1.0, 0.5, 1.0);
    v.clip[0] = v.position.x + planes.x;
    v.clip[1] = v.position.y + planes.y;
    out.set_vertex(tid, v);
    out.set_index(tid, tid);
    if (tid == 0) {
        out.set_primitive_count(1);
    }
}

fragment uint4 mesh_clip_distances_fragment() {
    return uint4(1);
}
