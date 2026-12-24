// Owned fixture: a mesh function that emits four triangles, one in each quarter of a 16 by 16
// target, for the conformance suite's `mesh-ids-and-indices`. Its twelve indices are written four at
// a time with `set_indices`, and each triangle's `[[primitive_id]]` is 100 more than seven times its
// place. The fragment function writes the id it reads and 1 to an RGBA32Uint attachment. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct IdVertex {
    float4 position [[position]];
};

struct IdPrimitive {
    uint id [[primitive_id]];
};

[[mesh]] void mesh_ids_and_indices(
    metal::mesh<IdVertex, IdPrimitive, 12, 4, topology::triangle> out,
    uint tid [[thread_index_in_threadgroup]]) {
    // The corners of triangle `tid / 3`, in pixels: no edge runs through a pixel's centre.
    uint triangle = tid / 3;
    uint corner = tid % 3;
    float2 place = float2(triangle & 1u, triangle >> 1u) * 8.0 +
                   float2(corner == 1 ? 7.25 : 0.0, corner == 2 ? 7.25 : 0.0);
    IdVertex v;
    v.position = float4(place.x / 8.0 - 1.0, 1.0 - place.y / 8.0, 0.5, 1.0);
    out.set_vertex(tid, v);
    if (tid < 3) {
        uchar first = uchar(4 * tid);
        out.set_indices(4 * tid, uchar4(first, first + 1, first + 2, first + 3));
    }
    if (tid < 4) {
        IdPrimitive p;
        p.id = 100 + 7 * tid;
        out.set_primitive(tid, p);
    }
    if (tid == 0) {
        out.set_primitive_count(4);
    }
}

fragment uint4 mesh_ids_and_indices_fragment(uint id [[primitive_id]]) {
    return uint4(id, 1, 0, 0);
}
