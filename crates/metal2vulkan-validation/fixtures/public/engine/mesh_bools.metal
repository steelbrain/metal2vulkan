// Owned fixture: a mesh function that draws two triangles and writes `bool` data of one to three
// lanes with each vertex and each primitive, every value the triangle's own; and a fragment
// function that returns them as the bits of a word beside a number of each. Written for this
// repository; no third-party source. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct MbVertex {
    float4 position [[position]];
    uint number [[flat]];
    bool one [[flat]];
    bool3 three [[flat]];
};

struct MbPrimitive {
    uint count [[flat]];
    bool only [[flat]];
    bool2 two [[flat]];
};

using MbMesh = metal::mesh<MbVertex, MbPrimitive, 6, 2, topology::triangle>;

// Vertices 3n to 3n + 2 are triangle `n`'s, in a column of eight of the target's 16 by 8 pixels.
[[mesh]] void mesh_bools(MbMesh out, uint tid [[thread_index_in_threadgroup]]) {
    if (tid < 6) {
        uint n = tid / 3u;
        float2 corner = float2(tid % 3u == 1u ? 7.25 : 1.25, tid % 3u == 2u ? 7.25 : 1.25);
        float2 at = corner + float2(8.0 * float(n), 0.0);
        MbVertex v;
        v.position = float4(at.x / 8.0 - 1.0, 1.0 - at.y / 4.0, 0.0, 1.0);
        v.number = n + 5u;
        v.one = n == 1u;
        v.three = bool3(n == 0u, n == 1u, n < 2u);
        out.set_vertex(tid, v);
        out.set_index(tid, uchar(tid));
    }
    if (tid < 2) {
        MbPrimitive p;
        p.count = tid + 9u;
        p.only = tid == 0u;
        p.two = bool2(tid == 1u, tid == 0u);
        out.set_primitive(tid, p);
    }
    if (tid == 0) {
        out.set_primitive_count(2);
    }
}

struct MbIn {
    MbVertex vertex_data;
    MbPrimitive primitive_data;
};

fragment uint4 mesh_bools_fragment(MbIn in [[stage_in]]) {
    bool3 three = in.vertex_data.three;
    bool2 two = in.primitive_data.two;
    uint bits = uint(in.vertex_data.one) | (uint(three.x) << 1) | (uint(three.y) << 2)
              | (uint(three.z) << 3) | (uint(in.primitive_data.only) << 4) | (uint(two.x) << 5)
              | (uint(two.y) << 6);
    return uint4(bits, in.vertex_data.number, in.primitive_data.count, 1u);
}
