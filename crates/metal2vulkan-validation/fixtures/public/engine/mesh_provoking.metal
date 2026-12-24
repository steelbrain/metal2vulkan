// Owned fixture: mesh functions that draw four triangles, and four lines, from shuffled indices of
// twelve and eight vertices, for the conformance suite's `private-render-state-provoking-vertex`:
// primitive `n` lies in column `n` of four of the target, and each vertex carries its index as a
// flat value. The fragment function writes that value and the primitive's number from 1 to an
// RGBA32Uint attachment, so a texel names the vertex a primitive's flat inputs are read from. No
// index is the first of one primitive and the last of another. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct ProvokingVertex {
    float4 position [[position]];
    uint index [[flat]];
};

struct ProvokingPrimitive {
    uint number [[flat]];
};

using ProvokingTriangles =
    metal::mesh<ProvokingVertex, ProvokingPrimitive, 12, 4, topology::triangle>;
using ProvokingLines = metal::mesh<ProvokingVertex, ProvokingPrimitive, 8, 4, topology::line>;

// The triangles' indices: (0, 1, 2), (5, 3, 4), (8, 6, 7), (10, 11, 9).
constant uchar TRIANGLES[12] = {0, 1, 2, 5, 3, 4, 8, 6, 7, 10, 11, 9};

// The lines' indices: (0, 1), (3, 2), (4, 5), (7, 6).
constant uchar LINES[8] = {0, 1, 3, 2, 4, 5, 7, 6};

// Corner `at % 3` of a triangle in column `at / 3`: two at the column's bottom, one above the left.
static float4 corner(uint at) {
    float left = -1.0 + 0.5 * float(at / 3);
    float x = at % 3 == 1 ? 0.4375 : 0.0625;
    float y = at % 3 == 2 ? 0.875 : -0.875;
    return float4(left + x, y, 0.5, 1.0);
}

[[mesh]] void provoking_triangles(ProvokingTriangles out,
                                  uint tid [[thread_index_in_threadgroup]]) {
    ProvokingVertex v;
    v.position = corner(tid);
    v.index = tid;
    out.set_vertex(tid, v);
    out.set_index(tid, TRIANGLES[tid]);
    if (tid < 4) {
        ProvokingPrimitive p;
        p.number = tid + 1;
        out.set_primitive(tid, p);
    }
    if (tid == 0) {
        out.set_primitive_count(4);
    }
}

// The ends of a line across the middle of column `at / 2`, on the centres of the row above the
// target's middle of 8 rows.
[[mesh]] void provoking_lines(ProvokingLines out, uint tid [[thread_index_in_threadgroup]]) {
    ProvokingVertex v;
    float left = -1.0 + 0.5 * float(tid / 2);
    v.position = float4(left + (tid % 2 == 1 ? 0.4375 : 0.0625), 0.125, 0.5, 1.0);
    v.index = tid;
    out.set_vertex(tid, v);
    out.set_index(tid, LINES[tid]);
    if (tid < 4) {
        ProvokingPrimitive p;
        p.number = tid + 1;
        out.set_primitive(tid, p);
    }
    if (tid == 0) {
        out.set_primitive_count(4);
    }
}

struct ProvokingIn {
    ProvokingVertex v;
    ProvokingPrimitive p;
};

fragment uint4 provoking_fragment(ProvokingIn in [[stage_in]]) {
    return uint4(in.v.index, in.p.number, 0, 1);
}
