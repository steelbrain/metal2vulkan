// Owned fixture: a mesh function whose vertices and primitive hold numbers of 16 and of 32 bits,
// one to four lanes of each, and whose primitive names its slice and its viewport by `uchar`s. The
// fragment function writes four numbers a pixel: texel `x + 4 * y` of a 4 by 4 block holds one
// type's lanes, a vertex's in the low 16 bits and the primitive's in the high.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

#define LANES(T, NAME) T NAME##1 [[flat]]; T##2 NAME##2 [[flat]]; T##3 NAME##3 [[flat]]; T##4 NAME##4 [[flat]];

struct TypedVertex {
    float4 position [[position]];
    LANES(half, vh) LANES(float, vf) LANES(ushort, vs) LANES(int, vi)
};

struct TypedPrimitive {
    LANES(half, ph) LANES(float, pf) LANES(short, ps) LANES(uint, pi)
    uchar slice [[render_target_array_index]];
    uchar viewport [[viewport_array_index]];
};

// Sixteen numbers of a type, each its own: `first` and up.
#define FILL(T, OUT, NAME, FIRST)                                                                    \
    OUT.NAME##1 = T(FIRST); OUT.NAME##2 = T##2(FIRST + 1, FIRST + 2);                                \
    OUT.NAME##3 = T##3(FIRST + 3, FIRST + 4, FIRST + 5);                                             \
    OUT.NAME##4 = T##4(FIRST + 6, FIRST + 7, FIRST + 8, FIRST + 9);

[[mesh]] void mesh_output_types(metal::mesh<TypedVertex, TypedPrimitive, 3, 1, topology::triangle> out,
                                constant uint *in [[buffer(0)]],
                                uint tid [[thread_index_in_threadgroup]]) {
    uint k = in[0];
    TypedVertex v;
    v.position = float4(tid == 1 ? 3.0 : -1.0, tid == 2 ? 3.0 : -1.0, 0.5, 1.0);
    FILL(half, v, vh, k) FILL(float, v, vf, k + 10) FILL(ushort, v, vs, k + 20) FILL(int, v, vi, k + 30)
    out.set_vertex(tid, v);
    out.set_index(tid, tid);
    if (tid == 0) {
        TypedPrimitive p;
        FILL(half, p, ph, k + 40) FILL(float, p, pf, k + 50) FILL(short, p, ps, k + 60) FILL(uint, p, pi, k + 70)
        p.slice = uchar(in[1]);
        p.viewport = uchar(in[2]);
        out.set_primitive(0, p);
        out.set_primitive_count(1);
    }
}

struct TypedIn {
    float4 position [[position]];
    LANES(half, vh) LANES(float, vf) LANES(ushort, vs) LANES(int, vi)
    LANES(half, ph) LANES(float, pf) LANES(short, ps) LANES(uint, pi)
};

#define TEXELS(BLOCK, V, P)                                                                          \
    if (at.y == BLOCK) {                                                                             \
        if (at.x == 0) return uint4(uint(V##1) | uint(P##1) << 16, 0, 0, 1);                         \
        if (at.x == 1) return uint4(uint2(V##2) | uint2(P##2) << 16, 0, 2);                          \
        if (at.x == 2) return uint4(uint3(V##3) | uint3(P##3) << 16, 3);                             \
        return uint4(V##4) | uint4(P##4) << 16;                                                      \
    }

fragment uint4 mesh_output_types_fragment(TypedIn in [[stage_in]]) {
    uint2 at = uint2(in.position.xy) % 4;
    TEXELS(0, in.vh, in.ph)
    TEXELS(1, in.vf, in.pf)
    TEXELS(2, in.vs, in.ps)
    TEXELS(3, in.vi, in.pi)
    return 0;
}
