// Owned fixture: a mesh function whose outputs take exactly 32,768 bytes, the output memory every
// committed profile allows, where its small outputs share locations and no primitive ID is written:
// at each of 256 vertices a position, four float4s and eight floats (seven locations), and at each
// of 128 primitives whether it is culled and four words (two). A location for each output, or a
// primitive ID, takes it past. It draws two triangles over the whole target from the last four
// vertices and the last two primitives, each output the same at every vertex, and the fragment
// functions write the outputs into two RGBA32Uint attachments, one of them with the primitive's
// ID in the last word, which the mesh function leaves to be its slot.
#include <metal_stdlib>
using namespace metal;

struct MemoryVertex {
    float4 position [[position]];
    float s0;
    float4 a;
    float s1;
    float4 b;
    float s2;
    float4 c;
    float s3;
    float4 d;
    float s4;
    float s5;
    float s6;
    float s7;
};

struct MemoryPrimitive {
    uint p [[flat]];
    uint q [[flat]];
    uint2 r [[flat]];
};

using MemoryMesh = metal::mesh<MemoryVertex, MemoryPrimitive, 256, 128, topology::triangle>;

// Thread `tid` of four writes vertex `252 + tid`, and threads 0 and 1 a triangle each.
[[mesh]] void mesh_memory_mesh(MemoryMesh out, uint tid [[thread_index_in_threadgroup]]) {
    if (tid < 4) {
        MemoryVertex v;
        v.position = float4((tid & 1) ? 1.0 : -1.0, (tid & 2) ? 1.0 : -1.0, 0.5, 1.0);
        v.a = float4(1.0, 2.0, 3.0, 4.0);
        v.b = float4(5.0, 6.0, 7.0, 8.0);
        v.c = float4(9.0, 10.0, 11.0, 12.0);
        v.d = float4(13.0, 14.0, 15.0, 16.0);
        v.s0 = 17.0;
        v.s1 = 18.0;
        v.s2 = 19.0;
        v.s3 = 20.0;
        v.s4 = 21.0;
        v.s5 = 22.0;
        v.s6 = 23.0;
        v.s7 = 24.0;
        out.set_vertex(252 + tid, v);
    }
    if (tid < 2) {
        MemoryPrimitive p;
        p.p = 25;
        p.q = 26;
        p.r = uint2(27, 28);
        out.set_primitive(126 + tid, p);
        out.set_index(3 * (126 + tid) + 0, 252 + tid);
        out.set_index(3 * (126 + tid) + 1, 253 + tid);
        out.set_index(3 * (126 + tid) + 2, 254 + tid);
    }
    if (tid == 0) {
        out.set_primitive_count(128);
    }
}

struct MemoryWords {
    uint4 first [[color(0)]];
    uint4 second [[color(1)]];
};

struct MemoryIn {
    MemoryVertex v;
    MemoryPrimitive p;
};

// The four values of `v`, whole numbers below 256, in one word.
static uint pack(float4 v) {
    uint4 u = uint4(round(v));
    return u.x | (u.y << 8) | (u.z << 16) | (u.w << 24);
}

static MemoryWords words(MemoryIn in) {
    MemoryWords w;
    w.first = uint4(pack(in.v.a), pack(in.v.b), pack(in.v.c), pack(in.v.d));
    w.second = uint4(pack(float4(in.v.s0, in.v.s1, in.v.s2, in.v.s3)),
                     pack(float4(in.v.s4, in.v.s5, in.v.s6, in.v.s7)),
                     in.p.p | (in.p.q << 8) | (in.p.r.x << 16) | (in.p.r.y << 24), 0);
    return w;
}

[[fragment]] MemoryWords mesh_memory_fragment(MemoryIn in [[stage_in]]) {
    return words(in);
}

[[fragment]] MemoryWords mesh_memory_fragment_id(MemoryIn in [[stage_in]],
                                                 uint id [[primitive_id]]) {
    MemoryWords w = words(in);
    w.second.w = id;
    return w;
}
