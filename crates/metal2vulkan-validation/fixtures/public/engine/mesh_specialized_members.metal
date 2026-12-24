// Owned fixture: members of a mesh function's vertex and primitive data that exist only where
// function constant 0 (`on`) holds, beside members that always exist, for the conformance suite's
// `mesh-members-under-a-function-constant`. One triangle over the target; the fragment function
// writes what it reads to an RGBA32Uint attachment, and 90 and 91 for the members `on` takes away.
// Loop-free.
#include <metal_stdlib>
using namespace metal;

constant bool on [[function_constant(0)]];

struct MsmVertex {
    float4 position [[position]];
    uint2 pair [[user(pair), flat]];
    uint tint [[user(tint), flat, function_constant(on)]];
};

struct MsmPrimitive {
    uint id [[user(id), flat]];
    uint weight [[user(weight), flat, function_constant(on)]];
};

struct MsmInputs {
    uint2 pair [[user(pair), flat]];
    uint id [[user(id), flat]];
    uint tint [[user(tint), flat, function_constant(on)]];
    uint weight [[user(weight), flat, function_constant(on)]];
};

[[mesh]] void mesh_specialized_members(
    metal::mesh<MsmVertex, MsmPrimitive, 3, 1, topology::triangle> out,
    uint tid [[thread_index_in_threadgroup]]) {
    if (tid < 3u) {
        MsmVertex v;
        v.position = float4(tid == 1u ? 3.0 : -1.0, tid == 2u ? 3.0 : -1.0, 0.5, 1.0);
        v.pair = uint2(21u, 22u);
        if (on) {
            v.tint = 31u;
        }
        out.set_vertex(tid, v);
        out.set_index(tid, uchar(tid));
    }
    if (tid == 0u) {
        MsmPrimitive p;
        p.id = 7u;
        if (on) {
            p.weight = 41u;
        }
        out.set_primitive(0, p);
        out.set_primitive_count(1);
    }
}

fragment uint4 mesh_specialized_members_fragment(MsmInputs in [[stage_in]]) {
    return uint4(in.pair.x * 100u + in.pair.y, in.id, on ? in.tint : 90u, on ? in.weight : 91u);
}
