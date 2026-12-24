// Owned fixture: a mesh function whose fragment function declares three of its inputs with fewer
// components than the mesh function writes, for the conformance suite's `mesh-narrower-inputs`: a
// float3 of a float4 and a float of a float2 of the vertex data, the second interpolated, and a
// float of a float3 of the primitive data. One triangle over the target; the fragment function
// writes what it reads (the interpolated one rounded to a whole number), as bits, to an RGBA32Uint
// attachment. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct WideVertex {
    float4 position [[position]];
    float4 four [[user(four), flat]];
    float2 two [[user(two)]];
};

struct WidePrimitive {
    float3 three [[user(three), flat]];
};

struct NarrowInputs {
    float3 four [[user(four), flat]];
    float two [[user(two)]];
    float three [[user(three), flat]];
};

[[mesh]] void mesh_narrower_inputs(
    metal::mesh<WideVertex, WidePrimitive, 3, 1, topology::triangle> out,
    uint tid [[thread_index_in_threadgroup]]) {
    WideVertex v;
    v.position = float4(tid == 1 ? 3.0 : -1.0, tid == 2 ? 3.0 : -1.0, 0.5, 1.0);
    v.four = float4(1.0, 2.0, 3.0, 4.0);
    v.two = float2(5.0, 6.0);
    out.set_vertex(tid, v);
    out.set_index(tid, uchar(tid));
    if (tid == 0) {
        WidePrimitive p;
        p.three = float3(7.0, 8.0, 9.0);
        out.set_primitive(0, p);
        out.set_primitive_count(1);
    }
}

fragment uint4 mesh_narrower_inputs_fragment(NarrowInputs in [[stage_in]]) {
    return uint4(as_type<uint>(in.four.x + 16.0 * in.four.y), as_type<uint>(in.four.z),
                 as_type<uint>(rint(in.two)), as_type<uint>(in.three));
}
