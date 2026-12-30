// Attributes of the type `bool`, which no vertex or attribute format is a value of: the vertex
// functions and the kernels of the conformance suite's `attribute-classes-of-bools`.
#include <metal_stdlib>
using namespace metal;

struct One {
    bool own [[attribute(0)]];
};

struct Four {
    bool4 own [[attribute(0)]];
};

vertex void ac_vertex_bool(One in [[stage_in]],
                           device uint *out [[buffer(0)]],
                           uint i [[vertex_id]]) {
    out[i] = in.own;
}

vertex void ac_vertex_bool4(Four in [[stage_in]],
                            device uint4 *out [[buffer(0)]],
                            uint i [[vertex_id]]) {
    out[i] = uint4(in.own);
}

kernel void ac_kernel_bool(One in [[stage_in]],
                           device uint *out [[buffer(0)]],
                           uint i [[thread_position_in_grid]]) {
    out[i] = in.own;
}

kernel void ac_kernel_bool4(Four in [[stage_in]],
                            device uint4 *out [[buffer(0)]],
                            uint i [[thread_position_in_grid]]) {
    out[i] = uint4(in.own);
}
