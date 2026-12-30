// Attributes of the types `bool2` and `bool3`, as `bool_attributes` has `bool` and `bool4`, in a
// vertex function and a kernel. A lane the type does not have is written as 7. No loop.
#include <metal_stdlib>
using namespace metal;

struct Two {
    bool2 own [[attribute(0)]];
};

struct Three {
    bool3 own [[attribute(0)]];
};

vertex void ac_vertex_bool2(Two in [[stage_in]],
                            device uint4 *out [[buffer(0)]],
                            uint i [[vertex_id]]) {
    out[i] = uint4(uint2(in.own), 7, 7);
}

vertex void ac_vertex_bool3(Three in [[stage_in]],
                            device uint4 *out [[buffer(0)]],
                            uint i [[vertex_id]]) {
    out[i] = uint4(uint3(in.own), 7);
}

kernel void ac_kernel_bool2(Two in [[stage_in]],
                            device uint4 *out [[buffer(0)]],
                            uint i [[thread_position_in_grid]]) {
    out[i] = uint4(uint2(in.own), 7, 7);
}

kernel void ac_kernel_bool3(Three in [[stage_in]],
                            device uint4 *out [[buffer(0)]],
                            uint i [[thread_position_in_grid]]) {
    out[i] = uint4(uint3(in.own), 7);
}
