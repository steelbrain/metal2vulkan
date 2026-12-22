// Owned fixture: draws of triangles that a kernel encodes into an indirect command buffer whose
// commands inherit the executing encoder's buffers. The kernels bind no buffer:
// `icb_inherited_plain` encodes the draw `draws[tid]` (vertex start, vertex count, instance count,
// base instance) as command `tid`, and `icb_inherited_indexed` the indexed draw `draws[tid]` (first
// index, index count, instance count, base vertex, base instance) of the 16-bit indices of
// `indices` from its first index. The vertex function reads its position, in pixels, from a vertex
// descriptor's attribute 0, a mark from vertex buffer 0 and the frame from vertex buffer 1 (the
// target's width and height in pixels), and the fragment function a tint from fragment buffer 0:
// all four are the encoder's. Each texel holds the mark, the provoking vertex's `vid`, its base
// instance and the tint. The vertex function writes no memory.
// Written for this repository; no third-party source.
// Loop-free.
#include <metal_stdlib>
using namespace metal;

struct InheritedCommands {
    command_buffer commands;
};

struct InheritedPlain {
    uint start;
    uint count;
    uint instances;
    uint base;
};

struct InheritedIndexed {
    uint first;
    uint count;
    uint instances;
    uint base_vertex;
    uint base_instance;
};

struct InheritedIn {
    float2 at [[attribute(0)]];
};

struct InheritedOut {
    float4 position [[position]];
    uint4 ids [[flat]];
};

kernel void icb_inherited_plain(device const InheritedCommands &encoder [[buffer(0)]],
                                device const InheritedPlain *draws [[buffer(1)]],
                                uint tid [[thread_position_in_grid]]) {
    render_command command(encoder.commands, tid);
    InheritedPlain d = draws[tid];
    command.draw_primitives(primitive_type::triangle, d.start, d.count, d.instances, d.base);
}

kernel void icb_inherited_indexed(device const InheritedCommands &encoder [[buffer(0)]],
                                  device const InheritedIndexed *draws [[buffer(1)]],
                                  device const ushort *indices [[buffer(6)]],
                                  uint tid [[thread_position_in_grid]]) {
    render_command command(encoder.commands, tid);
    InheritedIndexed d = draws[tid];
    command.draw_indexed_primitives(primitive_type::triangle, d.count, indices + d.first,
                                    d.instances, d.base_vertex, d.base_instance);
}

vertex InheritedOut icb_inherited_vertex(InheritedIn in [[stage_in]], uint vid [[vertex_id]],
                                         uint base [[base_instance]],
                                         constant uint &mark [[buffer(0)]],
                                         constant float4 &frame [[buffer(1)]]) {
    InheritedOut out;
    out.position =
        float4(2.0 * in.at.x / frame.x - 1.0, 1.0 - 2.0 * in.at.y / frame.y, 0.0, 1.0);
    out.ids = uint4(mark, vid, base, 0);
    return out;
}

fragment uint4 icb_inherited_fragment(InheritedOut in [[stage_in]],
                                      constant uint &tint [[buffer(0)]]) {
    return uint4(in.ids.x, in.ids.y, in.ids.z, tint);
}
