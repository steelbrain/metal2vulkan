// Owned fixture: draws of points, lines and triangle strips that a vertex function encodes into an
// indirect command buffer, as a pass with rasterization off encodes them. Vertex `vid` of
// `ivy_encode_<type>` encodes command `vid`: vertex buffer 0 its own word of `marks`, vertex buffer
// 1 the frame, vertex buffer 2 the vertices' pixel positions, and the draw `draws[vid]` (vertex
// start, vertex count, instance count, base instance) of its type: what the functions
// `icb_merged_vertex` and `icb_merged_fragment` of engine/icb_merged_draws draw.
// Written for this repository; no third-party source.
// Loop-free.
#include <metal_stdlib>
using namespace metal;

struct TypedCommands {
    command_buffer commands;
};

struct TypedDraw {
    uint start;
    uint count;
    uint instances;
    uint base;
};

static void encode(uint vid, device const TypedCommands &encoder, device const TypedDraw *draws,
                   constant uint *marks, constant float4 *frame, device const float2 *xy,
                   primitive_type type) {
    render_command command(encoder.commands, vid);
    command.set_vertex_buffer(marks + vid, 0);
    command.set_vertex_buffer(frame, 1);
    command.set_vertex_buffer(xy, 2);
    TypedDraw d = draws[vid];
    command.draw_primitives(type, d.start, d.count, d.instances, d.base);
}

vertex void ivy_encode_points(device const TypedCommands &encoder [[buffer(0)]],
                              device const TypedDraw *draws [[buffer(1)]],
                              constant uint *marks [[buffer(2)]],
                              constant float4 *frame [[buffer(3)]],
                              device const float2 *xy [[buffer(4)]],
                              uint vid [[vertex_id]]) {
    encode(vid, encoder, draws, marks, frame, xy, primitive_type::point);
}

vertex void ivy_encode_lines(device const TypedCommands &encoder [[buffer(0)]],
                             device const TypedDraw *draws [[buffer(1)]],
                             constant uint *marks [[buffer(2)]],
                             constant float4 *frame [[buffer(3)]],
                             device const float2 *xy [[buffer(4)]],
                             uint vid [[vertex_id]]) {
    encode(vid, encoder, draws, marks, frame, xy, primitive_type::line);
}

vertex void ivy_encode_strips(device const TypedCommands &encoder [[buffer(0)]],
                              device const TypedDraw *draws [[buffer(1)]],
                              constant uint *marks [[buffer(2)]],
                              constant float4 *frame [[buffer(3)]],
                              device const float2 *xy [[buffer(4)]],
                              uint vid [[vertex_id]]) {
    encode(vid, encoder, draws, marks, frame, xy, primitive_type::triangle_strip);
}
