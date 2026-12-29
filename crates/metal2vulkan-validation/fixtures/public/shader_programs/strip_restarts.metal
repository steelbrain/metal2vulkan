// Owned fixture: a kernel that encodes indexed draws of strips into an indirect command buffer, of
// 16-bit and of 32-bit indices, some of which restart their strip.
//
// Thread `at` encodes command `at` by plan `at`: `count` indices from `first` on, of `wide` or of
// `narrow`, one instance whose base is the command. The commands inherit the executing encoder's
// pipeline state and its buffers.
//   srs_named: the primitive type is one the kernel names, chosen by the plan's.
//   srs_read: it is the plan's word itself.
// What they draw: vertex `v` lies at place `v & 15`, `across` pixels to the right for each command
// before its own, on a target of 32 by 8. So the 32-bit index 65535 is a vertex of its own, where the
// 16-bit one restarts a strip. The fragment's word is the command's number and 1, and 101 by
// srs_fragment_beyond.
// Loop-free. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct SrsCommands {
    command_buffer commands;
};

struct SrsPlan {
    uint type;
    uint wide;
    uint first;
    uint count;
};

static void draw(render_command command, primitive_type type, constant SrsPlan &plan,
                 device const ushort *narrow, device const uint *wide, uint at) {
    if (plan.wide != 0) {
        command.draw_indexed_primitives(type, plan.count, wide + plan.first, 1, 0, at);
    } else {
        command.draw_indexed_primitives(type, plan.count, narrow + plan.first, 1, 0, at);
    }
}

kernel void srs_named(device const SrsCommands &encoder [[buffer(0)]],
                      constant SrsPlan *plans [[buffer(1)]],
                      device const ushort *narrow [[buffer(2)]],
                      device const uint *wide [[buffer(3)]],
                      uint at [[thread_position_in_grid]]) {
    render_command command(encoder.commands, at);
    constant SrsPlan &plan = plans[at];
    if (plan.type == uint(primitive_type::triangle_strip)) {
        draw(command, primitive_type::triangle_strip, plan, narrow, wide, at);
    } else if (plan.type == uint(primitive_type::line_strip)) {
        draw(command, primitive_type::line_strip, plan, narrow, wide, at);
    } else {
        draw(command, primitive_type::triangle, plan, narrow, wide, at);
    }
}

kernel void srs_read(device const SrsCommands &encoder [[buffer(0)]],
                     constant SrsPlan *plans [[buffer(1)]],
                     device const ushort *narrow [[buffer(2)]],
                     device const uint *wide [[buffer(3)]],
                     uint at [[thread_position_in_grid]]) {
    render_command command(encoder.commands, at);
    draw(command, primitive_type(plans[at].type), plans[at], narrow, wide, at);
}

struct SrsVertex {
    float4 position [[position]];
    uint command [[flat]];
};

vertex SrsVertex srs_vertex(uint v [[vertex_id]], uint command [[base_instance]],
                            device const packed_float2 *places [[buffer(0)]],
                            constant float &across [[buffer(1)]]) {
    float2 place = float2(places[v & 15]) + float2(across * float(command), 0);
    return {float4(place.x / 16 - 1, 1 - place.y / 4, 0, 1), command};
}

fragment uint4 srs_fragment(SrsVertex in [[stage_in]]) {
    return uint4(in.command + 1, 0, 0, 0);
}

fragment uint4 srs_fragment_beyond(SrsVertex in [[stage_in]]) {
    return uint4(in.command + 101, 0, 0, 0);
}
