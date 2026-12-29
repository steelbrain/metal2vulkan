// Owned fixture: a kernel that gives each command of an indirect command buffer one of several render
// pipeline states and a draw, for the conformance suite's case command-states-in-order and the
// runtime's tests of states a function chose. Every command covers the whole target with its own
// number at each texel, so that states that add it and states that subtract it leave, clamped at 0 and
// 1, what the order of the commands alone decides. Nothing loops, and the kernel reads fixed places.
#include <metal_stdlib>
using namespace metal;

struct Held {
    command_buffer commands;
    array<render_pipeline_state, 8> states;
};

// What a plan says of a command besides the place of its state.
constant uint RESET = 0xffffffff;
constant uint LEFT = 0xfffffffe;

kernel void ids_encode(device const Held &held [[buffer(0)]],
                       device const uint *plan [[buffer(1)]],
                       uint tid [[thread_position_in_grid]]) {
    render_command command(held.commands, tid);
    uint state = plan[tid];
    if (state == LEFT) {
        return;
    }
    if (state == RESET) {
        command.reset();
        return;
    }
    command.set_render_pipeline_state(held.states[state]);
    command.draw_primitives(primitive_type::triangle, 0, 3, 1, tid);
}

struct Covered {
    float4 position [[position]];
    uint command [[flat]];
};

vertex Covered ids_vertex(uint vertex_id [[vertex_id]], uint command [[base_instance]]) {
    float2 corner = float2(vertex_id == 1 ? 3.0 : -1.0, vertex_id == 2 ? 3.0 : -1.0);
    return {float4(corner, 0.0, 1.0), command};
}

// Four numbers of 0 to 63, as a texel of 8 bits a channel holds them.
fragment float4 ids_fragment(Covered in [[stage_in]], constant uint &seed [[buffer(0)]]) {
    uint2 at = uint2(in.position.xy);
    uint number = in.command * 1103515245u + at.x * 12345u + at.y * 2654435761u + seed;
    number ^= number >> 15;
    uint4 each = (uint4(number) >> uint4(0, 6, 12, 18)) & 63u;
    return float4(each) / 255.0;
}
