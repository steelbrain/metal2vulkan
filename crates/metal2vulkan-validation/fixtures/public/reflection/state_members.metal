// Owned fixture: an argument buffer of the states a kernel sets when it encodes indirect commands,
// whose reflection Metal answers: a command buffer, a compute and a render pipeline state and a
// depth/stencil state, an array of two of the last, and a texture behind them, whose argument
// index says how many the array takes. Written for this repository; no third-party source.
// Loop-free.
#include <metal_stdlib>
#include <metal_command_buffer>
using namespace metal;

struct StateMembers {
    command_buffer commands [[id(0)]];
    compute_pipeline_state kernel_state [[id(1)]];
    render_pipeline_state drawing_state [[id(2)]];
    depth_stencil_state depth_state [[id(3)]];
    array<depth_stencil_state, 2> depth_states [[id(4)]];
    texture2d<float> last [[id(6)]];
};

kernel void reflection_state_members(device StateMembers &args [[buffer(0)]],
                                     device uint *out [[buffer(1)]],
                                     uint tid [[thread_position_in_grid]]) {
    render_command cmd(args.commands, tid);
    cmd.set_render_pipeline_state(args.drawing_state);
    cmd.set_depth_stencil_state(args.depth_state);
    cmd.set_depth_stencil_state(args.depth_states[tid & 1u]);
    out[tid] = args.last.get_width();
}
