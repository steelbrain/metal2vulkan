// Owned fixture: a shader's copies of the commands of one indirect command buffer into another's
// (`copy_command`).
// - Thread `tid` of `icb_copies_render` copies render command `copies[tid].y` of `buffers.from` over
//   render command `copies[tid].x` of `buffers.into`, which may be the same command buffer.
// - Vertex `vid` of `icb_copies_render_vertex` makes the same copy in a pipeline state without
//   rasterization.
// - Thread `tid` of `icb_copies_compute` copies compute commands the same way.
// Written for this repository; no third-party source.
// Loop-free.
#include <metal_stdlib>
using namespace metal;

struct CommandCopies {
    command_buffer into;
    command_buffer from;
};

kernel void icb_copies_render(device const CommandCopies &buffers [[buffer(0)]],
                              device const uint2 *copies [[buffer(1)]],
                              uint tid [[thread_position_in_grid]]) {
    render_command command(buffers.into, copies[tid].x);
    command.copy_command(render_command(buffers.from, copies[tid].y));
}

vertex void icb_copies_render_vertex(device const CommandCopies &buffers [[buffer(0)]],
                                     device const uint2 *copies [[buffer(1)]],
                                     uint vid [[vertex_id]]) {
    render_command command(buffers.into, copies[vid].x);
    command.copy_command(render_command(buffers.from, copies[vid].y));
}

kernel void icb_copies_compute(device const CommandCopies &buffers [[buffer(0)]],
                               device const uint2 *copies [[buffer(1)]],
                               uint tid [[thread_position_in_grid]]) {
    compute_command command(buffers.into, copies[tid].x);
    command.copy_command(compute_command(buffers.from, copies[tid].y));
}
