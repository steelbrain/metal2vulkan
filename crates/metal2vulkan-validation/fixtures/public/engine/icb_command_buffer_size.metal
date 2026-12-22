// Owned fixture: a shader's reads of how many commands an indirect command buffer holds
// (`command_buffer::size`, Metal 2.2 and later).
// - Thread `tid` of `icb_sized_copies` copies render command `copies[tid].y` of `buffers.from`,
//   counted down from its last, over render command `copies[tid].x` of `buffers.into`, counted
//   down from its last, reading the two sizes through a `device` argument buffer.
// - Thread `tid` of `icb_sized_copies_constant` makes the same copy, reading the sizes and the
//   command buffers through a `constant` argument buffer.
// - Vertex `vid` of `icb_sized_copies_vertex` makes the first kernel's copy in a pipeline state
//   without rasterization.
// - Thread `tid` of `icb_sizes` writes the two sizes to `sizes[2 * tid]` and the word after it.
// Written for this repository; no third-party source.
// Loop-free.
#include <metal_stdlib>
using namespace metal;

struct CommandCopies {
    command_buffer into;
    command_buffer from;
};

kernel void icb_sized_copies(device const CommandCopies &buffers [[buffer(0)]],
                             device const uint2 *copies [[buffer(1)]],
                             uint tid [[thread_position_in_grid]]) {
    render_command command(buffers.into, uint(buffers.into.size()) - 1 - copies[tid].x);
    command.copy_command(
        render_command(buffers.from, uint(buffers.from.size()) - 1 - copies[tid].y));
}

kernel void icb_sized_copies_constant(constant CommandCopies &buffers [[buffer(0)]],
                                      device const uint2 *copies [[buffer(1)]],
                                      uint tid [[thread_position_in_grid]]) {
    render_command command(buffers.into, uint(buffers.into.size()) - 1 - copies[tid].x);
    command.copy_command(
        render_command(buffers.from, uint(buffers.from.size()) - 1 - copies[tid].y));
}

vertex void icb_sized_copies_vertex(device const CommandCopies &buffers [[buffer(0)]],
                                    device const uint2 *copies [[buffer(1)]],
                                    uint vid [[vertex_id]]) {
    render_command command(buffers.into, uint(buffers.into.size()) - 1 - copies[vid].x);
    command.copy_command(
        render_command(buffers.from, uint(buffers.from.size()) - 1 - copies[vid].y));
}

kernel void icb_sizes(device const CommandCopies &buffers [[buffer(0)]],
                      device uint *sizes [[buffer(1)]],
                      uint tid [[thread_position_in_grid]]) {
    sizes[2 * tid] = uint(buffers.into.size());
    sizes[2 * tid + 1] = uint(buffers.from.size());
}
