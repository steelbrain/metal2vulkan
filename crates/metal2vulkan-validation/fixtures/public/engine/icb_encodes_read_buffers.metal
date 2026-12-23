// Owned fixture: kernels that encode render commands over buffers they also read themselves, each
// only at constant offsets past its first byte, as a kernel that takes a command's counts from the
// parameters it binds to it does. Every address a command keeps is the buffer's own, whatever the
// kernel reads of it. Each encodes command `tid` of `encoder.commands`.
// - `icb_reads_drawn_buffers`: vertex buffer 0 is `frame`, whose word at byte 64 is in the draw's
//   vertex count, vertex buffer 1 the word before `marks`, whose words 4 and 5 are in it too, and
//   fragment buffer 0 `tint`, whose word at byte 64 is the instance count.
// - `icb_reads_drawn_indices`: an indexed draw over the 32-bit indices `indices`, whose word 16 is
//   its index count.
// - `icb_reads_drawn_patches`: an indexed patch draw of the patch indices `patches`, whose word 8
//   is its patch count, the control-point indices `points`, whose element 16 is its instance count,
//   and the factors `factors`, whose record 2 gives its base instance.
// Written for this repository; no third-party source.
// Loop-free.
#include <metal_stdlib>
using namespace metal;

struct ReadCommands {
    command_buffer commands;
};

struct ReadFrame {
    float4x4 view;
    uint count;
};

kernel void icb_reads_drawn_buffers(device const ReadCommands &encoder [[buffer(0)]],
                                    constant ReadFrame &frame [[buffer(1)]],
                                    device const uint *marks [[buffer(2)]],
                                    device const ReadFrame &tint [[buffer(3)]],
                                    uint tid [[thread_position_in_grid]]) {
    render_command command(encoder.commands, tid);
    command.set_vertex_buffer(&frame, 0);
    command.set_vertex_buffer(marks - 1, 1);
    command.set_fragment_buffer(&tint, 0);
    command.draw_primitives(primitive_type::triangle, 0, 3 * frame.count + marks[4] + marks[5],
                            tint.count, 0);
}

kernel void icb_reads_drawn_indices(device const ReadCommands &encoder [[buffer(0)]],
                                    device const uint *indices [[buffer(1)]],
                                    uint tid [[thread_position_in_grid]]) {
    render_command command(encoder.commands, tid);
    command.draw_indexed_primitives(primitive_type::triangle, indices[16], indices, 1, 0, 0);
}

kernel void icb_reads_drawn_patches(
    device const ReadCommands &encoder [[buffer(0)]], device const uint *patches [[buffer(1)]],
    device const ushort *points [[buffer(2)]],
    device const MTLQuadTessellationFactorsHalf *factors [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    render_command command(encoder.commands, tid);
    command.draw_indexed_patches(4, 0, patches[8], patches, points, points[16],
                                 uint(factors[2].edgeTessellationFactor[0]), factors, 0, 1.0f);
}
