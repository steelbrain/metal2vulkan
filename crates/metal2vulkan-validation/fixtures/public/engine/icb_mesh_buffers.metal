// Owned fixture: kernels that encode mesh draws into an indirect command buffer of render commands
// with buffers and object threadgroup memory of their own. Each takes its command buffer in an
// argument buffer at buffer 0.
//
// - `icb_mesh_lengths`' thread `i` sets command `i`'s object buffers (the four words of `uses` it
//   reads, which `mesh_object_lengths`' object function runs by, and `out`), its object threadgroup
//   memory of 512 and 256 bytes, and a draw of the threadgroups `grids` names, of 16 object threads
//   and one mesh thread.
// - `icb_mesh_slots` sets command `at.x`'s object, mesh and fragment buffers at slots `at.y`,
//   `at.z` and `at.w`, a length of the memory at an index it reads, and a draw of the threads and
//   the threadgroup sizes `draw` names.
//
// Loop-free.
#include <metal_stdlib>
using namespace metal;

struct Cmds {
    command_buffer cmds [[id(0)]];
};

kernel void icb_mesh_lengths(device const Cmds& e [[buffer(0)]],
                             device const uint4* uses [[buffer(1)]],
                             device uint4* out [[buffer(2)]],
                             device const uint4* grids [[buffer(3)]],
                             uint i [[thread_position_in_grid]]) {
    render_command c(e.cmds, i);
    c.set_object_buffer(uses + i, 0);
    c.set_object_buffer(out, 1);
    c.set_object_threadgroup_memory_length(512, 0);
    c.set_object_threadgroup_memory_length(256, 1);
    c.draw_mesh_threadgroups(grids[i].xyz, uint3(16, 1, 1), uint3(1, 1, 1));
}

kernel void icb_mesh_slots(device const Cmds& e [[buffer(0)]],
                           device const uint4* draw [[buffer(1)]],
                           device const uint4& at [[buffer(2)]],
                           device uint4* object [[buffer(3)]],
                           device uint4* mesh [[buffer(4)]],
                           device uint4* fragments [[buffer(5)]]) {
    render_command c(e.cmds, at.x);
    c.set_object_buffer(object, at.y);
    c.set_mesh_buffer(mesh, at.z);
    c.set_fragment_buffer(fragments, at.w);
    c.set_object_threadgroup_memory_length(draw[0].w, draw[1].w);
    c.draw_mesh_threads(draw[0].xyz, draw[1].xyz, draw[2].xyz);
}
