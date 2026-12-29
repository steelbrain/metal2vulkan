// Owned fixture: a kernel that gives each dispatch of an indirect command buffer one of four compute
// pipeline states, in turn, and a word of its own to write.
#include <metal_stdlib>
using namespace metal;

struct NamedHeld {
    command_buffer commands;
    array<compute_pipeline_state, 4> states;
};

kernel void ns_encode(device const NamedHeld &held [[buffer(0)]],
                      device uint *out [[buffer(1)]],
                      uint tid [[thread_position_in_grid]]) {
    compute_command command(held.commands, tid);
    command.set_compute_pipeline_state(held.states[tid % 4]);
    command.set_kernel_buffer(out + tid, 0);
    command.concurrent_dispatch_threadgroups(uint3(1), uint3(1));
}

kernel void ns_first(device uint &out [[buffer(0)]]) { out += 1; }
kernel void ns_second(device uint &out [[buffer(0)]]) { out += 2; }
kernel void ns_third(device uint &out [[buffer(0)]]) { out += 3; }
kernel void ns_fourth(device uint &out [[buffer(0)]]) { out += 4; }
