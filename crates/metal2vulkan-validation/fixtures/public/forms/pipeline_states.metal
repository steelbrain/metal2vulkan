// Owned fixture: a structure that holds a pipeline state, copied from one argument buffer to another.
// Written for this repository; no third-party source.
#include <metal_stdlib>
#include <metal_command_buffer>
using namespace metal;

struct States {
    compute_pipeline_state state;
    uint first;
    uint second;
};

// The answer is the two words beside the state, copied with it.
kernel void pipeline_states_copied(device const States *from [[buffer(0)]],
                                   device States *to [[buffer(1)]],
                                   device uint2 *words [[buffer(2)]],
                                   uint t [[thread_position_in_grid]]) {
    States held = from[3 - t];
    to[t] = held;
    words[t] = uint2(held.first, held.second);
}
