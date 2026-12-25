// Owned fixture: pointers of MSL 4.1's generic address space that point into device, thread or
// threadgroup memory as the run decides, from an array of one of each. Written for this repository;
// no third-party source.
// metal-std: metal4.1
#include <metal_stdlib>
using namespace metal;

kernel void generic_pointers_of_three_spaces(device int *in [[buffer(0)]], device int *out [[buffer(1)]],
                                             threadgroup int *shared [[threadgroup(0)]],
                                             uint t [[thread_position_in_grid]]) {
    int own = 50 + t;
    int *from[3] = {&in[t], &own, &shared[t]};
    shared[t] = 100 + t;
    out[t] = *from[t % 3];
}
