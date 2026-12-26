// Owned MSL: kernels that call the visible functions of `exported_unread_functions`, a library
// written by hand, whose metadata marks the arguments no function reads. Each kernel passes every
// argument, the unread ones among them. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct Levels {
    uint4 gain;
    uint2 bias;
};

[[visible]] uint unread_between(uint a, float4 unread, uint b);
[[visible]] uint unread_level(uint a, constant Levels &unread, constant Levels &levels);
[[visible]] uint unread_all(uint unread_a, float4 unread_b, constant Levels &unread_c);

kernel void exported_unread_between(device uint *out [[buffer(0)]],
                                    constant Levels *levels [[buffer(1)]],
                                    uint tid [[thread_position_in_grid]]) {
    out[tid] = unread_between(tid, float4(levels->gain), levels[1].bias.x);
}

kernel void exported_unread_level(device uint *out [[buffer(0)]],
                                  constant Levels *levels [[buffer(1)]],
                                  uint tid [[thread_position_in_grid]]) {
    out[tid] = unread_level(tid, levels[0], levels[1]);
}

kernel void exported_unread_all(device uint *out [[buffer(0)]],
                                constant Levels *levels [[buffer(1)]],
                                uint tid [[thread_position_in_grid]]) {
    out[tid] = tid + unread_all(tid, float4(levels->gain), levels[1]);
}
