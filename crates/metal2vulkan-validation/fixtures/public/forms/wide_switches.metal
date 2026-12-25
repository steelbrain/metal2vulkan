// Owned fixture: switches over 64-bit values, whose cases differ in either half.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

kernel void switch_on_a_long(device const ulong *in [[buffer(0)]], device uint *out [[buffer(1)]],
                             uint t [[thread_position_in_grid]]) {
    switch (in[t]) {
    case 0x100000001ul: out[t] = 11; break;
    case 0x200000001ul: out[t] = 22; break;
    case 1ul: out[t] = 33; break;
    case 0xffffffff00000000ul: out[t] = 44; break;
    default: out[t] = 99;
    }
}

kernel void switch_on_a_signed_long(device const long *in [[buffer(0)]], device int *out [[buffer(1)]],
                                    uint t [[thread_position_in_grid]]) {
    switch (in[t]) {
    case -1l: out[t] = 1; break;
    case -2l: out[t] = 2; break;
    case 5l: out[t] = 3; break;
    default: out[t] = int(in[t]);
    }
}
