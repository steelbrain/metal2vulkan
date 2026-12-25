// metal-std: macos-metal2.4
// Owned fixture: [[thread_execution_width]] as a language version up to 2.4 states it, in each
// type it may have. Written for this repository; no third-party source. No loops.
#include <metal_stdlib>
using namespace metal;

// The width of a SIMD-group, which each thread writes.
kernel void wm_width_uint(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]],
                          uint width [[thread_execution_width]]) {
    out[i] = width;
}

kernel void wm_width_ushort(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]],
                            ushort width [[thread_execution_width]]) {
    out[i] = width;
}
