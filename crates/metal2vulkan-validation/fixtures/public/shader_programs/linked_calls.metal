// Owned fixture: kernels that call visible functions of another library (`linked_functions.metal`),
// which the pipeline links. Read by the conformance suite's `shader_programs` family. Written
// for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

[[visible]] uint lf_descend(uint n);
[[visible]] float4 lf_shade(const constant void *bound, float2 at);

// The answer of a visible function that calls itself, `in[i]` deep.
kernel void lc_descend(device const uint *in [[buffer(0)]], device uint *out [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
    out[i] = lf_descend(min(in[i], 5u));
}

// An argument buffer given to a visible function as plain memory, which samples its texture.
kernel void lc_shade(const constant void *raw [[buffer(0)]], device float4 *out [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
    out[i] = lf_shade(raw, float2((float(i & 1) + 0.5f) * 0.5f, 0.5f));
}
