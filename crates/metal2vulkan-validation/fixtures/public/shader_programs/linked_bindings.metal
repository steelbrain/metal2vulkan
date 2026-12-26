// metal-std: metal3.2
// Owned fixture: kernels that call visible functions of another library (`linked_binding_functions`),
// which read and write what the dispatch binds, by names of program scope of their own. Read by the
// conformance suite's `shader_linked` family. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

constant uint *constant words [[buffer(1)]];

[[visible]] uint lb_words(uint i);
[[visible]] void lb_keeps(uint i, uint value);
[[visible]] float4 lb_samples(float2 at);
[[visible]] uint lb_shares(uint i);

// The functions alone name the buffers.
kernel void lb_reads(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    out[i] = lb_words(i & 7) + 1;
    lb_keeps(i & 7, i * 5 + 3);
}

// The kernel's own library binds the first buffer by the same type.
kernel void lb_both(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    out[i] = lb_words(i & 7) + words[7 - (i & 7)] * 1000;
}

// The kernel takes the first buffer as an argument.
kernel void lb_argument(device uint *out [[buffer(0)]], constant uint *given [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
    out[i] = lb_words(i & 7) + given[7 - (i & 7)] * 1000;
}

kernel void lb_texels(device float4 *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    out[i] = lb_samples((float2(i & 3, i >> 2) + 0.5f) / 4.0f);
}

kernel void lb_shared(device uint *out [[buffer(0)]], uint i [[thread_index_in_threadgroup]]) {
    out[i] = lb_shares(i & 7);
}
