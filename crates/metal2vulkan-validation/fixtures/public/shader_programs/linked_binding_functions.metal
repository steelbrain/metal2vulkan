// metal-std: metal3.2
// Owned fixture: visible functions of a library of their own that name a buffer read, a buffer
// written, a texture, a sampler and threadgroup memory at program scope: MSL 4.1 section 5.9, "you
// can use global variables in a dynamic library or a separately compiled binary function". Called by
// `linked_bindings`. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

constant uint *constant words [[buffer(1)]];
device uint *constant kept [[buffer(2)]];
constant texture2d<float> picture [[texture(0)]];
constant sampler state [[sampler(0)]];
threadgroup uint *constant shared [[threadgroup(0)]];

[[visible]] uint lb_words(uint i) {
    return words[i] * 3;
}

[[visible]] void lb_keeps(uint i, uint value) {
    kept[i] = value;
}

[[visible]] float4 lb_samples(float2 at) {
    return picture.sample(state, at, level(0));
}

// Each of eight threads writes its own word, then reads its neighbour's.
[[visible]] uint lb_shares(uint i) {
    shared[i] = i * 11 + 2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return shared[(i + 1) & 7];
}
