// Owned fixture: the functions of a dynamic library, which `dynamic_calls.metal`'s kernel calls.
// The kernel only gives the module an entry point. Written for this repository; no third-party
// source.
#include <metal_stdlib>
using namespace metal;

__attribute__((visibility("default"), noinline)) uint df_sum(uint x) { return x + 100; }
__attribute__((visibility("default"), noinline)) uint df_product(uint x) { return x * 3 + 1; }

kernel void dynamic_functions(device uint *out [[buffer(0)]]) { out[0] = df_sum(0); }
