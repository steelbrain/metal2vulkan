// Owned fixture: a tree of calls that tests a function constant before its first call, between its two
// and behind them. In line, the kernel would hold the last function 16,384 times. No loop, no
// recursion.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

constant uint added [[function_constant(0)]];
constant bool adds = added != 0u;

[[clang::noinline]] static uint more(uint x) {
    return (x ^ added) * 0x9e3779b1u + (x >> 7);
}

// Twice the calls of the function below it: `gated<N>` runs 2^N leaves.
template <int N>
[[clang::noinline]] static uint gated(uint x) {
    if (adds) {
        x = more(x);
    }
    uint first = gated<N - 1>(x * 3u + uint(N));
    if (adds) {
        first = more(first);
    }
    uint second = gated<N - 1>(first + 0x9e37u);
    return adds ? more(second) : first ^ second;
}

template <>
[[clang::noinline]] uint gated<0>(uint x) {
    x ^= x << 13;
    x ^= x >> 17;
    return x ^ x << 5;
}

kernel void cg_gated(device uint *out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    out[tid & 7u] = gated<14>(out[tid & 7u]);
}
