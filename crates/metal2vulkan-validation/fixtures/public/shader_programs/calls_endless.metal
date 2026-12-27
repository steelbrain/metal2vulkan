// Owned fixture: a tree of calls whose functions may call one that a function constant leaves without
// an end, behind a comparison no word meets, and go on after it. In line, the kernel would hold the last
// function 4,782,969 times. No recursion.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

constant bool endless [[function_constant(0)]];

[[clang::noinline]] static uint ring(uint x, device atomic_uint &bell) {
    do {
        atomic_fetch_add_explicit(&bell, 1u, memory_order_relaxed);
    } while (endless);
    x ^= x << 15;
    x ^= x >> 9;
    x = x * 0x9e3779b1u + 5u;
    return x ^ x >> 16;
}

// Twice the calls of the function below it: `rung<N>` runs 2^N leaves, as no value passes `most`.
template <int N>
[[clang::noinline]] static uint rung(uint x, uint most, device atomic_uint &bell) {
    uint first = rung<N - 1>(x * 3u + uint(N), most, bell);
    if (first > most) {
        first = rung<N - 1>(ring(first, bell), most, bell);
    }
    return first ^ rung<N - 1>(first + 0x9e37u, most, bell);
}

template <>
[[clang::noinline]] uint rung<0>(uint x, uint, device atomic_uint &) {
    x ^= x << 13;
    x ^= x >> 17;
    return x ^ x << 5;
}

// `most` is 0xffffffff, so no value is greater.
kernel void ce_rung(device uint *out [[buffer(0)]], constant uint &most [[buffer(1)]],
                    device atomic_uint &bell [[buffer(2)]],
                    uint tid [[thread_position_in_grid]]) {
    out[tid & 7u] = rung<14>(out[tid & 7u], most, bell);
}
