// metal-optimize: off
// Owned fixture: a tree of calls that adds to device memory at its leaves, compiled without
// optimization, where the order each atomic takes is a parameter of the function it is in. In line,
// the kernel would hold each leaf 16,384 times. No loop, no recursion.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

#define MIXED(x) \
    x ^= x << 13; \
    x ^= x >> 17; \
    x ^= x << 5; \
    x = x * 0x9e3779b1u + 7u;

// Twice the calls of the function below it: `tallied<N>` runs 2^N leaves.
template <int N>
static uint tallied(device atomic_uint *tallies, uint x) {
    return tallied<N - 1>(tallies, x * 3u + uint(N)) ^ tallied<N - 1>(tallies, x + 0x9e37u);
}

template <>
uint tallied<0>(device atomic_uint *tallies, uint x) {
    MIXED(x)
    MIXED(x)
    MIXED(x)
    MIXED(x)
    MIXED(x)
    MIXED(x)
    MIXED(x)
    MIXED(x)
    atomic_fetch_add_explicit(&tallies[x & 3u], (x >> 2) & 15u, memory_order_relaxed);
    return x;
}

kernel void cu_tallied(device uint *out [[buffer(0)]], device atomic_uint *tallies [[buffer(1)]],
                       uint tid [[thread_position_in_grid]]) {
    out[tid & 7u] = tallied<14>(tallies, out[tid & 7u]);
}
