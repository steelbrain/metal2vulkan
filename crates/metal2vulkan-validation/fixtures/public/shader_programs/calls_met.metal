// Owned fixture: a tree of calls that a kernel makes between barriers, and again where a thread's
// word says so. In line, the kernel would hold the last function 32,768 times. The one loop makes
// at most four rounds, and the calls are no recursion.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// Twice the calls of the function below it: `doubled<N>` runs 2^N leaves.
template <int N>
[[clang::noinline]] static uint doubled(uint x) {
    uint first = doubled<N - 1>(x * 3u + uint(N));
    return first ^ doubled<N - 1>(first + 0x9e37u);
}

template <>
[[clang::noinline]] uint doubled<0>(uint x) {
    x ^= x << 13;
    x ^= x >> 17;
    return x ^ x << 5;
}

// What the next of the threadgroup's eight threads gives.
[[clang::noinline]] static uint beside(threadgroup uint *cells, uint at, uint given) {
    cells[at] = given;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint taken = cells[(at + 1u) & 7u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return taken;
}

kernel void cm_met(device uint *out [[buffer(0)]], constant uint &rounds [[buffer(1)]],
                   uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint cells[8];
    uint at = tid & 7u;
    uint held = out[at];
    uint turns = min(rounds, 4u);
    for (uint round = 0; round < turns; ++round) {
        held = beside(cells, at, doubled<14>(held));
        if ((held >> round & 1u) != 0u) {
            held = doubled<14>(held ^ round);
        }
    }
    out[at] = held;
}
