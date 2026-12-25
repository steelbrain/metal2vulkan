// Owned fixture: threadgroup pointers kept in threadgroup memory. No thread reads what another wrote
// but behind a barrier.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

kernel void threadgroup_pointers_in_threadgroup_memory(threadgroup uint *cells [[threadgroup(0)]],
                                                       device uint *out [[buffer(0)]],
                                                       uint t [[thread_index_in_threadgroup]]) {
    threadgroup uint *threadgroup *held = (threadgroup uint *threadgroup *)(cells + 16);
    held[t] = cells + (3 - t) * 4;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    *held[(t + 1) & 3] = 100 + t;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[t] = cells[t * 4];
}
