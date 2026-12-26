// Owned fixture: generic pointers that the threads of a group leave one another in threadgroup
// memory. Written for this repository; no third-party source.
// metal-std: metal4.1
#include <metal_stdlib>
using namespace metal;

typedef const uint *Held;

kernel void sh_left(const device uint *words [[buffer(0)]], constant uint *which [[buffer(1)]],
                    device uint *out [[buffer(2)]], uint i [[thread_index_in_threadgroup]]) {
    threadgroup Held held[8];
    held[i & 7] = words + (which[i & 7] & 7);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[i] = *held[(i + 1) & 7];
}
