// Owned fixture: generic pointers of device and of threadgroup memory, as the thread's place picks,
// that the threads of a group leave one another in threadgroup memory. Written for this repository;
// no third-party source.
// metal-std: metal4.1
#include <metal_stdlib>
using namespace metal;

typedef const uint *Held;

kernel void sp_left(const device uint *words [[buffer(0)]], constant uint *which [[buffer(1)]],
                    device uint *out [[buffer(2)]], uint i [[thread_index_in_threadgroup]]) {
    threadgroup uint shared[8];
    threadgroup Held held[8];
    uint own = i & 7;
    shared[own] = 1000 + words[own];
    held[own] = (which[own] & 1) != 0 ? Held(words + own) : Held(shared + own);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[i] = *held[(i + 1) & 7];
}
