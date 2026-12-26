// Owned fixture: generic pointers a thread keeps in an array, of a buffer and of threadgroup memory,
// made integers and ordered: how far apart two pointers into one of the two are, which comes first,
// and what each reads. No integer is read through.
// Written for this repository; no third-party source.
// metal-std: metal4.1
#include <metal_stdlib>
using namespace metal;

// Each thread's four words: the pointer that overwrites the first of its two, the two it reads, which
// point into one memory, and an element below 4.
kernel void gw_apart(device uint *out [[buffer(0)]], const device uint *words [[buffer(1)]],
                     constant uint4 *which [[buffer(2)]], uint i [[thread_index_in_threadgroup]]) {
    threadgroup uint shared[8];
    shared[i & 7] = (i & 7) * 100 + 7;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint *kept[2] = {words, shared};
    kept[0] = kept[which[i].x & 1];
    const uint *one = kept[which[i].y & 1] + 2;
    const uint *other = kept[which[i].z & 1] + (which[i].w & 3);
    out[i * 4] = uint(reinterpret_cast<ulong>(other) - reinterpret_cast<ulong>(one));
    out[i * 4 + 1] = other < one;
    out[i * 4 + 2] = *one;
    out[i * 4 + 3] = *other;
}
