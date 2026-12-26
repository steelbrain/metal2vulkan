// Owned fixture: generic pointers a thread keeps in an array, of a buffer and of threadgroup memory,
// and how far apart two of them are as integers. Neither integer is read through.
// Written for this repository; no third-party source.
// metal-std: metal4.1
#include <metal_stdlib>
using namespace metal;

kernel void rp_kept(const device uint *words [[buffer(0)]], constant uint *which [[buffer(1)]],
                    device uint *out [[buffer(2)]], threadgroup uint *shared [[threadgroup(0)]],
                    uint i [[thread_index_in_threadgroup]]) {
    shared[i & 3] = (i & 3) * 100;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint *kept[2] = {words, shared};
    kept[which[0] & 1] = kept[which[1] & 1];
    const uint *one = kept[which[2] & 1];
    const uint *other = kept[which[3] & 1] + (i & 3);
    out[i] = uint(reinterpret_cast<ulong>(other) - reinterpret_cast<ulong>(one)) + *one;
}
