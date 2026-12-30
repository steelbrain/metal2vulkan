// Threadgroup memory of structures that hold pointers, as a pointer and as references to arrays.
#include <metal_stdlib>
using namespace metal;

struct Held {
    constant uint *words;
    uint own;
};

kernel void pointers_shared(constant uint *first [[buffer(0)]],
                            constant uint *second [[buffer(1)]],
                            device uint2 *out [[buffer(2)]],
                            threadgroup Held *held [[threadgroup(0)]],
                            threadgroup Held (&four [[threadgroup(1)]])[4],
                            uint i [[thread_position_in_threadgroup]]) {
    held[i] = Held{i & 1 ? first : second, i};
    four[i] = Held{i & 1 ? second : first, 3 - i};
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n = (i + 1) & 3;
    out[i] = uint2(held[n].words[held[n].own], four[n].words[four[n].own]);
}
