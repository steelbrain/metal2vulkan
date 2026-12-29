// metal-std: metal4.0
// Owned fixture: device memory that all threads of the device see alike (`coherent(device)`): numbers,
// vectors, structures, references and lists of it, written by one thread and read by the next
// behind a barrier. Thread t takes four words of the input (`words`), writes four words from 4t on, and
// the 64 bytes from 64t on of the coherent memory.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

static uint4 words(device const uint *in, uint t) {
    return uint4(in[t & 63], in[(t * 7 + 3) & 63], in[(t * 5 + 11) & 63], in[(t * 13 + 29) & 63]);
}

static void tell(device uint *out, uint t, uint a, uint b, uint c) {
    out[4 * t] = a;
    out[4 * t + 1] = b;
    out[4 * t + 2] = c;
    out[4 * t + 3] = t;
}

#define PROGRAM(name, held)                                                                        \
    kernel void name(device uint *out [[buffer(0)]], device const uint *in [[buffer(1)]],          \
                     coherent(device) device held *seen [[buffer(2)]],                             \
                     uint t [[thread_index_in_threadgroup]])

#define SEEN threadgroup_barrier(mem_flags::mem_device, thread_scope_device)

[[clang::noinline]] static void put(coherent(device) device uint &at, uint word) { at = word; }

[[clang::noinline]] static uint got(const coherent(device) device uint *from, uint n) {
    uint s = 0;
    for (uint i = 0; i < min(n, 16u); ++i) s = s * 31 + from[i];
    return s;
}

PROGRAM(ch_words, uint) {
    uint4 w = words(in, t);
    for (uint i = 0; i < 16; ++i) seen[16 * t + i] = w[i & 3] + i;
    put(seen[16 * t + (w.x & 15)], 9);
    coherent(device) device uint *own = seen + 16 * t;
    own[w.y & 15] ^= 0xffff;
    SEEN;
    uint next = (t + 1) & 31;
    tell(out, t, got(seen + 16 * next, 16), got(seen + 16 * ((t + 7) & 31) + 8, 8), own[w.z & 15]);
}

struct Kept {
    float4 lanes;
    float2 turn[2];
    ushort2 small;
    uint list[7];
};
static_assert(sizeof(Kept) == 64, "64 bytes");

PROGRAM(ch_structures, Kept) {
    uint4 w = words(in, t);
    float4 f = float4(w & 255);
    Kept own = {f, {f.xy, f.zw}, ushort2(w.xy), {w.x, w.y, w.z, w.w, 5, 6, 7}};
    seen[t] = own;
    seen[t].lanes.y = 3;
    seen[t].turn[w.x & 1] = float2(1, 2);
    seen[t].small.y = 4;
    seen[t].list[w.y % 7] += 8;
    SEEN;
    Kept next = seen[(t + 1) & 31];
    uint s = 0;
    for (uint i = 0; i < 7; ++i) s = s * 31 + next.list[i];
    coherent(device) device Kept &far = seen[(t + 5) & 31];
    tell(out, t, s, uint(dot(next.lanes, float4(1, 2, 3, 4)) + dot(next.turn[0], next.turn[1])),
         far.small.x ^ uint(far.small.y) << 16 ^ uint(far.lanes.w));
}
