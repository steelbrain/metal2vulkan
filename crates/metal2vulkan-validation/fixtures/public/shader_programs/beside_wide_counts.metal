// metal-std: metal4.0
// Owned fixture: a library of two kernels. The compiler's own count of a `long long`'s leading zeros is
// one of 128 bits, whose answer it bounds by a range of 128 bits, and Metal makes no pipeline of the
// kernel that has it; `bw_words` is as any other. Thread t writes four words from 4t on.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

kernel void bw_words(device uint *out [[buffer(0)]], device const uint *in [[buffer(1)]],
                     uint t [[thread_position_in_grid]]) {
    uint4 a = uint4(in[t & 63], in[(t * 7 + 3) & 63], in[(t * 5 + 11) & 63], in[(t * 13 + 29) & 63]);
    out[4 * t] = a.x + rotate(a.y, 5u);
    out[4 * t + 1] = a.z ^ (a.w >> 3);
    out[4 * t + 2] = clz(a.x | 1u) + popcount(a.y);
    out[4 * t + 3] = t;
}

kernel void bw_counts(device uint *out [[buffer(0)]], device const uint *in [[buffer(1)]],
                      uint t [[thread_position_in_grid]]) {
    ulong wide = as_type<ulong>(uint2(in[t & 63], in[(t * 7 + 3) & 63]));
    out[t] = uint(__builtin_clzll(wide >> (in[(t * 5 + 11) & 63] & 63) | 1ul));
}
