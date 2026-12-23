// Owned fixture: MSL 4.1's `interleave` and `deinterleave` at each width, of two scalars and of a
// vector. Thread `i` reads its pair of words and writes what the three widths make of them.
// Written for this repository; no third-party source. Loop-free.
// metal-std: metal4.1
// metal-macos-min: 27.0
#include <metal_stdlib>
using namespace metal;

kernel void interleave_bits(const device uint2 *in [[buffer(0)]],
                            device uint4 *out [[buffer(1)]],
                            uint i [[thread_position_in_grid]]) {
    uint2 v = in[i];
    uint2 joined = as_type<uint2>(interleave(v.x, v.y));
    out[2 * i] = uint4(joined, deinterleave(as_type<ulong>(v)));
    out[2 * i + 1] = uint4(interleave(ushort(v.x), ushort(v.y)),
                           as_type<uint>(deinterleave(v.x)),
                           interleave(uchar(v.x), uchar(v.y)),
                           as_type<uint>(uint2(deinterleave(ushort(v.x))).x << 8 |
                                         uint2(deinterleave(ushort(v.x))).y |
                                         uint(interleave(uchar2(v.x >> 8, v.y >> 8))) << 16));
}
