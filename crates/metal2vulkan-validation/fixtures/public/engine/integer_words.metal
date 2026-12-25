// Whole numbers whose words a driver's compiler has mistaken: 64-bit sums with constants from 2^31 up
// to 2^32, which read as negative in 32 bits; 64-bit lanes split into their words and joined again;
// and unsigned integers of 8 and 16 bits as floats, compared with constants between two whole numbers.
#include <metal_stdlib>
using namespace metal;

// Thread t writes, of x = in[t], six sums as two words each, the low one first: x + 2^31,
// x + (2^32 - 1), x - 2^31, x - (2^32 - 1), and the lanes of ulong2(x) + ulong2(2^31 + 1, 7).
kernel void word_sums(device uint4 *out [[buffer(0)]],
                      device const ulong *in [[buffer(1)]],
                      uint t [[thread_position_in_grid]]) {
    ulong x = in[t];
    out[3 * t] = as_type<uint4>(ulong2(x + 0x80000000ul, x + 0xfffffffful));
    out[3 * t + 1] = as_type<uint4>(ulong2(x - 0x80000000ul, x - 0xfffffffful));
    out[3 * t + 2] = as_type<uint4>(ulong2(x) + ulong2(0x80000001ul, 7ul));
}

// Thread t writes, of the lanes a and b of in[t], the words of both, low before high; then those of
// long(b) and of a with its words exchanged.
kernel void word_splits(device uint4 *out [[buffer(0)]],
                        device const ulong2 *in [[buffer(1)]],
                        uint t [[thread_position_in_grid]]) {
    ulong2 v = in[t];
    long b = long(v.y);
    out[2 * t] = as_type<uint4>(v);
    out[2 * t + 1] = uint4(as_type<uint2>(b), as_type<uint2>(as_type<ulong>(as_type<uint2>(v.x).yx)));
}

// Thread t writes, of c = bytes[t] and s = shorts[t], the bits of float(c) and of float(s); whether
// float(c) is above 127.5 with whether it is below 0.5 in the bit above; the same of float(s) and
// 32767.5; then the bits of the four lanes of float4(uchar4) and of float4(ushort4) at the same index.
kernel void narrow_floats(device uint4 *out [[buffer(0)]],
                          device const uchar *bytes [[buffer(1)]],
                          device const ushort *shorts [[buffer(2)]],
                          uint t [[thread_position_in_grid]]) {
    float c = float(bytes[t]), s = float(shorts[t]);
    out[3 * t] = uint4(as_type<uint2>(float2(c, s)), uint(c > 127.5f) | uint(c < 0.5f) << 1,
                       uint(s > 32767.5f) | uint(s < 0.5f) << 1);
    out[3 * t + 1] = as_type<uint4>(float4(((device const uchar4 *)bytes)[t / 4]));
    out[3 * t + 2] = as_type<uint4>(float4(((device const ushort4 *)shorts)[t / 4]));
}
