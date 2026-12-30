// Structures whose members are arrays of small vectors: read from constant and from device memory,
// and written with the arrays turned round. The vectors of three lanes are read alone, as Metal does
// not say what a store does to the bytes behind them.
#include <metal_stdlib>
using namespace metal;

struct Arrays {
    bool2 truths2[3];
    bool3 truths3[3];
    bool4 truths4[3];
    bfloat brains[3];
    bfloat2 brains2[3];
    bfloat3 brains3[3];
    bfloat4 brains4[3];
    uchar4 bytes4[3];
    ushort2 pairs[3];
    packed_ushort2 packed_pairs[3];
    long2 longs2[3];
    ulong2 ulongs2[3];
    uint last;
};

// The lanes of a value as floats, those it has not as 0.
float4 lanes(float a) { return float4(a, 0, 0, 0); }
float4 lanes(float2 a) { return float4(a, 0, 0); }
float4 lanes(float3 a) { return float4(a, 0); }
float4 lanes(float4 a) { return a; }

// Element `i` of each member of `from`, a row a member.
template <typename From>
void shows(From from, device float4 *out, uint i) {
    out[0] = lanes(float2(from.truths2[i % 3]));
    out[1] = lanes(float3(from.truths3[i % 3]));
    out[2] = lanes(float4(from.truths4[i % 3]));
    out[3] = lanes(float(from.brains[i % 3]));
    out[4] = lanes(float2(from.brains2[i % 3]));
    out[5] = lanes(float3(from.brains3[i % 3]));
    out[6] = lanes(float4(from.brains4[i % 3]));
    out[7] = lanes(float4(from.bytes4[i % 3]));
    out[8] = lanes(float2(from.pairs[i % 3]));
    out[9] = lanes(float2(ushort2(from.packed_pairs[i % 3])));
    out[10] = lanes(float2(from.longs2[i % 3]));
    out[11] = lanes(float2(from.ulongs2[i % 3]));
    out[12] = lanes(float(from.last));
}

kernel void reads_arrays(constant Arrays *here [[buffer(0)]],
                         const device Arrays &there [[buffer(1)]],
                         device float4 *out [[buffer(2)]],
                         uint i [[thread_position_in_grid]]) {
    shows<constant Arrays &>(here[i % 2], out + i * 26, i);
    shows<const device Arrays &>(there, out + i * 26 + 13, i);
}

// Thread i writes element i of each member from the last but i of `from`'s.
kernel void turns_arrays(constant Arrays &from [[buffer(0)]],
                         device Arrays &to [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
    to.truths2[i] = from.truths2[2 - i];
    to.truths4[i] = from.truths4[2 - i];
    to.brains[i] = from.brains[2 - i];
    to.brains2[i] = from.brains2[2 - i];
    to.brains4[i] = from.brains4[2 - i];
    to.bytes4[i] = from.bytes4[2 - i];
    to.pairs[i] = from.pairs[2 - i];
    to.packed_pairs[i] = from.packed_pairs[2 - i];
    to.longs2[i] = from.longs2[2 - i];
    to.ulongs2[i] = from.ulongs2[2 - i];
}
