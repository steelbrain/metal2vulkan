// Buffers whose elements are a vector, a packed vector or a matrix itself. Each kernel reads its
// type from constant and from device memory, and writes the device memory's elements to another
// buffer with their lanes turned round, a matrix's columns too.
#include <metal_stdlib>
using namespace metal;

// The lanes of a value as floats, those it has not as 0.
float4 lanes(float2 a) { return float4(a, 0, 0); }
float4 lanes(float3 a) { return float4(a, 0); }
float4 lanes(float4 a) { return a; }

#define VECTORS(T, OWN, LANES, TURNED)                          \
    kernel void moves_##T(constant T *here [[buffer(0)]],       \
                          const device T *there [[buffer(1)]],  \
                          device T *to [[buffer(2)]],           \
                          device float4 *out [[buffer(3)]],     \
                          uint i [[thread_position_in_grid]]) { \
        const OWN own = OWN(there[i]);                          \
        to[i] = T(own.TURNED);                                  \
        out[i * 2] = lanes(float##LANES(OWN(here[i])));         \
        out[i * 2 + 1] = lanes(float##LANES(own));              \
    }

#define MATRICES(T, COLUMNS, ROWS, TURNED)                                    \
    kernel void moves_##T(constant T *here [[buffer(0)]],                     \
                          const device T *there [[buffer(1)]],                \
                          device T *to [[buffer(2)]],                         \
                          device float4 *out [[buffer(3)]],                   \
                          uint i [[thread_position_in_grid]]) {               \
        for (uint c = 0; c < COLUMNS; c++) {                                  \
            to[i][COLUMNS - 1 - c] = there[i][c].TURNED;                      \
            out[(i * 2 + 0) * COLUMNS + c] = lanes(float##ROWS(here[i][c]));  \
            out[(i * 2 + 1) * COLUMNS + c] = lanes(float##ROWS(there[i][c])); \
        }                                                                     \
    }

VECTORS(bool2, bool2, 2, yx)
VECTORS(bool3, bool3, 3, zyx)
VECTORS(bool4, bool4, 4, wzyx)
VECTORS(char2, char2, 2, yx)
VECTORS(char3, char3, 3, zyx)
VECTORS(uchar2, uchar2, 2, yx)
VECTORS(uchar3, uchar3, 3, zyx)
VECTORS(short2, short2, 2, yx)
VECTORS(short3, short3, 3, zyx)
VECTORS(ushort2, ushort2, 2, yx)
VECTORS(ushort3, ushort3, 3, zyx)
VECTORS(int2, int2, 2, yx)
VECTORS(int3, int3, 3, zyx)
VECTORS(long3, long3, 3, zyx)
VECTORS(ulong3, ulong3, 3, zyx)
VECTORS(half3, half3, 3, zyx)
VECTORS(bfloat2, bfloat2, 2, yx)
VECTORS(bfloat3, bfloat3, 3, zyx)
VECTORS(bfloat4, bfloat4, 4, wzyx)

VECTORS(packed_char2, char2, 2, yx)
VECTORS(packed_char3, char3, 3, zyx)
VECTORS(packed_uchar2, uchar2, 2, yx)
VECTORS(packed_uchar3, uchar3, 3, zyx)
VECTORS(packed_short2, short2, 2, yx)
VECTORS(packed_short3, short3, 3, zyx)
VECTORS(packed_short4, short4, 4, wzyx)
VECTORS(packed_ushort2, ushort2, 2, yx)
VECTORS(packed_ushort3, ushort3, 3, zyx)
VECTORS(packed_ushort4, ushort4, 4, wzyx)
VECTORS(packed_int2, int2, 2, yx)
VECTORS(packed_int3, int3, 3, zyx)
VECTORS(packed_int4, int4, 4, wzyx)
VECTORS(packed_uint2, uint2, 2, yx)
VECTORS(packed_uint4, uint4, 4, wzyx)
VECTORS(packed_long2, long2, 2, yx)
VECTORS(packed_long3, long3, 3, zyx)
VECTORS(packed_long4, long4, 4, wzyx)
VECTORS(packed_ulong2, ulong2, 2, yx)
VECTORS(packed_ulong3, ulong3, 3, zyx)
VECTORS(packed_ulong4, ulong4, 4, wzyx)
VECTORS(packed_half2, half2, 2, yx)
VECTORS(packed_half3, half3, 3, zyx)
VECTORS(packed_half4, half4, 4, wzyx)
VECTORS(packed_bfloat2, bfloat2, 2, yx)
VECTORS(packed_bfloat3, bfloat3, 3, zyx)
VECTORS(packed_bfloat4, bfloat4, 4, wzyx)
VECTORS(packed_float2, float2, 2, yx)
VECTORS(packed_float4, float4, 4, wzyx)

MATRICES(half2x2, 2, 2, yx)
MATRICES(half2x3, 2, 3, zyx)
MATRICES(half2x4, 2, 4, wzyx)
MATRICES(half3x2, 3, 2, yx)
MATRICES(half3x3, 3, 3, zyx)
MATRICES(half3x4, 3, 4, wzyx)
MATRICES(half4x2, 4, 2, yx)
MATRICES(half4x3, 4, 3, zyx)
MATRICES(half4x4, 4, 4, wzyx)
MATRICES(float2x2, 2, 2, yx)
MATRICES(float2x3, 2, 3, zyx)
MATRICES(float2x4, 2, 4, wzyx)
MATRICES(float3x2, 3, 2, yx)
MATRICES(float3x3, 3, 3, zyx)
MATRICES(float3x4, 3, 4, wzyx)
MATRICES(float4x2, 4, 2, yx)
MATRICES(float4x3, 4, 3, zyx)
