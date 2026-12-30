// Attributes of small types and of fewer lanes than four, which a kernel's stage input and a vertex
// function read alike. Each thread or vertex writes the lanes of its own element.
#include <metal_stdlib>
using namespace metal;

// The lanes of a value as floats, those it has not as 0.
float4 lanes(float a) { return float4(a, 0, 0, 0); }
float4 lanes(float2 a) { return float4(a, 0, 0); }
float4 lanes(float3 a) { return float4(a, 0); }

#define FETCHES(T, F)                                             \
    struct Holds_##T {                                            \
        T own [[attribute(0)]];                                   \
    };                                                            \
    kernel void fetches_##T(Holds_##T in [[stage_in]],            \
                            device float4 *out [[buffer(1)]],     \
                            uint i [[thread_position_in_grid]]) { \
        out[i] = lanes(F(in.own));                                \
    }                                                             \
    vertex void pulls_##T(Holds_##T in [[stage_in]],              \
                          device float4 *out [[buffer(1)]],       \
                          uint i [[vertex_id]]) {                 \
        out[i] = lanes(F(in.own));                                \
    }

FETCHES(half, float)
FETCHES(half2, float2)
FETCHES(half3, float3)
FETCHES(float3, float3)
FETCHES(char, float)
FETCHES(char2, float2)
FETCHES(char3, float3)
FETCHES(uchar, float)
FETCHES(uchar2, float2)
FETCHES(uchar3, float3)
FETCHES(short, float)
FETCHES(short2, float2)
FETCHES(short3, float3)
FETCHES(ushort, float)
FETCHES(ushort2, float2)
FETCHES(ushort3, float3)
FETCHES(int2, float2)
FETCHES(int3, float3)
