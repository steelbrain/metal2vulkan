// Visible functions that take and return vectors of small and of large types, two of each type, and
// kernels that call them through a table: thread i calls entry i % 2 with two elements of a buffer.
#include <metal_stdlib>
using namespace metal;

#define NUMBERS(T)                                      \
    [[visible]] T adds_##T(T a, T b) { return a + b; }  \
    [[visible]] T turns_##T(T a, T b) { return b - a; }

#define TRUTHS(T)                                         \
    [[visible]] T adds_##T(T a, T b) { return a || b; }   \
    [[visible]] T turns_##T(T a, T b) { return b && !a; }

NUMBERS(int2)
NUMBERS(int4)
NUMBERS(short2)
NUMBERS(short4)
NUMBERS(ushort2)
NUMBERS(ushort3)
NUMBERS(ushort4)
NUMBERS(ulong2)
NUMBERS(long4)
NUMBERS(bfloat)
NUMBERS(bfloat2)
NUMBERS(bfloat3)
NUMBERS(bfloat4)
TRUTHS(bool2)
TRUTHS(bool3)
TRUTHS(bool4)

// The lanes of a value as floats, those it has not as 0.
float4 lanes(float a) { return float4(a, 0, 0, 0); }
float4 lanes(float2 a) { return float4(a, 0, 0); }
float4 lanes(float3 a) { return float4(a, 0); }
float4 lanes(float4 a) { return a; }

#define CALLS(T, F)                                                            \
    kernel void calls_##T(constant T *in [[buffer(0)]],                        \
                          visible_function_table<T(T, T)> table [[buffer(1)]], \
                          device float4 *out [[buffer(2)]],                    \
                          uint i [[thread_position_in_grid]]) {                \
        out[i] = lanes(F(table[i % 2](in[i], in[i + 1])));                     \
    }

CALLS(int2, float2)
CALLS(int4, float4)
CALLS(short2, float2)
CALLS(short4, float4)
CALLS(ushort2, float2)
CALLS(ushort3, float3)
CALLS(ushort4, float4)
CALLS(ulong2, float2)
CALLS(long4, float4)
CALLS(bfloat, float)
CALLS(bfloat2, float2)
CALLS(bfloat3, float3)
CALLS(bfloat4, float4)
CALLS(bool2, float2)
CALLS(bool3, float3)
CALLS(bool4, float4)
