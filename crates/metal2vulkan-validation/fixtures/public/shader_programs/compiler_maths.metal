// Owned fixture: maths by the names the compiler has for it (`__builtin_floorf`), as C++ carried
// over to a kernel calls it, beside the language's own (`floor`). Each is one operation of LLVM.
// A result is stored as an integer: the sign of a zero is not stated under fast math, and what is
// not exact (`exp`, `log`) is scaled and rounded, over inputs that lie far from a half. No loop;
// each thread writes 32 words, or 4, of its own.

#include <metal_stdlib>
using namespace metal;

/// Rounding, of a `float` and of a `half`, alone and in the lanes of a vector.
kernel void cm_rounded(device const float *in [[buffer(0)]],
                       device int *out [[buffer(1)]],
                       uint t [[thread_position_in_grid]]) {
    device int *to = out + 32 * t;
    float x = in[t];
    to[0] = int(__builtin_floorf(x));
    to[1] = int(__builtin_ceilf(x));
    to[2] = int(__builtin_truncf(x));
    to[3] = int(__builtin_roundf(x));
    to[4] = int(__builtin_rintf(x));
    float4 v = float4(x, -x, x * 0.5f, x + 0.25f);
    *(device packed_int4 *)(to + 5) = int4(__builtin_elementwise_floor(v));
    *(device packed_int4 *)(to + 9) = int4(__builtin_elementwise_ceil(v));
    *(device packed_int4 *)(to + 13) = int4(__builtin_elementwise_trunc(v));
    half h = half(x);
    to[17] = int(__builtin_floorf16(h));
    to[18] = int(__builtin_ceilf16(h));
    to[19] = int(__builtin_truncf16(h));
    to[20] = int(__builtin_roundf16(h));
    to[21] = int(__builtin_rintf16(h));
    half3 w = half3(h, -h, h + 0.5h);
    *(device packed_int3 *)(to + 22) = int3(__builtin_elementwise_floor(w));
    *(device packed_int3 *)(to + 25) = int3(__builtin_elementwise_ceil(w));
    *(device packed_int3 *)(to + 28) = int3(__builtin_elementwise_trunc(w));
    to[31] = int(__builtin_floorf(__builtin_ceilf(x) * 0.5f));
}

/// The exponential and the logarithm: `in` holds an exponent and a positive number.
kernel void cm_grown(device const float2 *in [[buffer(0)]],
                     device int *out [[buffer(1)]],
                     uint t [[thread_position_in_grid]]) {
    device int *to = out + 4 * t;
    float2 p = in[t];
    to[0] = int(__builtin_roundf(__builtin_expf(p.x) * 8.0f));
    to[1] = int(__builtin_roundf(__builtin_logf(p.y) * 256.0f));
    to[2] = int(__builtin_roundf16(__builtin_expf16(half(min(p.x, 2.25f))) * 4.0h));
    to[3] = int(__builtin_roundf16(__builtin_logf16(half(p.y)) * 8.0h));
}

/// Only translated: Metal makes the kernel, but no document says what a thread does at a trap.
kernel void cm_trap(device uint *out [[buffer(0)]], uint t [[thread_position_in_grid]]) {
    if (out[t] > 100) {
        __builtin_trap();
    }
    out[t] = 1;
}
