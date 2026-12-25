// Owned fixture: buffers of `float`s read and written through `float4 *`, as a kernel does that takes
// its nodes or vertices as plain words. The argument's own alignment is 4, so Metal binds such a
// buffer at any multiple of 4; each access states 16 (AIR's `align 16`), a multiple of which its
// offset from the bind address is. Loop-free; no float arithmetic but negation, so every answer is
// the words Metal moved.
//
// `sal_vec16`: thread t of 64 does what `vwp_vec16` of `vector_word_phases.metal` does, whose
// arguments are `float4 *`: it writes `-a[t]` to `b[t]`, updates `b[64 + t]` by `^=` the bits of
// `a[64 + t]` without their exponent bits, and copies `a[128 + t]` to `b[128 + t]`, each index one
// of a `float4`.
//
// `sal_packed`: the same through `packed_float4 *`, whose accesses state 4.
//
// `sal_vertex` and `sal_fragment`: a triangle whose corners and whose colour are read so.
#include <metal_stdlib>
using namespace metal;

/// The bits of a `float` but its exponent.
constant uint NOT_EXPONENT = 0x807fffff;

kernel void sal_vec16(
    device const float *a [[buffer(0)]],
    device float *b [[buffer(1)]],
    uint t [[thread_position_in_grid]])
{
    device const float4 *from = (device const float4 *)a;
    device float4 *to = (device float4 *)b;
    to[t] = -from[t];
    uint4 k = as_type<uint4>(from[64 + t]) & NOT_EXPONENT;
    to[64 + t] = as_type<float4>(as_type<uint4>(to[64 + t]) ^ k);
    ((device uint4 *)b)[128 + t] = ((device const uint4 *)a)[128 + t];
}

kernel void sal_packed(
    device const float *a [[buffer(0)]],
    device float *b [[buffer(1)]],
    uint t [[thread_position_in_grid]])
{
    device const packed_float4 *from = (device const packed_float4 *)a;
    device packed_float4 *to = (device packed_float4 *)b;
    to[t] = packed_float4(-float4(from[t]));
    uint4 k = as_type<uint4>(float4(from[64 + t])) & NOT_EXPONENT;
    to[64 + t] = packed_float4(as_type<float4>(as_type<uint4>(float4(to[64 + t])) ^ k));
    ((device packed_uint4 *)b)[128 + t] = ((device const packed_uint4 *)a)[128 + t];
}

vertex float4 sal_vertex(device const float *corners [[buffer(0)]], uint v [[vertex_id]])
{
    return ((device const float4 *)corners)[v];
}

fragment float4 sal_fragment(
    float4 at [[position]],
    device const float *colours [[buffer(0)]])
{
    return ((device const float4 *)colours)[uint(at.x) & 3];
}
