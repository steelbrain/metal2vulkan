// metal-std: metal4.0
// metal-fast-math: off
// Owned fixture: what a normalized colour attachment, a normalized pack and `fract` answer for
// values no code stands for: a NaN, an infinity, a value past the format's range, a denormal.
//
//  * norm_specials_vertex: one triangle over the whole target, vertex v at clip position
//    (2 (v << 1 & 2) - 1, 2 (v & 2) - 1, 0, 1).
//  * norm_specials_fragment: the pixel at (x, 0) returns the float4 whose bits are values[x], the
//    attachment converting it.
//  * norm_specials_words: thread i takes the float4 v whose bits are values[i] and the half4 h
//    whose bits are halves[i], and writes 16 words: v and h packed to snorm4x8, to snorm2x16 (xy),
//    to snorm10a2, to unorm4x8, to unorm10a2 and to unorm565 (xyz), a float word and a half word a
//    format; then the bits of fract(v.x), of fract(h.x), of precise floor(v.x) and of floor(h.x).
//
// Loop-free. The bits come from memory, so no compiler folds a NaN.
#include <metal_stdlib>
using namespace metal;

vertex float4 norm_specials_vertex(uint vertex_id [[vertex_id]]) {
    float2 corner = float2((vertex_id << 1) & 2, vertex_id & 2);
    return float4(corner * 2.0 - 1.0, 0.0, 1.0);
}

fragment float4 norm_specials_fragment(float4 position [[position]],
                                       device const uint4 *values [[buffer(0)]]) {
    return as_type<float4>(values[uint(position.x)]);
}

kernel void norm_specials_words(device const uint4 *values [[buffer(0)]],
                                device const ushort4 *halves [[buffer(1)]],
                                device uint *words [[buffer(2)]],
                                uint i [[thread_position_in_grid]]) {
    float4 v = as_type<float4>(values[i]);
    half4 h = as_type<half4>(halves[i]);
    device uint *out = words + 16 * i;
    out[0] = pack_float_to_snorm4x8(v);
    out[1] = pack_half_to_snorm4x8(h);
    out[2] = pack_float_to_snorm2x16(v.xy);
    out[3] = pack_half_to_snorm2x16(h.xy);
    out[4] = pack_float_to_snorm10a2(v);
    out[5] = pack_half_to_snorm10a2(h);
    out[6] = pack_float_to_unorm4x8(v);
    out[7] = pack_half_to_unorm4x8(h);
    out[8] = pack_float_to_unorm10a2(v);
    out[9] = pack_half_to_unorm10a2(h);
    out[10] = uint(pack_float_to_unorm565(v.xyz));
    out[11] = uint(pack_half_to_unorm565(h.xyz));
    out[12] = as_type<uint>(fract(v.x));
    out[13] = uint(as_type<ushort>(fract(h.x)));
    out[14] = as_type<uint>(floor(v.x));
    out[15] = uint(as_type<ushort>(floor(h.x)));
}
