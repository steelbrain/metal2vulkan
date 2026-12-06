// Owned fixture for the translator's tests of `half` outputs to an `RGB9E5Float` word attachment
// (`lower::stage_io::word_color`): the shapes in which the output's `half` reaches a conversion of a
// `float`. The conformance cases do not read it.
//
// `hwp_vertex` draws Metal's fullscreen triangle. Each fragment function reads its pixel's
// `float4` from buffer 0, the pixel `(x, y)` of a 256-texel row at index `y * 256 + x`:
//
// - `hwp_member` returns the `half4` it converts to as the one member of a struct: a conversion
//   nothing else reads, through an insertion nothing else reads;
// - `hwp_gathered` returns the conversion of its red, green and blue beside a `half` alpha of 1:
//   the conversion's lanes moved into the output;
// - `hwp_shared` returns the conversion and also writes it to buffer 1: a conversion read twice.
#include <metal_stdlib>
using namespace metal;

struct HwpOut {
    float4 position [[position]];
};

vertex HwpOut hwp_vertex(uint vid [[vertex_id]]) {
    float2 corner = float2((vid << 1) & 2, vid & 2);
    HwpOut out;
    out.position = float4(corner * 2.0f - 1.0f, 0.0f, 1.0f);
    return out;
}

static uint hwp_pixel(float4 position) {
    uint2 p = uint2(position.xy);
    return p.y * 256 + p.x;
}

struct HwpColor {
    half4 color [[color(0)]];
};

fragment HwpColor hwp_member(HwpOut in [[stage_in]], device const float4 *values [[buffer(0)]]) {
    HwpColor out;
    out.color = half4(values[hwp_pixel(in.position)]);
    return out;
}

fragment half4 hwp_gathered(HwpOut in [[stage_in]], device const float4 *values [[buffer(0)]]) {
    return half4(half3(values[hwp_pixel(in.position)].xyz), 1.0h);
}

fragment half4 hwp_shared(HwpOut in [[stage_in]], device const float4 *values [[buffer(0)]],
        device half4 *copies [[buffer(1)]]) {
    uint i = hwp_pixel(in.position);
    half4 h = half4(values[i]);
    copies[i] = h;
    return h;
}
