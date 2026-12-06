// metal-fast-math: off
//
// Owned fixture for the conformance cases `shared-exponent-draw-*-safe`: `half_word_outputs`'s
// fragment functions compiled without fast math, so the module records
// `air.compile.fast_math_disable` and no float operation carries a fast-math flag.
//
// `hws_vertex` draws Metal's fullscreen triangle. Each fragment function reads the value of its
// pixel from buffer 0, the pixel `(x, y)` of a 256-texel row at index `y * 256 + x`, and returns it:
//
// - `hws_converted` reads a `float4` and returns the `half4` it converts to;
// - `hws_loaded` reads a `half4` and returns it as it is.
#include <metal_stdlib>
using namespace metal;

struct HwsOut {
    float4 position [[position]];
};

vertex HwsOut hws_vertex(uint vid [[vertex_id]]) {
    float2 corner = float2((vid << 1) & 2, vid & 2);
    HwsOut out;
    out.position = float4(corner * 2.0f - 1.0f, 0.0f, 1.0f);
    return out;
}

static uint hws_pixel(float4 position) {
    uint2 p = uint2(position.xy);
    return p.y * 256 + p.x;
}

fragment half4 hws_converted(HwsOut in [[stage_in]], device const float4 *values [[buffer(0)]]) {
    return half4(values[hws_pixel(in.position)]);
}

fragment half4 hws_loaded(HwsOut in [[stage_in]], device const half4 *values [[buffer(0)]]) {
    return values[hws_pixel(in.position)];
}
