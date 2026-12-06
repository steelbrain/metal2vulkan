// Owned fixture for the conformance cases `shared-exponent-draw-*`: fragment functions whose
// output an `RGB9E5Float` color attachment stores, compiled with the compiler's default fast math
// (`half_word_outputs_safe` is the same without it).
//
// `hwo_vertex` draws Metal's fullscreen triangle. Each fragment function reads the value of its
// pixel from buffer 0, the pixel `(x, y)` of a 256-texel row at index `y * 256 + x`, and returns it:
//
// - `hwo_converted` reads a `float4` and returns the `half4` it converts to: the output is a
//   conversion of a `float` the function holds;
// - `hwo_loaded` reads a `half4` and returns it as it is: no `float` comes before the output;
// - `hwo_float` reads a `float4` and returns it as it is.
#include <metal_stdlib>
using namespace metal;

struct HwoOut {
    float4 position [[position]];
};

vertex HwoOut hwo_vertex(uint vid [[vertex_id]]) {
    float2 corner = float2((vid << 1) & 2, vid & 2);
    HwoOut out;
    out.position = float4(corner * 2.0f - 1.0f, 0.0f, 1.0f);
    return out;
}

static uint hwo_pixel(float4 position) {
    uint2 p = uint2(position.xy);
    return p.y * 256 + p.x;
}

fragment half4 hwo_converted(HwoOut in [[stage_in]], device const float4 *values [[buffer(0)]]) {
    return half4(values[hwo_pixel(in.position)]);
}

fragment half4 hwo_loaded(HwoOut in [[stage_in]], device const half4 *values [[buffer(0)]]) {
    return values[hwo_pixel(in.position)];
}

fragment float4 hwo_float(HwoOut in [[stage_in]], device const float4 *values [[buffer(0)]]) {
    return values[hwo_pixel(in.position)];
}
