// Owned fixture: what a fragment function reads of color 0 through programmable blending when it
// reads red, green and blue alone. `xrf_fetch_fill` writes color 0 alone, the `float4` of its pixel
// in a buffer of rows `width` long (a draw earlier in the pass sets the attachment's tile);
// `xrf_fetch_read_rgb` reads color 0 as a `float4` and `xrf_fetch_read_rgb_half` as a `half4`, each
// writing what it read of red, green and blue to color 1 with an alpha of 0.25, the attachment a
// test reads. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct XrfVertex {
    float4 position [[position]];
};

// The fullscreen triangle, (-1, -1), (3, -1), (-1, 3).
vertex XrfVertex xrf_fetch_vertex(uint id [[vertex_id]]) {
    float2 a = float2(float(id & 1u), float(id >> 1));
    return XrfVertex { float4(4.0 * a - 1.0, 0.0, 1.0) };
}

struct XrfFill {
    float4 color [[color(0)]];
};

fragment XrfFill xrf_fetch_fill(XrfVertex input [[stage_in]],
        const device float4 *values [[buffer(0)]], constant uint &width [[buffer(1)]]) {
    uint x = uint(input.position.x);
    uint y = uint(input.position.y);
    return XrfFill { values[y * width + x] };
}

struct XrfRead {
    float4 color [[color(1)]];
};

fragment XrfRead xrf_fetch_read_rgb(XrfVertex input [[stage_in]], float4 previous [[color(0)]]) {
    return XrfRead { float4(previous.rgb, 0.25) };
}

fragment XrfRead xrf_fetch_read_rgb_half(XrfVertex input [[stage_in]],
        half4 previous [[color(0)]]) {
    return XrfRead { float4(float3(previous.rgb), 0.25) };
}
