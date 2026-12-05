// Owned fixture: render pipelines of two two-plane extended-range attachments (`RGB10A8_2P_XR10`)
// at colour attachments 0 and 2 of one pass, with another attachment between them. `xpp_pair`
// writes colour 0 from buffer 0 and colour 2 from buffer 2, each a `half4` at the fragment's own
// texel in a row of `width` texels (buffer 1), and colour 1 a constant, so the two targets take
// different values at every pixel and a case can compare an exact texel of each. The values come
// from buffers rather than from an interpolated varying because a varying's last bits are the
// rasterizer's answer. The vertex function is the fullscreen triangle (-1, -1), (3, -1), (-1, 3)
// at depth 0.5. Written for this repository; no third-party source. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct XppPoint {
    float4 position [[position]];
};

vertex XppPoint xpp_vertex(uint vid [[vertex_id]]) {
    float2 a = float2(float(vid & 1u), float(vid >> 1));
    return XppPoint { float4(4.0 * a - 1.0, 0.5, 1.0) };
}

struct XppColors {
    half4 zero [[color(0)]];
    half4 one [[color(1)]];
    half4 two [[color(2)]];
};

fragment XppColors xpp_pair(XppPoint input [[stage_in]],
        const device half4 *zeros [[buffer(0)]], constant uint &width [[buffer(1)]],
        const device half4 *twos [[buffer(2)]]) {
    uint i = uint(input.position.y) * width + uint(input.position.x);
    return XppColors { zeros[i], half4(0.25h, 0.5h, 0.75h, 1.0h), twos[i] };
}
