// fpv_srgb_draw_storage.metal (metal2vulkan): vertex and fragment functions writing an 8-bit
// sRGB texture at a storage slot, `float` and `half`, written from scratch for the draw-side
// sRGB storage lane. Each writes element `y * width + x` of buffer 0 at its texel (x, y) of a
// row `width` texels wide (buffer 1): a fragment at its pixel, a vertex at its vertex ID's place.
#include <metal_stdlib>
using namespace metal;

struct FpvCover {
    float4 position [[position]];
};

// One triangle over the whole viewport: vertices 0, 1 and 2 at (-1, -1), (3, -1) and (-1, 3).
vertex FpvCover fpv_srgb_cover(uint vid [[vertex_id]]) {
    float2 p = float2(float((vid & 1u) << 2), float((vid & 2u) << 1)) - 1.0;
    FpvCover out;
    out.position = float4(p, 0.0, 1.0);
    return out;
}

fragment float4 fpv_srgb_fragment_write(FpvCover in [[stage_in]],
                                        texture2d<float, access::write> t [[texture(0)]],
                                        device const float4 *values [[buffer(0)]],
                                        constant uint &width [[buffer(1)]]) {
    uint2 p = uint2(in.position.xy);
    t.write(values[p.y * width + p.x], p);
    return float4(0.0);
}

fragment float4 fpv_srgb_fragment_write_half(FpvCover in [[stage_in]],
                                             texture2d<half, access::write> t [[texture(0)]],
                                             device const half4 *values [[buffer(0)]],
                                             constant uint &width [[buffer(1)]]) {
    uint2 p = uint2(in.position.xy);
    t.write(values[p.y * width + p.x], p);
    return float4(0.0);
}

// Rasterization off: one vertex a texel.
vertex void fpv_srgb_vertex_write(uint vid [[vertex_id]],
                                  texture2d<float, access::write> t [[texture(0)]],
                                  device const float4 *values [[buffer(0)]],
                                  constant uint &width [[buffer(1)]]) {
    t.write(values[vid], uint2(vid % width, vid / width));
}
