// Owned fixture: a draw into a chosen layer of a render target, whose fragment function reads one
// named slice, level or plane of a texture at its own pixel, so a pass that renders a texture and
// reads it says which of the two layers the read answered. Written for this repository; no
// third-party source. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct LayerVertex {
    float4 position [[position]];
    uint layer [[render_target_array_index]];
};

// Metal's fullscreen triangle, (-1, -1), (3, -1), (-1, 3), into layer `layer` of the pass.
vertex LayerVertex lrd_vertex(uint vid [[vertex_id]], constant uint &layer [[buffer(0)]]) {
    float2 a = float2(float((vid << 1) & 2u), float(vid & 2u));
    LayerVertex out;
    out.position = float4(a * 2.0 - 1.0, 0.5, 1.0);
    out.layer = layer;
    return out;
}

// The same triangle in a pass of one layer.
vertex float4 lrd_plain_vertex(uint vid [[vertex_id]]) {
    float2 a = float2(float((vid << 1) & 2u), float(vid & 2u));
    return float4(a * 2.0 - 1.0, 0.5, 1.0);
}

// The texel of t under the pixel.
fragment float4 lrd_plane(float4 position [[position]],
                          texture2d<float, access::read> t [[texture(0)]]) {
    return t.read(uint2(position.xy));
}

// The same of slice `slice` of an array.
fragment float4 lrd_array(float4 position [[position]],
                          texture2d_array<float, access::read> t [[texture(0)]],
                          constant uint &slice [[buffer(0)]]) {
    return t.read(uint2(position.xy), slice);
}

// The same of sample 1 of a multisampled texture.
fragment float4 lrd_samples(float4 position [[position]],
                            texture2d_ms<float, access::read> t [[texture(0)]]) {
    return t.read(uint2(position.xy), 1u);
}

// The same of plane `plane` of a volume.
fragment float4 lrd_volume(float4 position [[position]],
                           texture3d<float, access::read> t [[texture(0)]],
                           constant uint &plane [[buffer(0)]]) {
    return t.read(uint3(uint2(position.xy), plane));
}

// The same of face `face` of a cube.
fragment float4 lrd_cube(float4 position [[position]],
                         texturecube<float, access::read> t [[texture(0)]],
                         constant uint &face [[buffer(0)]]) {
    return t.read(uint2(position.xy), face);
}

// Colour 0 as the pass holds it in red, and the texel of t under the pixel in green.
fragment float4 lrd_fetch(float4 position [[position]], float4 own [[color(0)]],
                          texture2d<float, access::read> t [[texture(0)]]) {
    return float4(own.r, t.read(uint2(position.xy)).r, 0.25, 1.0);
}
