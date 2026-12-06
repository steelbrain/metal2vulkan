// Owned fixture: fragment functions that read a texture at the fragment's own pixel,
// `t.read(uint2(in.position.xy))` at level 0 with no offset, as `tob_renders`' `tob_read` does, but
// beside a second argument, so the stage pushes more than one field; and the vertex function the
// runtime's draw tests pair them with. Written for this repository; no third-party source.
// Loop-free. `scripts/regen-air-fixtures/regen-air-fixtures.sh --dir own_pixel_tail` compiles it;
// no translator sweep reads this directory.
#include <metal_stdlib>
using namespace metal;

struct OptVaryings {
    float4 position [[position]];
    float4 color [[flat]];
};

// A triangle list whose vertices read their positions and colours from two buffers by vertex ID.
vertex OptVaryings opt_vertex(device const float2 *positions [[buffer(0)]],
                              device const float4 *colors [[buffer(1)]],
                              uint id [[vertex_id]]) {
    OptVaryings out;
    out.position = float4(positions[id], 0.0, 1.0);
    out.color = colors[id];
    return out;
}

// The texel of t under the pixel, plus a colour from a buffer.
fragment float4 opt_read_tinted(OptVaryings in [[stage_in]],
                                texture2d<float, access::read> t [[texture(0)]],
                                constant float4 &tint [[buffer(0)]]) {
    return t.read(uint2(in.position.xy)) + tint;
}

// The texels of a and b under the pixel, summed.
fragment float4 opt_read_two(OptVaryings in [[stage_in]],
                             texture2d<float, access::read> a [[texture(0)]],
                             texture2d<float, access::read> b [[texture(1)]]) {
    uint2 p = uint2(in.position.xy);
    return a.read(p) + b.read(p);
}

// The texel of a under the pixel, plus b's first texel: b is read at another pixel.
fragment float4 opt_read_and_first(OptVaryings in [[stage_in]],
                                   texture2d<float, access::read> a [[texture(0)]],
                                   texture2d<float, access::read> b [[texture(1)]]) {
    return a.read(uint2(in.position.xy)) + b.read(uint2(0, 0));
}
