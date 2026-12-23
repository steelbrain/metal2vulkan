// Owned fixture: fragment functions that read a texture at the fragment's own pixel through 16-bit
// coordinates, `t.read(ushort2(in.position.xy))`, and one whose coordinates pass through 8 bits,
// which is the fragment's own pixel only on the first 256 of each axis; and the vertex function the
// runtime's draw tests pair them with. Written for this repository; no third-party source.
// Loop-free. `scripts/regen-air-fixtures/regen-air-fixtures.sh --dir own_pixel_tail own_pixel_short`
// compiles it; no translator sweep reads this directory.
#include <metal_stdlib>
using namespace metal;

struct OpsVaryings {
    float4 position [[position]];
    float4 color [[flat]];
};

// A triangle list whose vertices read their positions and colours from two buffers by vertex ID.
vertex OpsVaryings ops_vertex(device const float2 *positions [[buffer(0)]],
                              device const float4 *colors [[buffer(1)]],
                              uint id [[vertex_id]]) {
    OpsVaryings out;
    out.position = float4(positions[id], 0.0, 1.0);
    out.color = colors[id];
    return out;
}

// The texel of t under the pixel, its coordinates converted to 16 bits, plus the vertices' colour.
fragment float4 ops_read_short(OpsVaryings in [[stage_in]],
                               texture2d<float, access::read> t [[texture(0)]]) {
    return t.read(ushort2(in.position.xy)) + in.color;
}

// The same, its coordinates converted to 32 bits and then to 16, which drops their high bits.
fragment float4 ops_read_narrowed(OpsVaryings in [[stage_in]],
                                  texture2d<float, access::read> t [[texture(0)]]) {
    return t.read(ushort2(uint2(in.position.xy))) + in.color;
}

// The texel of t at the pixel's coordinates converted to 8 bits, 255 for each past it.
fragment float4 ops_read_byte(OpsVaryings in [[stage_in]],
                              texture2d<float, access::read> t [[texture(0)]]) {
    return t.read(ushort2(uchar2(in.position.xy))) + in.color;
}

// The texel of t at the low 8 bits of the pixel's coordinates.
fragment float4 ops_read_low_byte(OpsVaryings in [[stage_in]],
                                  texture2d<float, access::read> t [[texture(0)]]) {
    return t.read(uint2(in.position.xy) & 0xffu) + in.color;
}
