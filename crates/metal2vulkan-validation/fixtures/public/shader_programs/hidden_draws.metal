// Owned fixture: draws that rasterize nothing and keep words of a buffer, and draws into a texture
// over other bytes of the same buffer. Read by the conformance suite's `reading_passes` family.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// The texels of a row of the target.
constant uint SIDE = 64;

// The word at the vertex's own place, kept in another buffer.
vertex void hd_keeps(constant uint *words [[buffer(0)]], device uint *kept [[buffer(1)]],
                     uint id [[vertex_id]]) {
    kept[id] = words[id];
}

struct Covering {
    float4 position [[position]];
};

vertex Covering hd_cover(uint id [[vertex_id]]) {
    return {float4(id == 1 ? 3.0f : -1.0f, id == 2 ? 3.0f : -1.0f, 0.0f, 1.0f)};
}

// A number of the fragment's own place.
fragment uint hd_texel(constant uint &plus [[buffer(0)]], float4 position [[position]]) {
    uint2 at = uint2(position.xy);
    return at.y * SIDE + at.x + plus;
}
