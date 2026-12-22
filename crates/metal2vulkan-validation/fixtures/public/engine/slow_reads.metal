// Owned fixture: fragment functions that read colour 0 of their pass at their own pixel after a
// loop whose length a buffer gives, and store what they read anywhere but in colour 0: in colour
// 1, or in a buffer; and a solid rectangle over the whole target. Written for this repository; no
// third-party source.
#include <metal_stdlib>
using namespace metal;

struct SlowOut {
    float4 seen [[color(1)]];
};

struct SlowSolid {
    float4 target [[color(0)]];
};

// The whole target, one triangle.
vertex float4 slow_whole(uint vid [[vertex_id]]) {
    return float4(vid == 1u ? 3.0 : -1.0, vid == 2u ? 3.0 : -1.0, 0.0, 1.0);
}

// A value only the loop's end knows: `rounds.x` steps of xorshift from the pixel's own seed, never
// 0 and never `rounds.y`, which the caller gives as 0.
static uint slow_word(float4 position, constant uint2 &rounds) {
    uint word = uint(position.x) * 4099u + uint(position.y) * 65537u + 1u;
    for (uint i = 0u; i < rounds.x; ++i) {
        word ^= word << 13;
        word ^= word >> 17;
        word ^= word << 5;
    }
    return word;
}

// The colour fetched, into colour 1.
fragment SlowOut slow_fetch_beside(float4 position [[position]], float4 under [[color(0)]],
                                   constant uint2 &rounds [[buffer(0)]]) {
    SlowOut out;
    out.seen = float4(0.0);
    if (slow_word(position, rounds) != rounds.y) {
        out.seen = under;
    }
    return out;
}

// The same, the depth and stencil tests before the function.
[[early_fragment_tests]] fragment SlowOut
slow_fetch_beside_early(float4 position [[position]], float4 under [[color(0)]],
                        constant uint2 &rounds [[buffer(0)]]) {
    SlowOut out;
    out.seen = float4(0.0);
    if (slow_word(position, rounds) != rounds.y) {
        out.seen = under;
    }
    return out;
}

// The colour fetched, into a buffer of the target's `width` words a row: no colour written.
fragment void slow_fetch_stored(float4 position [[position]], float4 under [[color(0)]],
                                constant uint2 &rounds [[buffer(0)]],
                                constant uint &width [[buffer(1)]],
                                device uint *seen [[buffer(2)]]) {
    if (slow_word(position, rounds) != rounds.y) {
        uint2 at = uint2(position.xy);
        seen[at.y * width + at.x] = pack_float_to_unorm4x8(under);
    }
}

// The same, the depth and stencil tests before the function.
[[early_fragment_tests]] fragment void
slow_fetch_stored_early(float4 position [[position]], float4 under [[color(0)]],
                        constant uint2 &rounds [[buffer(0)]], constant uint &width [[buffer(1)]],
                        device uint *seen [[buffer(2)]]) {
    if (slow_word(position, rounds) != rounds.y) {
        uint2 at = uint2(position.xy);
        seen[at.y * width + at.x] = pack_float_to_unorm4x8(under);
    }
}

// The colour fetched, into the buffer and into colour 1, which a pipeline may mask.
fragment SlowOut slow_fetch_both(float4 position [[position]], float4 under [[color(0)]],
                                 constant uint2 &rounds [[buffer(0)]],
                                 constant uint &width [[buffer(1)]],
                                 device uint *seen [[buffer(2)]]) {
    SlowOut out;
    out.seen = float4(0.0);
    if (slow_word(position, rounds) != rounds.y) {
        uint2 at = uint2(position.xy);
        seen[at.y * width + at.x] = pack_float_to_unorm4x8(under);
        out.seen = under;
    }
    return out;
}

// The colour read through a texture, at the fragment's own pixel, into colour 1.
fragment SlowOut slow_read_beside(float4 position [[position]],
                                  constant uint2 &rounds [[buffer(0)]],
                                  texture2d<float, access::read> t [[texture(0)]]) {
    SlowOut out;
    out.seen = float4(0.0);
    if (slow_word(position, rounds) != rounds.y) {
        out.seen = t.read(uint2(position.xy));
    }
    return out;
}

// One colour over what it covers.
fragment SlowSolid slow_solid(constant float4 &color [[buffer(0)]]) {
    SlowSolid out;
    out.target = color;
    return out;
}
