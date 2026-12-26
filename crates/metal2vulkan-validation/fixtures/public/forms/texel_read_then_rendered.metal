// Owned fixture: functions that read, after a loop whose length a buffer gives, a texel of colour 0
// of their pass a distance off their fragment's own, into colour 1; and one word over the whole of
// colour 0. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// The side of the targets, and of the corner whose pixels read.
constant uint SIDE = 256u;
constant uint CORNER = 8u;

struct Seen {
    float4 position [[position]];
    float size [[point_size]];
    uint word [[flat]];
};

struct Beside {
    uint word [[color(1)]];
};

struct Under {
    uint word [[color(0)]];
};

// A value only the loop's end knows: `rounds.x` steps of xorshift from `seed`, never 0 and never
// `rounds.y`, which the caller gives as 0.
static uint late(uint seed, constant uint2 &rounds) {
    uint word = seed + 1u;
    for (uint i = 0u; i < rounds.x; ++i) {
        word ^= word << 13;
        word ^= word >> 17;
        word ^= word << 5;
    }
    return word;
}

// Vertex `n` is the point over pixel `n` of the corner, with the texel `off` from it as it is after
// the loop.
vertex Seen late_texel_vertex(uint n [[vertex_id]], constant uint2 &rounds [[buffer(0)]],
                              constant uint2 &off [[buffer(1)]],
                              texture2d<uint, access::read> t [[texture(0)]]) {
    uint2 at = uint2(n % CORNER, n / CORNER);
    float2 centre = (float2(at) + 0.5) / float(SIDE);
    Seen out;
    out.position = float4(centre.x * 2.0 - 1.0, 1.0 - centre.y * 2.0, 0.0, 1.0);
    out.size = 1.0;
    out.word = 0u;
    if (late(n, rounds) != rounds.y) {
        out.word = t.read(at + off).x;
    }
    return out;
}

fragment Beside seen_beside(Seen in [[stage_in]]) {
    return {in.word};
}

// The whole target, one triangle.
vertex float4 whole_picture(uint n [[vertex_id]]) {
    return float4(n == 1u ? 3.0 : -1.0, n == 2u ? 3.0 : -1.0, 0.0, 1.0);
}

// The texel `off` from the pixel as it is after the loop.
fragment Beside late_texel_fragment(float4 position [[position]],
                                    constant uint2 &rounds [[buffer(0)]],
                                    constant uint2 &off [[buffer(1)]],
                                    texture2d<uint, access::read> t [[texture(0)]]) {
    uint2 at = uint2(position.xy);
    bool read = late(at.y * CORNER + at.x, rounds) != rounds.y;
    return {read ? t.read(at + off).x : 0u};
}

fragment Under word_under(constant uint &word [[buffer(0)]]) {
    return {word};
}
