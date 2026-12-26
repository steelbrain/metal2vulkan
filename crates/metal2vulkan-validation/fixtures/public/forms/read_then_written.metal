// Owned fixture: functions that read a word of a buffer after a loop whose length a buffer gives,
// and functions that write the words of that buffer at once. Written for this repository; no
// third-party source.
#include <metal_stdlib>
using namespace metal;

// The side of the target, a pixel for each word.
constant uint SIDE = 8u;

struct Seen {
    float4 position [[position]];
    float size [[point_size]];
    uint word [[flat]];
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

static float4 pixel(uint at) {
    float2 centre = (float2(at % SIDE, at / SIDE) + 0.5) / float(SIDE);
    return float4(centre.x * 2.0 - 1.0, 1.0 - centre.y * 2.0, 0.0, 1.0);
}

// Vertex `n` is the point over pixel `n`, with the word `n` as it is after the loop.
vertex Seen late_vertex(uint n [[vertex_id]], constant uint2 &rounds [[buffer(0)]],
                        const device uint *words [[buffer(1)]]) {
    Seen out;
    out.position = pixel(n);
    out.size = 1.0;
    out.word = 0u;
    if (late(n, rounds) != rounds.y) {
        out.word = words[n];
    }
    return out;
}

fragment uint seen_word(Seen in [[stage_in]]) {
    return in.word;
}

// The whole target, one triangle.
vertex float4 whole_target(uint n [[vertex_id]]) {
    return float4(n == 1u ? 3.0 : -1.0, n == 2u ? 3.0 : -1.0, 0.0, 1.0);
}

// Pixel `n`'s word as it is after the loop.
fragment uint late_fragment(float4 position [[position]], constant uint2 &rounds [[buffer(0)]],
                            const device uint *words [[buffer(1)]]) {
    uint n = uint(position.y) * SIDE + uint(position.x);
    return late(n, rounds) != rounds.y ? words[n] : 0u;
}

// Vertex `n` writes word `n`, and draws nothing.
vertex void write_vertex(uint n [[vertex_id]], constant uint &value [[buffer(0)]],
                         device uint *words [[buffer(1)]]) {
    words[n] = value + n;
}

// Pixel `n` writes the word as far from the end as `n` is from the start, and no colour.
fragment void write_fragment(float4 position [[position]], constant uint &value [[buffer(0)]],
                             device uint *words [[buffer(1)]]) {
    uint n = SIDE * SIDE - 1u - (uint(position.y) * SIDE + uint(position.x));
    words[n] = value + n;
}
