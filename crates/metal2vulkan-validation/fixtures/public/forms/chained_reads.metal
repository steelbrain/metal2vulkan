// Owned fixture: fragment functions over two colours of unsigned integers, each a step whose
// result tells the order it ran in: a colour set to a word, a colour read and written again, a
// colour written from the other one, both read at once, and a colour's texture read at the
// fragment's own pixel. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct ChainZero {
    uint value [[color(0)]];
};

struct ChainOne {
    uint value [[color(1)]];
};

struct ChainBoth {
    uint zero [[color(0)]];
    uint one [[color(1)]];
};

// The whole target, one triangle.
vertex float4 chain_whole(uint vid [[vertex_id]]) {
    return float4(vid == 1u ? 3.0 : -1.0, vid == 2u ? 3.0 : -1.0, 0.0, 1.0);
}

// Colour 0, or colour 1, set to `word`.
fragment ChainZero chain_set_zero(constant uint &word [[buffer(0)]]) {
    return {word};
}

fragment ChainOne chain_set_one(constant uint &word [[buffer(0)]]) {
    return {word};
}

// Colour 0, or colour 1, five times what lies there and `word`.
fragment ChainZero chain_step_zero(uint zero [[color(0)]], constant uint &word [[buffer(0)]]) {
    return {zero * 5u + word};
}

fragment ChainOne chain_step_one(uint one [[color(1)]], constant uint &word [[buffer(0)]]) {
    return {one * 5u + word};
}

// Colour 0 from colour 1, itself not read.
fragment ChainZero chain_cross(uint one [[color(1)]], constant uint &word [[buffer(0)]]) {
    return {one * 3u + word};
}

// Both colours from both.
fragment ChainBoth chain_both(uint zero [[color(0)]], uint one [[color(1)]],
                              constant uint &word [[buffer(0)]]) {
    return {zero * 5u + one + word, one * 7u + zero};
}

// Colour 1 from a texture, read at the fragment's own pixel.
fragment ChainOne chain_texture(float4 position [[position]], constant uint &word [[buffer(0)]],
                                texture2d<uint, access::read> t [[texture(0)]]) {
    return {t.read(uint2(position.xy)).x * 9u + word};
}
