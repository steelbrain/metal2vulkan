// Owned fixture: draws whose pass renders a texture over one part of a buffer while they read
// another part of it, or words of another buffer, at a slot or through an argument buffer. Read by
// the conformance suite's `reading_passes` family. Written for this repository; no third-party
// source.
#include <metal_stdlib>
using namespace metal;

// The words from a row of the buffer to the next, and of a texture's row.
constant uint PITCH = 128;
constant uint SIDE = 64;

struct Covering {
    float4 position [[position]];
};

vertex Covering rp_cover(uint id [[vertex_id]]) {
    return {float4(id == 1 ? 3.0f : -1.0f, id == 2 ? 3.0f : -1.0f, 0.0f, 1.0f)};
}

struct Words {
    constant uint *words;
};

struct Beside {
    texture2d<uint, access::sample> beside;
};

struct Written {
    device uint *words;
};

// The texel at the fragment's own place of the texture beside the target.
fragment uint rp_slot(texture2d<uint, access::sample> beside [[texture(0)]],
                      constant uint &plus [[buffer(0)]], float4 position [[position]]) {
    return beside.read(uint2(position.xy)).x + plus;
}

// The same, the texture named by an argument buffer.
fragment uint rp_named(constant Beside &held [[buffer(1)]], constant uint &plus [[buffer(0)]],
                       float4 position [[position]]) {
    return held.beside.read(uint2(position.xy)).x + plus;
}

// The same word, of the buffer behind the row of the target.
fragment uint rp_behind(constant uint *words [[buffer(1)]], constant uint &plus [[buffer(0)]],
                        float4 position [[position]]) {
    uint2 at = uint2(position.xy);
    return words[at.y * PITCH + SIDE + at.x] + plus;
}

// A word of another buffer, which an argument buffer names.
fragment uint rp_words(constant Words &held [[buffer(1)]], constant uint &plus [[buffer(0)]],
                       float4 position [[position]]) {
    uint2 at = uint2(position.xy);
    return held.words[at.y * SIDE + at.x] + plus;
}

// A number, kept in a word of another buffer, which an argument buffer names, as well.
fragment uint rp_writes(constant Written &held [[buffer(1)]], constant uint &plus [[buffer(0)]],
                        float4 position [[position]]) {
    uint2 at = uint2(position.xy);
    uint x = (at.y * SIDE + at.x) * 3 + plus;
    held.words[at.y * SIDE + at.x] = x;
    return x;
}
