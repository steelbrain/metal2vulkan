// Owned fixture: render passes whose attachments are drawn by lot, for the conformance suite's case of
// that name. A triangle covers the target at one depth; a fragment function makes four whole numbers of
// its pixel's place, or of what another texture holds there, and writes them as multiples of four into
// a target of 8-bit codes, one of 16-bit floats and one of words, in the samples the draw names. Two
// kernels write the same numbers into the textures that take a shader's writes. No function loops, and
// none reads past what it is given.
#include <metal_stdlib>
using namespace metal;

struct Step {
    uint salt;
    uint samples;
    float depth;
    // Of the texture read: its texels a side less one, the level, the slice and the sample.
    uint last;
    uint level;
    uint slice;
    uint sample;
    uint unused;
};

struct Told {
    float4 codes [[color(0)]];
    float4 halves [[color(1)]];
    uint words [[color(2)]];
    uint samples [[sample_mask]];
};

vertex float4 over_all(uint number [[vertex_id]], constant Step &step [[buffer(0)]]) {
    float2 at = float2(uint2(number << 1, number) & 2);
    return float4(at * 2.0 - 1.0, step.depth, 1.0);
}

static uint4 numbers(uint4 from, uint salt) {
    return from + salt * uint4(1, 3, 5, 7);
}

static uint word(uint4 n) {
    return n.x * 0x9e3779b1u + n.y;
}

static Told told(uint4 from, constant Step &step) {
    uint4 n = numbers(from, step.salt);
    return {float4(n & 252) / 255.0, float4(n & 1020), word(n), step.samples};
}

static uint4 placed(uint2 at) {
    return uint4(at.x, at.y, at.x ^ at.y, at.x + at.y);
}

static uint4 of_a_code(float4 texel) {
    return uint4(round(texel * 255.0));
}

static uint4 of_a_word(uint texel) {
    return uint4(texel, texel >> 8, texel >> 16, texel >> 24) & 255;
}

static uint4 of_a_depth(float depth) {
    uint whole = uint(depth * 1024.0);
    return uint4(whole, whole >> 2, whole >> 4, whole >> 6);
}

fragment Told of_the_place(float4 at [[position]], constant Step &step [[buffer(0)]]) {
    return told(placed(uint2(at.xy)), step);
}

fragment Told of_codes(float4 at [[position]], constant Step &step [[buffer(0)]],
                       texture2d_array<float> from [[texture(0)]]) {
    return told(of_a_code(from.read(uint2(at.xy) & step.last, step.slice, step.level)), step);
}

fragment Told of_halves(float4 at [[position]], constant Step &step [[buffer(0)]],
                        texture2d_array<float> from [[texture(0)]]) {
    return told(uint4(from.read(uint2(at.xy) & step.last, step.slice, step.level)), step);
}

fragment Told of_words(float4 at [[position]], constant Step &step [[buffer(0)]],
                       texture2d_array<uint> from [[texture(0)]]) {
    return told(of_a_word(from.read(uint2(at.xy) & step.last, step.slice, step.level).x), step);
}

fragment Told of_depths(float4 at [[position]], constant Step &step [[buffer(0)]],
                        depth2d_array<float> from [[texture(0)]]) {
    return told(of_a_depth(from.read(uint2(at.xy) & step.last, step.slice, step.level)), step);
}

fragment Told of_code_samples(float4 at [[position]], constant Step &step [[buffer(0)]],
                              texture2d_ms<float> from [[texture(0)]]) {
    return told(of_a_code(from.read(uint2(at.xy) & step.last, step.sample)), step);
}

fragment Told of_half_samples(float4 at [[position]], constant Step &step [[buffer(0)]],
                              texture2d_ms<float> from [[texture(0)]]) {
    return told(uint4(from.read(uint2(at.xy) & step.last, step.sample)), step);
}

fragment Told of_word_samples(float4 at [[position]], constant Step &step [[buffer(0)]],
                              texture2d_ms<uint> from [[texture(0)]]) {
    return told(of_a_word(from.read(uint2(at.xy) & step.last, step.sample).x), step);
}

fragment Told of_depth_samples(float4 at [[position]], constant Step &step [[buffer(0)]],
                               depth2d_ms<float> from [[texture(0)]]) {
    return told(of_a_depth(from.read(uint2(at.xy) & step.last, step.sample)), step);
}

kernel void into_halves(uint2 at [[thread_position_in_grid]], constant Step &step [[buffer(0)]],
                        texture2d_array<float, access::write> into [[texture(0)]]) {
    uint4 n = numbers(placed(at), step.salt);
    into.write(float4(n & 1020), at, step.slice, step.level);
}

kernel void into_words(uint2 at [[thread_position_in_grid]], constant Step &step [[buffer(0)]],
                       texture2d_array<uint, access::write> into [[texture(0)]]) {
    into.write(uint4(word(numbers(placed(at), step.salt)), 0, 0, 0), at, step.slice, step.level);
}
