// Owned fixture: draws and dispatches whose order is drawn by lot, for the conformance suite's cases of
// that name. A step reads four whole numbers from one place (a level and slice of a texture through the
// texture whole or through a view of them alone, the words of a buffer, or the place of the pixel or
// thread itself), mixes them with the step's salt and writes them to another. Codes are multiples of four
// and floats multiples of 64 below 2,048, so a mean of four of them is a whole number too. The function
// constants choose the two places. No function loops, and none reads or writes past what it is given.
#include <metal_stdlib>
using namespace metal;

// 0: the place itself, 1 and 2: codes and floats of a 2D texture, 3: its words, 4 to 6: the same of an
// array, 7: a buffer.
constant uint source [[function_constant(0)]];
// The same of what a kernel writes, 0 left out.
constant uint target [[function_constant(1)]];
// Whether the fragment function writes a buffer too.
constant bool keeps [[function_constant(2)]];

constant bool of_texels = source == 1 || source == 2;
constant bool of_words = source == 3;
constant bool of_slices = source == 4 || source == 5;
constant bool of_word_slices = source == 6;
constant bool of_a_buffer = source == 7;
constant bool to_texels = target == 1 || target == 2;
constant bool to_words = target == 3;
constant bool to_slices = target == 4 || target == 5;
constant bool to_word_slices = target == 6;
constant bool to_a_buffer = target == 7;

constant uint SIDE = 16;

struct Step {
    uint salt;
    // Of the texture read: its texels a side less one, the level and the slice.
    uint last;
    uint level;
    uint slice;
    // The first word read and the first written.
    uint first;
    uint into;
    // Of the texture written: the level and the slice.
    uint into_level;
    uint into_slice;
    // The first texel written.
    uint2 origin;
};

struct Told {
    float4 codes [[color(0)]];
    float4 floats [[color(1)]];
    uint words [[color(2)]];
};

static uint4 numbers(uint4 from, uint salt) {
    return from + salt * uint4(1, 3, 5, 7);
}

static float4 codes(uint4 n) {
    return float4(n & 252) / 255.0;
}

static float4 floats(uint4 n) {
    return float4((n & 31) * 64);
}

static uint word(uint4 n) {
    return n.x * 0x9e3779b1u + n.y;
}

static uint4 of_a_word(uint n) {
    return uint4(n, n >> 8, n >> 16, n >> 24) & 255;
}

static uint4 of_a_texel(float4 texel, bool coded) {
    return coded ? uint4(round(texel * 255.0)) : uint4(texel);
}

static uint place(uint first, uint2 at) {
    return first + at.y * SIDE + at.x;
}

vertex float4 whole(uint number [[vertex_id]]) {
    float2 at = float2(uint2(number << 1, number) & 2);
    return float4(at * 2.0 - 1.0, 0.0, 1.0);
}

static uint4 found(uint2 at, constant Step &step, texture2d<float> texels, texture2d<uint> words,
                   texture2d_array<float> slices, texture2d_array<uint> word_slices,
                   const device uint *buffer) {
    uint2 there = at & step.last;
    switch (source) {
        case 1:
        case 2: return of_a_texel(texels.read(there), source == 1);
        case 3: return of_a_word(words.read(there).x);
        case 4:
        case 5: return of_a_texel(slices.read(there, step.slice, step.level), source == 4);
        case 6: return of_a_word(word_slices.read(there, step.slice, step.level).x);
        case 7: return of_a_word(buffer[place(step.first, at)]);
        default: return uint4(at.x, at.y, at.x ^ at.y, at.x + at.y);
    }
}

fragment Told drawn(float4 position [[position]], constant Step &step [[buffer(0)]],
                    const device uint *buffer [[buffer(1), function_constant(of_a_buffer)]],
                    device uint *kept [[buffer(2), function_constant(keeps)]],
                    texture2d<float> texels [[texture(0), function_constant(of_texels)]],
                    texture2d<uint> words [[texture(1), function_constant(of_words)]],
                    texture2d_array<float> slices [[texture(2), function_constant(of_slices)]],
                    texture2d_array<uint> word_slices
                        [[texture(3), function_constant(of_word_slices)]]) {
    uint2 at = uint2(position.xy);
    uint4 n = numbers(found(at, step, texels, words, slices, word_slices, buffer), step.salt);
    if (keeps) {
        kept[place(step.into, at)] = word(n);
    }
    return {codes(n), floats(n), word(n)};
}

kernel void moved(uint2 number [[thread_position_in_grid]], constant Step &step [[buffer(0)]],
                  const device uint *buffer [[buffer(1), function_constant(of_a_buffer)]],
                  device uint *into_buffer [[buffer(2), function_constant(to_a_buffer)]],
                  texture2d<float> texels [[texture(0), function_constant(of_texels)]],
                  texture2d<uint> words [[texture(1), function_constant(of_words)]],
                  texture2d_array<float> slices [[texture(2), function_constant(of_slices)]],
                  texture2d_array<uint> word_slices [[texture(3), function_constant(of_word_slices)]],
                  texture2d<float, access::write> into_texels
                      [[texture(4), function_constant(to_texels)]],
                  texture2d<uint, access::write> into_words
                      [[texture(5), function_constant(to_words)]],
                  texture2d_array<float, access::write> into_slices
                      [[texture(6), function_constant(to_slices)]],
                  texture2d_array<uint, access::write> into_word_slices
                      [[texture(7), function_constant(to_word_slices)]]) {
    uint2 at = step.origin + number;
    uint4 n = numbers(found(at, step, texels, words, slices, word_slices, buffer), step.salt);
    uint4 one = uint4(word(n), 0, 0, 0);
    switch (target) {
        case 1: into_texels.write(codes(n), at); break;
        case 2: into_texels.write(floats(n), at); break;
        case 3: into_words.write(one, at); break;
        case 4: into_slices.write(codes(n), at, step.into_slice, step.into_level); break;
        case 5: into_slices.write(floats(n), at, step.into_slice, step.into_level); break;
        case 6: into_word_slices.write(one, at, step.into_slice, step.into_level); break;
        case 7: into_buffer[place(step.into, at)] = word(n); break;
        default: break;
    }
}
