// Owned fixture: the kernels, the vertex function and the fragment functions of encoders drawn by lot,
// each of which makes 32-bit words of what one buffer or texture holds and what another held. A word
// is a buffer's, the texel of an `R32Uint` texture, or the four 8-bit codes of an `RGBA8Unorm` texel.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// Where a step reads and where it writes, a word's place or a texel's, and what it adds.
struct Step {
    uint from;
    uint into;
    uint salt;
    uint spare;
};

static uint turned(uint held, uint read, uint salt) { return held * 5u + read * 3u + salt; }
static uint2 texel(uint place) { return uint2(place & 15u, (place >> 4) & 15u); }

static uint read_of(device const uint *from, uint place) { return from[place & 255u]; }
static uint read_of(texture2d<float> from, uint place) {
    return pack_float_to_unorm4x8(from.read(texel(place)));
}
static uint read_of(texture2d<uint> from, uint place) { return from.read(texel(place)).x; }

kernel void words_to_words(device const uint *from [[buffer(0)]], device uint *into [[buffer(1)]],
                           constant Step &step [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
    uint n = at.y * 16u + at.x;
    into[step.into + n] = turned(into[step.into + n], read_of(from, step.from + n * 7u), step.salt + n);
}

kernel void codes_to_words(texture2d<float> from [[texture(0)]], device uint *into [[buffer(1)]],
                           constant Step &step [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
    uint n = at.y * 16u + at.x;
    into[step.into + n] = turned(into[step.into + n], read_of(from, step.from + n * 7u), step.salt + n);
}

kernel void whole_to_words(texture2d<uint> from [[texture(0)]], device uint *into [[buffer(1)]],
                           constant Step &step [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
    uint n = at.y * 16u + at.x;
    into[step.into + n] = turned(into[step.into + n], read_of(from, step.from + n * 7u), step.salt + n);
}

kernel void words_to_codes(device const uint *from [[buffer(0)]],
                           texture2d<float, access::write> into [[texture(1)]],
                           constant Step &step [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
    uint n = at.y * 16u + at.x;
    uint word = turned(n, read_of(from, step.from + n * 7u), step.salt);
    into.write(unpack_unorm4x8_to_float(word), texel(step.into) + at);
}

kernel void codes_to_codes(texture2d<float> from [[texture(0)]],
                           texture2d<float, access::write> into [[texture(1)]],
                           constant Step &step [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
    uint n = at.y * 16u + at.x;
    uint word = turned(n, read_of(from, step.from + n * 7u), step.salt);
    into.write(unpack_unorm4x8_to_float(word), texel(step.into) + at);
}

kernel void whole_to_codes(texture2d<uint> from [[texture(0)]],
                           texture2d<float, access::write> into [[texture(1)]],
                           constant Step &step [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
    uint n = at.y * 16u + at.x;
    uint word = turned(n, read_of(from, step.from + n * 7u), step.salt);
    into.write(unpack_unorm4x8_to_float(word), texel(step.into) + at);
}

kernel void words_to_whole(device const uint *from [[buffer(0)]],
                           texture2d<uint, access::write> into [[texture(1)]],
                           constant Step &step [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
    uint n = at.y * 16u + at.x;
    uint word = turned(n, read_of(from, step.from + n * 7u), step.salt);
    into.write(uint4(word), texel(step.into) + at);
}

kernel void codes_to_whole(texture2d<float> from [[texture(0)]],
                           texture2d<uint, access::write> into [[texture(1)]],
                           constant Step &step [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
    uint n = at.y * 16u + at.x;
    uint word = turned(n, read_of(from, step.from + n * 7u), step.salt);
    into.write(uint4(word), texel(step.into) + at);
}

kernel void whole_to_whole(texture2d<uint> from [[texture(0)]],
                           texture2d<uint, access::write> into [[texture(1)]],
                           constant Step &step [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
    uint n = at.y * 16u + at.x;
    uint word = turned(n, read_of(from, step.from + n * 7u), step.salt);
    into.write(uint4(word), texel(step.into) + at);
}

// The arguments of an indirect draw of one or two instances, and of a dispatch of one to four
// threadgroups behind them.
kernel void words_to_arguments(device const uint *from [[buffer(0)]], device uint *into [[buffer(1)]],
                               constant Step &step [[buffer(2)]]) {
    uint word = read_of(from, step.from);
    into[step.into] = 3u;
    into[step.into + 1u] = 1u + (word & 1u);
    into[step.into + 2u] = 0u;
    into[step.into + 3u] = 0u;
    into[step.into + 4u] = 1u + (word >> 1 & 3u);
    into[step.into + 5u] = 1u;
    into[step.into + 6u] = 1u;
}

struct Corner {
    float4 at [[position]];
    uint word [[flat]];
};

vertex Corner corner_of_words(uint vertex_at [[vertex_id]], uint instance [[instance_id]],
                              device const uint *from [[buffer(0)]],
                              constant Step &step [[buffer(1)]]) {
    Corner corner;
    corner.at = float4(vertex_at == 1u ? 3.0f : -1.0f, vertex_at == 2u ? 3.0f : -1.0f, 0.0f, 1.0f);
    corner.word = read_of(from, step.into + instance) * 3u + instance;
    return corner;
}

static uint place_of(Corner corner) { return uint(corner.at.y) * 16u + uint(corner.at.x); }

fragment float4 codes_of_words(Corner corner [[stage_in]], device const uint *from [[buffer(0)]],
                               constant Step &step [[buffer(1)]]) {
    uint n = place_of(corner);
    return unpack_unorm4x8_to_float(turned(corner.word, read_of(from, step.from + n * 7u), step.salt + n));
}

fragment float4 codes_of_codes(Corner corner [[stage_in]], texture2d<float> from [[texture(0)]],
                               constant Step &step [[buffer(1)]]) {
    uint n = place_of(corner);
    return unpack_unorm4x8_to_float(turned(corner.word, read_of(from, step.from + n * 7u), step.salt + n));
}

fragment float4 codes_of_whole(Corner corner [[stage_in]], texture2d<uint> from [[texture(0)]],
                               constant Step &step [[buffer(1)]]) {
    uint n = place_of(corner);
    return unpack_unorm4x8_to_float(turned(corner.word, read_of(from, step.from + n * 7u), step.salt + n));
}

fragment uint whole_of_words(Corner corner [[stage_in]], device const uint *from [[buffer(0)]],
                             constant Step &step [[buffer(1)]]) {
    uint n = place_of(corner);
    return turned(corner.word, read_of(from, step.from + n * 7u), step.salt + n);
}

fragment uint whole_of_codes(Corner corner [[stage_in]], texture2d<float> from [[texture(0)]],
                             constant Step &step [[buffer(1)]]) {
    uint n = place_of(corner);
    return turned(corner.word, read_of(from, step.from + n * 7u), step.salt + n);
}

fragment uint whole_of_whole(Corner corner [[stage_in]], texture2d<uint> from [[texture(0)]],
                             constant Step &step [[buffer(1)]]) {
    uint n = place_of(corner);
    return turned(corner.word, read_of(from, step.from + n * 7u), step.salt + n);
}

// The two that also store a word a pixel.
fragment float4 codes_and_stores(Corner corner [[stage_in]], device const uint *from [[buffer(0)]],
                                 constant Step &step [[buffer(1)]], device uint *into [[buffer(2)]]) {
    uint n = place_of(corner);
    uint word = turned(corner.word, read_of(from, step.from + n * 7u), step.salt + n);
    into[n] = into[n] * 9u + word;
    return unpack_unorm4x8_to_float(word);
}

fragment uint whole_and_stores(Corner corner [[stage_in]], device const uint *from [[buffer(0)]],
                               constant Step &step [[buffer(1)]], device uint *into [[buffer(2)]]) {
    uint n = place_of(corner);
    uint word = turned(corner.word, read_of(from, step.from + n * 7u), step.salt + n);
    into[n] = into[n] * 9u + word;
    return word;
}
