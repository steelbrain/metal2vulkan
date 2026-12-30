// Owned fixture: kernels that reach a texture over a buffer and the buffer's own words through one
// argument buffer. Read by the conformance suite's `words_beside_texels` family. Written for this
// repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// The words from one row of the texture to the next: 64 texels, and 20 words between two rows.
constant uint PITCH = 84;

struct Both {
    texture2d<uint, access::read_write> image;
    device uint *words;
};

static uint left_at(uint2 at) {
    return 0x01000000u + at.y * PITCH + at.x;
}

// A thread reads a texel of an even row, which nothing writes, and writes the word below it.
kernel void wbt_reads(constant Both &both [[buffer(0)]], uint2 at [[thread_position_in_grid]]) {
    uint2 above = uint2(at.x, 2 * at.y), below = above + uint2(0, 1);
    both.words[below.y * PITCH + below.x] = left_at(below) ^ both.image.read(above).x;
}

// A thread writes a word of an odd row, and reaches no texture.
kernel void wbt_words(constant Both &both [[buffer(0)]], uint2 at [[thread_position_in_grid]]) {
    uint2 below = uint2(at.x, 2 * at.y + 1);
    both.words[below.y * PITCH + below.x] = left_at(below);
}

// A thread writes one element, as a texel or as a word, by what its place says.
kernel void wbt_either(constant Both &both [[buffer(0)]], uint2 at [[thread_position_in_grid]]) {
    if ((at.x * 7 + at.y * 13) % 5 == 0) {
        both.image.write(uint4(left_at(at)), at);
    } else {
        both.words[at.y * PITCH + at.x] = left_at(at);
    }
}
