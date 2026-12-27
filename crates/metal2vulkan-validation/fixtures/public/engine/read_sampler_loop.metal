// Owned fixture: loops whose condition reads a texture, whose body reads one too and which store as
// they go, so that Metal's compiler, which tests the condition before the loop and again at each
// turn's end, passes the body's read a sampler that is one of the two tests' own (a PHI of read
// samplers): of a texture buffer, and of a depth texture behind a 2D one. No loop is of more than seven
// turns, by its condition's own mask. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// Eight elements, each naming the next one (its first number) and a value (its second): what a walk
// of element `p` adds up, and each sum on the way.
kernel void read_sampler_list(texture_buffer<uint> list [[texture(0)]],
                              device uint *out [[buffer(0)]],
                              uint p [[thread_position_in_grid]]) {
    uint sum = p;
    for (uint k = 0u; k < (list.read((sum + k) & 7u).x & 7u); ++k) {
        sum = sum * 3u + list.read((sum + 2u * k) & 7u).y;
        out[8u + (p & 7u) * 8u + k] = sum;
    }
    out[p & 7u] = sum;
}

// The same of the eight by eight texels of a 2D texture, whose loops' bodies read a depth texture.
kernel void read_sampler_row(texture2d<uint> words [[texture(0)]],
                             depth2d<float> depths [[texture(1)]],
                             device float *out [[buffer(0)]],
                             uint p [[thread_position_in_grid]]) {
    float sum = 0.0;
    for (uint x = 0u; x < (words.read(uint2((p + x) & 7u, p & 7u)).x & 7u); ++x) {
        sum = sum * 0.5 + depths.read(uint2(7u - (x & 7u), p & 7u));
        out[8u + (p & 7u) * 8u + x] = sum;
    }
    out[p & 7u] = sum;
}
