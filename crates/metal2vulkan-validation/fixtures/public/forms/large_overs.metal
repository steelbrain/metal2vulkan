// Owned fixture: texels written to a buffer's rows or to the texture over them, and the count of
// the texels that are not the ones written and a sum of their words, read from either. `how` holds
// the texels between two rows' starts, what the texels hold (0: a gradient, one step of each
// channel in 64 texels; 1: one colour; 2: noise) and the texels' seed. Each kernel's buffers lie at
// the indices from 0 up, with none between that it does not use.
#include <metal_stdlib>
using namespace metal;

static uchar4 texel_at(uint2 at, uint4 how) {
    if (how.y == 1u) {
        return uchar4(how.z, how.z ^ 0x40u, how.z ^ 0x20u, 255u);
    }
    if (how.y == 2u) {
        uint noise = (at.x * 0x9E3779B1u) ^ (at.y * 0x85EBCA77u) ^ (how.z * 0xC2B2AE3Du);
        noise = (noise ^ (noise >> 15)) * 0x2C1B3C6Du;
        noise ^= noise >> 12;
        return as_type<uchar4>(noise);
    }
    return uchar4(at.x / 64u + how.z, at.y / 64u + how.z, (at.x + at.y) / 64u + how.z, 255u);
}

kernel void rows_written(constant uint4 &how [[buffer(0)]],
                         device uchar4 *rows [[buffer(1)]],
                         uint2 at [[thread_position_in_grid]]) {
    rows[at.y * how.x + at.x] = texel_at(at, how);
}

kernel void texels_written(texture2d<float, access::write> texels [[texture(0)]],
                           constant uint4 &how [[buffer(0)]],
                           uint2 at [[thread_position_in_grid]]) {
    texels.write(float4(texel_at(at, how)) / 255.0f, at);
}

// Counts a texel that is not the one written in the first word, and adds a word of the texel and its
// place to the second, a sum no order of the threads changes.
static void tallied(uchar4 texel, uint2 at, uint4 how, device atomic_uint *tally) {
    if (any(texel != texel_at(at, how))) {
        atomic_fetch_add_explicit(&tally[0], 1u, memory_order_relaxed);
    }
    uint word = as_type<uint>(texel) ^ (at.x * 0x9E3779B1u) ^ (at.y * 0x85EBCA77u);
    word = (word ^ (word >> 15)) * 0x2C1B3C6Du;
    atomic_fetch_add_explicit(&tally[1], word ^ (word >> 13), memory_order_relaxed);
}

kernel void rows_counted(constant uint4 &how [[buffer(0)]],
                         device atomic_uint *tally [[buffer(1)]],
                         device const uchar4 *rows [[buffer(2)]],
                         uint2 at [[thread_position_in_grid]]) {
    tallied(rows[at.y * how.x + at.x], at, how, tally);
}

kernel void texels_counted(texture2d<float, access::read> texels [[texture(0)]],
                           constant uint4 &how [[buffer(0)]],
                           device atomic_uint *tally [[buffer(1)]],
                           uint2 at [[thread_position_in_grid]]) {
    tallied(uchar4(round(texels.read(at) * 255.0f)), at, how, tally);
}
