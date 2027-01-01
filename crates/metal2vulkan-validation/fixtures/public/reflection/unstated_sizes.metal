// Owned fixture: buffers and threadgroup memory whose nodes leave out the size of their type, its
// alignment or both, as Apple's OpenGL front end leaves both out of a uniform block's. It names a
// block's type `uchar` and states its length alone, `air.buffer_size`. Metal's compiler states both
// of each argument here, so the lines below take them out. Written for this repository; no
// third-party source. Loop-free.
//
// air-unstated: block size align
// air-unstated: block_sized align
// air-unstated: block_aligned size
// air-unstated: words size align
// air-unstated: words_sized align
// air-unstated: words_aligned size
// air-unstated: held size align
// air-unstated: held_sized align
// air-unstated: held_aligned size
// air-unstated: drawn size align
// air-unstated: shown size align
#include <metal_stdlib>
using namespace metal;

kernel void us_blocks(constant uchar (&block [[buffer(0)]])[272],
                      constant uchar (&block_sized [[buffer(1)]])[272],
                      constant uchar (&block_aligned [[buffer(2)]])[272],
                      constant uchar (&block_stated [[buffer(3)]])[272],
                      device uchar *out [[buffer(4)]],
                      uint i [[thread_position_in_grid]]) {
    out[i] = block[i] + block_sized[i] + block_aligned[i] + block_stated[i];
}

kernel void us_words(device float4 *words [[buffer(0)]],
                     device float4 *words_sized [[buffer(1)]],
                     device float4 *words_aligned [[buffer(2)]],
                     device float4 *words_stated [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
    words[i] = words_sized[i] + words_aligned[i] + words_stated[i];
}

kernel void us_held(threadgroup float4 *held [[threadgroup(0)]],
                    threadgroup float4 *held_sized [[threadgroup(1)]],
                    threadgroup float4 *held_aligned [[threadgroup(2)]],
                    threadgroup float4 *held_stated [[threadgroup(3)]],
                    device float4 *sums [[buffer(0)]],
                    uint i [[thread_position_in_grid]],
                    uint local [[thread_index_in_threadgroup]]) {
    held[local] = held_sized[local] = held_aligned[local] = held_stated[local] = sums[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sums[i] = held[local] + held_sized[local] + held_aligned[local] + held_stated[local];
}

// The two stages of a program that share a uniform block.
struct Passed {
    float4 position [[position]];
    float4 tint;
};

vertex Passed us_vertex(constant uchar (&drawn [[buffer(0)]])[272], uint i [[vertex_id]]) {
    Passed out;
    out.position = float4(float(i & 1) * 4 - 1, float(i >> 1) * 4 - 1, 0, 1);
    out.tint = float4(drawn[i]) / 255;
    return out;
}

fragment float4 us_fragment(Passed in [[stage_in]], constant uchar (&shown [[buffer(0)]])[272]) {
    return in.tint * float(shown[uint(in.position.x) & 255]);
}
