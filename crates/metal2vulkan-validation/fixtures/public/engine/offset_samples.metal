// Owned fixture: samples a texel offset moves, through whichever sampler is bound, each to the
// nearest 1/32. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

constant uint MOVES = 6;

// Every answer is some 32nds; what a device's filter is off by is less than half of one.
template <typename T>
static float4 near(vec<T, 4> seen) {
    return rint(float4(seen) * 32.0) / 32.0;
}

template <typename T>
static void moved(texture2d<T> from, sampler with, float2 at, float lod, thread float4 *seen) {
    seen[0] = near(from.sample(with, at, level(lod)));
    seen[1] = near(from.sample(with, at, level(lod), int2(2, 0)));
    seen[2] = near(from.sample(with, at, level(lod), int2(-1, 1)));
    seen[3] = near(from.sample(with, at, level(lod), int2(0, -2)));
    seen[4] = near(from.sample(with, at, level(lod), int2(7, -8)));
    seen[5] = near(from.sample(with, at, level(lod), int2(-8, 7)));
}

kernel void os_float(texture2d<float> from [[texture(0)]], sampler with [[sampler(0)]],
                     constant float2 *at [[buffer(0)]], device float4 *out [[buffer(1)]],
                     constant float &lod [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    float4 seen[MOVES];
    moved(from, with, at[i], lod, seen);
    for (uint n = 0; n < MOVES; n++) {
        out[i * MOVES + n] = seen[n];
    }
}

kernel void os_half(texture2d<half> from [[texture(0)]], sampler with [[sampler(0)]],
                    constant float2 *at [[buffer(0)]], device float4 *out [[buffer(1)]],
                    constant float &lod [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    float4 seen[MOVES];
    moved(from, with, at[i], lod, seen);
    for (uint n = 0; n < MOVES; n++) {
        out[i * MOVES + n] = seen[n];
    }
}

struct Placed {
    float4 at [[position]];
};

vertex Placed os_vertex(uint v [[vertex_id]]) {
    return {float4(v == 1 ? 3.0 : -1.0, v == 2 ? 3.0 : -1.0, 0.0, 1.0)};
}

// A pixel's column picks the place, its row the move.
fragment float4 os_fragment(Placed in [[stage_in]], texture2d<float> from [[texture(0)]],
                            sampler with [[sampler(0)]], constant float2 *at [[buffer(0)]],
                            constant float &lod [[buffer(2)]]) {
    float4 seen[MOVES];
    moved(from, with, at[uint(in.at.x)], lod, seen);
    return seen[uint(in.at.y) % MOVES];
}
