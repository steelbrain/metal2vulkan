// Owned fixture (written for this repository): float atomics of a fragment function over quads a
// triangle covers in part, so each such quad runs its uncovered pixels as helpers, whose atomics
// have no effect on memory (MSL 4.1 section 6.11.1). Each function runs its atomics first and then
// takes a derivative, so the helpers still have work to do when the atomics run.
// - `ffa_cells` draws a small triangle in each 8 by 8 cell of a 64 by 64 target, whose edges cross
//   quads.
// - `ffa_both` adds 1 to word 0 and subtracts 1 from word 1. `ffa_after_discard` discards every
//   third pixel and then does the same. `ffa_kernel` adds 1 to word 0 a thread.
// - Each fragment function writes (dfdx x, dfdy y, 0, 1) of its place in pixels: (1, 1, 0, 1), but
//   for the interpolation's rounding.
// The words' values are small integers, exact in a float whatever the order of the atomics.
// Loop-free.
#include <metal_stdlib>
using namespace metal;

struct FfaVertex {
    float4 position [[position]];
    float2 at;
};

// Small triangles, one in each 8 by 8 cell of a 64 by 64 target (vertex 3k + c is corner c of
// cell k).
vertex FfaVertex ffa_cells(uint id [[vertex_id]]) {
    uint cell = id / 3u;
    float2 corners[3] = {float2(1.3f, 0.7f), float2(6.6f, 1.9f), float2(2.1f, 6.8f)};
    float2 at = float2(float(cell % 8u), float(cell / 8u)) * 8.0f + corners[id % 3u];
    FfaVertex out;
    out.position = float4(at.x / 32.0f - 1.0f, 1.0f - at.y / 32.0f, 0.0f, 1.0f);
    out.at = at;
    return out;
}

static float4 ffa_texel(float2 at) {
    return float4(dfdx(at.x), dfdy(at.y), 0.0f, 1.0f);
}

fragment float4 ffa_both(FfaVertex in [[stage_in]], device atomic_float *words [[buffer(0)]]) {
    atomic_fetch_add_explicit(&words[0], 1.0f, memory_order_relaxed);
    atomic_fetch_sub_explicit(&words[1], 1.0f, memory_order_relaxed);
    return ffa_texel(in.at);
}

fragment float4 ffa_after_discard(FfaVertex in [[stage_in]],
                                  device atomic_float *words [[buffer(0)]]) {
    uint2 p = uint2(in.position.xy);
    if ((p.x + p.y) % 3u == 0u) {
        discard_fragment();
    }
    atomic_fetch_add_explicit(&words[0], 1.0f, memory_order_relaxed);
    atomic_fetch_sub_explicit(&words[1], 1.0f, memory_order_relaxed);
    return ffa_texel(in.at);
}

kernel void ffa_kernel(device atomic_float *words [[buffer(0)]]) {
    atomic_fetch_add_explicit(&words[0], 1.0f, memory_order_relaxed);
}
