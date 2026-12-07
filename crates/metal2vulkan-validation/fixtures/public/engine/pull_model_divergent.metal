// Owned fixture: pull-model interpolation where some of the quad's invocations have left. The odd
// columns of a full-screen draw read a `float4` perspective interpolant past an early return the
// even columns take, so every quad of the draw has two invocations that read and two that left:
// at the constant offset (0.25, 0.75) and at the constant sample 2, which the translator makes at
// the function's entry and holds (`FragmentStrategy::Hoisted`), and at the run-time sample index
// `x + y` of the pixel, for which it reads the interpolant at every sample of the pipeline at the
// entry and takes element `(x + y) & (n - 1)` past the return (`FragmentStrategy::AtEverySample`).
// Each read's x and y are scaled by 64 and rounded, a step of 1/16 pixel on a 4 x 4 target over
// which the read lanes run from 0 to 1, and packed as `64 * x + y`: a read at its place gives a
// whole number, and a read at another place or pixel moves it by at least one step.
// Written for this repository; no third-party source.
// Loop-free.
#include <metal_stdlib>
using namespace metal;

struct PmdIn {
    float4 position [[position]];
    interpolant<float4, interpolation::perspective> p;
};

// `v`'s x and y at 1/64, rounded, packed as `64 * x + y`.
static float packed(float4 v) {
    float2 q = rint(v.xy * 64.0f);
    return q.x * 64.0f + q.y;
}

fragment float4 pmd_branch_reads(PmdIn in [[stage_in]]) {
    uint2 pixel = uint2(in.position.xy);
    if ((pixel.x & 1) == 0) {
        return float4(0.0f);
    }
    return float4(packed(in.p.interpolate_at_offset(float2(0.25f, 0.75f))),
                  packed(in.p.interpolate_at_sample(2)),
                  packed(in.p.interpolate_at_sample(pixel.x + pixel.y)), 1.0f);
}
