// Owned fixture: a draw that samples two textures, each through a sampler of another index, and
// draws whose depth lies in, before and past the range. Written for this repository; no
// third-party source.
#include <metal_stdlib>
using namespace metal;

struct Placed {
    float4 at [[position]];
};

// A triangle over the whole target, at the depth bound.
vertex Placed osb_vertex(uint v [[vertex_id]], constant float &depth [[buffer(0)]]) {
    return {float4(v == 1 ? 3.0 : -1.0, v == 2 ? 3.0 : -1.0, depth, 1.0)};
}

// The left half through texture 1 and sampler 3, the right through texture 4 and sampler 0.
fragment float4 osb_two(Placed in [[stage_in]], texture2d<float> left [[texture(1)]],
                        texture2d<float> right [[texture(4)]], sampler clamped [[sampler(3)]],
                        sampler repeated [[sampler(0)]]) {
    float2 at = (floor(in.at.xy) + 0.5) / 4.0 - 0.5;
    return in.at.x < 4.0 ? left.sample(clamped, at, level(0)) : right.sample(repeated, at, level(0));
}

fragment float4 osb_solid(Placed in [[stage_in]], constant float4 &color [[buffer(0)]]) {
    return color;
}
