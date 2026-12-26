// Owned fixture: a pyramid of unsigned integers whose levels are each drawn from another one, the
// level read a uniform's, so nothing in the function says which level a draw samples. Each texel is
// a sum of four samples of the level, each with a weight of its own, so a sample of another level
// or place leaves another word. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct PyramidStep {
    // One over the size of the level the draw renders, and where its samples lie from its pixel.
    float2 scale;
    float2 offset;
    // The four samples' distance from there, and the level they read.
    float2 spread;
    float level;
    uint word;
};

// The whole target, one triangle.
vertex float4 pyramid_whole(uint vid [[vertex_id]]) {
    return float4(vid == 1u ? 3.0 : -1.0, vid == 2u ? 3.0 : -1.0, 0.0, 1.0);
}

// A word for each pixel.
fragment uint pyramid_fill(float4 position [[position]],
                           constant PyramidStep &step [[buffer(0)]]) {
    uint2 at = uint2(position.xy);
    return at.x * 7u + at.y * 131u + step.word;
}

// Four samples of the level the uniform names.
fragment uint pyramid_step(float4 position [[position]],
                           constant PyramidStep &step [[buffer(0)]],
                           texture2d<uint> pyramid [[texture(0)]]) {
    constexpr sampler nearest(coord::normalized, address::clamp_to_edge, filter::nearest,
                              mip_filter::nearest);
    float2 at = position.xy * step.scale + step.offset;
    float2 by = step.spread;
    uint a = pyramid.sample(nearest, at - by, level(step.level)).x;
    uint b = pyramid.sample(nearest, at + float2(by.x, -by.y), level(step.level)).x;
    uint c = pyramid.sample(nearest, at + float2(-by.x, by.y), level(step.level)).x;
    uint d = pyramid.sample(nearest, at + by, level(step.level)).x;
    return a + b * 3u + c * 5u + d * 7u + step.word;
}
