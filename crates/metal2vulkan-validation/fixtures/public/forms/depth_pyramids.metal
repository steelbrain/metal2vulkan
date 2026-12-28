// Owned fixture: a pyramid of depths whose levels are each drawn from another one, as the depths a
// draw writes, the level read a uniform's, so nothing in the function says which level a draw
// samples. Each depth is a code of 16 bits, and each code a sum of four samples' codes, each with a
// weight of its own, so a sample of another level or place leaves another code. Written for this
// repository; no third-party source. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct DepthStep {
    // One over the size of the level the draw renders, and where its samples lie from its pixel.
    float2 scale;
    float2 offset;
    // The four samples' distance from there, and the level they read.
    float2 spread;
    float level;
    uint word;
    // The code of a depth of one, and the depth between two codes.
    float codes;
    float code;
};

struct Depth {
    float depth [[depth(any)]];
};

static uint code_at(depth2d<float> pyramid, float2 at, float from, float codes) {
    constexpr sampler nearest(coord::normalized, address::clamp_to_edge, filter::nearest,
                              mip_filter::nearest);
    return uint(round(pyramid.sample(nearest, at, level(from)) * codes));
}

// The whole target, one triangle.
vertex float4 depth_pyramid_whole(uint vid [[vertex_id]]) {
    return float4(vid == 1u ? 3.0 : -1.0, vid == 2u ? 3.0 : -1.0, 0.0, 1.0);
}

// A code for each pixel.
fragment Depth depth_pyramid_fill(float4 position [[position]],
                                  constant DepthStep &step [[buffer(0)]]) {
    uint2 at = uint2(position.xy);
    uint code = (at.x * 1031u + at.y * 4099u + step.word) & 0xffffu;
    return {float(code) * step.code};
}

// Four samples of the level the uniform names.
fragment Depth depth_pyramid_step(float4 position [[position]],
                                  constant DepthStep &step [[buffer(0)]],
                                  depth2d<float> pyramid [[texture(0)]]) {
    float2 at = position.xy * step.scale + step.offset;
    float2 by = step.spread;
    uint a = code_at(pyramid, at - by, step.level, step.codes);
    uint b = code_at(pyramid, at + float2(by.x, -by.y), step.level, step.codes);
    uint c = code_at(pyramid, at + float2(-by.x, by.y), step.level, step.codes);
    uint d = code_at(pyramid, at + by, step.level, step.codes);
    uint code = (a + b * 3u + c * 5u + d * 7u + step.word) & 0xffffu;
    return {float(code) * step.code};
}

// A sample of a texture's first level and one of the level the uniform names of another.
fragment Depth depth_pyramid_pair(float4 position [[position]],
                                  constant DepthStep &step [[buffer(0)]],
                                  depth2d<float> beside [[texture(1)]],
                                  depth2d<float> pyramid [[texture(0)]]) {
    float2 at = position.xy * step.scale + step.offset - step.spread;
    uint a = code_at(beside, at, 0.0, step.codes);
    uint b = code_at(pyramid, at, step.level, step.codes);
    uint code = (a + b * 3u + step.word) & 0xffffu;
    return {float(code) * step.code};
}

// Keeps the pixels where the sample's code is even, and writes no depth: the stencil marks them.
fragment void depth_pyramid_mark(float4 position [[position]],
                                 constant DepthStep &step [[buffer(0)]],
                                 depth2d<float> pyramid [[texture(0)]]) {
    float2 at = position.xy * step.scale + step.offset;
    if ((code_at(pyramid, at, step.level, step.codes) & 1u) != 0u) {
        discard_fragment();
    }
}
