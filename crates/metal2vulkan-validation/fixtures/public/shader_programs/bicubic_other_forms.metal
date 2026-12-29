// Owned fixture: samples through a bicubic sampler in forms a program seldom asks for: of a 3D
// texture, with a texel offset the thread computes, and of a texture at a computed place of an
// array an argument buffer holds, whose structure the function copies whole. Each thread takes one point. Read by the conformance
// suite's `bicubic_samples` family. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

constexpr sampler edge(filter::bicubic, address::clamp_to_edge);

kernel void bo_volume(texture3d<float> volume [[texture(0)]],
                      device const float2 *points [[buffer(0)]], device float4 *out [[buffer(1)]],
                      uint at [[thread_position_in_grid]]) {
    out[at] = volume.sample(edge, float3(points[at], 0.5f));
}

kernel void bo_offset(texture2d<float> plane [[texture(0)]],
                      device const float2 *points [[buffer(0)]], device float4 *out [[buffer(1)]],
                      uint at [[thread_position_in_grid]]) {
    out[at] = plane.sample(edge, points[at], int2(int(at % 4) - 1, int(at / 4) - 1));
}

struct Held {
    array<texture2d<float>, 2> planes [[id(0)]];
};

kernel void bo_loaded(constant Held &held [[buffer(2)]], device const float2 *points [[buffer(0)]],
                      device float4 *out [[buffer(1)]], uint at [[thread_position_in_grid]]) {
    Held own = held;
    out[at] = own.planes[at % 2].sample(edge, points[at]);
}
