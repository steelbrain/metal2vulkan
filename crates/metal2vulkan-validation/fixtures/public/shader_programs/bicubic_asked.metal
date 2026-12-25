// Owned fixture: samples and gathers through bicubic samplers in the forms no probe of ours asked
// Metal: `mirrored_repeat` over a 1D texture, beside a texel offset on the mirrored axis and in a
// gather, and a texture an argument buffer holds. Each thread takes one point. Read by the
// conformance suite's `bicubic_samples` family. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

constexpr sampler edge(filter::bicubic, address::clamp_to_edge);
constexpr sampler mirrored(filter::bicubic, address::mirrored_repeat);

kernel void ba_line(texture1d<float> line [[texture(0)]],
                    device const float2 *points [[buffer(0)]], device float4 *out [[buffer(1)]],
                    uint at [[thread_position_in_grid]]) {
    out[at] = line.sample(mirrored, points[at].x);
}

kernel void ba_offset(texture2d<float> plane [[texture(0)]],
                      device const float2 *points [[buffer(0)]], device float4 *out [[buffer(1)]],
                      uint at [[thread_position_in_grid]]) {
    out[at] = plane.sample(mirrored, points[at], int2(1, 0));
}

kernel void ba_gather(texture2d<float> plane [[texture(0)]],
                      device const float2 *points [[buffer(0)]], device float4 *out [[buffer(1)]],
                      uint at [[thread_position_in_grid]]) {
    out[at] = plane.gather(mirrored, points[at]);
}

struct Held {
    texture2d<float> plane [[id(0)]];
};

kernel void ba_held(device const Held &held [[buffer(2)]],
                    device const float2 *points [[buffer(0)]], device float4 *out [[buffer(1)]],
                    uint at [[thread_position_in_grid]]) {
    out[at] = held.plane.sample(edge, points[at]);
}
