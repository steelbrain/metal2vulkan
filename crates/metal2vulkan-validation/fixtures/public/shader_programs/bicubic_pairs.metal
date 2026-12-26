// Owned fixture: samples of a 4:2:2 texture through bicubic samplers. Each thread takes one point.
// Read by the conformance suite's `bicubic_samples` family. Written for this repository; no
// third-party source.
#include <metal_stdlib>
using namespace metal;

constexpr sampler edge(filter::bicubic, address::clamp_to_edge);
constexpr sampler around(filter::bicubic, address::repeat);

// The texture under two address modes.
kernel void bp_sampled(texture2d<float> plane [[texture(0)]],
                       device const float2 *points [[buffer(0)]], device float4 *out [[buffer(1)]],
                       uint at [[thread_position_in_grid]]) {
    out[2 * at] = plane.sample(edge, points[at]);
    out[2 * at + 1] = plane.sample(around, points[at]);
}
