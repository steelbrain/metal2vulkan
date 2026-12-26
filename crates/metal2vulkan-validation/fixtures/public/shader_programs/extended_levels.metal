// A texture sampled between two of its levels, through a sampler the shader states.
#include <metal_stdlib>
using namespace metal;

constexpr sampler between(filter::linear, mip_filter::linear, address::clamp_to_edge);

// A quarter of a level further for each thread.
kernel void el_between(texture2d<float> from [[texture(0)]], constant float2 *at [[buffer(0)]],
                       device float4 *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    out[i] = from.sample(between, at[i], level(0.25f * i));
}
