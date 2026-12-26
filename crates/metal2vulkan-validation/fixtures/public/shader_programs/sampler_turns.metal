// A texture sampled through whichever sampler is bound, by a kernel and by a fragment function.
#include <metal_stdlib>
using namespace metal;

kernel void st_kernel(texture2d<float> from [[texture(0)]], sampler with [[sampler(0)]],
                      constant float2 *at [[buffer(0)]], device float4 *out [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    out[i] = from.sample(with, at[i], level(0));
}

struct Placed {
    float4 at [[position]];
};

vertex Placed st_vertex(uint v [[vertex_id]]) {
    return {float4(v == 1 ? 3.0 : -1.0, v == 2 ? 3.0 : -1.0, 0, 1)};
}

fragment float4 st_fragment(Placed in [[stage_in]], texture2d<float> from [[texture(0)]],
                            sampler with [[sampler(0)]], constant float2 *at [[buffer(0)]]) {
    return from.sample(with, at[uint(in.at.x)], level(0));
}
