// Owned fixture (written for this repository): a depth texture read through a `texture2d<float>`
// slot, beside the same texture's `depth2d` read and comparison. Each kernel samples slot 0
// through the runtime sampler at slot 0 at lane `i`'s normalized coordinate and writes one
// `float4`: the texture2d sample, its gather of green and of alpha, the depth2d sample in red
// (green, blue and alpha 0), and the depth2d comparison against 0.5 in red.
#include <metal_stdlib>
using namespace metal;

kernel void dvw_sample(texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]],
                       device float4 *out [[buffer(0)]], device const float2 *uv [[buffer(1)]],
                       uint i [[thread_position_in_grid]])
{
    out[i] = t.sample(s, uv[i]);
}

kernel void dvw_gather_green(texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]],
                             device float4 *out [[buffer(0)]], device const float2 *uv [[buffer(1)]],
                             uint i [[thread_position_in_grid]])
{
    out[i] = t.gather(s, uv[i], int2(0), component::y);
}

kernel void dvw_gather_alpha(texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]],
                             device float4 *out [[buffer(0)]], device const float2 *uv [[buffer(1)]],
                             uint i [[thread_position_in_grid]])
{
    out[i] = t.gather(s, uv[i], int2(0), component::w);
}

kernel void dvw_depth(depth2d<float> t [[texture(0)]], sampler s [[sampler(0)]],
                      device float4 *out [[buffer(0)]], device const float2 *uv [[buffer(1)]],
                      uint i [[thread_position_in_grid]])
{
    out[i] = float4(t.sample(s, uv[i]), 0.0f, 0.0f, 0.0f);
}

kernel void dvw_compare(depth2d<float> t [[texture(0)]], sampler s [[sampler(0)]],
                        device float4 *out [[buffer(0)]], device const float2 *uv [[buffer(1)]],
                        uint i [[thread_position_in_grid]])
{
    out[i] = float4(t.sample_compare(s, uv[i], 0.5f), 0.0f, 0.0f, 0.0f);
}
