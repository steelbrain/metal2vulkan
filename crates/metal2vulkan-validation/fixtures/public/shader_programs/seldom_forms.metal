// Owned fixture: a texel read, a bicubic sample, one of a second colour, and the level of detail of a texture and a sampler
// chosen by words. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

kernel void sf_texels(texture2d<float> source [[texture(0)]], device float4 *out [[buffer(0)]],
                      uint i [[thread_position_in_grid]]) {
    out[i] = source.read(uint2(i & 3, i >> 2 & 3));
}

kernel void sf_bicubic(texture2d<float> source [[texture(0)]], device float4 *out [[buffer(0)]],
                       uint i [[thread_position_in_grid]]) {
    constexpr sampler cubic(filter::bicubic, address::clamp_to_edge, coord::pixel);
    out[i] = source.sample(cubic, float2(i & 3, i >> 2 & 3) + 0.5f);
}

struct Drawn {
    float4 position [[position]];
};

vertex Drawn sf_covers(uint vertex_index [[vertex_id]]) {
    Drawn out;
    out.position = float4(float(vertex_index & 1) * 4 - 1, float(vertex_index >> 1) * 4 - 1, 0, 1);
    return out;
}

fragment float4 sf_level(Drawn in [[stage_in]], array<texture2d<float>, 96> of [[texture(0)]],
                         array<sampler, 2> by [[sampler(0)]],
                         constant uint2 &pick [[buffer(0)]]) {
    const float2 at = in.position.xy / 16;
    const texture2d<float> source = of[min(pick.x, 95u)];
    const sampler state = by[pick.y & 1];
    return float4(source.calculate_unclamped_lod(state, at),
                  source.calculate_clamped_lod(state, at), 0, 1);
}

struct Two {
    float4 plain [[color(0)]];
    float4 smooth [[color(1)]];
};

// The second colour is a bicubic sample.
fragment Two sf_two(Drawn in [[stage_in]], texture2d<float> source [[texture(0)]]) {
    constexpr sampler cubic(filter::bicubic, address::clamp_to_edge, coord::normalized);
    Two out;
    out.plain = float4(in.position.xy, 1, 0);
    out.smooth = source.sample(cubic, in.position.xy / 8);
    return out;
}
