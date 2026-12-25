// Owned fixture: levels of detail a kernel asks of depth textures, through samplers with a bias and
// of every shape of texture.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

kernel void level_of_a_depth_texture(depth2d<float> image [[texture(0)]], sampler s [[sampler(0)]],
                                     device float *out [[buffer(0)]],
                                     uint t [[thread_position_in_grid]]) {
    out[2 * t] = image.calculate_clamped_lod(s, float2(t, t) / 8.0f);
    out[2 * t + 1] = image.calculate_unclamped_lod(s, float2(t, t) / 8.0f);
}

kernel void level_through_a_biased_sampler(texture2d<float> image [[texture(0)]],
                                           device float *out [[buffer(0)]],
                                           uint t [[thread_position_in_grid]]) {
    constexpr sampler s(filter::linear, mip_filter::linear, bias(1.0f));
    out[2 * t] = image.calculate_clamped_lod(s, float2(t, t) / 8.0f);
    out[2 * t + 1] = image.calculate_unclamped_lod(s, float2(t, t) / 8.0f);
}

template <typename T, typename C>
static float4 levels(T image, C where) {
    constexpr sampler clamped(filter::linear, mip_filter::linear, lod_clamp(1.5f, 3.0f));
    constexpr sampler biased(filter::linear, mip_filter::linear, lod_clamp(1.5f, 3.0f), bias(1.0f));
    return float4(image.calculate_clamped_lod(clamped, where), image.calculate_unclamped_lod(clamped, where),
                  image.calculate_clamped_lod(biased, where), image.calculate_unclamped_lod(biased, where));
}

// An integer texture takes no linear filter.
template <typename T, typename C>
static float4 integer_levels(T image, C where) {
    constexpr sampler clamped(filter::nearest, mip_filter::nearest, lod_clamp(1.0f, 3.0f));
    constexpr sampler biased(filter::nearest, mip_filter::nearest, lod_clamp(1.0f, 3.0f), bias(1.0f));
    return float4(image.calculate_clamped_lod(clamped, where), image.calculate_unclamped_lod(clamped, where),
                  image.calculate_clamped_lod(biased, where), image.calculate_unclamped_lod(biased, where));
}

kernel void levels_of_every_shape(depth2d<float> a [[texture(0)]], depth2d_array<float> b [[texture(1)]],
                                  depthcube<float> c [[texture(2)]], depthcube_array<float> d [[texture(3)]],
                                  texturecube_array<float> e [[texture(4)]], texture2d<int> f [[texture(5)]],
                                  texture2d_array<uint> g [[texture(6)]], device float4 *out [[buffer(0)]]) {
    out[0] = levels(a, float2(0.5f));
    out[1] = levels(b, float2(0.5f));
    out[2] = levels(c, float3(1.0f, 0.0f, 0.0f));
    out[3] = levels(d, float3(1.0f, 0.0f, 0.0f));
    out[4] = levels(e, float3(1.0f, 0.0f, 0.0f));
    out[5] = integer_levels(f, float2(0.5f));
    out[6] = integer_levels(g, float2(0.5f));
}
