// Owned fixture: samples whose level a gradient, a level or a level under a floor chooses, on the
// layered shapes: thread t samples at c[t].xyz, layer c[t].w, with the gradients gx[t] and gy[t].
// Every texel of a level of a layer of a face holds one colour, so an answer names the level, the
// layer and the face, and no texel choice. The sampler takes the nearest level. Loop-free.
#include <metal_stdlib>
using namespace metal;

constexpr sampler nearest_level(filter::nearest, mip_filter::nearest, address::clamp_to_edge);

kernel void msg_2d_array(texture2d_array<float> x [[texture(0)]], device const float4 *c [[buffer(0)]],
                         device const float4 *gx [[buffer(1)]], device const float4 *gy [[buffer(2)]],
                         device float4 *out [[buffer(3)]], uint t [[thread_position_in_grid]]) {
    uint layer = uint(c[t].w);
    out[3u * t] = x.sample(nearest_level, c[t].xy, layer, gradient2d(gx[t].xy, gy[t].xy));
    out[3u * t + 1u] = x.sample(nearest_level, c[t].xy, layer, level(gx[t].w));
    out[3u * t + 2u] = x.sample(nearest_level, c[t].xy, layer, gradient2d(gx[t].xy, gy[t].xy),
                                min_lod_clamp(1.0f));
}

kernel void msg_cube_array(texturecube_array<float> x [[texture(0)]],
                           device const float4 *c [[buffer(0)]], device const float4 *gx [[buffer(1)]],
                           device const float4 *gy [[buffer(2)]], device float4 *out [[buffer(3)]],
                           uint t [[thread_position_in_grid]]) {
    uint layer = uint(c[t].w);
    out[3u * t] = x.sample(nearest_level, c[t].xyz, layer, gradientcube(gx[t].xyz, gy[t].xyz));
    out[3u * t + 1u] = x.sample(nearest_level, c[t].xyz, layer, level(gx[t].w));
    out[3u * t + 2u] = x.sample(nearest_level, c[t].xyz, layer, gradientcube(gx[t].xyz, gy[t].xyz),
                                min_lod_clamp(1.0f));
}
