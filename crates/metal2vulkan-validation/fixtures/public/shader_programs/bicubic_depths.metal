// A depth texture sampled through constexpr bicubic samplers, one thread a point: clamped to the
// edge, repeated, with a white and with an opaque black border.
#include <metal_stdlib>
using namespace metal;

kernel void bd_points(depth2d<float> from [[texture(0)]], device const float2 *at [[buffer(0)]],
                      device float4 *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    constexpr sampler edge(filter::bicubic, address::clamp_to_edge);
    constexpr sampler repeated(filter::bicubic, address::repeat);
    constexpr sampler white(filter::bicubic, address::clamp_to_border, border_color::opaque_white);
    constexpr sampler black(filter::bicubic, address::clamp_to_border, border_color::opaque_black);
    out[i] = float4(from.sample(edge, at[i]), from.sample(repeated, at[i]),
                    from.sample(white, at[i]), from.sample(black, at[i]));
}
