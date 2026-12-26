// Owned fixture: samples whose texel offset a word gives in part, of a texture's levels and of a
// ten-bit plane, through samplers the source states. Read by the conformance suite's `quiet_words`
// family. Written for this repository.
#include <metal_stdlib>
using namespace metal;

constexpr sampler nearest_levels(filter::nearest, mip_filter::nearest, address::clamp_to_edge);

// Texel centres of a level 0 of 16 by 16, a word's offset on one axis and the source's on the other.
kernel void sa_offsets(texture2d<float> t [[texture(0)]], device float4 *out [[buffer(0)]],
                       constant int *words [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    const float2 at = (float2(i & 3, i >> 2) * 4 + 1.5f) / 16;
    int2 offset = int2(words[i], 3);
    offset = (offset ^ int2(0, 1)) - int2(0, 4);
    out[4 * i] = t.sample(nearest_levels, at, level(0), offset);
    out[4 * i + 1] = t.sample(nearest_levels, at, level(1), offset.yx);
    out[4 * i + 2] = t.gather(nearest_levels, at + 1.0f / 32, int2(offset.y & 1, words[i]));
    out[4 * i + 3] = t.sample(nearest_levels, at, gradient2d(float2(1.0f / 8, 0), float2(0, 1.0f / 8)),
                              int2(words[i] * 0 + 1, words[i]));
}

struct Drawn {
    float4 position [[position]];
};

vertex Drawn sa_covers(uint v [[vertex_id]]) {
    return {float4(float(v & 1) * 4 - 1, float(v >> 1) * 4 - 1, 0, 1)};
}

struct Three {
    float4 plain [[color(0)]];
    float4 nudged [[color(1)]];
    float4 beyond [[color(2)]];
};

// Each pixel steps two texels of level 0: level 1, and level 2 under the greater bias.
fragment Three sa_drawn(Drawn in [[stage_in]], texture2d<float> t [[texture(0)]],
                        constant int2 &by [[buffer(0)]], constant float2 &biases [[buffer(1)]]) {
    const float2 at = (floor(in.position.xy) + 0.5f) / 8;
    return {t.sample(nearest_levels, at, by), t.sample(nearest_levels, at, bias(biases.x), by),
            t.sample(nearest_levels, at, bias(biases.y), by.yx)};
}

// `line` steps by half a texel along one axis, an eighth of the plane's width, and lies on the other's
// texel centres: a linear weight is a quarter or three. `off` is a quarter from every texel's edge
// and centre on both.
template <typename S>
static void sampled(texture2d<float> t, S s, float2 line, float2 off, device float4 *out) {
    out[0] = t.sample(s, line);
    out[1] = t.sample(s, line, level(0), int2(1, -2));
    out[2] = t.gather(s, off, int2(-1, 1), component::x);
}

// A plane 4 by 4, from past one edge to past the other.
kernel void sa_plane(texture2d<float> t [[texture(0)]], device float4 *out [[buffer(0)]],
                     uint i [[thread_position_in_grid]]) {
    constexpr sampler repeated(filter::linear, address::repeat);
    constexpr sampler mirrored(filter::linear, address::mirrored_repeat);
    constexpr sampler zeroed(filter::nearest, address::clamp_to_zero);
    constexpr sampler bordered(filter::linear, address::clamp_to_border,
                               border_color::opaque_white);
    constexpr sampler leveled(filter::linear, mip_filter::linear, address::clamp_to_edge);
    const int x = int(i) * 2 - 7, y = int(i * 5 % 9) - 2;
    const float2 line = float2(x, 4 * y + 2) / 16, off = float2(x, 4 * y + 1) / 16;
    device float4 *o = out + 13 * i;
    sampled(t, repeated, line, off, o);
    sampled(t, mirrored, line, off, o + 3);
    sampled(t, zeroed, off, off, o + 6);
    sampled(t, bordered, line, off, o + 9);
    o[12] = t.sample(leveled, line, level(float(i & 3) / 2));
}
