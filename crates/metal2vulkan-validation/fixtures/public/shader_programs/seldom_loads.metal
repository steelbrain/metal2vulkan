// Fields read beside each other through a pointer an argument buffer holds, levels chosen by a bias
// beside a sampler's own, and a store that a branch's arm repeats around a quad's read.
#include <metal_stdlib>
using namespace metal;

struct Material {
    float4 color;
    packed_float3 glow;
    uint flags;
    short2 small;
    uchar4 codes;
    float2 scale;
    float4x4 turn;
};

struct Things {
    constant Material *materials;
    constant uint *which;
};

kernel void sl_fields(constant Things &things [[buffer(0)]], device float4 *out [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    constant Material &of = things.materials[things.which[i]];
    out[4 * i] = of.color + float4(float3(of.glow), float(of.flags));
    out[4 * i + 1] = float4(float2(of.small), float(of.codes.x), float(of.codes.w));
    out[4 * i + 2] = of.turn * of.color;
    out[4 * i + 3] = float4(of.scale, of.turn[3].xy);
}

constexpr sampler wide(coord::normalized, filter::linear, mip_filter::nearest, max_anisotropy(8));
constexpr sampler biased(coord::normalized, filter::nearest, mip_filter::nearest, bias(1.0f));
constexpr sampler plain(coord::normalized, filter::nearest, mip_filter::nearest);
// A sixteenth of a level, which moves no level these samples read.
constexpr sampler slightly_wide(coord::normalized, filter::linear, mip_filter::nearest,
                                max_anisotropy(8), bias(0.0625f));
constexpr sampler slightly(coord::normalized, filter::nearest, mip_filter::nearest, bias(0.0625f));

// The level an implicit sample reads, `scale` texels of the first one a pixel, under `more`.
fragment float4 sl_wide(float4 position [[position]], texture2d<float> levels [[texture(0)]],
                        constant float2 &scale [[buffer(0)]], constant float &more [[buffer(1)]]) {
    return levels.sample(wide, position.xy * scale, bias(more));
}

fragment float4 sl_both(float4 position [[position]], texture2d<float> levels [[texture(0)]],
                        constant float2 &scale [[buffer(0)]], constant float &more [[buffer(1)]]) {
    return levels.sample(biased, position.xy * scale, bias(more));
}

fragment float4 sl_fixed(float4 position [[position]], texture2d<float> levels [[texture(0)]],
                         constant float2 &scale [[buffer(0)]],
                         constant float &more [[buffer(1)]]) {
    return levels.sample(plain, position.xy * scale, bias(-1.0f)) * (more < 9 ? 1.0f : 0.0f);
}

fragment float4 sl_leaning(float4 position [[position]], texture2d<float> levels [[texture(0)]],
                           constant float2 &scale [[buffer(0)]],
                           constant float &more [[buffer(1)]]) {
    return levels.sample(slightly_wide, position.xy * scale, bias(more));
}

fragment float4 sl_set(float4 position [[position]], texture2d<float> levels [[texture(0)]],
                       constant float2 &scale [[buffer(0)]], constant float &more [[buffer(1)]]) {
    return levels.sample(slightly, position.xy * scale, bias(-1.0f)) * (more < 9 ? 1.0f : 0.0f);
}

fragment float4 sl_far(float4 position [[position]], texture2d<float> levels [[texture(0)]],
                       constant float2 &scale [[buffer(0)]], constant float &more [[buffer(1)]]) {
    return levels.sample(slightly, position.xy * scale, bias(15.984375f)) *
           (more < 9 ? 1.0f : 0.0f);
}

// The arm's store repeats the one before the branch, and its value is the quad's first lane's.
kernel void sl_repeated(device uint *out [[buffer(0)]], constant uint &every [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
    out[i] = 7777;
    if (i % every != 0) {
        out[i] = quad_broadcast_first(10 * i + 1);
    }
}
