// Owned fixture: a structure of textures of which a function fills as many as it is made for.
// Written for this repository; no third-party source.
//
// `has_second` says whether the function takes its second texture. Where it does not, the
// structure's second member is the null texture, and `count`, the number of layers there are, keeps
// every read of it from running.
#include <metal_stdlib>
using namespace metal;

constant bool has_second [[function_constant(0)]];

struct Layers {
    texture2d<float> first;
    texture2d<float> second;
};

struct Kept {
    sampler with;
};

static Layers filled(texture2d<float> first, texture2d<float> second) {
    Layers held = {first};
    if (has_second) {
        held.second = second;
    }
    return held;
}

kernel void nl_read(texture2d<float> first [[texture(0)]],
                    texture2d<float> second [[texture(1), function_constant(has_second)]],
                    sampler with [[sampler(0)]], constant Kept &kept [[buffer(1)]],
                    constant uint &count [[buffer(2)]], device float4 *out [[buffer(0)]]) {
    constexpr sampler fixed(filter::nearest, address::clamp_to_edge);
    Layers held = filled(first, second);
    float2 at = float2(0.375, 0.625);
    out[0] = held.first.sample(with, at, level(0.0));
    out[1] = float4(is_null_texture(held.first), is_null_texture(held.second), 0.0, 0.0);
    if (count > 1) {
        out[2] = held.second.sample(with, at, level(0.0));
        out[3] = held.second.sample(fixed, at, level(0.0));
        out[4] = held.second.sample(kept.with, at, level(0.0));
        out[5] = held.second.gather(with, at);
        out[6] = held.second.gather(kept.with, at, int2(1, 0), component::y);
        out[7] = held.second.read(uint2(1, 2));
    }
}

struct Placed {
    float4 at [[position]];
    float2 place;
};

vertex Placed nl_vertex(uint v [[vertex_id]]) {
    float2 at = float2(v == 1 ? 3.0 : -1.0, v == 2 ? 3.0 : -1.0);
    return {float4(at, 0.0, 1.0), at * float2(0.5, -0.5) + 0.5};
}

// The layers there are, each over half of what lies under it, at levels the draw works out.
fragment float4 nl_drawn(Placed in [[stage_in]], texture2d<float> first [[texture(0)]],
                         texture2d<float> second [[texture(1), function_constant(has_second)]],
                         sampler with [[sampler(0)]], constant uint &count [[buffer(2)]]) {
    Layers held = filled(first, second);
    float4 color = held.first.sample(with, in.place);
    if (count > 1) {
        color = color * 0.5 + held.second.sample(with, in.place);
    }
    return color;
}
