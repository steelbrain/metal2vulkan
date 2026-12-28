// metal-std: metal4.0
//
// Constant tables of numbers beside samplers, whose numbers are read through pointers to the one kind
// they hold or to their bytes, past the array each pointer starts at and never at a sampler's bytes.
#include <metal_stdlib>
using namespace metal;

struct Words {
    uint a[2];
    uint b;
    sampler s;
    uint c;
};

struct Bytes {
    uchar a[4];
    uint b;
    float c;
    ushort3 d;
    half e;
    sampler s;
};

constexpr sampler EDGE(address::clamp_to_edge, filter::nearest);
constexpr sampler ZERO(address::clamp_to_zero, filter::nearest);

constant Words WORDS[2] = {{{1, 2}, 3, EDGE, 4}, {{5, 6}, 7, ZERO, 8}};
constant Bytes BYTES = {{1, 2, 3, 4}, 0x05060708, 1.5f, ushort3(0x0900, 0x0a0b, 12), 2.5h, ZERO};

struct Picture {
    texture2d<float> t [[id(0)]];
};

kernel void words(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
                  constant Picture &picture [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    constant uint *p = (constant uint *)&WORDS[i % 2];
    // Beside the texture: 0 where the coordinate is cleared, the last texel where it is clamped.
    float4 texel = picture.t.sample(WORDS[in[i] % 2].s, float2(1.5, 0.1), level(0));
    out[i * 3] = p[in[i]], out[i * 3 + 1] = as_type<uint>(texel.x);
    out[i * 3 + 2] = WORDS[(i + 1) % 2].a[i % 2];
}

kernel void bytes(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
                  constant Picture &picture [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    constant uchar *p = (constant uchar *)&BYTES;
    float4 texel = picture.t.sample(BYTES.s, float2(1.5, 0.1), level(0));
    out[i * 2] = p[in[i]], out[i * 2 + 1] = as_type<uint>(texel.x);
}
