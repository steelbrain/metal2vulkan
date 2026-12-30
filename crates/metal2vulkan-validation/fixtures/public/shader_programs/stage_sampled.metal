// metal-std: metal4.0
//
// Owned fixture: draws that sample, gather, compare and read textures, drawn by lot by
// scripts/drawn-programs/stage_functions.py. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// The two triangles that cover a target.
vertex float4 covers(uint v [[vertex_id]]) {
    return float4(float(v & 1u) * 2.0f - 1.0f, float(v >> 1u) * 2.0f - 1.0f, 0.0f, 1.0f);
}

static uint mix(uint x) {
    x = (x ^ x >> 15) * 0x2c1b3cedu;
    x = (x ^ x >> 12) * 0x297a2d39u;
    return x ^ x >> 15;
}

// A place on an axis of `size` texels, `half_` or a quarter less or more past a texel's start: from a
// whole size before the texture to one behind it, or inside it where `inside` says so.
static float axis(uint h, float size, float half_, uint inside) {
    uint side = uint(size);
    int texel = inside == 0 ? int(h % (3 * side)) - int(side) : int(h % (side + 1 - inside));
    return float(texel) + half_ + 0.25f * float(int((h >> 16) % 3) - 1);
}

// The direction of place `at` of a cube's face.
static float3 toward(uint face, float2 at) {
    float2 s = at * 2.0f - 1.0f;
    switch (face) {
        case 0: return float3(1, -s.y, -s.x);
        case 1: return float3(-1, -s.y, s.x);
        case 2: return float3(s.x, 1, s.y);
        case 3: return float3(s.x, -1, -s.y);
        case 4: return float3(s.x, -s.y, 1);
        default: return float3(-s.x, -s.y, -1);
    }
}

fragment void sampled_0(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    array<texture2d<float, access::sample>, 2> t0 [[texture(0)]],
    sampler repeats [[sampler(0)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    constexpr sampler own0(mag_filter::nearest, address::repeat, mip_filter::nearest, min_filter::nearest, lod_clamp(2.0f, 3.0f));
    constexpr sampler own1(filter::nearest, r_address::mirrored_repeat, s_address::clamp_to_border, t_address::repeat, border_color::transparent_black);
    constexpr sampler own2(address::clamp_to_edge, mag_filter::nearest, mip_filter::nearest, min_filter::nearest);
    constexpr sampler own3(t_address::clamp_to_zero, coord::pixel, r_address::clamp_to_edge, filter::nearest, s_address::clamp_to_edge);
    constexpr sampler own4(t_address::repeat, s_address::clamp_to_border, border_color::opaque_black, r_address::clamp_to_edge, filter::nearest);
    {
    uint h = mix(i * 39712u + in[3]);
    float2 size = float2(7.0f, 5.0f);
    auto got = t0[in[4] & 1u].gather(repeats, float2(axis(mix(h + 0u), size.x, 1.0f, 1), axis(mix(h + 1u), size.y, 1.0f, 1)) / size, int2(0, 0), component::x);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 0u] = word;
    }
    {
    uint h = mix(i * 57085u + in[0]);
    float2 size = float2(t0[in[0] & 1u].get_width(clamp((h >> 27) % 3u, 2u, 2u)), t0[in[0] & 1u].get_height(clamp((h >> 27) % 3u, 2u, 2u)));
    auto got = t0[in[0] & 1u].sample(own0, float2(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1)) / size, level(float((h >> 27) % 3u)), int2(0, 0));
    uint word = uint((got.x));
    out[i * 8u + 1u] = word;
    }
    {
    uint h = mix(i * 62583u + in[6]);
    uint2 size = uint2(float2(t0[in[2] & 1u].get_width((h >> 27) % 4u), t0[in[2] & 1u].get_height((h >> 27) % 4u)));
    auto got = t0[in[2] & 1u].read(uint2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), (h >> 27) % 4u);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 2u] = word;
    }
    {
    uint h = mix(i * 58963u + in[7]);
    float2 size = float2(7.0f, 5.0f);
    auto got = t0[in[7] & 1u].sample(own1, float2(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1)) / size, level(1.0f), int2(0, 0));
    uint word = uint((got.x));
    out[i * 8u + 3u] = word;
    }
    {
    uint h = mix(i * 61221u + in[1]);
    float2 size = float2(t0[in[5] & 1u].get_width(clamp((h >> 27) % 4u, 0u, 3u)), t0[in[5] & 1u].get_height(clamp((h >> 27) % 4u, 0u, 3u)));
    auto got = t0[in[5] & 1u].sample(own2, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, level(float((h >> 27) % 4u)));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 4u] = word;
    }
    {
    uint h = mix(i * 23748u + in[5]);
    float2 size = float2(t0[in[0] & 1u].get_width(0), t0[in[0] & 1u].get_height(0));
    auto got = t0[in[0] & 1u].sample(repeats, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size);
    uint word = uint((got.x));
    out[i * 8u + 5u] = word;
    }
    {
    uint h = mix(i * 24452u + in[4]);
    float2 size = float2(t0[in[0] & 1u].get_width(0), t0[in[0] & 1u].get_height(0));
    auto got = t0[in[0] & 1u].sample(own3, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)));
    uint word = uint((got.x));
    out[i * 8u + 6u] = word;
    }
    {
    uint h = mix(i * 36144u + in[0]);
    float2 size = float2(7.0f, 5.0f);
    auto got = t0[in[7] & 1u].sample(own4, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, level(0.0f));
    uint word = uint((got.x));
    out[i * 8u + 7u] = word;
    }
}

constexpr sampler sampled_1_own0(t_address::clamp_to_edge, r_address::clamp_to_zero, coord::pixel, s_address::clamp_to_edge, filter::nearest);
constexpr sampler sampled_1_own1(compare_func::less_equal, t_address::repeat, r_address::repeat, mip_filter::nearest, lod_clamp(0.0f, 0.0f), filter::nearest, s_address::mirrored_repeat);
vertex void sampled_1(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d_array<int, access::sample> t0 [[texture(0)]],
    depth2d<float, access::sample> t1 [[texture(1)]],
    sampler clamps [[sampler(1)]],
    uint i [[vertex_id]]) {
    constexpr sampler own2(address::mirrored_repeat, mip_filter::nearest, min_filter::nearest, mag_filter::nearest);
    constexpr sampler own3(filter::nearest, t_address::mirrored_repeat, s_address::mirrored_repeat, r_address::clamp_to_zero);
    {
    uint h = mix(i * 45841u + in[2]);
    float2 size = float2(4.0f, 8.0f);
    auto got = t0.sample(sampled_1_own0, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)), (h >> 24) % 4u);
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 0u] = word;
    }
    {
    uint h = mix(i * 46498u + in[5]);
    float2 size = float2(8.0f, 6.0f);
    auto got = t1.gather(sampled_1_own1, float2(axis(mix(h + 0u), size.x, 1.0f, 0), axis(mix(h + 1u), size.y, 1.0f, 0)) / size, int2(0));
    uint word = (((uint((got.x * 4096.0f))) * 31u + uint((got.y * 4096.0f))) * 31u + uint((got.z * 4096.0f))) * 31u + uint((got.w * 4096.0f));
    out[i * 8u + 1u] = word;
    }
    {
    uint h = mix(i * 35097u + in[6]);
    uint2 size = uint2(float2(t1.get_width(2), t1.get_height(2)));
    auto got = t1.read(uint2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), 2u);
    uint word = uint((got * 4096.0f));
    out[i * 8u + 2u] = word;
    }
    {
    uint h = mix(i * 38082u + in[0]);
    uint2 size = uint2(float2(t0.get_width((h >> 27) % 2u), t0.get_height((h >> 27) % 2u)));
    auto got = t0.read(uint2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), (h >> 24) % 4u, (h >> 27) % 2u);
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 3u] = word;
    }
    {
    uint h = mix(i * 40011u + in[5]);
    float2 size = float2(4.0f, 8.0f);
    auto got = t0.sample(own2, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, 2u, level(0.0f));
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 4u] = word;
    }
    {
    uint h = mix(i * 14364u + in[7]);
    float2 size = float2(t0.get_width(0), t0.get_height(0));
    auto got = t0.sample(clamps, float2(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1)) / size, 0u, level(0.0f), int2(-1, 1));
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 5u] = word;
    }
    {
    uint h = mix(i * 5277u + in[5]);
    uint2 size = uint2(float2(t0.get_width(0), t0.get_height(0)));
    auto got = t0.read(uint2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), (h >> 24) % 4u, 0u);
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 6u] = word;
    }
    {
    uint h = mix(i * 47417u + in[7]);
    float2 size = float2(4.0f, 8.0f);
    auto got = t0.sample(own3, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, 3u);
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 7u] = word;
    }
}

fragment void sampled_2(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    array<texture2d<float, access::sample>, 2> t0 [[texture(0)]],
    depthcube<float, access::sample> t1 [[texture(2)]],
    texture2d<float, access::sample> t2 [[texture(3)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    constexpr sampler own0(mip_filter::nearest, filter::nearest, t_address::clamp_to_edge, r_address::mirrored_repeat, compare_func::equal, s_address::clamp_to_edge);
    constexpr sampler own1(mag_filter::nearest, min_filter::nearest, address::clamp_to_border, border_color::opaque_black);
    constexpr sampler own2(mip_filter::nearest, border_color::opaque_black, t_address::mirrored_repeat, s_address::clamp_to_edge, r_address::clamp_to_border, filter::nearest);
    constexpr sampler own3(t_address::clamp_to_edge, compare_func::greater, mip_filter::nearest, filter::nearest, s_address::mirrored_repeat, r_address::clamp_to_edge);
    constexpr sampler own4(filter::nearest, t_address::clamp_to_zero, r_address::clamp_to_edge, s_address::mirrored_repeat);
    constexpr sampler own5(filter::nearest, compare_func::always, t_address::repeat, s_address::clamp_to_edge, r_address::mirrored_repeat, mip_filter::nearest);
    constexpr sampler own6(mip_filter::nearest, lod_clamp(0.0f, 2.0f), compare_func::less_equal, r_address::repeat, s_address::mirrored_repeat, filter::nearest, t_address::mirrored_repeat);
    {
    uint h = mix(i * 8423u + in[4]);
    uint2 size = uint2(float2(1.0f, 1.0f));
    auto got = t0[in[0] & 1u].read(uint2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), 2u);
    uint word = uint((got.x));
    out[i * 8u + 0u] = word;
    }
    {
    uint h = mix(i * 28761u + in[2]);
    float2 size = float2(8.0f, 8.0f);
    auto got = t1.gather(own0, toward((h >> 21) % 6u, (float2(axis(mix(h + 0u), size.x, 1.0f, 2), axis(mix(h + 1u), size.y, 1.0f, 2))) / size));
    uint word = (((uint((got.x * 4096.0f))) * 31u + uint((got.y * 4096.0f))) * 31u + uint((got.z * 4096.0f))) * 31u + uint((got.w * 4096.0f));
    out[i * 8u + 1u] = word;
    }
    {
    uint h = mix(i * 30583u + in[7]);
    float2 size = float2(7.0f, 5.0f);
    auto got = t2.sample(own1, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, level(1.0f));
    uint word = uint((got.x));
    out[i * 8u + 2u] = word;
    }
    {
    uint h = mix(i * 5336u + in[3]);
    float2 size = float2(7.0f, 5.0f);
    auto got = t2.gather(own2, float2(axis(mix(h + 0u), size.x, 1.0f, 1), axis(mix(h + 1u), size.y, 1.0f, 1)) / size, int2(-1, 0), component::x);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 3u] = word;
    }
    {
    uint h = mix(i * 48775u + in[3]);
    float beside = float(1u + (h >> 5) % 1647u) / 4096.0f;
    float2 size = float2(8.0f, 8.0f);
    auto got = t1.gather_compare(own3, toward((h >> 21) % 6u, (float2(axis(mix(h + 0u), size.x, 1.0f, 2), axis(mix(h + 1u), size.y, 1.0f, 2))) / size), beside);
    uint word = uint(dot(got, float4(1.0f, 2.0f, 4.0f, 8.0f)));
    out[i * 8u + 4u] = word;
    }
    {
    uint h = mix(i * 43150u + in[1]);
    float2 size = float2(t2.get_width(0), t2.get_height(0));
    auto got = t2.gather(own4, float2(axis(mix(h + 0u), size.x, 1.0f, 1), axis(mix(h + 1u), size.y, 1.0f, 1)) / size, int2(0, -1), component::x);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 5u] = word;
    }
    {
    uint h = mix(i * 44282u + in[4]);
    float2 size = float2(t1.get_width(1), t1.get_height(1));
    auto got = t1.sample(own5, toward((h >> 21) % 6u, (float2(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1))) / size), level(1.0f));
    uint word = uint((got * 4096.0f));
    out[i * 8u + 6u] = word;
    }
    {
    uint h = mix(i * 19935u + in[5]);
    float2 size = float2(t1.get_width(0), t1.get_height(0));
    auto got = t1.gather(own6, toward((h >> 21) % 6u, (float2(axis(mix(h + 0u), size.x, 1.0f, 2), axis(mix(h + 1u), size.y, 1.0f, 2))) / size));
    uint word = (((uint((got.x * 4096.0f))) * 31u + uint((got.y * 4096.0f))) * 31u + uint((got.z * 4096.0f))) * 31u + uint((got.w * 4096.0f));
    out[i * 8u + 7u] = word;
    }
}

#if __METAL_VERSION__ >= 230
constexpr sampler sampled_3_own4(compare_func::never, r_address::clamp_to_edge, t_address::repeat, filter::nearest, s_address::mirrored_repeat, mip_filter::nearest);
vertex void sampled_3(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    depth2d<float, access::sample> t0 [[texture(0)]],
    uint i [[vertex_id]]) {
    constexpr sampler own0(mip_filter::nearest, filter::nearest, compare_func::greater_equal, lod_clamp(0.0f, 0.0f), t_address::clamp_to_edge, s_address::repeat, r_address::mirrored_repeat);
    constexpr sampler own1(r_address::mirrored_repeat, compare_func::always, s_address::mirrored_repeat, filter::nearest, t_address::mirrored_repeat);
    constexpr sampler own2(filter::nearest, compare_func::less, lod_clamp(2.0f, 3.0f), r_address::clamp_to_edge, s_address::repeat, t_address::repeat, mip_filter::nearest);
    constexpr sampler own3(s_address::clamp_to_edge, compare_func::less_equal, filter::nearest, r_address::repeat, mip_filter::nearest, t_address::clamp_to_edge);
    {
    uint h = mix(i * 56138u + in[5]);
    uint2 size = uint2(float2(t0.get_width((h >> 27) % 3u), t0.get_height((h >> 27) % 3u)));
    auto got = t0.read(ushort2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), ushort((h >> 27) % 3u));
    uint word = uint((got * 4096.0f));
    out[i * 8u + 0u] = word;
    }
    {
    uint h = mix(i * 32610u + in[7]);
    float2 size = float2(8.0f, 6.0f);
    auto got = t0.gather(own0, float2(axis(mix(h + 0u), size.x, 1.0f, 0), axis(mix(h + 1u), size.y, 1.0f, 0)) / size, int2(0));
    uint word = (((uint((got.x * 4096.0f))) * 31u + uint((got.y * 4096.0f))) * 31u + uint((got.z * 4096.0f))) * 31u + uint((got.w * 4096.0f));
    out[i * 8u + 1u] = word;
    }
    {
    uint h = mix(i * 52986u + in[5]);
    float2 size = float2(8.0f, 6.0f);
    auto got = t0.gather(own1, float2(axis(mix(h + 0u), size.x, 1.0f, 0), axis(mix(h + 1u), size.y, 1.0f, 0)) / size, int2(0));
    uint word = (((uint((got.x * 4096.0f))) * 31u + uint((got.y * 4096.0f))) * 31u + uint((got.z * 4096.0f))) * 31u + uint((got.w * 4096.0f));
    out[i * 8u + 2u] = word;
    }
    {
    uint h = mix(i * 31237u + in[1]);
    float2 size = float2(t0.get_width(clamp((h >> 27) % 3u, 2u, 2u)), t0.get_height(clamp((h >> 27) % 3u, 2u, 2u)));
    auto got = t0.sample(own2, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, level(float((h >> 27) % 3u)));
    uint word = uint((got * 4096.0f));
    out[i * 8u + 3u] = word;
    }
    {
    uint h = mix(i * 6229u + in[2]);
    uint2 size = uint2(float2(t0.get_width((h >> 27) % 3u), t0.get_height((h >> 27) % 3u)));
    auto got = t0.read(ushort2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), ushort((h >> 27) % 3u));
    uint word = uint((got * 4096.0f));
    out[i * 8u + 4u] = word;
    }
    {
    uint h = mix(i * 22459u + in[3]);
    uint2 size = uint2(float2(t0.get_width(2), t0.get_height(2)));
    auto got = t0.read(uint2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), 2u);
    uint word = uint((got * 4096.0f));
    out[i * 8u + 5u] = word;
    }
    {
    uint h = mix(i * 42466u + in[0]);
    float2 size = float2(2.0f, 1.0f);
    auto got = t0.sample(own3, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, level(2.0f + 0.25f));
    uint word = uint((got * 4096.0f));
    out[i * 8u + 6u] = word;
    }
    {
    uint h = mix(i * 38536u + in[7]);
    float beside = float(1u + (h >> 5) % 519u) / 4096.0f;
    float2 size = float2(t0.get_width(2), t0.get_height(2));
    uint word = uint(t0.sample_compare(sampled_3_own4, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, beside, level(2.0f)));
    out[i * 8u + 7u] = word;
    }
}
#endif

fragment void sampled_4(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    array<texture2d<float, access::sample>, 2> t0 [[texture(0)]],
    sampler repeats [[sampler(0)]],
    sampler clamps [[sampler(1)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    constexpr sampler own0(min_filter::nearest, mip_filter::nearest, address::mirrored_repeat, mag_filter::nearest);
    constexpr sampler own1(r_address::repeat, t_address::mirrored_repeat, mip_filter::nearest, s_address::clamp_to_zero, filter::nearest);
    constexpr sampler own2(t_address::clamp_to_edge, lod_clamp(2.0f, 4.0f), s_address::repeat, r_address::clamp_to_zero, filter::nearest, mip_filter::nearest);
    constexpr sampler own3(filter::nearest, border_color::opaque_black, s_address::repeat, r_address::repeat, t_address::clamp_to_border);
    constexpr sampler own4(t_address::mirrored_repeat, mip_filter::nearest, r_address::repeat, s_address::repeat, filter::nearest);
    {
    uint h = mix(i * 3262u + in[7]);
    float2 size = float2(7.0f, 5.0f);
    auto got = t0[in[7] & 1u].sample(repeats, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, level(1.0f));
    uint word = uint((got.x));
    out[i * 8u + 0u] = word;
    }
    {
    uint h = mix(i * 13082u + in[0]);
    float2 size = float2(7.0f, 5.0f);
    auto got = t0[in[0] & 1u].gather(own0, float2(axis(mix(h + 0u), size.x, 1.0f, 0), axis(mix(h + 1u), size.y, 1.0f, 0)) / size, int2(0), component::x);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 1u] = word;
    }
    {
    uint h = mix(i * 54613u + in[2]);
    float2 size = float2(t0[in[1] & 1u].get_width(0), t0[in[1] & 1u].get_height(0));
    auto got = t0[in[1] & 1u].sample(repeats, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, level(0.0f));
    uint word = uint((got.x));
    out[i * 8u + 2u] = word;
    }
    {
    uint h = mix(i * 20558u + in[4]);
    float2 size = float2(7.0f, 5.0f);
    auto got = t0[in[6] & 1u].sample(own1, float2(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1)) / size, level(0.0f), int2(0, 0));
    uint word = uint((got.x));
    out[i * 8u + 3u] = word;
    }
    {
    uint h = mix(i * 39197u + in[5]);
    float2 size = float2(t0[in[2] & 1u].get_width(clamp((h >> 27) % 4u, 2u, 3u)), t0[in[2] & 1u].get_height(clamp((h >> 27) % 4u, 2u, 3u)));
    auto got = t0[in[2] & 1u].sample(own2, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, level(float((h >> 27) % 4u)));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 4u] = word;
    }
    {
    uint h = mix(i * 14051u + in[6]);
    float2 size = float2(t0[in[0] & 1u].get_width(0), t0[in[0] & 1u].get_height(0));
    auto got = t0[in[0] & 1u].sample(own3, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, level(1.0f));
    uint word = uint((got.x));
    out[i * 8u + 5u] = word;
    }
    {
    uint h = mix(i * 20281u + in[1]);
    float2 size = float2(t0[in[5] & 1u].get_width(2), t0[in[5] & 1u].get_height(2));
    auto got = t0[in[5] & 1u].sample(own4, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, level(2.0f - 0.25f));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 6u] = word;
    }
    {
    uint h = mix(i * 37998u + in[2]);
    float2 size = float2(7.0f, 5.0f);
    auto got = t0[in[4] & 1u].sample(clamps, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, level(1.0f));
    uint word = uint((got.x));
    out[i * 8u + 7u] = word;
    }
}

constexpr sampler sampled_5_own0(mag_filter::nearest, min_filter::nearest, address::mirrored_repeat, compare_func::not_equal);
constexpr sampler sampled_5_own1(s_address::clamp_to_zero, r_address::clamp_to_zero, filter::nearest, t_address::clamp_to_edge);
constexpr sampler sampled_5_own5(filter::nearest, t_address::clamp_to_zero, lod_clamp(1.0f, 1.0f), r_address::clamp_to_zero, s_address::clamp_to_edge, mip_filter::nearest);
vertex void sampled_5(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    depth2d<float, access::sample> t0 [[texture(0)]],
    texturecube_array<uint, access::sample> t1 [[texture(1)]],
    uint i [[vertex_id]]) {
    constexpr sampler own2(mip_filter::nearest, min_filter::nearest, address::repeat, mag_filter::nearest, compare_func::never);
    constexpr sampler own3(address::mirrored_repeat, compare_func::greater, mag_filter::nearest, min_filter::nearest, mip_filter::nearest);
    constexpr sampler own4(lod_clamp(0.0f, 1.0f), compare_func::less, r_address::mirrored_repeat, s_address::mirrored_repeat, t_address::mirrored_repeat, mip_filter::nearest, filter::nearest);
    {
    uint h = mix(i * 52481u + in[3]);
    float2 size = float2(t0.get_width(0), t0.get_height(0));
    auto got = t0.sample(sampled_5_own0, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size);
    uint word = uint((got * 4096.0f));
    out[i * 8u + 0u] = word;
    }
    {
    uint h = mix(i * 16346u + in[2]);
    float2 size = float2(4.0f, 4.0f);
    auto got = t1.gather(sampled_5_own1, toward((h >> 21) % 6u, (float2(axis(mix(h + 0u), size.x, 1.0f, 2), axis(mix(h + 1u), size.y, 1.0f, 2))) / size), (h >> 24) % 2u, component::x);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 1u] = word;
    }
    {
    uint h = mix(i * 3528u + in[6]);
    float beside = float(1u + (h >> 5) % 981u) / 4096.0f;
    float2 size = float2(8.0f, 6.0f);
    uint word = uint(t0.sample_compare(own2, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, beside, level(0.0f)));
    out[i * 8u + 2u] = word;
    }
    {
    uint h = mix(i * 21082u + in[3]);
    float2 size = float2(t0.get_width(0), t0.get_height(0));
    auto got = t0.sample(own3, float2(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1)) / size, level(0.0f + 0.25f), int2(-2, 0));
    uint word = uint((got * 4096.0f));
    out[i * 8u + 3u] = word;
    }
    {
    uint h = mix(i * 23817u + in[4]);
    uint2 size = uint2(float2(t1.get_width((h >> 27) % 2u), t1.get_height((h >> 27) % 2u)));
    auto got = t1.read(ushort2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), ushort((h >> 21) % 6u), ushort((h >> 24) % 2u), ushort((h >> 27) % 2u));
    uint word = uint((got.x));
    out[i * 8u + 4u] = word;
    }
    {
    uint h = mix(i * 22901u + in[0]);
    float2 size = float2(8.0f, 6.0f);
    auto got = t0.sample(own4, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, level(0.0f));
    uint word = uint((got * 4096.0f));
    out[i * 8u + 5u] = word;
    }
    {
    uint h = mix(i * 60907u + in[1]);
    uint2 size = uint2(float2(t0.get_width((h >> 27) % 3u), t0.get_height((h >> 27) % 3u)));
    auto got = t0.read(uint2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), (h >> 27) % 3u);
    uint word = uint((got * 4096.0f));
    out[i * 8u + 6u] = word;
    }
    {
    uint h = mix(i * 5243u + in[4]);
    float2 size = float2(t1.get_width(0), t1.get_height(0));
    auto got = t1.gather(sampled_5_own5, toward((h >> 21) % 6u, (float2(axis(mix(h + 0u), size.x, 1.0f, 2), axis(mix(h + 1u), size.y, 1.0f, 2))) / size), (h >> 24) % 2u, component::x);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 7u] = word;
    }
}

fragment void sampled_6(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d<half, access::sample> t0 [[texture(0)]],
    sampler repeats [[sampler(0)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    constexpr sampler own0(mip_filter::nearest, address::clamp_to_zero, min_filter::nearest, mag_filter::nearest, lod_clamp(0.0f, 3.0f));
    constexpr sampler own1(t_address::clamp_to_zero, s_address::mirrored_repeat, filter::nearest, r_address::clamp_to_edge);
    constexpr sampler own2(filter::nearest, t_address::clamp_to_zero, coord::pixel, r_address::clamp_to_zero, s_address::clamp_to_edge);
    constexpr sampler own3(min_filter::nearest, lod_clamp(3.0f, 4.0f), mag_filter::nearest, address::clamp_to_edge, mip_filter::nearest);
    {
    uint h = mix(i * 46215u + in[2]);
    float2 size = float2(1.0f, 1.0f);
    auto got = t0.sample(own0, float2(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1)) / size, level(3.0f + 0.25f), int2(-1, 0));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 0u] = word;
    }
    {
    uint h = mix(i * 34207u + in[7]);
    float2 size = float2(t0.get_width(0), t0.get_height(0));
    auto got = t0.sample(own1, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, level(1.0f));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 1u] = word;
    }
    {
    uint h = mix(i * 29659u + in[5]);
    float2 size = float2(8.0f, 8.0f);
    auto got = t0.gather(own2, float2(axis(mix(h + 0u), size.x, 1.0f, 0), axis(mix(h + 1u), size.y, 1.0f, 0)), int2(0), component::z);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 2u] = word;
    }
    {
    uint h = mix(i * 43740u + in[0]);
    uint2 size = uint2(float2(t0.get_width(1), t0.get_height(1)));
    auto got = t0.read(uint2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), 1u);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 3u] = word;
    }
    {
    uint h = mix(i * 21137u + in[5]);
    uint2 size = uint2(float2(2.0f, 2.0f));
    auto got = t0.read(uint2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), 2u);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 4u] = word;
    }
    {
    uint h = mix(i * 26368u + in[3]);
    uint2 size = uint2(float2(t0.get_width((h >> 27) % 4u), t0.get_height((h >> 27) % 4u)));
    auto got = t0.read(uint2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), (h >> 27) % 4u);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 5u] = word;
    }
    {
    uint h = mix(i * 46804u + in[0]);
    float2 size = float2(1.0f, 1.0f);
    auto got = t0.sample(own3, float2(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1)) / size, level(2.0f), int2(-1, -1));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 6u] = word;
    }
    {
    uint h = mix(i * 26079u + in[4]);
    float2 size = float2(8.0f, 8.0f);
    auto got = t0.gather(repeats, float2(axis(mix(h + 0u), size.x, 1.0f, 0), axis(mix(h + 1u), size.y, 1.0f, 0)) / size, int2(0), component::z);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 7u] = word;
    }
}

constexpr sampler sampled_7_own1(coord::pixel, min_filter::nearest, address::clamp_to_zero, mag_filter::nearest);
vertex void sampled_7(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d<ushort, access::sample> t0 [[texture(0)]],
    texture1d_array<float, access::sample> t1 [[texture(1)]],
    texture2d<ushort, access::sample> t2 [[texture(2)]],
    sampler clamps [[sampler(1)]],
    uint i [[vertex_id]]) {
    constexpr sampler own0(t_address::clamp_to_zero, s_address::clamp_to_edge, coord::pixel, filter::nearest, r_address::clamp_to_edge);
    constexpr sampler own2(t_address::repeat, lod_clamp(0.0f, 2.0f), r_address::repeat, s_address::clamp_to_edge, mip_filter::nearest, filter::nearest);
    constexpr sampler own3(s_address::repeat, t_address::clamp_to_zero, r_address::clamp_to_zero, mip_filter::nearest, filter::nearest, lod_clamp(2.0f, 2.0f));
    constexpr sampler own4(t_address::clamp_to_zero, filter::nearest, coord::pixel, s_address::clamp_to_edge, r_address::clamp_to_edge);
    constexpr sampler own5(address::clamp_to_edge, min_filter::nearest, mag_filter::nearest);
    constexpr sampler own6(s_address::clamp_to_edge, r_address::clamp_to_zero, coord::pixel, t_address::clamp_to_edge, filter::nearest);
    {
    uint h = mix(i * 51840u + in[2]);
    float2 size = float2(t0.get_width(0), t0.get_height(0));
    auto got = t0.sample(own0, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)), level(0.0f));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 0u] = word;
    }
    {
    uint h = mix(i * 24933u + in[1]);
    float size = float(8.0f);
    auto got = t1.sample(sampled_7_own1, axis(mix(h + 0u), size, 0.5f, 0), (h >> 24) % 3u);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 1u] = word;
    }
    {
    uint h = mix(i * 5099u + in[6]);
    float2 size = float2(t2.get_width(0), t2.get_height(0));
    auto got = t2.sample(clamps, float2(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1)) / size, level(0.0f), int2(-5, 2));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 2u] = word;
    }
    {
    uint h = mix(i * 10091u + in[3]);
    float2 size = float2(16.0f, 4.0f);
    auto got = t0.gather(own2, float2(axis(mix(h + 0u), size.x, 1.0f, 1), axis(mix(h + 1u), size.y, 1.0f, 1)) / size, int2(-1, 0), component::x);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 3u] = word;
    }
    {
    uint h = mix(i * 22313u + in[2]);
    float2 size = float2(t0.get_width(clamp((h >> 27) % 3u, 2u, 2u)), t0.get_height(clamp((h >> 27) % 3u, 2u, 2u)));
    auto got = t0.sample(own3, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, level(float((h >> 27) % 3u)));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 4u] = word;
    }
    {
    uint h = mix(i * 44459u + in[2]);
    float2 size = float2(t2.get_width(0), t2.get_height(0));
    auto got = t2.sample(own4, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)), level(0.0f));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 5u] = word;
    }
    {
    uint h = mix(i * 22600u + in[2]);
    float2 size = float2(5.0f, 3.0f);
    auto got = t2.gather(own5, float2(axis(mix(h + 0u), size.x, 1.0f, 1), axis(mix(h + 1u), size.y, 1.0f, 1)) / size, int2(-4, -3), component::y);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 6u] = word;
    }
    {
    uint h = mix(i * 43368u + in[1]);
    float2 size = float2(16.0f, 4.0f);
    auto got = t0.gather(own6, float2(axis(mix(h + 0u), size.x, 1.0f, 0), axis(mix(h + 1u), size.y, 1.0f, 0)), int2(0), component::z);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 7u] = word;
    }
}

constexpr sampler sampled_8_own0(min_filter::nearest, mip_filter::nearest, mag_filter::nearest, address::clamp_to_edge);
constexpr sampler sampled_8_own3(coord::pixel, min_filter::nearest, mag_filter::nearest, address::clamp_to_zero);
fragment void sampled_8(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture1d<float, access::sample> t0 [[texture(0)]],
    texture3d<half, access::sample> t1 [[texture(1)]],
    sampler repeats [[sampler(0)]],
    sampler clamps [[sampler(1)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    constexpr sampler own1(mip_filter::nearest, t_address::clamp_to_edge, filter::nearest, r_address::clamp_to_zero, lod_clamp(0.0f, 2.0f), s_address::clamp_to_zero);
    constexpr sampler own2(coord::pixel, r_address::clamp_to_edge, filter::nearest, s_address::clamp_to_edge, t_address::clamp_to_zero);
    {
    uint h = mix(i * 14855u + in[0]);
    float size = float(t0.get_width());
    auto got = t0.sample(repeats, axis(mix(h + 0u), size, 0.5f, 0) / size);
    uint word = uint((got.x));
    out[i * 8u + 0u] = word;
    }
    {
    uint h = mix(i * 65083u + in[1]);
    float3 size = float3(t1.get_width(1), t1.get_height(1), t1.get_depth(1));
    auto got = t1.sample(sampled_8_own0, float3(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1), axis(mix(h + 2u), size.z, 0.5f, 1)) / size, level(1.0f), int3(0, -1, 1));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 1u] = word;
    }
    {
    uint h = mix(i * 50233u + in[4]);
    uint3 size = uint3(float3(t1.get_width((h >> 27) % 2u), t1.get_height((h >> 27) % 2u), t1.get_depth((h >> 27) % 2u)));
    auto got = t1.read(uint3(mix(h + 0u) % size.x, mix(h + 1u) % size.y, mix(h + 2u) % size.z), (h >> 27) % 2u);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 2u] = word;
    }
    {
    uint h = mix(i * 37666u + in[5]);
    float3 size = float3(t1.get_width(clamp((h >> 27) % 2u, 0u, 1u)), t1.get_height(clamp((h >> 27) % 2u, 0u, 1u)), t1.get_depth(clamp((h >> 27) % 2u, 0u, 1u)));
    auto got = t1.sample(own1, float3(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0), axis(mix(h + 2u), size.z, 0.5f, 0)) / size, level(float((h >> 27) % 2u)));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 3u] = word;
    }
    {
    uint h = mix(i * 9268u + in[1]);
    float3 size = float3(4.0f, 6.0f, 5.0f);
    auto got = t1.sample(own2, float3(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0), axis(mix(h + 2u), size.z, 0.5f, 0)));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 4u] = word;
    }
    {
    uint h = mix(i * 36131u + in[4]);
    float3 size = float3(t1.get_width(0), t1.get_height(0), t1.get_depth(0));
    auto got = t1.sample(clamps, float3(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1), axis(mix(h + 2u), size.z, 0.5f, 1)) / size, level(1.0f), int3(-2, -3, 1));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 5u] = word;
    }
    {
    uint h = mix(i * 61521u + in[4]);
    float3 size = float3(4.0f, 6.0f, 5.0f);
    auto got = t1.sample(sampled_8_own3, float3(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0), axis(mix(h + 2u), size.z, 0.5f, 0)));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 6u] = word;
    }
    {
    uint h = mix(i * 8826u + in[6]);
    float3 size = float3(4.0f, 6.0f, 5.0f);
    auto got = t1.sample(repeats, float3(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0), axis(mix(h + 2u), size.z, 0.5f, 0)) / size);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 7u] = word;
    }
}

constexpr sampler sampled_9_own2(filter::nearest, r_address::clamp_to_zero, s_address::clamp_to_zero, coord::pixel, t_address::clamp_to_edge);
vertex void sampled_9(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture1d_array<float, access::sample> t0 [[texture(0)]],
    array<texture2d<float, access::sample>, 2> t1 [[texture(1)]],
    depth2d<float, access::sample> t2 [[texture(3)]],
    sampler repeats [[sampler(0)]],
    sampler clamps [[sampler(1)]],
    uint i [[vertex_id]]) {
    constexpr sampler own0(compare_func::greater_equal, address::mirrored_repeat, mip_filter::nearest, mag_filter::nearest, min_filter::nearest);
    constexpr sampler own1(s_address::mirrored_repeat, r_address::clamp_to_zero, t_address::mirrored_repeat, filter::nearest);
    {
    uint h = mix(i * 6758u + in[0]);
    float size = float(t0.get_width());
    auto got = t0.sample(repeats, axis(mix(h + 0u), size, 0.5f, 0) / size, 1u);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 0u] = word;
    }
    {
    uint h = mix(i * 60928u + in[5]);
    float2 size = float2(t1[in[0] & 1u].get_width(0), t1[in[0] & 1u].get_height(0));
    auto got = t1[in[0] & 1u].sample(repeats, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, level(0.0f));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 1u] = word;
    }
    {
    uint h = mix(i * 10685u + in[6]);
    float2 size = float2(t2.get_width(clamp((h >> 27) % 3u, 0u, 2u)), t2.get_height(clamp((h >> 27) % 3u, 0u, 2u)));
    auto got = t2.sample(own0, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, level(float((h >> 27) % 3u)));
    uint word = uint((got * 4096.0f));
    out[i * 8u + 2u] = word;
    }
    {
    uint h = mix(i * 13456u + in[2]);
    uint2 size = uint2(float2(t2.get_width(1), t2.get_height(1)));
    auto got = t2.read(uint2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), 1u);
    uint word = uint((got * 4096.0f));
    out[i * 8u + 3u] = word;
    }
    {
    uint h = mix(i * 25358u + in[4]);
    float size = float(8.0f);
    auto got = t0.sample(clamps, axis(mix(h + 0u), size, 0.5f, 0) / size, 1u);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 4u] = word;
    }
    {
    uint h = mix(i * 50144u + in[4]);
    float size = float(8.0f);
    auto got = t0.sample(own1, axis(mix(h + 0u), size, 0.5f, 0) / size, (h >> 24) % 3u);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 5u] = word;
    }
    {
    uint h = mix(i * 30244u + in[1]);
    float size = float(t0.get_width());
    auto got = t0.sample(sampled_9_own2, axis(mix(h + 0u), size, 0.5f, 0), (h >> 24) % 3u);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 6u] = word;
    }
    {
    uint h = mix(i * 47851u + in[0]);
    float size = float(8.0f);
    auto got = t0.sample(clamps, axis(mix(h + 0u), size, 0.5f, 0) / size, (h >> 24) % 3u);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 7u] = word;
    }
}

fragment void sampled_10(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d_array<float, access::sample> t0 [[texture(0)]],
    sampler repeats [[sampler(0)]],
    sampler clamps [[sampler(1)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    constexpr sampler own0(t_address::clamp_to_edge, s_address::clamp_to_edge, r_address::clamp_to_edge, filter::nearest, mip_filter::nearest);
    constexpr sampler own1(t_address::mirrored_repeat, filter::nearest, mip_filter::nearest, r_address::repeat, s_address::clamp_to_edge);
    constexpr sampler own2(min_filter::nearest, address::clamp_to_edge, mag_filter::nearest, mip_filter::nearest);
    constexpr sampler own3(address::clamp_to_edge, mip_filter::nearest, mag_filter::nearest, min_filter::nearest);
    constexpr sampler own4(t_address::clamp_to_border, filter::nearest, r_address::clamp_to_edge, border_color::opaque_white, s_address::repeat);
    {
    uint h = mix(i * 55003u + in[1]);
    float2 size = float2(t0.get_width(0), t0.get_height(0));
    auto got = t0.sample(clamps, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, (h >> 24) % 3u);
    uint word = (uint((got.x))) * 31u + uint((got.y));
    out[i * 8u + 0u] = word;
    }
    {
    uint h = mix(i * 49301u + in[0]);
    float2 size = float2(6.0f, 6.0f);
    auto got = t0.sample(repeats, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, (h >> 24) % 3u);
    uint word = (uint((got.x))) * 31u + uint((got.y));
    out[i * 8u + 1u] = word;
    }
    {
    uint h = mix(i * 7432u + in[2]);
    float2 size = float2(6.0f, 6.0f);
    auto got = t0.gather(own0, float2(axis(mix(h + 0u), size.x, 1.0f, 0), axis(mix(h + 1u), size.y, 1.0f, 0)) / size, (h >> 24) % 3u, int2(0), component::x);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 2u] = word;
    }
    {
    uint h = mix(i * 62948u + in[3]);
    float2 size = float2(t0.get_width(clamp((h >> 27) % 2u, 0u, 1u)), t0.get_height(clamp((h >> 27) % 2u, 0u, 1u)));
    auto got = t0.sample(own1, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, (h >> 24) % 3u, level(float((h >> 27) % 2u)));
    uint word = (uint((got.x))) * 31u + uint((got.y));
    out[i * 8u + 3u] = word;
    }
    {
    uint h = mix(i * 30087u + in[3]);
    float2 size = float2(t0.get_width(0), t0.get_height(0));
    auto got = t0.gather(own2, float2(axis(mix(h + 0u), size.x, 1.0f, 0), axis(mix(h + 1u), size.y, 1.0f, 0)) / size, 0u, int2(0), component::x);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 4u] = word;
    }
    {
    uint h = mix(i * 57679u + in[6]);
    float2 size = float2(6.0f, 6.0f);
    auto got = t0.gather(own3, float2(axis(mix(h + 0u), size.x, 1.0f, 1), axis(mix(h + 1u), size.y, 1.0f, 1)) / size, (h >> 24) % 3u, int2(2, 0), component::x);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 5u] = word;
    }
    {
    uint h = mix(i * 27382u + in[4]);
    float2 size = float2(6.0f, 6.0f);
    auto got = t0.sample(repeats, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, 0u, level(0.0f));
    uint word = (uint((got.x))) * 31u + uint((got.y));
    out[i * 8u + 6u] = word;
    }
    {
    uint h = mix(i * 29607u + in[0]);
    float2 size = float2(6.0f, 6.0f);
    auto got = t0.sample(own4, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, 2u);
    uint word = (uint((got.x))) * 31u + uint((got.y));
    out[i * 8u + 7u] = word;
    }
}

#if __METAL_VERSION__ >= 230
constexpr sampler sampled_11_own2(r_address::clamp_to_edge, filter::nearest, s_address::clamp_to_edge, compare_func::less_equal, t_address::clamp_to_edge, mip_filter::nearest);
constexpr sampler sampled_11_own3(t_address::mirrored_repeat, s_address::repeat, filter::nearest, compare_func::never, r_address::repeat);
constexpr sampler sampled_11_own5(min_filter::nearest, mag_filter::nearest, compare_func::greater_equal, mip_filter::nearest, address::clamp_to_edge);
vertex void sampled_11(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    depth2d_array<float, access::sample> t0 [[texture(0)]],
    depth2d<float, access::sample> t1 [[texture(1)]],
    texture3d<float, access::sample> t2 [[texture(2)]],
    uint i [[vertex_id]]) {
    constexpr sampler own0(compare_func::less, r_address::mirrored_repeat, filter::nearest, t_address::repeat, s_address::mirrored_repeat);
    constexpr sampler own1(mag_filter::nearest, compare_func::equal, min_filter::nearest, address::clamp_to_edge);
    constexpr sampler own4(mip_filter::nearest, min_filter::nearest, compare_func::equal, address::mirrored_repeat, mag_filter::nearest);
    {
    uint h = mix(i * 4410u + in[3]);
    float2 size = float2(4.0f, 4.0f);
    auto got = t0.sample(own0, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, 0u, level(0.0f));
    uint word = uint((got * 4096.0f));
    out[i * 8u + 0u] = word;
    }
    {
    uint h = mix(i * 27297u + in[1]);
    float beside = float(1u + (h >> 5) % 677u) / 4096.0f;
    float2 size = float2(8.0f, 6.0f);
    uint word = uint(t1.sample_compare(own1, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, beside));
    out[i * 8u + 1u] = word;
    }
    {
    uint h = mix(i * 85u + in[1]);
    uint3 size = uint3(float3(2.0f, 3.0f, 2.0f));
    auto got = t2.read(ushort3(mix(h + 0u) % size.x, mix(h + 1u) % size.y, mix(h + 2u) % size.z), ushort(1u));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 2u] = word;
    }
    {
    uint h = mix(i * 27360u + in[0]);
    float2 size = float2(8.0f, 6.0f);
    auto got = t1.gather(sampled_11_own2, float2(axis(mix(h + 0u), size.x, 1.0f, 1), axis(mix(h + 1u), size.y, 1.0f, 1)) / size, int2(0, -1));
    uint word = (((uint((got.x * 4096.0f))) * 31u + uint((got.y * 4096.0f))) * 31u + uint((got.z * 4096.0f))) * 31u + uint((got.w * 4096.0f));
    out[i * 8u + 3u] = word;
    }
    {
    uint h = mix(i * 17228u + in[7]);
    float2 size = float2(t1.get_width(0), t1.get_height(0));
    auto got = t1.gather(sampled_11_own3, float2(axis(mix(h + 0u), size.x, 1.0f, 1), axis(mix(h + 1u), size.y, 1.0f, 1)) / size, int2(-1, 0));
    uint word = (((uint((got.x * 4096.0f))) * 31u + uint((got.y * 4096.0f))) * 31u + uint((got.z * 4096.0f))) * 31u + uint((got.w * 4096.0f));
    out[i * 8u + 4u] = word;
    }
    {
    uint h = mix(i * 38028u + in[1]);
    uint3 size = uint3(float3(2.0f, 3.0f, 2.0f));
    auto got = t2.read(ushort3(mix(h + 0u) % size.x, mix(h + 1u) % size.y, mix(h + 2u) % size.z), ushort(1u));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 5u] = word;
    }
    {
    uint h = mix(i * 1293u + in[7]);
    float beside = float(1u + (h >> 5) % 1656u) / 4096.0f;
    float2 size = float2(8.0f, 6.0f);
    uint word = uint(t1.sample_compare(own4, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, beside, level(0.0f - 0.25f)));
    out[i * 8u + 6u] = word;
    }
    {
    uint h = mix(i * 17733u + in[0]);
    float2 size = float2(t1.get_width(0), t1.get_height(0));
    auto got = t1.gather(sampled_11_own5, float2(axis(mix(h + 0u), size.x, 1.0f, 0), axis(mix(h + 1u), size.y, 1.0f, 0)) / size, int2(0));
    uint word = (((uint((got.x * 4096.0f))) * 31u + uint((got.y * 4096.0f))) * 31u + uint((got.z * 4096.0f))) * 31u + uint((got.w * 4096.0f));
    out[i * 8u + 7u] = word;
    }
}
#endif

constexpr sampler sampled_12_own5(address::clamp_to_edge, coord::pixel, min_filter::nearest, mag_filter::nearest);
fragment void sampled_12(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d_array<int, access::sample> t0 [[texture(0)]],
    texture2d_array<int, access::sample> t1 [[texture(1)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    constexpr sampler own0(mag_filter::nearest, address::clamp_to_zero, min_filter::nearest, mip_filter::nearest);
    constexpr sampler own1(r_address::mirrored_repeat, s_address::repeat, t_address::mirrored_repeat, mip_filter::nearest, filter::nearest);
    constexpr sampler own2(mip_filter::nearest, mag_filter::nearest, min_filter::nearest, address::clamp_to_edge);
    constexpr sampler own3(min_filter::nearest, address::mirrored_repeat, mag_filter::nearest, mip_filter::nearest);
    constexpr sampler own4(r_address::clamp_to_zero, filter::nearest, t_address::clamp_to_edge, coord::pixel, s_address::clamp_to_zero);
    constexpr sampler own6(address::clamp_to_edge, mag_filter::nearest, min_filter::nearest, coord::pixel);
    {
    uint h = mix(i * 64448u + in[6]);
    float2 size = float2(t0.get_width(clamp((h >> 27) % 2u, 0u, 1u)), t0.get_height(clamp((h >> 27) % 2u, 0u, 1u)));
    auto got = t0.sample(own0, float2(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1)) / size, 3u, level(float((h >> 27) % 2u)), int2(1, 3));
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 0u] = word;
    }
    {
    uint h = mix(i * 13680u + in[7]);
    uint2 size = uint2(float2(t1.get_width((h >> 27) % 2u), t1.get_height((h >> 27) % 2u)));
    auto got = t1.read(uint2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), 2u, (h >> 27) % 2u);
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 1u] = word;
    }
    {
    uint h = mix(i * 3289u + in[1]);
    float2 size = float2(4.0f, 8.0f);
    auto got = t1.sample(own1, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, 3u, level(0.0f));
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 2u] = word;
    }
    {
    uint h = mix(i * 41444u + in[5]);
    float2 size = float2(2.0f, 4.0f);
    auto got = t1.sample(own2, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, 1u, level(1.0f));
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 3u] = word;
    }
    {
    uint h = mix(i * 22245u + in[3]);
    float2 size = float2(2.0f, 4.0f);
    auto got = t1.sample(own3, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, (h >> 24) % 4u, level(1.0f));
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 4u] = word;
    }
    {
    uint h = mix(i * 21213u + in[2]);
    float2 size = float2(t1.get_width(0), t1.get_height(0));
    auto got = t1.gather(own4, float2(axis(mix(h + 0u), size.x, 1.0f, 0), axis(mix(h + 1u), size.y, 1.0f, 0)), 0u, int2(0), component::w);
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 5u] = word;
    }
    {
    uint h = mix(i * 63415u + in[1]);
    float2 size = float2(t0.get_width(0), t0.get_height(0));
    auto got = t0.sample(sampled_12_own5, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)), 1u, level(0.0f));
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 6u] = word;
    }
    {
    uint h = mix(i * 35645u + in[1]);
    float2 size = float2(t1.get_width(0), t1.get_height(0));
    auto got = t1.sample(own6, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)), (h >> 24) % 4u);
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 7u] = word;
    }
}

vertex void sampled_13(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d_array<int, access::sample> t0 [[texture(0)]],
    uint i [[vertex_id]]) {
    constexpr sampler own0(t_address::mirrored_repeat, s_address::clamp_to_zero, r_address::clamp_to_edge, filter::nearest);
    constexpr sampler own1(filter::nearest, r_address::mirrored_repeat, t_address::repeat, mip_filter::nearest, s_address::clamp_to_zero);
    constexpr sampler own2(t_address::mirrored_repeat, mip_filter::nearest, filter::nearest, r_address::clamp_to_edge, s_address::repeat);
    {
    uint h = mix(i * 33987u + in[1]);
    float2 size = float2(t0.get_width(0), t0.get_height(0));
    auto got = t0.sample(own0, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, (h >> 24) % 4u, level(1.0f));
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 0u] = word;
    }
    {
    uint h = mix(i * 48493u + in[5]);
    uint2 size = uint2(float2(2.0f, 4.0f));
    auto got = t0.read(ushort2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), ushort((h >> 24) % 4u), ushort(1u));
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 1u] = word;
    }
    {
    uint h = mix(i * 38457u + in[6]);
    uint2 size = uint2(float2(t0.get_width((h >> 27) % 2u), t0.get_height((h >> 27) % 2u)));
    auto got = t0.read(uint2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), (h >> 24) % 4u, (h >> 27) % 2u);
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 2u] = word;
    }
    {
    uint h = mix(i * 6819u + in[0]);
    float2 size = float2(t0.get_width(0), t0.get_height(0));
    auto got = t0.sample(own1, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, 2u, level(0.0f));
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 3u] = word;
    }
    {
    uint h = mix(i * 22027u + in[0]);
    float2 size = float2(t0.get_width(0), t0.get_height(0));
    auto got = t0.gather(own2, float2(axis(mix(h + 0u), size.x, 1.0f, 0), axis(mix(h + 1u), size.y, 1.0f, 0)) / size, (h >> 24) % 4u, int2(0), component::y);
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 4u] = word;
    }
    {
    uint h = mix(i * 22993u + in[0]);
    uint2 size = uint2(float2(t0.get_width((h >> 27) % 2u), t0.get_height((h >> 27) % 2u)));
    auto got = t0.read(uint2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), (h >> 24) % 4u, (h >> 27) % 2u);
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 5u] = word;
    }
    {
    uint h = mix(i * 6775u + in[3]);
    uint2 size = uint2(float2(t0.get_width((h >> 27) % 2u), t0.get_height((h >> 27) % 2u)));
    auto got = t0.read(uint2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), (h >> 24) % 4u, (h >> 27) % 2u);
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 6u] = word;
    }
    {
    uint h = mix(i * 40269u + in[7]);
    uint2 size = uint2(float2(t0.get_width(0), t0.get_height(0)));
    auto got = t0.read(ushort2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), ushort((h >> 24) % 4u), ushort(0u));
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 7u] = word;
    }
}

fragment void sampled_14(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d_array<int, access::sample> t0 [[texture(0)]],
    texture2d<float, access::sample> t1 [[texture(1)]],
    sampler repeats [[sampler(0)]],
    sampler clamps [[sampler(1)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    constexpr sampler own0(t_address::repeat, r_address::repeat, filter::nearest, s_address::clamp_to_edge);
    constexpr sampler own1(mip_filter::nearest, s_address::repeat, filter::nearest, t_address::clamp_to_zero, r_address::mirrored_repeat);
    constexpr sampler own2(t_address::repeat, s_address::clamp_to_edge, mip_filter::nearest, r_address::mirrored_repeat, filter::nearest, lod_clamp(1.0f, 1.0f));
    constexpr sampler own3(mip_filter::nearest, min_filter::nearest, address::repeat, mag_filter::nearest, lod_clamp(2.0f, 2.0f));
    constexpr sampler own4(address::clamp_to_edge, mag_filter::nearest, mip_filter::nearest, min_filter::nearest);
    {
    uint h = mix(i * 57529u + in[6]);
    float2 size = float2(t0.get_width(0), t0.get_height(0));
    auto got = t0.sample(own0, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, (h >> 24) % 4u);
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 0u] = word;
    }
    {
    uint h = mix(i * 57885u + in[4]);
    float2 size = float2(7.0f, 5.0f);
    auto got = t1.gather(repeats, float2(axis(mix(h + 0u), size.x, 1.0f, 0), axis(mix(h + 1u), size.y, 1.0f, 0)) / size, int2(0), component::x);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 1u] = word;
    }
    {
    uint h = mix(i * 42722u + in[7]);
    float2 size = float2(7.0f, 5.0f);
    auto got = t1.sample(own1, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, level(0.0f));
    uint word = uint((got.x));
    out[i * 8u + 2u] = word;
    }
    {
    uint h = mix(i * 44165u + in[2]);
    float2 size = float2(t0.get_width(clamp((h >> 27) % 2u, 1u, 1u)), t0.get_height(clamp((h >> 27) % 2u, 1u, 1u)));
    auto got = t0.sample(own2, float2(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1)) / size, 2u, level(float((h >> 27) % 2u)), int2(0, 2));
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 3u] = word;
    }
    {
    uint h = mix(i * 20013u + in[6]);
    float2 size = float2(4.0f, 8.0f);
    auto got = t0.sample(clamps, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, (h >> 24) % 4u);
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 4u] = word;
    }
    {
    uint h = mix(i * 61772u + in[6]);
    float2 size = float2(t1.get_width(clamp((h >> 27) % 3u, 2u, 2u)), t1.get_height(clamp((h >> 27) % 3u, 2u, 2u)));
    auto got = t1.sample(own3, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, level(float((h >> 27) % 3u)));
    uint word = uint((got.x));
    out[i * 8u + 5u] = word;
    }
    {
    uint h = mix(i * 14309u + in[4]);
    uint2 size = uint2(float2(t1.get_width(0), t1.get_height(0)));
    auto got = t1.read(uint2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), 0u);
    uint word = uint((got.x));
    out[i * 8u + 6u] = word;
    }
    {
    uint h = mix(i * 39030u + in[0]);
    float2 size = float2(t1.get_width(2), t1.get_height(2));
    auto got = t1.sample(own4, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, level(2.0f - 0.25f));
    uint word = uint((got.x));
    out[i * 8u + 7u] = word;
    }
}

constexpr sampler sampled_15_own0(mag_filter::nearest, min_filter::nearest, mip_filter::nearest, address::clamp_to_zero);
constexpr sampler sampled_15_own2(compare_func::equal, r_address::repeat, t_address::repeat, s_address::clamp_to_edge, filter::nearest);
vertex void sampled_15(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d_array<int, access::sample> t0 [[texture(0)]],
    texture2d_array<int, access::sample> t1 [[texture(1)]],
    depth2d_array<float, access::sample> t2 [[texture(2)]],
    sampler clamps [[sampler(1)]],
    uint i [[vertex_id]]) {
    constexpr sampler own1(filter::nearest, s_address::clamp_to_edge, r_address::clamp_to_zero, t_address::clamp_to_edge, mip_filter::nearest);
    constexpr sampler own3(s_address::clamp_to_zero, r_address::clamp_to_zero, coord::pixel, filter::nearest, t_address::clamp_to_zero);
    {
    uint h = mix(i * 20019u + in[0]);
    float2 size = float2(t0.get_width(clamp((h >> 27) % 2u, 0u, 1u)), t0.get_height(clamp((h >> 27) % 2u, 0u, 1u)));
    auto got = t0.sample(sampled_15_own0, float2(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1)) / size, 2u, level(float((h >> 27) % 2u)), int2(1, 0));
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 0u] = word;
    }
    {
    uint h = mix(i * 57180u + in[1]);
    float2 size = float2(t1.get_width(0), t1.get_height(0));
    auto got = t1.gather(own1, float2(axis(mix(h + 0u), size.x, 1.0f, 0), axis(mix(h + 1u), size.y, 1.0f, 0)) / size, 3u, int2(0), component::y);
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 1u] = word;
    }
    {
    uint h = mix(i * 42673u + in[7]);
    uint2 size = uint2(float2(t2.get_width(0), t2.get_height(0)));
    auto got = t2.read(uint2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), (h >> 24) % 3u, 0u);
    uint word = uint((got * 4096.0f));
    out[i * 8u + 2u] = word;
    }
    {
    uint h = mix(i * 57701u + in[6]);
    float beside = float(1u + (h >> 5) % 1504u) / 4096.0f;
    float2 size = float2(4.0f, 4.0f);
    uint word = uint(t2.sample_compare(sampled_15_own2, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, 1u, beside));
    out[i * 8u + 3u] = word;
    }
    {
    uint h = mix(i * 45235u + in[6]);
    uint2 size = uint2(float2(2.0f, 4.0f));
    auto got = t1.read(uint2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), 0u, 1u);
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 4u] = word;
    }
    {
    uint h = mix(i * 12641u + in[6]);
    uint2 size = uint2(float2(t0.get_width(0), t0.get_height(0)));
    auto got = t0.read(uint2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), (h >> 24) % 4u, 0u);
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 5u] = word;
    }
    {
    uint h = mix(i * 21240u + in[4]);
    float2 size = float2(t1.get_width(0), t1.get_height(0));
    auto got = t1.gather(clamps, float2(axis(mix(h + 0u), size.x, 1.0f, 0), axis(mix(h + 1u), size.y, 1.0f, 0)) / size, 1u, int2(0), component::w);
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 6u] = word;
    }
    {
    uint h = mix(i * 26689u + in[2]);
    float2 size = float2(t0.get_width(0), t0.get_height(0));
    auto got = t0.gather(own3, float2(axis(mix(h + 0u), size.x, 1.0f, 0), axis(mix(h + 1u), size.y, 1.0f, 0)), (h >> 24) % 4u, int2(0), component::w);
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 7u] = word;
    }
}
