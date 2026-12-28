// metal-std: metal4.0
//
// Owned fixture: kernels that sample, gather, compare and read textures, drawn by lot by
// scripts/drawn-programs/sampled_textures.py. Every place lies a quarter of a texel or more from
// where two texels meet. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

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

kernel void sampled_0(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture1d_array<float, access::sample> t0 [[texture(0)]],
    sampler repeats [[sampler(0)]],
    uint i [[thread_position_in_grid]]) {
    constexpr sampler own0(coord::pixel, t_address::clamp_to_zero, r_address::clamp_to_edge, s_address::clamp_to_edge, filter::nearest);
    constexpr sampler own1(min_filter::nearest, mag_filter::nearest, address::clamp_to_border, border_color::opaque_black);
    constexpr sampler own2(filter::nearest, t_address::clamp_to_edge, r_address::clamp_to_edge, coord::pixel, s_address::clamp_to_zero);
    constexpr sampler own3(r_address::clamp_to_zero, s_address::clamp_to_edge, coord::pixel, filter::nearest, t_address::clamp_to_zero);
    {
    uint h = mix(i * 16717u + in[1]);
    uint size = uint(float(8.0f));
    auto got = t0.read(ushort(mix(h + 0u) % size), ushort((h >> 24) % 3u));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 0u] = word;
    }
    {
    uint h = mix(i * 31973u + in[0]);
    uint size = uint(float(8.0f));
    auto got = t0.read(ushort(mix(h + 0u) % size), ushort((h >> 24) % 3u));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 1u] = word;
    }
    {
    uint h = mix(i * 47287u + in[3]);
    float size = float(8.0f);
    auto got = t0.sample(own0, axis(mix(h + 0u), size, 0.5f, 0), 0u);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 2u] = word;
    }
    {
    uint h = mix(i * 60720u + in[0]);
    uint size = uint(float(t0.get_width()));
    auto got = t0.read(uint(mix(h + 0u) % size), 2u);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 3u] = word;
    }
    {
    uint h = mix(i * 58693u + in[6]);
    float size = float(8.0f);
    auto got = t0.sample(own1, axis(mix(h + 0u), size, 0.5f, 0) / size, 2u);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 4u] = word;
    }
    {
    uint h = mix(i * 34141u + in[6]);
    float size = float(t0.get_width());
    auto got = t0.sample(own2, axis(mix(h + 0u), size, 0.5f, 0), (h >> 24) % 3u);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 5u] = word;
    }
    {
    uint h = mix(i * 25146u + in[2]);
    float size = float(8.0f);
    auto got = t0.sample(own3, axis(mix(h + 0u), size, 0.5f, 0), (h >> 24) % 3u);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 6u] = word;
    }
    {
    uint h = mix(i * 56428u + in[1]);
    float size = float(t0.get_width());
    auto got = t0.sample(repeats, axis(mix(h + 0u), size, 0.5f, 0) / size, (h >> 24) % 3u);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 7u] = word;
    }
}

constexpr sampler sampled_1_own1(border_color::opaque_white, s_address::clamp_to_border, t_address::repeat, filter::nearest, r_address::clamp_to_edge);
constexpr sampler sampled_1_own7(mag_filter::nearest, min_filter::nearest, address::clamp_to_zero, coord::pixel);
kernel void sampled_1(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d_array<half, access::sample> t0 [[texture(0)]],
    array<texture2d<float, access::sample>, 2> t1 [[texture(1)]],
    uint i [[thread_position_in_grid]]) {
    constexpr sampler own0(mip_filter::nearest, r_address::mirrored_repeat, border_color::transparent_black, s_address::mirrored_repeat, lod_clamp(1.0f, 1.0f), filter::nearest, t_address::clamp_to_border);
    constexpr sampler own2(lod_clamp(0.0f, 1.0f), mip_filter::nearest, address::clamp_to_edge, min_filter::nearest, mag_filter::nearest);
    constexpr sampler own3(filter::nearest, s_address::clamp_to_zero, r_address::mirrored_repeat, t_address::repeat);
    constexpr sampler own4(coord::pixel, t_address::clamp_to_zero, filter::nearest, r_address::clamp_to_zero, s_address::clamp_to_zero);
    constexpr sampler own5(s_address::repeat, mip_filter::nearest, filter::nearest, t_address::clamp_to_edge, r_address::mirrored_repeat);
    constexpr sampler own6(filter::nearest, s_address::clamp_to_edge, r_address::clamp_to_edge, t_address::clamp_to_edge, coord::pixel);
    {
    uint h = mix(i * 10462u + in[4]);
    float2 size = float2(t0.get_width(0), t0.get_height(0));
    auto got = t0.gather(own0, float2(axis(mix(h + 0u), size.x, 1.0f, 0), axis(mix(h + 1u), size.y, 1.0f, 0)) / size, 0u, int2(0), component::x);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 0u] = word;
    }
    {
    uint h = mix(i * 46178u + in[6]);
    float2 size = float2(t1[in[7] & 1u].get_width(0), t1[in[7] & 1u].get_height(0));
    auto got = t1[in[7] & 1u].gather(sampled_1_own1, float2(axis(mix(h + 0u), size.x, 1.0f, 0), axis(mix(h + 1u), size.y, 1.0f, 0)) / size, int2(0), component::x);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 1u] = word;
    }
    {
    uint h = mix(i * 20340u + in[4]);
    float2 size = float2(3.0f, 3.0f);
    auto got = t0.sample(own2, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, 2u, level(1.0f + 0.25f));
    uint word = (uint((got.x))) * 31u + uint((got.y));
    out[i * 8u + 2u] = word;
    }
    {
    uint h = mix(i * 10287u + in[3]);
    float2 size = float2(7.0f, 5.0f);
    auto got = t1[in[0] & 1u].sample(own3, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, level(1.0f));
    uint word = uint((got.x));
    out[i * 8u + 3u] = word;
    }
    {
    uint h = mix(i * 8718u + in[2]);
    float2 size = float2(6.0f, 6.0f);
    auto got = t0.sample(own4, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)), (h >> 24) % 3u, level(0.0f));
    uint word = (uint((got.x))) * 31u + uint((got.y));
    out[i * 8u + 4u] = word;
    }
    {
    uint h = mix(i * 22342u + in[1]);
    float2 size = float2(t0.get_width(0), t0.get_height(0));
    auto got = t0.gather(own5, float2(axis(mix(h + 0u), size.x, 1.0f, 0), axis(mix(h + 1u), size.y, 1.0f, 0)) / size, (h >> 24) % 3u, int2(0), component::x);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 5u] = word;
    }
    {
    uint h = mix(i * 12316u + in[3]);
    float2 size = float2(t0.get_width(0), t0.get_height(0));
    auto got = t0.gather(own6, float2(axis(mix(h + 0u), size.x, 1.0f, 0), axis(mix(h + 1u), size.y, 1.0f, 0)), 1u, int2(0), component::x);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 6u] = word;
    }
    {
    uint h = mix(i * 29482u + in[6]);
    float2 size = float2(t1[in[5] & 1u].get_width(0), t1[in[5] & 1u].get_height(0));
    auto got = t1[in[5] & 1u].sample(sampled_1_own7, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 7u] = word;
    }
}

constexpr sampler sampled_2_own1(t_address::mirrored_repeat, r_address::repeat, s_address::clamp_to_edge, filter::nearest);
constexpr sampler sampled_2_own3(s_address::clamp_to_zero, filter::nearest, r_address::repeat, t_address::repeat, lod_clamp(1.0f, 2.0f), mip_filter::nearest);
constexpr sampler sampled_2_own5(filter::nearest, t_address::clamp_to_edge, s_address::repeat, r_address::clamp_to_zero);
kernel void sampled_2(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    array<texture2d<ushort, access::sample>, 2> t0 [[texture(0)]],
    uint i [[thread_position_in_grid]]) {
    constexpr sampler own0(mip_filter::nearest, address::clamp_to_edge, min_filter::nearest, lod_clamp(0.0f, 0.0f), mag_filter::nearest);
    constexpr sampler own2(t_address::clamp_to_edge, r_address::clamp_to_edge, filter::nearest, coord::pixel, s_address::clamp_to_zero);
    constexpr sampler own4(r_address::clamp_to_edge, t_address::clamp_to_edge, lod_clamp(1.0f, 2.0f), filter::nearest, mip_filter::nearest, s_address::clamp_to_zero);
    {
    uint h = mix(i * 61652u + in[3]);
    uint2 size = uint2(float2(t0[in[5] & 1u].get_width(0), t0[in[5] & 1u].get_height(0)));
    auto got = t0[in[5] & 1u].read(ushort2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), ushort(0u));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 0u] = word;
    }
    {
    uint h = mix(i * 21911u + in[1]);
    float2 size = float2(16.0f, 4.0f);
    auto got = t0[in[3] & 1u].gather(own0, float2(axis(mix(h + 0u), size.x, 1.0f, 1), axis(mix(h + 1u), size.y, 1.0f, 1)) / size, int2(-2, -1), component::z);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 1u] = word;
    }
    {
    uint h = mix(i * 11769u + in[2]);
    float2 size = float2(t0[in[2] & 1u].get_width(0), t0[in[2] & 1u].get_height(0));
    auto got = t0[in[2] & 1u].sample(sampled_2_own1, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, level(0.0f));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 2u] = word;
    }
    {
    uint h = mix(i * 50973u + in[1]);
    uint2 size = uint2(float2(t0[in[4] & 1u].get_width((h >> 27) % 3u), t0[in[4] & 1u].get_height((h >> 27) % 3u)));
    auto got = t0[in[4] & 1u].read(ushort2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), ushort((h >> 27) % 3u));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 3u] = word;
    }
    {
    uint h = mix(i * 25934u + in[5]);
    float2 size = float2(t0[in[0] & 1u].get_width(0), t0[in[0] & 1u].get_height(0));
    auto got = t0[in[0] & 1u].sample(own2, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)), level(0.0f));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 4u] = word;
    }
    {
    uint h = mix(i * 31851u + in[0]);
    float2 size = float2(4.0f, 1.0f);
    auto got = t0[in[3] & 1u].sample(sampled_2_own3, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, level(2.0f + 0.25f));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 5u] = word;
    }
    {
    uint h = mix(i * 19577u + in[4]);
    float2 size = float2(16.0f, 4.0f);
    auto got = t0[in[4] & 1u].gather(own4, float2(axis(mix(h + 0u), size.x, 1.0f, 0), axis(mix(h + 1u), size.y, 1.0f, 0)) / size, int2(0), component::y);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 6u] = word;
    }
    {
    uint h = mix(i * 52950u + in[4]);
    float2 size = float2(16.0f, 4.0f);
    auto got = t0[in[1] & 1u].sample(sampled_2_own5, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, level(0.0f));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 7u] = word;
    }
}

kernel void sampled_3(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d_array<float, access::sample> t0 [[texture(0)]],
    texturecube<half, access::sample> t1 [[texture(1)]],
    uint i [[thread_position_in_grid]]) {
    constexpr sampler own0(mag_filter::nearest, address::repeat, mip_filter::nearest, lod_clamp(0.0f, 1.0f), min_filter::nearest);
    constexpr sampler own1(r_address::clamp_to_edge, mip_filter::nearest, t_address::clamp_to_edge, filter::nearest, s_address::clamp_to_edge);
    constexpr sampler own2(filter::nearest, t_address::repeat, s_address::mirrored_repeat, border_color::opaque_white, r_address::clamp_to_border, mip_filter::nearest);
    constexpr sampler own3(r_address::mirrored_repeat, t_address::clamp_to_zero, s_address::repeat, filter::nearest);
    constexpr sampler own4(r_address::clamp_to_edge, filter::nearest, t_address::mirrored_repeat, lod_clamp(1.0f, 1.0f), mip_filter::nearest, s_address::clamp_to_edge);
    constexpr sampler own5(mag_filter::nearest, min_filter::nearest, address::mirrored_repeat);
    {
    uint h = mix(i * 59592u + in[1]);
    float2 size = float2(3.0f, 3.0f);
    auto got = t0.sample(own0, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, (h >> 24) % 3u, level(1.0f));
    uint word = (uint((got.x))) * 31u + uint((got.y));
    out[i * 8u + 0u] = word;
    }
    {
    uint h = mix(i * 50402u + in[3]);
    float2 size = float2(t1.get_width(0), t1.get_height(0));
    auto got = t1.gather(own1, toward((h >> 21) % 6u, (float2(axis(mix(h + 0u), size.x, 1.0f, 2), axis(mix(h + 1u), size.y, 1.0f, 2))) / size), component::z);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 1u] = word;
    }
    {
    uint h = mix(i * 56u + in[1]);
    uint2 size = uint2(float2(t1.get_width((h >> 27) % 3u), t1.get_height((h >> 27) % 3u)));
    auto got = t1.read(ushort2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), ushort((h >> 21) % 6u), ushort((h >> 27) % 3u));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 2u] = word;
    }
    {
    uint h = mix(i * 7412u + in[6]);
    uint2 size = uint2(float2(t1.get_width((h >> 27) % 3u), t1.get_height((h >> 27) % 3u)));
    auto got = t1.read(uint2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), uint((h >> 21) % 6u), (h >> 27) % 3u);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 3u] = word;
    }
    {
    uint h = mix(i * 64686u + in[7]);
    float2 size = float2(6.0f, 6.0f);
    auto got = t0.gather(own2, float2(axis(mix(h + 0u), size.x, 1.0f, 0), axis(mix(h + 1u), size.y, 1.0f, 0)) / size, (h >> 24) % 3u, int2(0), component::x);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 4u] = word;
    }
    {
    uint h = mix(i * 64726u + in[3]);
    float2 size = float2(8.0f, 8.0f);
    auto got = t1.sample(own3, toward((h >> 21) % 6u, (float2(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1))) / size), level(0.0f));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 5u] = word;
    }
    {
    uint h = mix(i * 9967u + in[7]);
    float2 size = float2(t1.get_width(clamp((h >> 27) % 3u, 1u, 1u)), t1.get_height(clamp((h >> 27) % 3u, 1u, 1u)));
    auto got = t1.sample(own4, toward((h >> 21) % 6u, (float2(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1))) / size), level(float((h >> 27) % 3u)));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 6u] = word;
    }
    {
    uint h = mix(i * 34610u + in[3]);
    float2 size = float2(t0.get_width(0), t0.get_height(0));
    auto got = t0.sample(own5, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, (h >> 24) % 3u, level(1.0f));
    uint word = (uint((got.x))) * 31u + uint((got.y));
    out[i * 8u + 7u] = word;
    }
}

kernel void sampled_4(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d<ushort, access::sample> t0 [[texture(0)]],
    texture2d_array<int, access::sample> t1 [[texture(1)]],
    uint i [[thread_position_in_grid]]) {
    constexpr sampler own0(address::repeat, min_filter::nearest, mag_filter::nearest);
    constexpr sampler own1(lod_clamp(1.0f, 1.0f), t_address::mirrored_repeat, mip_filter::nearest, r_address::mirrored_repeat, s_address::clamp_to_zero, filter::nearest);
    constexpr sampler own2(coord::pixel, filter::nearest, r_address::clamp_to_zero, s_address::clamp_to_edge, t_address::clamp_to_zero);
    constexpr sampler own3(filter::nearest, t_address::clamp_to_edge, s_address::clamp_to_zero, coord::pixel, r_address::clamp_to_zero);
    {
    uint h = mix(i * 55299u + in[0]);
    float2 size = float2(5.0f, 3.0f);
    auto got = t0.gather(own0, float2(axis(mix(h + 0u), size.x, 1.0f, 1), axis(mix(h + 1u), size.y, 1.0f, 1)) / size, int2(0, 0), component::w);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 0u] = word;
    }
    {
    uint h = mix(i * 34511u + in[2]);
    float2 size = float2(t1.get_width(clamp((h >> 27) % 2u, 1u, 1u)), t1.get_height(clamp((h >> 27) % 2u, 1u, 1u)));
    auto got = t1.sample(own1, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, (h >> 24) % 4u, level(float((h >> 27) % 2u)));
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 1u] = word;
    }
    {
    uint h = mix(i * 44781u + in[0]);
    uint2 size = uint2(float2(5.0f, 3.0f));
    auto got = t0.read(ushort2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), ushort(0u));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 2u] = word;
    }
    {
    uint h = mix(i * 6242u + in[3]);
    uint2 size = uint2(float2(t0.get_width(0), t0.get_height(0)));
    auto got = t0.read(uint2(mix(h + 0u) % size.x, mix(h + 1u) % size.y));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 3u] = word;
    }
    {
    uint h = mix(i * 15450u + in[4]);
    uint2 size = uint2(float2(t0.get_width(0), t0.get_height(0)));
    auto got = t0.read(ushort2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), ushort(0u));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 4u] = word;
    }
    {
    uint h = mix(i * 38904u + in[1]);
    float2 size = float2(4.0f, 8.0f);
    auto got = t1.sample(own2, float2(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1)), 0u, int2(-2, -4));
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 5u] = word;
    }
    {
    uint h = mix(i * 8519u + in[1]);
    uint2 size = uint2(float2(4.0f, 8.0f));
    auto got = t1.read(ushort2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), ushort((h >> 24) % 4u), ushort(0u));
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 6u] = word;
    }
    {
    uint h = mix(i * 2806u + in[4]);
    float2 size = float2(5.0f, 3.0f);
    auto got = t0.sample(own3, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 7u] = word;
    }
}

kernel void sampled_5(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    array<texture2d<ushort, access::sample>, 2> t0 [[texture(0)]],
    texture1d<float, access::sample> t1 [[texture(2)]],
    texture1d<float, access::sample> t2 [[texture(3)]],
    sampler repeats [[sampler(0)]],
    sampler clamps [[sampler(1)]],
    uint i [[thread_position_in_grid]]) {
    constexpr sampler own0(t_address::mirrored_repeat, s_address::clamp_to_edge, r_address::repeat, filter::nearest);
    constexpr sampler own1(coord::pixel, r_address::clamp_to_zero, s_address::clamp_to_edge, filter::nearest, t_address::clamp_to_zero);
    constexpr sampler own2(r_address::clamp_to_zero, t_address::clamp_to_edge, s_address::clamp_to_zero, coord::pixel, filter::nearest);
    {
    uint h = mix(i * 60288u + in[1]);
    float2 size = float2(5.0f, 3.0f);
    auto got = t0[in[6] & 1u].sample(own0, float2(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1)) / size, int2(3, 0));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 0u] = word;
    }
    {
    uint h = mix(i * 6507u + in[5]);
    float size = float(9.0f);
    auto got = t1.sample(repeats, axis(mix(h + 0u), size, 0.5f, 0) / size);
    uint word = uint((got.x));
    out[i * 8u + 1u] = word;
    }
    {
    uint h = mix(i * 58682u + in[6]);
    uint size = uint(float(t2.get_width()));
    auto got = t2.read(uint(mix(h + 0u) % size));
    uint word = uint((got.x));
    out[i * 8u + 2u] = word;
    }
    {
    uint h = mix(i * 5623u + in[4]);
    float size = float(t1.get_width());
    auto got = t1.sample(own1, axis(mix(h + 0u), size, 0.5f, 0));
    uint word = uint((got.x));
    out[i * 8u + 3u] = word;
    }
    {
    uint h = mix(i * 33379u + in[6]);
    uint size = uint(float(9.0f));
    auto got = t1.read(uint(mix(h + 0u) % size));
    uint word = uint((got.x));
    out[i * 8u + 4u] = word;
    }
    {
    uint h = mix(i * 34325u + in[0]);
    float size = float(t1.get_width());
    auto got = t1.sample(own2, axis(mix(h + 0u), size, 0.5f, 0));
    uint word = uint((got.x));
    out[i * 8u + 5u] = word;
    }
    {
    uint h = mix(i * 49070u + in[0]);
    float size = float(9.0f);
    auto got = t1.sample(clamps, axis(mix(h + 0u), size, 0.5f, 0) / size);
    uint word = uint((got.x));
    out[i * 8u + 6u] = word;
    }
    {
    uint h = mix(i * 64187u + in[4]);
    uint size = uint(float(9.0f));
    auto got = t1.read(ushort(mix(h + 0u) % size));
    uint word = uint((got.x));
    out[i * 8u + 7u] = word;
    }
}

constexpr sampler sampled_6_own3(filter::nearest, r_address::clamp_to_zero, s_address::mirrored_repeat, t_address::clamp_to_zero);
constexpr sampler sampled_6_own4(address::mirrored_repeat, min_filter::nearest, mip_filter::nearest, compare_func::less, mag_filter::nearest);
kernel void sampled_6(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d<ushort, access::sample> t0 [[texture(0)]],
    depthcube<float, access::sample> t1 [[texture(1)]],
    uint i [[thread_position_in_grid]]) {
    constexpr sampler own0(filter::nearest, r_address::mirrored_repeat, s_address::mirrored_repeat, t_address::repeat);
    constexpr sampler own1(s_address::clamp_to_edge, compare_func::greater_equal, r_address::repeat, lod_clamp(1.0f, 1.0f), mip_filter::nearest, filter::nearest, t_address::clamp_to_edge);
    constexpr sampler own2(s_address::mirrored_repeat, mip_filter::nearest, compare_func::always, r_address::repeat, t_address::mirrored_repeat, filter::nearest);
    constexpr sampler own5(mag_filter::nearest, compare_func::not_equal, address::clamp_to_edge, min_filter::nearest);
    {
    uint h = mix(i * 8820u + in[0]);
    float2 size = float2(t0.get_width(0), t0.get_height(0));
    auto got = t0.gather(own0, float2(axis(mix(h + 0u), size.x, 1.0f, 1), axis(mix(h + 1u), size.y, 1.0f, 1)) / size, int2(0, 0), component::y);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 0u] = word;
    }
    {
    uint h = mix(i * 16393u + in[3]);
    float2 size = float2(4.0f, 4.0f);
    auto got = t1.sample(own1, toward((h >> 21) % 6u, (float2(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1))) / size), level(1.0f));
    uint word = uint((got * 4096.0f));
    out[i * 8u + 1u] = word;
    }
    {
    uint h = mix(i * 46549u + in[4]);
    uint2 size = uint2(float2(4.0f, 4.0f));
    auto got = t1.read(uint2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), uint((h >> 21) % 6u), 1u);
    uint word = uint((got * 4096.0f));
    out[i * 8u + 2u] = word;
    }
    {
    uint h = mix(i * 29635u + in[5]);
    uint2 size = uint2(float2(8.0f, 8.0f));
    auto got = t1.read(ushort2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), ushort((h >> 21) % 6u), ushort(0u));
    uint word = uint((got * 4096.0f));
    out[i * 8u + 3u] = word;
    }
    {
    uint h = mix(i * 26694u + in[3]);
    float2 size = float2(t1.get_width(clamp((h >> 27) % 2u, 0u, 1u)), t1.get_height(clamp((h >> 27) % 2u, 0u, 1u)));
    auto got = t1.sample(own2, toward((h >> 21) % 6u, (float2(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1))) / size), level(float((h >> 27) % 2u)));
    uint word = uint((got * 4096.0f));
    out[i * 8u + 4u] = word;
    }
    {
    uint h = mix(i * 53862u + in[4]);
    float2 size = float2(t0.get_width(0), t0.get_height(0));
    auto got = t0.gather(sampled_6_own3, float2(axis(mix(h + 0u), size.x, 1.0f, 0), axis(mix(h + 1u), size.y, 1.0f, 0)) / size, int2(0), component::y);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 5u] = word;
    }
    {
    uint h = mix(i * 41725u + in[0]);
    float beside = float(1u + (h >> 5) % 1575u) / 4096.0f;
    float2 size = float2(t1.get_width(1), t1.get_height(1));
    uint word = uint(t1.sample_compare(sampled_6_own4, toward((h >> 21) % 6u, (float2(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1))) / size), beside, level(1.0f - 0.25f)));
    out[i * 8u + 6u] = word;
    }
    {
    uint h = mix(i * 52661u + in[1]);
    float beside = float(1u + (h >> 5) % 727u) / 4096.0f;
    float2 size = float2(t1.get_width(0), t1.get_height(0));
    auto got = t1.gather_compare(own5, toward((h >> 21) % 6u, (float2(axis(mix(h + 0u), size.x, 1.0f, 2), axis(mix(h + 1u), size.y, 1.0f, 2))) / size), beside);
    uint word = uint(dot(got, float4(1.0f, 2.0f, 4.0f, 8.0f)));
    out[i * 8u + 7u] = word;
    }
}

constexpr sampler sampled_7_own0(min_filter::nearest, address::clamp_to_zero, mag_filter::nearest);
constexpr sampler sampled_7_own3(mip_filter::nearest, min_filter::nearest, mag_filter::nearest, address::repeat);
constexpr sampler sampled_7_own4(filter::nearest, t_address::mirrored_repeat, r_address::repeat, s_address::repeat, mip_filter::nearest);
kernel void sampled_7(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d_array<int, access::sample> t0 [[texture(0)]],
    depth2d_array<float, access::sample> t1 [[texture(1)]],
    texturecube<half, access::sample> t2 [[texture(2)]],
    sampler repeats [[sampler(0)]],
    uint i [[thread_position_in_grid]]) {
    constexpr sampler own1(t_address::repeat, filter::nearest, s_address::clamp_to_edge, r_address::mirrored_repeat, compare_func::greater_equal);
    constexpr sampler own2(s_address::clamp_to_edge, t_address::clamp_to_border, border_color::opaque_black, mip_filter::nearest, filter::nearest, r_address::clamp_to_edge);
    constexpr sampler own5(filter::nearest, mip_filter::nearest, r_address::clamp_to_edge, t_address::repeat, s_address::clamp_to_zero);
    {
    uint h = mix(i * 50922u + in[7]);
    float2 size = float2(t0.get_width(0), t0.get_height(0));
    auto got = t0.sample(sampled_7_own0, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, (h >> 24) % 4u);
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 0u] = word;
    }
    {
    uint h = mix(i * 47416u + in[2]);
    float2 size = float2(4.0f, 4.0f);
    auto got = t1.sample(own1, float2(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1)) / size, (h >> 24) % 3u, int2(2, -3));
    uint word = uint((got * 4096.0f));
    out[i * 8u + 1u] = word;
    }
    {
    uint h = mix(i * 11734u + in[7]);
    float2 size = float2(t2.get_width(clamp((h >> 27) % 3u, 0u, 2u)), t2.get_height(clamp((h >> 27) % 3u, 0u, 2u)));
    auto got = t2.sample(own2, toward((h >> 21) % 6u, (float2(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1))) / size), level(float((h >> 27) % 3u)));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 2u] = word;
    }
    {
    uint h = mix(i * 16883u + in[6]);
    float2 size = float2(8.0f, 8.0f);
    auto got = t2.gather(sampled_7_own3, toward((h >> 21) % 6u, (float2(axis(mix(h + 0u), size.x, 1.0f, 2), axis(mix(h + 1u), size.y, 1.0f, 2))) / size), component::x);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 3u] = word;
    }
    {
    uint h = mix(i * 33294u + in[4]);
    float2 size = float2(t0.get_width(clamp((h >> 27) % 2u, 0u, 1u)), t0.get_height(clamp((h >> 27) % 2u, 0u, 1u)));
    auto got = t0.sample(sampled_7_own4, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, 2u, level(float((h >> 27) % 2u)));
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 4u] = word;
    }
    {
    uint h = mix(i * 22178u + in[2]);
    float2 size = float2(4.0f, 8.0f);
    auto got = t0.gather(own5, float2(axis(mix(h + 0u), size.x, 1.0f, 0), axis(mix(h + 1u), size.y, 1.0f, 0)) / size, (h >> 24) % 4u, int2(0), component::y);
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 5u] = word;
    }
    {
    uint h = mix(i * 41633u + in[0]);
    float2 size = float2(t0.get_width(0), t0.get_height(0));
    auto got = t0.gather(repeats, float2(axis(mix(h + 0u), size.x, 1.0f, 0), axis(mix(h + 1u), size.y, 1.0f, 0)) / size, 2u, int2(0), component::x);
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 6u] = word;
    }
    {
    uint h = mix(i * 53853u + in[4]);
    float2 size = float2(4.0f, 8.0f);
    auto got = t0.gather(repeats, float2(axis(mix(h + 0u), size.x, 1.0f, 0), axis(mix(h + 1u), size.y, 1.0f, 0)) / size, (h >> 24) % 4u, int2(0), component::z);
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 7u] = word;
    }
}

kernel void sampled_8(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    depth2d_array<float, access::sample> t0 [[texture(0)]],
    array<texture2d<float, access::sample>, 2> t1 [[texture(1)]],
    texture2d_array<int, access::sample> t2 [[texture(3)]],
    uint i [[thread_position_in_grid]]) {
    constexpr sampler own0(compare_func::not_equal, filter::nearest, r_address::mirrored_repeat, t_address::clamp_to_edge, s_address::clamp_to_edge);
    constexpr sampler own1(mag_filter::nearest, min_filter::nearest, address::repeat, mip_filter::nearest);
    constexpr sampler own2(r_address::mirrored_repeat, s_address::clamp_to_edge, mip_filter::nearest, t_address::mirrored_repeat, filter::nearest);
    constexpr sampler own3(min_filter::nearest, compare_func::less, address::clamp_to_edge, mag_filter::nearest);
    constexpr sampler own4(r_address::clamp_to_edge, filter::nearest, s_address::clamp_to_edge, t_address::mirrored_repeat, compare_func::equal);
    constexpr sampler own5(mag_filter::nearest, address::repeat, min_filter::nearest, compare_func::less);
    {
    uint h = mix(i * 44644u + in[0]);
    float beside = float(1u + (h >> 5) % 285u) / 4096.0f;
    float2 size = float2(t0.get_width(0), t0.get_height(0));
    uint word = uint(t0.sample_compare(own0, float2(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1)) / size, 1u, beside, int2(1, -1)));
    out[i * 8u + 0u] = word;
    }
    {
    uint h = mix(i * 62846u + in[1]);
    float2 size = float2(2.0f, 2.0f);
    auto got = t1[in[5] & 1u].sample(own1, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, level(2.0f));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 1u] = word;
    }
    {
    uint h = mix(i * 11479u + in[3]);
    float2 size = float2(t2.get_width(clamp((h >> 27) % 2u, 0u, 1u)), t2.get_height(clamp((h >> 27) % 2u, 0u, 1u)));
    auto got = t2.sample(own2, float2(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1)) / size, (h >> 24) % 4u, level(float((h >> 27) % 2u)), int2(-2, 0));
    uint word = (((uint(int(got.x))) * 31u + uint(int(got.y))) * 31u + uint(int(got.z))) * 31u + uint(int(got.w));
    out[i * 8u + 2u] = word;
    }
    {
    uint h = mix(i * 59866u + in[2]);
    uint2 size = uint2(float2(t0.get_width(0), t0.get_height(0)));
    auto got = t0.read(ushort2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), ushort((h >> 24) % 3u), ushort(0u));
    uint word = uint((got * 4096.0f));
    out[i * 8u + 3u] = word;
    }
    {
    uint h = mix(i * 55648u + in[6]);
    float beside = float(1u + (h >> 5) % 831u) / 4096.0f;
    float2 size = float2(t0.get_width(0), t0.get_height(0));
    auto got = t0.gather_compare(own3, float2(axis(mix(h + 0u), size.x, 1.0f, 0), axis(mix(h + 1u), size.y, 1.0f, 0)) / size, (h >> 24) % 3u, beside, int2(0));
    uint word = uint(dot(got, float4(1.0f, 2.0f, 4.0f, 8.0f)));
    out[i * 8u + 4u] = word;
    }
    {
    uint h = mix(i * 18093u + in[5]);
    uint2 size = uint2(float2(t1[in[6] & 1u].get_width(2), t1[in[6] & 1u].get_height(2)));
    auto got = t1[in[6] & 1u].read(ushort2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), ushort(2u));
    uint word = uint((got.x));
    out[i * 8u + 5u] = word;
    }
    {
    uint h = mix(i * 42342u + in[0]);
    float2 size = float2(4.0f, 4.0f);
    auto got = t0.sample(own4, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, (h >> 24) % 3u);
    uint word = uint((got * 4096.0f));
    out[i * 8u + 6u] = word;
    }
    {
    uint h = mix(i * 50912u + in[0]);
    float beside = float(1u + (h >> 5) % 904u) / 4096.0f;
    float2 size = float2(t0.get_width(0), t0.get_height(0));
    uint word = uint(t0.sample_compare(own5, float2(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1)) / size, 2u, beside, level(0.0f), int2(-1, -2)));
    out[i * 8u + 7u] = word;
    }
}

kernel void sampled_9(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d<ushort, access::sample> t0 [[texture(0)]],
    depthcube<float, access::sample> t1 [[texture(1)]],
    texture1d_array<float, access::sample> t2 [[texture(2)]],
    uint i [[thread_position_in_grid]]) {
    constexpr sampler own0(mip_filter::nearest, t_address::repeat, filter::nearest, r_address::clamp_to_edge, s_address::repeat);
    constexpr sampler own1(t_address::clamp_to_edge, s_address::clamp_to_edge, r_address::clamp_to_edge, filter::nearest, coord::pixel);
    constexpr sampler own2(s_address::clamp_to_edge, filter::nearest, t_address::mirrored_repeat, r_address::clamp_to_edge, compare_func::never);
    {
    uint h = mix(i * 31475u + in[3]);
    uint2 size = uint2(float2(t0.get_width(1), t0.get_height(1)));
    auto got = t0.read(uint2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), 1u);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 0u] = word;
    }
    {
    uint h = mix(i * 21995u + in[5]);
    uint2 size = uint2(float2(t1.get_width((h >> 27) % 2u), t1.get_height((h >> 27) % 2u)));
    auto got = t1.read(ushort2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), ushort((h >> 21) % 6u), ushort((h >> 27) % 2u));
    uint word = uint((got * 4096.0f));
    out[i * 8u + 1u] = word;
    }
    {
    uint h = mix(i * 43463u + in[3]);
    uint size = uint(float(8.0f));
    auto got = t2.read(ushort(mix(h + 0u) % size), ushort(0u));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 2u] = word;
    }
    {
    uint h = mix(i * 9823u + in[0]);
    uint2 size = uint2(float2(16.0f, 4.0f));
    auto got = t0.read(ushort2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), ushort(0u));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 3u] = word;
    }
    {
    uint h = mix(i * 30068u + in[6]);
    float2 size = float2(16.0f, 4.0f);
    auto got = t0.gather(own0, float2(axis(mix(h + 0u), size.x, 1.0f, 1), axis(mix(h + 1u), size.y, 1.0f, 1)) / size, int2(-2, 0), component::x);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 4u] = word;
    }
    {
    uint h = mix(i * 61305u + in[2]);
    float size = float(t2.get_width());
    auto got = t2.sample(own1, axis(mix(h + 0u), size, 0.5f, 0), (h >> 24) % 3u);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 5u] = word;
    }
    {
    uint h = mix(i * 36698u + in[1]);
    uint2 size = uint2(float2(t0.get_width((h >> 27) % 3u), t0.get_height((h >> 27) % 3u)));
    auto got = t0.read(uint2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), (h >> 27) % 3u);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 6u] = word;
    }
    {
    uint h = mix(i * 30568u + in[4]);
    float beside = float(1u + (h >> 5) % 797u) / 4096.0f;
    float2 size = float2(8.0f, 8.0f);
    uint word = uint(t1.sample_compare(own2, toward((h >> 21) % 6u, (float2(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1))) / size), beside, level(1.0f)));
    out[i * 8u + 7u] = word;
    }
}

kernel void sampled_10(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    array<texture2d<ushort, access::sample>, 2> t0 [[texture(0)]],
    texture1d_array<half, access::sample> t1 [[texture(2)]],
    sampler clamps [[sampler(1)]],
    uint i [[thread_position_in_grid]]) {
    constexpr sampler own0(s_address::clamp_to_zero, t_address::clamp_to_zero, coord::pixel, filter::nearest, r_address::clamp_to_zero);
    constexpr sampler own1(r_address::clamp_to_zero, filter::nearest, t_address::clamp_to_zero, s_address::clamp_to_zero, coord::pixel);
    constexpr sampler own2(address::clamp_to_zero, coord::pixel, min_filter::nearest, mag_filter::nearest);
    {
    uint h = mix(i * 51155u + in[1]);
    float2 size = float2(16.0f, 4.0f);
    auto got = t0[in[2] & 1u].sample(own0, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 0u] = word;
    }
    {
    uint h = mix(i * 35230u + in[3]);
    uint size = uint(float(t1.get_width()));
    auto got = t1.read(uint(mix(h + 0u) % size), (h >> 24) % 3u);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 1u] = word;
    }
    {
    uint h = mix(i * 40987u + in[1]);
    float2 size = float2(t0[in[1] & 1u].get_width(0), t0[in[1] & 1u].get_height(0));
    auto got = t0[in[1] & 1u].sample(own1, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)), level(0.0f));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 2u] = word;
    }
    {
    uint h = mix(i * 23388u + in[2]);
    float size = float(t1.get_width());
    auto got = t1.sample(own2, axis(mix(h + 0u), size, 0.5f, 0), 0u);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 3u] = word;
    }
    {
    uint h = mix(i * 10480u + in[2]);
    float size = float(8.0f);
    auto got = t1.sample(clamps, axis(mix(h + 0u), size, 0.5f, 0) / size, (h >> 24) % 3u);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 4u] = word;
    }
    {
    uint h = mix(i * 7967u + in[3]);
    uint size = uint(float(8.0f));
    auto got = t1.read(uint(mix(h + 0u) % size), (h >> 24) % 3u);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 5u] = word;
    }
    {
    uint h = mix(i * 64629u + in[6]);
    uint2 size = uint2(float2(t0[in[3] & 1u].get_width(0), t0[in[3] & 1u].get_height(0)));
    auto got = t0[in[3] & 1u].read(uint2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), 0u);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 6u] = word;
    }
    {
    uint h = mix(i * 63423u + in[4]);
    uint2 size = uint2(float2(t0[in[6] & 1u].get_width(0), t0[in[6] & 1u].get_height(0)));
    auto got = t0[in[6] & 1u].read(ushort2(mix(h + 0u) % size.x, mix(h + 1u) % size.y));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 7u] = word;
    }
}

constexpr sampler sampled_11_own2(filter::nearest, r_address::clamp_to_zero, s_address::clamp_to_edge, coord::pixel, t_address::clamp_to_zero);
constexpr sampler sampled_11_own3(mag_filter::nearest, min_filter::nearest, address::mirrored_repeat);
kernel void sampled_11(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    array<texture2d<ushort, access::sample>, 2> t0 [[texture(0)]],
    sampler repeats [[sampler(0)]],
    uint i [[thread_position_in_grid]]) {
    constexpr sampler own0(t_address::mirrored_repeat, s_address::clamp_to_zero, filter::nearest, r_address::mirrored_repeat);
    constexpr sampler own1(lod_clamp(2.0f, 2.0f), mip_filter::nearest, min_filter::nearest, mag_filter::nearest, address::clamp_to_edge);
    constexpr sampler own4(t_address::clamp_to_edge, s_address::repeat, r_address::clamp_to_zero, filter::nearest);
    {
    uint h = mix(i * 25818u + in[5]);
    float2 size = float2(5.0f, 3.0f);
    auto got = t0[in[3] & 1u].sample(repeats, float2(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1)) / size, level(0.0f), int2(0, 0));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 0u] = word;
    }
    {
    uint h = mix(i * 34199u + in[5]);
    float2 size = float2(5.0f, 3.0f);
    auto got = t0[in[6] & 1u].sample(repeats, float2(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1)) / size, level(0.0f), int2(0, 0));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 1u] = word;
    }
    {
    uint h = mix(i * 55955u + in[4]);
    uint2 size = uint2(float2(4.0f, 1.0f));
    auto got = t0[in[2] & 1u].read(uint2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), 2u);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 2u] = word;
    }
    {
    uint h = mix(i * 65083u + in[6]);
    float2 size = float2(5.0f, 3.0f);
    auto got = t0[in[1] & 1u].gather(own0, float2(axis(mix(h + 0u), size.x, 1.0f, 1), axis(mix(h + 1u), size.y, 1.0f, 1)) / size, int2(-3, 0), component::z);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 3u] = word;
    }
    {
    uint h = mix(i * 27206u + in[6]);
    float2 size = float2(16.0f, 4.0f);
    auto got = t0[in[5] & 1u].gather(own1, float2(axis(mix(h + 0u), size.x, 1.0f, 0), axis(mix(h + 1u), size.y, 1.0f, 0)) / size, int2(0), component::x);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 4u] = word;
    }
    {
    uint h = mix(i * 23649u + in[3]);
    float2 size = float2(16.0f, 4.0f);
    auto got = t0[in[5] & 1u].sample(sampled_11_own2, float2(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1)), int2(-1, 0));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 5u] = word;
    }
    {
    uint h = mix(i * 37603u + in[1]);
    float2 size = float2(t0[in[4] & 1u].get_width(0), t0[in[4] & 1u].get_height(0));
    auto got = t0[in[4] & 1u].sample(sampled_11_own3, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 6u] = word;
    }
    {
    uint h = mix(i * 53872u + in[1]);
    float2 size = float2(5.0f, 3.0f);
    auto got = t0[in[3] & 1u].gather(own4, float2(axis(mix(h + 0u), size.x, 1.0f, 0), axis(mix(h + 1u), size.y, 1.0f, 0)) / size, int2(0), component::w);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 7u] = word;
    }
}

constexpr sampler sampled_12_own0(r_address::clamp_to_zero, filter::nearest, t_address::mirrored_repeat, s_address::clamp_to_edge);
constexpr sampler sampled_12_own1(r_address::clamp_to_zero, coord::pixel, t_address::clamp_to_zero, s_address::clamp_to_edge, filter::nearest);
kernel void sampled_12(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d_array<float, access::sample> t0 [[texture(0)]],
    sampler repeats [[sampler(0)]],
    uint i [[thread_position_in_grid]]) {
    constexpr sampler own2(filter::nearest, s_address::mirrored_repeat, t_address::mirrored_repeat, r_address::clamp_to_edge);
    constexpr sampler own3(min_filter::nearest, mag_filter::nearest, mip_filter::nearest, address::clamp_to_zero);
    constexpr sampler own4(t_address::repeat, s_address::clamp_to_edge, r_address::clamp_to_edge, filter::nearest);
    constexpr sampler own5(filter::nearest, r_address::repeat, t_address::clamp_to_edge, border_color::transparent_black, s_address::clamp_to_border, mip_filter::nearest);
    constexpr sampler own6(filter::nearest, s_address::clamp_to_zero, r_address::clamp_to_zero, t_address::clamp_to_zero, coord::pixel);
    {
    uint h = mix(i * 7522u + in[2]);
    float2 size = float2(t0.get_width(0), t0.get_height(0));
    auto got = t0.gather(sampled_12_own0, float2(axis(mix(h + 0u), size.x, 1.0f, 0), axis(mix(h + 1u), size.y, 1.0f, 0)) / size, 2u, int2(0), component::x);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 0u] = word;
    }
    {
    uint h = mix(i * 34361u + in[2]);
    float2 size = float2(t0.get_width(0), t0.get_height(0));
    auto got = t0.sample(sampled_12_own1, float2(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1)), (h >> 24) % 3u, level(0.0f), int2(1, 0));
    uint word = (uint((got.x))) * 31u + uint((got.y));
    out[i * 8u + 1u] = word;
    }
    {
    uint h = mix(i * 1354u + in[1]);
    float2 size = float2(6.0f, 6.0f);
    auto got = t0.gather(own2, float2(axis(mix(h + 0u), size.x, 1.0f, 1), axis(mix(h + 1u), size.y, 1.0f, 1)) / size, (h >> 24) % 3u, int2(0, 0), component::y);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 2u] = word;
    }
    {
    uint h = mix(i * 39806u + in[4]);
    float2 size = float2(6.0f, 6.0f);
    auto got = t0.sample(own3, float2(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1)) / size, (h >> 24) % 3u, level(0.0f + 0.25f), int2(-3, -1));
    uint word = (uint((got.x))) * 31u + uint((got.y));
    out[i * 8u + 3u] = word;
    }
    {
    uint h = mix(i * 24821u + in[0]);
    float2 size = float2(6.0f, 6.0f);
    auto got = t0.sample(own4, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, 2u, level(1.0f));
    uint word = (uint((got.x))) * 31u + uint((got.y));
    out[i * 8u + 4u] = word;
    }
    {
    uint h = mix(i * 49515u + in[5]);
    float2 size = float2(t0.get_width(clamp((h >> 27) % 2u, 0u, 1u)), t0.get_height(clamp((h >> 27) % 2u, 0u, 1u)));
    auto got = t0.sample(own5, float2(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1)) / size, (h >> 24) % 3u, level(float((h >> 27) % 2u)), int2(-1, 2));
    uint word = (uint((got.x))) * 31u + uint((got.y));
    out[i * 8u + 5u] = word;
    }
    {
    uint h = mix(i * 29116u + in[7]);
    float2 size = float2(6.0f, 6.0f);
    auto got = t0.sample(own6, float2(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1)), 0u, level(0.0f), int2(2, 0));
    uint word = (uint((got.x))) * 31u + uint((got.y));
    out[i * 8u + 6u] = word;
    }
    {
    uint h = mix(i * 28625u + in[5]);
    float2 size = float2(t0.get_width(0), t0.get_height(0));
    auto got = t0.sample(repeats, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, 0u);
    uint word = (uint((got.x))) * 31u + uint((got.y));
    out[i * 8u + 7u] = word;
    }
}

constexpr sampler sampled_13_own2(filter::nearest, s_address::clamp_to_edge, t_address::mirrored_repeat, r_address::repeat, mip_filter::nearest);
kernel void sampled_13(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d<half, access::sample> t0 [[texture(0)]],
    depth2d_array<float, access::sample> t1 [[texture(1)]],
    array<texture2d<float, access::sample>, 2> t2 [[texture(2)]],
    sampler repeats [[sampler(0)]],
    uint i [[thread_position_in_grid]]) {
    constexpr sampler own0(compare_func::never, address::clamp_to_edge, min_filter::nearest, mag_filter::nearest);
    constexpr sampler own1(s_address::mirrored_repeat, r_address::clamp_to_edge, mip_filter::nearest, filter::nearest, t_address::repeat);
    constexpr sampler own3(compare_func::less, filter::nearest, r_address::repeat, s_address::repeat, t_address::repeat);
    constexpr sampler own4(mip_filter::nearest, r_address::mirrored_repeat, lod_clamp(1.0f, 2.0f), t_address::repeat, s_address::mirrored_repeat, filter::nearest);
    constexpr sampler own5(coord::pixel, s_address::clamp_to_edge, filter::nearest, r_address::clamp_to_edge, t_address::clamp_to_edge);
    {
    uint h = mix(i * 51456u + in[0]);
    float2 size = float2(t0.get_width(0), t0.get_height(0));
    auto got = t0.gather(repeats, float2(axis(mix(h + 0u), size.x, 1.0f, 0), axis(mix(h + 1u), size.y, 1.0f, 0)) / size, int2(0), component::z);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 0u] = word;
    }
    {
    uint h = mix(i * 58248u + in[3]);
    float2 size = float2(t1.get_width(0), t1.get_height(0));
    auto got = t1.sample(own0, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, (h >> 24) % 3u);
    uint word = uint((got * 4096.0f));
    out[i * 8u + 1u] = word;
    }
    {
    uint h = mix(i * 14312u + in[3]);
    float2 size = float2(t2[in[2] & 1u].get_width(clamp((h >> 27) % 3u, 0u, 2u)), t2[in[2] & 1u].get_height(clamp((h >> 27) % 3u, 0u, 2u)));
    auto got = t2[in[2] & 1u].sample(own1, float2(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1)) / size, level(float((h >> 27) % 3u)), int2(0, 0));
    uint word = uint((got.x));
    out[i * 8u + 2u] = word;
    }
    {
    uint h = mix(i * 5730u + in[3]);
    float2 size = float2(t2[in[1] & 1u].get_width(clamp((h >> 27) % 4u, 0u, 3u)), t2[in[1] & 1u].get_height(clamp((h >> 27) % 4u, 0u, 3u)));
    auto got = t2[in[1] & 1u].sample(sampled_13_own2, float2(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1)) / size, level(float((h >> 27) % 4u)), int2(0, 0));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 3u] = word;
    }
    {
    uint h = mix(i * 15711u + in[1]);
    uint2 size = uint2(float2(2.0f, 2.0f));
    auto got = t2[in[1] & 1u].read(ushort2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), ushort(2u));
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 4u] = word;
    }
    {
    uint h = mix(i * 26822u + in[7]);
    float beside = float(1u + (h >> 5) % 1786u) / 4096.0f;
    float2 size = float2(t1.get_width(0), t1.get_height(0));
    uint word = uint(t1.sample_compare(own3, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, (h >> 24) % 3u, beside));
    out[i * 8u + 5u] = word;
    }
    {
    uint h = mix(i * 8860u + in[2]);
    float2 size = float2(3.0f, 2.0f);
    auto got = t2[in[2] & 1u].sample(own4, float2(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1)) / size, level(0.0f), int2(0, 0));
    uint word = uint((got.x));
    out[i * 8u + 6u] = word;
    }
    {
    uint h = mix(i * 22419u + in[1]);
    float2 size = float2(t2[in[5] & 1u].get_width(0), t2[in[5] & 1u].get_height(0));
    auto got = t2[in[5] & 1u].sample(own5, float2(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1)), int2(-1, -1));
    uint word = uint((got.x));
    out[i * 8u + 7u] = word;
    }
}

constexpr sampler sampled_14_own0(coord::pixel, address::clamp_to_edge, mag_filter::nearest, min_filter::nearest);
constexpr sampler sampled_14_own3(mag_filter::nearest, min_filter::nearest, address::repeat);
kernel void sampled_14(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    texture2d_array<half, access::sample> t0 [[texture(0)]],
    sampler repeats [[sampler(0)]],
    sampler clamps [[sampler(1)]],
    uint i [[thread_position_in_grid]]) {
    constexpr sampler own1(r_address::clamp_to_zero, t_address::clamp_to_edge, s_address::clamp_to_edge, coord::pixel, filter::nearest);
    constexpr sampler own2(t_address::clamp_to_zero, filter::nearest, coord::pixel, r_address::clamp_to_zero, s_address::clamp_to_edge);
    {
    uint h = mix(i * 33172u + in[4]);
    float2 size = float2(6.0f, 6.0f);
    auto got = t0.sample(repeats, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)) / size, (h >> 24) % 3u, level(0.0f));
    uint word = (uint((got.x))) * 31u + uint((got.y));
    out[i * 8u + 0u] = word;
    }
    {
    uint h = mix(i * 56539u + in[7]);
    float2 size = float2(t0.get_width(0), t0.get_height(0));
    auto got = t0.gather(sampled_14_own0, float2(axis(mix(h + 0u), size.x, 1.0f, 0), axis(mix(h + 1u), size.y, 1.0f, 0)), 1u, int2(0), component::x);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 1u] = word;
    }
    {
    uint h = mix(i * 5707u + in[7]);
    float2 size = float2(6.0f, 6.0f);
    auto got = t0.sample(own1, float2(axis(mix(h + 0u), size.x, 0.5f, 0), axis(mix(h + 1u), size.y, 0.5f, 0)), (h >> 24) % 3u);
    uint word = (uint((got.x))) * 31u + uint((got.y));
    out[i * 8u + 2u] = word;
    }
    {
    uint h = mix(i * 39657u + in[5]);
    float2 size = float2(6.0f, 6.0f);
    auto got = t0.gather(clamps, float2(axis(mix(h + 0u), size.x, 1.0f, 0), axis(mix(h + 1u), size.y, 1.0f, 0)) / size, 0u, int2(0), component::y);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 3u] = word;
    }
    {
    uint h = mix(i * 64865u + in[2]);
    float2 size = float2(t0.get_width(0), t0.get_height(0));
    auto got = t0.sample(clamps, float2(axis(mix(h + 0u), size.x, 0.5f, 1), axis(mix(h + 1u), size.y, 0.5f, 1)) / size, (h >> 24) % 3u, level(0.0f), int2(0, 0));
    uint word = (uint((got.x))) * 31u + uint((got.y));
    out[i * 8u + 4u] = word;
    }
    {
    uint h = mix(i * 3186u + in[1]);
    uint2 size = uint2(float2(t0.get_width((h >> 27) % 2u), t0.get_height((h >> 27) % 2u)));
    auto got = t0.read(ushort2(mix(h + 0u) % size.x, mix(h + 1u) % size.y), ushort((h >> 24) % 3u), ushort((h >> 27) % 2u));
    uint word = (uint((got.x))) * 31u + uint((got.y));
    out[i * 8u + 5u] = word;
    }
    {
    uint h = mix(i * 37751u + in[4]);
    float2 size = float2(t0.get_width(0), t0.get_height(0));
    auto got = t0.gather(own2, float2(axis(mix(h + 0u), size.x, 1.0f, 1), axis(mix(h + 1u), size.y, 1.0f, 1)), (h >> 24) % 3u, int2(-2, -3), component::x);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 6u] = word;
    }
    {
    uint h = mix(i * 34037u + in[7]);
    float2 size = float2(t0.get_width(0), t0.get_height(0));
    auto got = t0.gather(sampled_14_own3, float2(axis(mix(h + 0u), size.x, 1.0f, 0), axis(mix(h + 1u), size.y, 1.0f, 0)) / size, 2u, int2(0), component::y);
    uint word = (((uint((got.x))) * 31u + uint((got.y))) * 31u + uint((got.z))) * 31u + uint((got.w));
    out[i * 8u + 7u] = word;
    }
}
