// metal-std: metal4.0
//
// Owned fixture: fragment functions whose pixels work by quads, drawn by lot by
// scripts/drawn-programs/drawn_pixels.py. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct Sent {
    float4 position [[position]];
    uint tag [[flat]];
};

// A rectangle of whole pixels, from (in[0], in[1]) to (in[2], in[3]), of a target of 16 by 16.
vertex Sent sends(uint v [[vertex_id]], constant uint *in [[buffer(0)]]) {
    uint2 corner = uint2(uint3(0u, 1u, 1u)[v % 3] ^ (v / 3), uint3(0u, 0u, 1u)[v % 3] ^ (v / 3));
    uint2 at = uint2(in[corner.x * 2u], in[corner.y * 2u + 1u]);
    return {float4(float(at.x) / 8.0f - 1.0f, 1.0f - float(at.y) / 8.0f, 0.5f, 1.0f), in[4]};
}

static uint mix(uint x) {
    x = (x ^ x >> 15) * 0x2c1b3cedu;
    x = (x ^ x >> 12) * 0x297a2d39u;
    return x ^ x >> 15;
}

struct pixel_0_told {
    uint4 c0 [[color(0)]];
    float depth [[depth(any)]];
};

fragment pixel_0_told pixel_0(Sent sent [[stage_in]],
    device atomic_uint *counts [[buffer(1)]],
    texture2d<uint> t0 [[texture(0)]],
    texture2d_array<float> t1 [[texture(1)]],
    texture2d<half> t2 [[texture(2)]]) {
    uint2 at = uint2(sent.position.xy);
    uint tag = sent.tag, lane = (at.y & 1u) * 2u + (at.x & 1u);
    uint a = at.x * 0x9e3779b9u, b = at.y * 7u + tag, c = (at.x ^ at.y) + 3u, d = tag;
    atomic_fetch_add_explicit(&counts[at.y * 16u + at.x], (c + 21u), memory_order_relaxed);
    d = d * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(at.xy * 4u + uint2(5u, 3u) * 4u) + 2.0f) / 8.0f, at.x & 1u).x);
    if ((lane + 4u) % 4u == 0) { discard_fragment(); }
    if (((at.x >> 1) * 23u + (at.y >> 1) + tag >> 2u & 1u) != 0) {
        switch ((b & c) & 3u) {
            case 0: {
                d = d * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(int2(uint2((d + 22u), (c * 3u + c)) & 15u) - 4) + 0.5f) / float((8u >> (((a * 17u + b) >> 4) % 4u))), level(float(((a * 17u + b) >> 4) % 4u))).x);
                b = b * 67u + (c + 21u);
                break;
            }
            case 1: {
                c = c * 77u + (b & b);
                break;
            }
            default: {
                b = b * 69u + (lane * 13u + c);
                d = d * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(int2(uint2((d & c), (b ^ d >> 16u)) & 15u) - 4) + 0.5f) / float((8u >> 2u)), level(float(2u))).x);
                break;
            }
        }
        b = b * 15u + (b & b);
    }
    a = a * 5u + uint(int(fwidth(float(mix(at.x + 289u) & 255u) + float(mix(at.y + 341u) & 255u))));
    a = a * 5u + uint(round(t1.calculate_clamped_lod(sampler(filter::nearest, mip_filter::nearest, address::repeat), (float2(at.xy * 2u + uint2(4u, 1u) * 2u) + 1.0f) / 8.0f)));
    b = b * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(at.xy * 4u + uint2(4u, 7u) * 4u) + 2.0f) / 8.0f, at.x & 1u, bias(0.0f)).x);
    d = d * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(at.yx * 2u + uint2(3u, 4u) * 2u) + 1.0f) / 8.0f, at.x & 1u, bias(1.0f)).x);
    d = d * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(at.yx * 1u + uint2(0u, 6u) * 1u) + 0.5f) / 8.0f).x);
    for (uint k0 = 0; k0 < 3; k0++) {
        for (uint k1 = 0; k1 < 3 && (lane < 22u); k1++) {
            a = a * 43u + b;
            b = b * 5u + (b ^ d >> 19u);
        }
        switch ((a & b) & 3u) {
            case 0: {
                a = a * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(int2(uint2((b + 4u), d) & 15u) - 4) + 0.5f) / float((8u >> (((d * 17u + c) >> 4) % 4u))), gradient2d(float2(float(1u << (((d * 17u + c) >> 4) % 4u)) / 8.0f, 0.0f), float2(0.0f, float(1u << (((d * 17u + c) >> 4) % 4u)) / 8.0f))).x);
                break;
            }
            case 1: {
                b = b * 47u + (b & c);
                break;
            }
            default: {
                c = c * 71u + (c * 27u + a);
                a = a * 21u + b;
                break;
            }
        }
    }
    b = b * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat, lod_clamp(1.0f, 3.0f)), (float2(at.xy * 2u + uint2(4u, 5u) * 2u) + 1.0f) / 8.0f, bias(0.0f)).x);
    if (((a * 2u + c) & 31u) < 13u) {
        d = d * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(int2(uint2((b ^ a >> 31u), (c & c)) & 15u) - 4) + 0.5f) / float((8u >> (((a ^ d >> 29u) >> 4) % 4u))), level(float(((a ^ d >> 29u) >> 4) % 4u))).x);
    } else {
        b = b * 33u + a;
        switch ((d * 4u + b) & 1u) {
            case 0: {
                c = c * 73u + (a * 30u + d);
                break;
            }
            default: {
                c = c * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(int2(uint2(b, (a & c)) & 15u) - 4) + 0.5f) / float((8u >> (((c ^ d >> 13u) >> 4) % 4u))), (c ^ d >> 13u) >> 8 & 1u, level(float(((c ^ d >> 13u) >> 4) % 4u))).x);
                a = a * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat), (float2(int2(uint2((b ^ d >> 22u), (c + 18u)) & 15u) - 4) + 0.5f) / float((8u >> (((c ^ b >> 8u) >> 4) % 4u))), (c ^ b >> 8u) >> 8 & 1u, gradient2d(float2(float(1u << (((c ^ b >> 8u) >> 4) % 4u)) / 8.0f, 0.0f), float2(0.0f, float(1u << (((c ^ b >> 8u) >> 4) % 4u)) / 8.0f))).x);
                break;
            }
        }
        switch ((d & a) & 3u) {
            case 0: {
                b = b * 43u + (d ^ c >> 2u);
                b = b * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(int2(uint2((a + 8u), a) & 15u) - 4) + 0.5f) / float((8u >> ((c >> 4) % 4u))), c >> 8 & 1u, gradient2d(float2(float(1u << ((c >> 4) % 4u)) / 8.0f, 0.0f), float2(0.0f, float(1u << ((c >> 4) % 4u)) / 8.0f))).x);
                break;
            }
            case 1: {
                c = c * 13u + (d & b);
                b = b * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(int2(uint2((b ^ b >> 27u), (c & a)) & 15u) - 4) + 0.5f) / float((8u >> (((c + 29u) >> 4) % 4u))), level(float(((c + 29u) >> 4) % 4u))).x);
                break;
            }
            case 2: {
                a = a * 89u + (c + 18u);
                break;
            }
            default: {
                c = c * 73u + (a * 26u + d);
                break;
            }
        }
    }
    switch ((d ^ a >> 13u) & 1u) {
        case 0: {
            a = a * 49u + a;
            b = b * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(int2(uint2((c & c), d) & 15u) - 4) + 0.5f) / float((8u >> 3u)), level(float(3u))).x);
            break;
        }
        default: {
            b = b * 55u + (c * 22u + d);
            break;
        }
    }
    return {uint4(d, a, b, c), float(d & 4095u) / 4096.0f};
}

struct pixel_1_told {
    uint4 c0 [[color(0)]];
};

fragment pixel_1_told pixel_1(Sent sent [[stage_in]],
    device atomic_uint *counts [[buffer(1)]],
    texture2d<uint> t0 [[texture(0)]],
    texture2d_array<float> t1 [[texture(1)]],
    texture2d<half> t2 [[texture(2)]],
    uint4 was [[color(0)]]) {
    uint2 at = uint2(sent.position.xy);
    uint tag = sent.tag, lane = (at.y & 1u) * 2u + (at.x & 1u);
    uint a = at.x * 0x9e3779b9u ^ was.x, b = at.y * 7u + tag, c = (at.x ^ at.y) + 3u, d = tag;
    atomic_fetch_add_explicit(&counts[at.y * 16u + at.x], (c & a), memory_order_relaxed);
    a = a * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(at.xy * 2u + uint2(6u, 6u) * 2u) + 1.0f) / 8.0f).x);
    d = d * 19u + (a & d);
    b = b * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(int2(uint2((a * 17u + b), (a & a)) & 15u) - 4) + 0.5f) / float((8u >> (((b + 7u) >> 4) % 4u))), (b + 7u) >> 8 & 1u, gradient2d(float2(float(1u << (((b + 7u) >> 4) % 4u)) / 8.0f, 0.0f), float2(0.0f, float(1u << (((b + 7u) >> 4) % 4u)) / 8.0f))).x);
    c = c * 5u + uint(int(fwidth(float(mix(at.x + 1829u) & 255u) + float(mix(at.y + 3241u) & 255u))));
    if (((at.x >> 1) * 28u + (at.y >> 1) + tag >> 0u & 1u) != 0) {
        d = d * 5u + uint(int(dfdy(float(mix(at.x + 3505u) & 255u) + float(mix(at.y + 499u) & 255u))));
        if (((at.x >> 1) * 7u + (at.y >> 1) + tag >> 2u & 1u) != 0) {
            a = a * 5u + uint(round(t1.calculate_clamped_lod(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(at.xy * 1u + uint2(0u, 4u) * 1u) + 0.5f) / 8.0f)));
            c = c * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat), (float2(int2(uint2(c, (d ^ d >> 12u)) & 15u) - 4) + 0.5f) / float((8u >> 3u)), gradient2d(float2(float(1u << 3u) / 8.0f, 0.0f), float2(0.0f, float(1u << 3u) / 8.0f))).x);
        }
        if ((d & 31u) < 21u) { discard_fragment(); }
    }
    if (((d + 23u) & 31u) < 20u) {
        if (((a * 19u + d) >> 3u & 1u) != 0) {
            c = c * 5u + uint(t0.read(uint2((lane * 24u + a), (b ^ d >> 26u)) % (8u >> (((b & a) >> 4) % 4u)), ((b & a) >> 4) % 4u).x);
            d = d * 25u + (c ^ b >> 15u);
        } else {
            a = a * 87u + (a ^ d >> 3u);
        }
        if (((lane * 17u + a) >> 1u & 1u) != 0) {
            c = c * 5u + uint(t2.read(uint2((c + 17u), b) % (8u >> 0u), 0u).x);
            b = b * 53u + (lane * 20u + c);
        } else {
            c = c * 81u + (c + 23u);
        }
    }
    b = b * 37u + (d * 30u + c);
    b = b * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat, lod_clamp(1.0f, 3.0f)), (float2(at.xy * 4u + uint2(2u, 4u) * 4u) + 2.0f) / 8.0f, bias(1.0f)).x);
    c = c * 5u + uint(int(dfdy(float(mix(at.x + 986u) & 255u) + float(mix(at.y + 475u) & 255u))));
    if (((at.x >> 1) * 7u + (at.y >> 1) + tag >> 2u & 1u) != 0) {
        a = a * 5u + uint(int(dfdx(float(mix(at.x + 933u) & 255u) + float(mix(at.y + 1627u) & 255u))));
        d = d * 5u + uint(int(dfdx(float(mix(at.x + 3913u) & 255u) + float(mix(at.y + 765u) & 255u))));
        a = a * 5u + uint(round(t0.calculate_clamped_lod(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge, lod_clamp(0.0f, 1.0f)), (float2(at.xy * 1u + uint2(7u, 7u) * 1u) + 0.5f) / 8.0f)));
    } else {
        if (lane < 18u) { discard_fragment(); }
        c = c * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat, lod_clamp(0.0f, 3.0f)), (float2(at.xy * 2u + uint2(1u, 3u) * 2u) + 1.0f) / 8.0f, at.x & 1u, bias(1.0f)).x);
    }
    d = d * 5u + uint(int(fwidth(float(mix(at.x + 1177u) & 255u) + float(mix(at.y + 3764u) & 255u))));
    b = b * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(at.xy * 4u + uint2(0u, 0u) * 4u) + 2.0f) / 8.0f, at.x & 1u).x);
    b = b * 5u + uint(int(dfdx(float(mix(at.x + 1896u) & 255u) + float(mix(at.y + 2672u) & 255u))));
    return {uint4(c, d, a, b)};
}

struct pixel_2_told {
    uint4 c1 [[color(1)]];
    float depth [[depth(any)]];
};

fragment pixel_2_told pixel_2(Sent sent [[stage_in]],
    device atomic_uint *counts [[buffer(1)]],
    texture2d<uint> t0 [[texture(0)]],
    texture2d_array<float> t1 [[texture(1)]],
    texture2d<half> t2 [[texture(2)]]) {
    uint2 at = uint2(sent.position.xy);
    uint tag = sent.tag, lane = (at.y & 1u) * 2u + (at.x & 1u);
    uint a = at.x * 0x9e3779b9u, b = at.y * 7u + tag, c = (at.x ^ at.y) + 3u, d = tag;
    atomic_fetch_add_explicit(&counts[at.y * 16u + at.x], (lane * 10u + b), memory_order_relaxed);
    if (((at.x >> 1) * 3u + (at.y >> 1) + tag >> 1u & 1u) != 0) {
        a = a * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(at.xy * 1u + uint2(0u, 0u) * 1u) + 0.5f) / 8.0f, bias(1.0f)).x);
    } else {
        a = a * 5u + uint(round(t0.calculate_clamped_lod(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat, lod_clamp(2.0f, 2.0f)), (float2(at.yx * 2u + uint2(6u, 7u) * 2u) + 1.0f) / 8.0f)));
        a = a * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(at.yx * 4u + uint2(5u, 2u) * 4u) + 2.0f) / 8.0f, at.x & 1u, bias(0.0f)).x);
    }
    d = d * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(int2(uint2((b ^ c >> 30u), (d + 4u)) & 15u) - 4) + 0.5f) / float((8u >> 1u)), level(float(1u))).x);
    if (((c ^ a >> 14u) >> 1u & 1u) != 0) { discard_fragment(); }
    c = c * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(at.yx * 2u + uint2(5u, 5u) * 2u) + 1.0f) / 8.0f, at.x & 1u, bias(0.0f)).x);
    c = c * 45u + (lane * 11u + a);
    c = c * 51u + (d * 16u + c);
    a = a * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(at.xy * 1u + uint2(7u, 4u) * 1u) + 0.5f) / 8.0f).x);
    c = c * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat), (float2(int2(uint2((c + 1u), (c + 19u)) & 15u) - 4) + 0.5f) / float((8u >> 0u)), (a * 25u + b) >> 8 & 1u, gradient2d(float2(float(1u << 0u) / 8.0f, 0.0f), float2(0.0f, float(1u << 0u) / 8.0f))).x);
    for (uint k0 = 0; k0 < 3; k0++) {
        if (lane < 17u) {
            break;
        }
        b = b * 65u + (d ^ d >> 22u);
    }
    if (((at.x >> 1) * 3u + (at.y >> 1) + tag >> 1u & 1u) != 0) {
        d = d * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(at.xy * 4u + uint2(1u, 6u) * 4u) + 2.0f) / 8.0f, bias(1.0f)).x);
        if ((lane + 7u) % 2u == 0) {
            for (uint k1 = 0; k1 < 2; k1++) {
                c = c * 5u + uint(t1.read(uint2((lane * 20u + d), (c + 10u)) % (8u >> (((d + 18u) >> 4) % 4u)), (d + 18u) >> 8 & 1u, ((d + 18u) >> 4) % 4u).x);
                c = c * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(int2(uint2((lane * 30u + d), a) & 15u) - 4) + 0.5f) / float((8u >> (((a * 9u + d) >> 4) % 4u))), gradient2d(float2(float(1u << (((a * 9u + d) >> 4) % 4u)) / 8.0f, 0.0f), float2(0.0f, float(1u << (((a * 9u + d) >> 4) % 4u)) / 8.0f))).x);
                d = d * 49u + c;
            }
            c = c * 51u + (d + 1u);
            switch ((b * 31u + c) & 3u) {
                case 0: {
                    c = c * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(int2(uint2((lane * 7u + c), (d * 23u + d)) & 15u) - 4) + 0.5f) / float((8u >> 1u)), (a + 5u) >> 8 & 1u, gradient2d(float2(float(1u << 1u) / 8.0f, 0.0f), float2(0.0f, float(1u << 1u) / 8.0f))).x);
                    a = a * 55u + (a * 5u + c);
                    break;
                }
                case 1: {
                    b = b * 71u + a;
                    break;
                }
                default: {
                    d = d * 89u + (a & a);
                    c = c * 5u + uint(t0.read(uint2((lane * 16u + c), (lane * 22u + a)) % (8u >> (((lane * 4u + a) >> 4) % 4u)), ((lane * 4u + a) >> 4) % 4u).x);
                    break;
                }
            }
        } else {
            b = b * 25u + (lane * 20u + b);
            if (lane < 28u) {
                c = c * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(int2(uint2((lane * 25u + a), (c & c)) & 15u) - 4) + 0.5f) / float((8u >> ((d >> 4) % 4u))), gradient2d(float2(float(1u << ((d >> 4) % 4u)) / 8.0f, 0.0f), float2(0.0f, float(1u << ((d >> 4) % 4u)) / 8.0f))).x);
                d = d * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat), (float2(int2(uint2((b * 7u + c), (a * 31u + b)) & 15u) - 4) + 0.5f) / float((8u >> (((lane * 16u + c) >> 4) % 4u))), level(float(((lane * 16u + c) >> 4) % 4u))).x);
                b = b * 81u + (c ^ d >> 8u);
            }
        }
    }
    for (uint k2 = 0; k2 < 3; k2++) {
        if ((lane + 16u) % 5u == 0) {
            a = a * 75u + b;
        } else {
            a = a * 5u + (b ^ c >> 14u);
        }
        switch ((b + 24u) & 3u) {
            case 0: {
                c = c * 21u + (d ^ a >> 4u);
                a = a * 47u + (c & b);
                break;
            }
            case 1: {
                c = c * 71u + (a + 11u);
                break;
            }
            default: {
                c = c * 85u + (a * 5u + a);
                break;
            }
        }
    }
    if (((at.x >> 1) * 8u + (at.y >> 1) + tag >> 0u & 1u) != 0) {
        c = c * 5u + uint(int(dfdx(float(mix(at.x + 2111u) & 255u) + float(mix(at.y + 3639u) & 255u))));
        a = a * 5u + uint(int(dfdy(float(mix(at.x + 3782u) & 255u) + float(mix(at.y + 3292u) & 255u))));
        for (uint k3 = 0; k3 < 2; k3++) {
            for (uint k4 = 0; k4 < 3; k4++) {
                a = a * 79u + (b + 18u);
                c = c * 73u + (b * 29u + b);
                if (((c + 16u) >> 3u & 1u) != 0) {
                    a = a * 83u + (a & c);
                    continue;
                }
                d = d * 45u + (a + 22u);
            }
            b = b * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(int2(uint2((d & d), (lane * 10u + b)) & 15u) - 4) + 0.5f) / float((8u >> (((lane * 30u + a) >> 4) % 4u))), gradient2d(float2(float(1u << (((lane * 30u + a) >> 4) % 4u)) / 8.0f, 0.0f), float2(0.0f, float(1u << (((lane * 30u + a) >> 4) % 4u)) / 8.0f))).x);
            if (lane < 13u) {
                break;
            }
        }
    } else {
        switch ((c & c) & 3u) {
            case 0: {
                c = c * 23u + (b & b);
                c = c * 35u + (lane * 14u + a);
                break;
            }
            case 1: {
                d = d * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(int2(uint2((c ^ c >> 25u), (d & b)) & 15u) - 4) + 0.5f) / float((8u >> (((lane * 11u + b) >> 4) % 4u))), (lane * 11u + b) >> 8 & 1u, gradient2d(float2(float(1u << (((lane * 11u + b) >> 4) % 4u)) / 8.0f, 0.0f), float2(0.0f, float(1u << (((lane * 11u + b) >> 4) % 4u)) / 8.0f))).x);
                break;
            }
            case 2: {
                d = d * 83u + (a + 16u);
                c = c * 45u + (d + 4u);
                break;
            }
            default: {
                d = d * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat), (float2(int2(uint2((d * 14u + b), (d * 19u + a)) & 15u) - 4) + 0.5f) / float((8u >> ((c >> 4) % 4u))), c >> 8 & 1u, gradient2d(float2(float(1u << ((c >> 4) % 4u)) / 8.0f, 0.0f), float2(0.0f, float(1u << ((c >> 4) % 4u)) / 8.0f))).x);
                break;
            }
        }
        c = c * 23u + (b * 25u + d);
        a = a * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(at.xy * 2u + uint2(7u, 6u) * 2u) + 1.0f) / 8.0f).x);
    }
    for (uint k5 = 0; k5 < 3; k5++) {
        if (((lane * 11u + b) & 31u) < 3u) {
            a = a * 69u + (a + 14u);
        }
        for (uint k6 = 0; k6 < 2 && (((lane * 19u + d) >> 0u & 1u) != 0); k6++) {
            if ((lane + 1u) % 2u == 0) {
                break;
            }
            b = b * 67u + (b * 23u + d);
            b = b * 83u + (b ^ c >> 19u);
            if ((lane + 9u) % 4u == 0) {
                b = b * 35u + (c + 1u);
                break;
            }
        }
        if (lane < 5u) {
            b = b * 89u + b;
            break;
        }
        if (((d & b) >> 1u & 1u) != 0) {
            d = d * 49u + (lane * 7u + b);
        }
    }
    return {uint4(a, b, c, d), float(d & 4095u) / 4096.0f};
}

struct pixel_3_told {
    uint4 c2 [[color(2)]];
};

fragment pixel_3_told pixel_3(Sent sent [[stage_in]],
    device atomic_uint *counts [[buffer(1)]],
    texture2d<uint> t0 [[texture(0)]],
    texture2d_array<float> t1 [[texture(1)]],
    texture2d<half> t2 [[texture(2)]],
    uint4 was [[color(2)]]) {
    uint2 at = uint2(sent.position.xy);
    uint tag = sent.tag, lane = (at.y & 1u) * 2u + (at.x & 1u);
    uint a = at.x * 0x9e3779b9u ^ was.x, b = at.y * 7u + tag, c = (at.x ^ at.y) + 3u, d = tag;
    atomic_fetch_add_explicit(&counts[at.y * 16u + at.x], (a + 14u), memory_order_relaxed);
    if (((at.x >> 1) * 19u + (at.y >> 1) + tag >> 1u & 1u) != 0) {
        if (((lane * 2u + b) & 31u) < 22u) {
            d = d * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat), (float2(int2(uint2((lane * 4u + c), b) & 15u) - 4) + 0.5f) / float((8u >> (((d + 16u) >> 4) % 4u))), gradient2d(float2(float(1u << (((d + 16u) >> 4) % 4u)) / 8.0f, 0.0f), float2(0.0f, float(1u << (((d + 16u) >> 4) % 4u)) / 8.0f))).x);
            d = d * 27u + (a * 28u + a);
        }
        if ((lane + 8u) % 3u == 0) {
            if ((a & 31u) < 2u) {
                a = a * 75u + (d & a);
            } else {
                c = c * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat), (float2(int2(uint2(c, (d ^ a >> 14u)) & 15u) - 4) + 0.5f) / float((8u >> 2u)), gradient2d(float2(float(1u << 2u) / 8.0f, 0.0f), float2(0.0f, float(1u << 2u) / 8.0f))).x);
                d = d * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(int2(uint2((a & a), (a ^ a >> 29u)) & 15u) - 4) + 0.5f) / float((8u >> (((c & c) >> 4) % 4u))), (c & c) >> 8 & 1u, gradient2d(float2(float(1u << (((c & c) >> 4) % 4u)) / 8.0f, 0.0f), float2(0.0f, float(1u << (((c & c) >> 4) % 4u)) / 8.0f))).x);
            }
            d = d * 45u + (d & a);
            if (((a ^ b >> 30u) & 31u) < 7u) {
                d = d * 49u + (a & d);
                a = a * 83u + (lane * 2u + c);
                a = a * 13u + (c ^ d >> 18u);
            }
        }
        d = d * 5u + uint(int(dfdx(float(mix(at.x + 518u) & 255u) + float(mix(at.y + 1157u) & 255u))));
    } else {
        b = b * 5u + uint(int(dfdx(float(mix(at.x + 405u) & 255u) + float(mix(at.y + 1136u) & 255u))));
        atomic_fetch_add_explicit(&counts[at.y * 16u + at.x], (d & a), memory_order_relaxed);
        b = b * 5u + uint(int(fwidth(float(mix(at.x + 308u) & 255u) + float(mix(at.y + 2256u) & 255u))));
    }
    c = c * 5u + uint(int(dfdy(float(mix(at.x + 3521u) & 255u) + float(mix(at.y + 2115u) & 255u))));
    d = d * 5u + uint(round(t0.calculate_clamped_lod(sampler(filter::nearest, mip_filter::nearest, address::repeat), (float2(at.xy * 2u + uint2(0u, 5u) * 2u) + 1.0f) / 8.0f)));
    for (uint k0 = 0; k0 < 3 && (((b & b) >> 1u & 1u) != 0); k0++) {
        if ((lane + 30u) % 4u == 0) {
            break;
        }
        if (((b + 17u) & 31u) < 31u) {
            c = c * 45u + (c & b);
            break;
        }
        c = c * 77u + (b & b);
        if (lane < 22u) {
            c = c * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(int2(uint2((d & b), (lane * 20u + d)) & 15u) - 4) + 0.5f) / float((8u >> 2u)), (d ^ d >> 6u) >> 8 & 1u, level(float(2u))).x);
            a = a * 61u + c;
            b = b * 63u + (c * 17u + b);
        }
    }
    atomic_fetch_add_explicit(&counts[at.y * 16u + at.x], (b * 28u + d), memory_order_relaxed);
    a = a * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat), (float2(at.xy * 2u + uint2(4u, 0u) * 2u) + 1.0f) / 8.0f).x);
    if (((at.x >> 1) * 27u + (at.y >> 1) + tag >> 0u & 1u) != 0) {
        atomic_fetch_add_explicit(&counts[at.y * 16u + at.x], (lane * 4u + a), memory_order_relaxed);
    }
    c = c * 33u + (b * 31u + c);
    b = b * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(at.xy * 4u + uint2(4u, 4u) * 4u) + 2.0f) / 8.0f, bias(0.0f)).x);
    return {uint4(c, d, a, b)};
}

struct pixel_4_told {
    uint4 c0 [[color(0)]];
    uint4 c2 [[color(2)]];
    uint4 c3 [[color(3)]];
    float depth [[depth(any)]];
};

fragment pixel_4_told pixel_4(Sent sent [[stage_in]],
    device atomic_uint *counts [[buffer(1)]],
    texture2d<uint> t0 [[texture(0)]],
    texture2d_array<float> t1 [[texture(1)]],
    texture2d<half> t2 [[texture(2)]]) {
    uint2 at = uint2(sent.position.xy);
    uint tag = sent.tag, lane = (at.y & 1u) * 2u + (at.x & 1u);
    uint a = at.x * 0x9e3779b9u, b = at.y * 7u + tag, c = (at.x ^ at.y) + 3u, d = tag;
    atomic_fetch_add_explicit(&counts[at.y * 16u + at.x], (a + 1u), memory_order_relaxed);
    for (uint k0 = 0; k0 < 3 && (((b & a) & 31u) < 17u); k0++) {
        if ((a >> 0u & 1u) != 0) {
            break;
        }
        if ((lane + 17u) % 6u == 0) {
            b = b * 75u + b;
        }
    }
    c = c * 5u + uint(round(t1.calculate_clamped_lod(sampler(filter::nearest, mip_filter::nearest, address::repeat), (float2(at.xy * 2u + uint2(0u, 2u) * 2u) + 1.0f) / 8.0f)));
    a = a * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat, lod_clamp(2.0f, 2.0f)), (float2(at.xy * 1u + uint2(2u, 1u) * 1u) + 0.5f) / 8.0f, at.x & 1u, bias(0.0f)).x);
    a = a * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat, lod_clamp(0.0f, 1.0f)), (float2(at.yx * 2u + uint2(3u, 2u) * 2u) + 1.0f) / 8.0f).x);
    if (((at.x >> 1) * 24u + (at.y >> 1) + tag >> 0u & 1u) != 0) {
        atomic_fetch_add_explicit(&counts[at.y * 16u + at.x], (c + 28u), memory_order_relaxed);
        atomic_fetch_add_explicit(&counts[at.y * 16u + at.x], (a + 25u), memory_order_relaxed);
    } else {
        switch ((d * 3u + d) & 1u) {
            case 0: {
                d = d * 39u + b;
                c = c * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(int2(uint2((d ^ d >> 12u), (c * 31u + d)) & 15u) - 4) + 0.5f) / float((8u >> (((a ^ c >> 5u) >> 4) % 4u))), (a ^ c >> 5u) >> 8 & 1u, gradient2d(float2(float(1u << (((a ^ c >> 5u) >> 4) % 4u)) / 8.0f, 0.0f), float2(0.0f, float(1u << (((a ^ c >> 5u) >> 4) % 4u)) / 8.0f))).x);
                break;
            }
            default: {
                a = a * 81u + (d + 5u);
                break;
            }
        }
        b = b * 5u + uint(int(dfdy(float(mix(at.x + 2643u) & 255u) + float(mix(at.y + 1292u) & 255u))));
    }
    d = d * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(at.xy * 2u + uint2(6u, 2u) * 2u) + 1.0f) / 8.0f, at.x & 1u).x);
    b = b * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat), (float2(int2(uint2((a + 24u), (c ^ c >> 17u)) & 15u) - 4) + 0.5f) / float((8u >> ((c >> 4) % 4u))), gradient2d(float2(float(1u << ((c >> 4) % 4u)) / 8.0f, 0.0f), float2(0.0f, float(1u << ((c >> 4) % 4u)) / 8.0f))).x);
    b = b * 5u + uint(int(dfdx(float(mix(at.x + 1012u) & 255u) + float(mix(at.y + 3432u) & 255u))));
    c = c * 5u + uint(int(fwidth(float(mix(at.x + 1651u) & 255u) + float(mix(at.y + 1001u) & 255u))));
    a = a * 5u + uint(int(dfdx(float(mix(at.x + 3858u) & 255u) + float(mix(at.y + 1191u) & 255u))));
    atomic_fetch_add_explicit(&counts[at.y * 16u + at.x], (a + 4u), memory_order_relaxed);
    c = c * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(at.xy * 1u + uint2(3u, 1u) * 1u) + 0.5f) / 8.0f, at.x & 1u).x);
    switch ((d & d) & 3u) {
        case 0: {
            b = b * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat), (float2(int2(uint2((a + 7u), (b + 25u)) & 15u) - 4) + 0.5f) / float((8u >> (((a ^ b >> 16u) >> 4) % 4u))), (a ^ b >> 16u) >> 8 & 1u, gradient2d(float2(float(1u << (((a ^ b >> 16u) >> 4) % 4u)) / 8.0f, 0.0f), float2(0.0f, float(1u << (((a ^ b >> 16u) >> 4) % 4u)) / 8.0f))).x);
            break;
        }
        case 1: {
            b = b * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(int2(uint2((d ^ b >> 20u), (b ^ a >> 7u)) & 15u) - 4) + 0.5f) / float((8u >> 3u)), level(float(3u))).x);
            break;
        }
        default: {
            c = c * 81u + (d ^ a >> 17u);
            a = a * 37u + (a * 11u + d);
            break;
        }
    }
    return {uint4(c, d, a, b), uint4(a, b, c, d), uint4(c, d, a, b), float(d & 4095u) / 4096.0f};
}

struct pixel_5_told {
    uint4 c1 [[color(1)]];
    uint4 c3 [[color(3)]];
};

fragment pixel_5_told pixel_5(Sent sent [[stage_in]],
    device atomic_uint *counts [[buffer(1)]],
    texture2d<uint> t0 [[texture(0)]],
    texture2d_array<float> t1 [[texture(1)]],
    texture2d<half> t2 [[texture(2)]],
    uint4 was [[color(1)]]) {
    uint2 at = uint2(sent.position.xy);
    uint tag = sent.tag, lane = (at.y & 1u) * 2u + (at.x & 1u);
    uint a = at.x * 0x9e3779b9u ^ was.x, b = at.y * 7u + tag, c = (at.x ^ at.y) + 3u, d = tag;
    atomic_fetch_add_explicit(&counts[at.y * 16u + at.x], (lane * 12u + a), memory_order_relaxed);
    atomic_fetch_add_explicit(&counts[at.y * 16u + at.x], (a & a), memory_order_relaxed);
    if (lane < 19u) {
        c = c * 9u + (d & d);
        switch ((c + 15u) & 3u) {
            case 0: {
                b = b * 59u + (d + 7u);
                d = d * 65u + (c + 26u);
                break;
            }
            case 1: {
                a = a * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat), (float2(int2(uint2((b * 13u + b), (a + 9u)) & 15u) - 4) + 0.5f) / float((8u >> 2u)), gradient2d(float2(float(1u << 2u) / 8.0f, 0.0f), float2(0.0f, float(1u << 2u) / 8.0f))).x);
                break;
            }
            case 2: {
                c = c * 79u + (d & c);
                c = c * 19u + c;
                break;
            }
            default: {
                d = d * 49u + (b & d);
                a = a * 71u + a;
                break;
            }
        }
    } else {
        if (((b & d) & 31u) < 2u) {
            b = b * 79u + (d ^ d >> 10u);
            a = a * 73u + b;
            a = a * 53u + (d ^ c >> 15u);
        } else {
            a = a * 25u + (d & d);
            c = c * 21u + (d + 17u);
        }
        b = b * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(int2(uint2((b + 21u), a) & 15u) - 4) + 0.5f) / float((8u >> (((d & b) >> 4) % 4u))), level(float(((d & b) >> 4) % 4u))).x);
    }
    d = d * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(at.xy * 4u + uint2(4u, 4u) * 4u) + 2.0f) / 8.0f, at.x & 1u, bias(1.0f)).x);
    if (((at.x >> 1) * 10u + (at.y >> 1) + tag >> 0u & 1u) != 0) {
        a = a * 71u + d;
    } else {
        if (lane < 11u) {
            if (((b & b) & 31u) < 28u) {
                c = c * 49u + a;
            } else {
                b = b * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(int2(uint2((lane * 13u + b), (d * 1u + b)) & 15u) - 4) + 0.5f) / float((8u >> 2u)), c >> 8 & 1u, gradient2d(float2(float(1u << 2u) / 8.0f, 0.0f), float2(0.0f, float(1u << 2u) / 8.0f))).x);
                c = c * 15u + c;
                b = b * 47u + (lane * 18u + b);
            }
            c = c * 29u + (d & d);
            b = b * 19u + (b + 18u);
        } else {
            c = c * 79u + (d ^ b >> 28u);
            b = b * 33u + (a + 25u);
            for (uint k0 = 0; k0 < 3; k0++) {
                b = b * 49u + (b + 19u);
                a = a * 71u + (c * 13u + a);
            }
        }
        c = c * 9u + b;
    }
    b = b * 5u + uint(int(dfdx(float(mix(at.x + 3266u) & 255u) + float(mix(at.y + 434u) & 255u))));
    if (((at.x >> 1) * 25u + (at.y >> 1) + tag >> 0u & 1u) != 0) {
        a = a * 5u + uint(int(dfdy(float(mix(at.x + 2944u) & 255u) + float(mix(at.y + 3812u) & 255u))));
        if ((lane + 21u) % 4u == 0) {
            if (((d & c) >> 1u & 1u) != 0) {
                d = d * 61u + (lane * 8u + b);
            }
            if (lane < 2u) {
                c = c * 57u + (lane * 23u + b);
                c = c * 77u + (lane * 5u + a);
            } else {
                a = a * 49u + (a + 31u);
            }
        } else {
            d = d * 15u + d;
            if (lane < 21u) {
                d = d * 5u + uint(t1.read(uint2(c, b) % (8u >> (((c + 29u) >> 4) % 4u)), (c + 29u) >> 8 & 1u, ((c + 29u) >> 4) % 4u).x);
            } else {
                d = d * 75u + c;
            }
        }
    } else {
        a = a * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(at.yx * 2u + uint2(7u, 3u) * 2u) + 1.0f) / 8.0f, bias(1.0f)).x);
        if ((lane + 15u) % 5u == 0) {
            if (lane < 25u) {
                d = d * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat), (float2(int2(uint2(b, b) & 15u) - 4) + 0.5f) / float((8u >> 2u)), gradient2d(float2(float(1u << 2u) / 8.0f, 0.0f), float2(0.0f, float(1u << 2u) / 8.0f))).x);
                d = d * 63u + b;
                c = c * 5u + uint(t2.read(uint2(c, b) % (8u >> (((lane * 1u + d) >> 4) % 4u)), ((lane * 1u + d) >> 4) % 4u).x);
            } else {
                d = d * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat), (float2(int2(uint2((lane * 19u + d), a) & 15u) - 4) + 0.5f) / float((8u >> 1u)), (a & a) >> 8 & 1u, level(float(1u))).x);
            }
            if ((lane + 17u) % 2u == 0) {
                c = c * 5u + uint(t1.read(uint2((b + 19u), a) % (8u >> (((d * 27u + c) >> 4) % 4u)), (d * 27u + c) >> 8 & 1u, ((d * 27u + c) >> 4) % 4u).x);
                c = c * 49u + (a * 31u + d);
                b = b * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat), (float2(int2(uint2(b, (d + 27u)) & 15u) - 4) + 0.5f) / float((8u >> 3u)), level(float(3u))).x);
            } else {
                d = d * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(int2(uint2((c + 29u), b) & 15u) - 4) + 0.5f) / float((8u >> ((d >> 4) % 4u))), gradient2d(float2(float(1u << ((d >> 4) % 4u)) / 8.0f, 0.0f), float2(0.0f, float(1u << ((d >> 4) % 4u)) / 8.0f))).x);
                c = c * 15u + (c & d);
                b = b * 67u + b;
            }
            d = d * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(int2(uint2((d * 21u + a), b) & 15u) - 4) + 0.5f) / float((8u >> 1u)), gradient2d(float2(float(1u << 1u) / 8.0f, 0.0f), float2(0.0f, float(1u << 1u) / 8.0f))).x);
        } else {
            if ((lane + 23u) % 6u == 0) {
                a = a * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(int2(uint2(d, c) & 15u) - 4) + 0.5f) / float((8u >> 1u)), gradient2d(float2(float(1u << 1u) / 8.0f, 0.0f), float2(0.0f, float(1u << 1u) / 8.0f))).x);
                d = d * 11u + d;
                d = d * 13u + a;
            } else {
                c = c * 49u + a;
            }
            d = d * 5u + uint(t0.read(uint2((c + 28u), (c & b)) % (8u >> (((lane * 21u + b) >> 4) % 4u)), ((lane * 21u + b) >> 4) % 4u).x);
            c = c * 5u + uint(t2.read(uint2((lane * 9u + a), (b + 8u)) % (8u >> (((a + 13u) >> 4) % 4u)), ((a + 13u) >> 4) % 4u).x);
        }
        if (((b * 2u + b) >> 1u & 1u) != 0) { discard_fragment(); }
    }
    if (((at.x >> 1) * 29u + (at.y >> 1) + tag >> 1u & 1u) != 0) {
        if (((at.x >> 1) * 21u + (at.y >> 1) + tag >> 1u & 1u) != 0) {
            if (lane < 4u) {
                switch ((d + 20u) & 3u) {
                    case 0: {
                        b = b * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat), (float2(int2(uint2((b & c), (c ^ c >> 9u)) & 15u) - 4) + 0.5f) / float((8u >> 3u)), level(float(3u))).x);
                        c = c * 17u + (lane * 15u + a);
                        break;
                    }
                    case 1: {
                        b = b * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat), (float2(int2(uint2((b & b), a) & 15u) - 4) + 0.5f) / float((8u >> 0u)), level(float(0u))).x);
                        break;
                    }
                    default: {
                        a = a * 69u + (a & b);
                        break;
                    }
                }
                if ((lane + 9u) % 6u == 0) {
                    d = d * 5u + uint(t1.read(uint2((d + 3u), (d & d)) % (8u >> 1u), b >> 8 & 1u, 1u).x);
                    d = d * 67u + (d * 29u + a);
                }
                d = d * 73u + (a * 18u + b);
            } else {
                c = c * 69u + (b * 23u + c);
            }
            c = c * 5u + uint(round(t2.calculate_clamped_lod(sampler(filter::nearest, mip_filter::nearest, address::repeat, lod_clamp(2.0f, 3.0f)), (float2(at.yx * 1u + uint2(3u, 1u) * 1u) + 0.5f) / 8.0f)));
            d = d * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat), (float2(at.xy * 2u + uint2(3u, 7u) * 2u) + 1.0f) / 8.0f).x);
        }
    } else {
        if (lane < 28u) {
            if (((c & d) >> 1u & 1u) != 0) {
                c = c * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(int2(uint2((a & d), (d * 25u + a)) & 15u) - 4) + 0.5f) / float((8u >> 2u)), level(float(2u))).x);
            } else {
                c = c * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(int2(uint2((b ^ d >> 22u), (lane * 16u + d)) & 15u) - 4) + 0.5f) / float((8u >> (((d & a) >> 4) % 4u))), level(float(((d & a) >> 4) % 4u))).x);
                b = b * 31u + (a & c);
                d = d * 85u + (a ^ b >> 15u);
            }
            switch ((lane * 22u + d) & 1u) {
                case 0: {
                    a = a * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(int2(uint2((a ^ c >> 2u), (c * 18u + b)) & 15u) - 4) + 0.5f) / float((8u >> (((c ^ a >> 15u) >> 4) % 4u))), level(float(((c ^ a >> 15u) >> 4) % 4u))).x);
                    a = a * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat), (float2(int2(uint2((d + 13u), (b * 3u + b)) & 15u) - 4) + 0.5f) / float((8u >> ((a >> 4) % 4u))), level(float((a >> 4) % 4u))).x);
                    break;
                }
                default: {
                    d = d * 55u + c;
                    a = a * 13u + (d ^ c >> 15u);
                    break;
                }
            }
        } else {
            for (uint k1 = 0; k1 < 3 && (((d & b) & 31u) < 25u); k1++) {
                c = c * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat), (float2(int2(uint2((d * 18u + d), (c & b)) & 15u) - 4) + 0.5f) / float((8u >> (((lane * 1u + b) >> 4) % 4u))), (lane * 1u + b) >> 8 & 1u, gradient2d(float2(float(1u << (((lane * 1u + b) >> 4) % 4u)) / 8.0f, 0.0f), float2(0.0f, float(1u << (((lane * 1u + b) >> 4) % 4u)) / 8.0f))).x);
                if (((c + 1u) & 31u) < 4u) {
                    break;
                }
                d = d * 85u + (a & c);
            }
            c = c * 51u + (c ^ d >> 4u);
            for (uint k2 = 0; k2 < 3 && (lane < 14u); k2++) {
                if ((lane + 3u) % 5u == 0) {
                    a = a * 71u + (lane * 25u + b);
                    break;
                }
                c = c * 25u + (c + 25u);
                a = a * 71u + (d ^ d >> 16u);
                if ((lane + 15u) % 5u == 0) {
                    break;
                }
            }
        }
        d = d * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge, lod_clamp(3.0f, 3.0f)), (float2(at.yx * 1u + uint2(0u, 1u) * 1u) + 0.5f) / 8.0f).x);
    }
    c = c * 5u + uint(t2.read(uint2((d * 23u + a), (lane * 3u + d)) % (8u >> (((c & b) >> 4) % 4u)), ((c & b) >> 4) % 4u).x);
    return {uint4(d, a, b, c), uint4(a, b, c, d)};
}

struct pixel_6_told {
    uint4 c3 [[color(3)]];
};

fragment pixel_6_told pixel_6(Sent sent [[stage_in]],
    device atomic_uint *counts [[buffer(1)]],
    texture2d<uint> t0 [[texture(0)]],
    texture2d_array<float> t1 [[texture(1)]],
    texture2d<half> t2 [[texture(2)]]) {
    uint2 at = uint2(sent.position.xy);
    uint tag = sent.tag, lane = (at.y & 1u) * 2u + (at.x & 1u);
    uint a = at.x * 0x9e3779b9u, b = at.y * 7u + tag, c = (at.x ^ at.y) + 3u, d = tag;
    atomic_fetch_add_explicit(&counts[at.y * 16u + at.x], b, memory_order_relaxed);
    for (uint k0 = 0; k0 < 3; k0++) {
        if (((a & d) & 31u) < 30u) {
            break;
        }
        if ((lane + 26u) % 2u == 0) {
            break;
        }
        switch ((a + 31u) & 3u) {
            case 0: {
                a = a * 7u + a;
                break;
            }
            case 1: {
                a = a * 9u + (c ^ d >> 5u);
                break;
            }
            default: {
                b = b * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat), (float2(int2(uint2((d & b), (d & b)) & 15u) - 4) + 0.5f) / float((8u >> 2u)), level(float(2u))).x);
                a = a * 39u + (lane * 28u + a);
                break;
            }
        }
        if ((c & 31u) < 10u) {
            a = a * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(int2(uint2((lane * 14u + d), (b ^ c >> 4u)) & 15u) - 4) + 0.5f) / float((8u >> (((c & b) >> 4) % 4u))), gradient2d(float2(float(1u << (((c & b) >> 4) % 4u)) / 8.0f, 0.0f), float2(0.0f, float(1u << (((c & b) >> 4) % 4u)) / 8.0f))).x);
            b = b * 55u + (lane * 12u + b);
            d = d * 5u + uint(t1.read(uint2(d, (c + 7u)) % (8u >> (((b ^ b >> 13u) >> 4) % 4u)), (b ^ b >> 13u) >> 8 & 1u, ((b ^ b >> 13u) >> 4) % 4u).x);
        }
    }
    d = d * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge, lod_clamp(1.0f, 3.0f)), (float2(at.yx * 1u + uint2(1u, 3u) * 1u) + 0.5f) / 8.0f, at.x & 1u, bias(0.0f)).x);
    c = c * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat, lod_clamp(2.0f, 3.0f)), (float2(at.xy * 2u + uint2(5u, 4u) * 2u) + 1.0f) / 8.0f, bias(0.0f)).x);
    if (((at.x >> 1) * 20u + (at.y >> 1) + tag >> 2u & 1u) != 0) {
        a = a * 5u + uint(int(dfdx(float(mix(at.x + 2859u) & 255u) + float(mix(at.y + 823u) & 255u))));
    } else {
        c = c * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(at.xy * 4u + uint2(3u, 1u) * 4u) + 2.0f) / 8.0f, at.x & 1u, bias(0.0f)).x);
    }
    d = d * 5u + uint(int(dfdy(float(mix(at.x + 4095u) & 255u) + float(mix(at.y + 2411u) & 255u))));
    if (((at.x >> 1) * 23u + (at.y >> 1) + tag >> 1u & 1u) != 0) {
        if (((at.x >> 1) * 20u + (at.y >> 1) + tag >> 1u & 1u) != 0) {
            c = c * 39u + (d * 20u + b);
            atomic_fetch_add_explicit(&counts[at.y * 16u + at.x], (a & a), memory_order_relaxed);
        }
        b = b * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat, lod_clamp(1.0f, 2.0f)), (float2(at.xy * 4u + uint2(4u, 6u) * 4u) + 2.0f) / 8.0f, bias(1.0f)).x);
    }
    for (uint k1 = 0; k1 < 3 && ((lane + 7u) % 5u == 0); k1++) {
        switch ((c + 26u) & 3u) {
            case 0: {
                c = c * 29u + (b & d);
                c = c * 67u + (a & c);
                break;
            }
            case 1: {
                b = b * 37u + (b ^ c >> 9u);
                d = d * 9u + (d + 24u);
                break;
            }
            default: {
                c = c * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(int2(uint2(c, c) & 15u) - 4) + 0.5f) / float((8u >> 1u)), level(float(1u))).x);
                break;
            }
        }
        if ((lane + 6u) % 2u == 0) {
            b = b * 9u + (lane * 10u + b);
            continue;
        }
        if ((lane + 8u) % 2u == 0) {
            d = d * 5u + uint(t2.read(uint2((lane * 11u + b), (d + 25u)) % (8u >> (((lane * 26u + d) >> 4) % 4u)), ((lane * 26u + d) >> 4) % 4u).x);
            a = a * 27u + (a ^ c >> 2u);
        }
        for (uint k2 = 0; k2 < 3 && (((c + 16u) & 31u) < 18u); k2++) {
            if (lane < 1u) {
                b = b * 13u + (lane * 20u + c);
                break;
            }
            d = d * 5u + uint(t2.read(uint2((a * 30u + b), (a * 17u + a)) % (8u >> 1u), 1u).x);
        }
    }
    d = d * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(at.xy * 4u + uint2(4u, 3u) * 4u) + 2.0f) / 8.0f, bias(0.0f)).x);
    c = c * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat, lod_clamp(1.0f, 2.0f)), (float2(at.xy * 4u + uint2(2u, 4u) * 4u) + 2.0f) / 8.0f, bias(0.0f)).x);
    for (uint k3 = 0; k3 < 2 && (((c ^ b >> 24u) >> 1u & 1u) != 0); k3++) {
        if (((lane * 7u + c) >> 2u & 1u) != 0) {
            c = c * 49u + (b * 31u + d);
            continue;
        }
        if (((b ^ c >> 30u) & 31u) < 16u) {
            c = c * 13u + b;
            a = a * 37u + (b ^ d >> 28u);
            d = d * 57u + (a * 26u + d);
        }
        for (uint k4 = 0; k4 < 3; k4++) {
            b = b * 47u + (lane * 3u + c);
            d = d * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(int2(uint2((d & a), (lane * 8u + b)) & 15u) - 4) + 0.5f) / float((8u >> (((lane * 6u + d) >> 4) % 4u))), (lane * 6u + d) >> 8 & 1u, level(float(((lane * 6u + d) >> 4) % 4u))).x);
            b = b * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(int2(uint2((d & b), (b + 25u)) & 15u) - 4) + 0.5f) / float((8u >> (((a & c) >> 4) % 4u))), (a & c) >> 8 & 1u, gradient2d(float2(float(1u << (((a & c) >> 4) % 4u)) / 8.0f, 0.0f), float2(0.0f, float(1u << (((a & c) >> 4) % 4u)) / 8.0f))).x);
            b = b * 19u + (lane * 22u + a);
        }
        if (((b + 9u) & 31u) < 29u) {
            continue;
        }
    }
    if (((at.x >> 1) * 16u + (at.y >> 1) + tag >> 0u & 1u) != 0) {
        b = b * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(at.xy * 1u + uint2(2u, 4u) * 1u) + 0.5f) / 8.0f).x);
    } else {
        d = d * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(at.xy * 2u + uint2(2u, 1u) * 2u) + 1.0f) / 8.0f).x);
        for (uint k5 = 0; k5 < 3 && (lane < 28u); k5++) {
            if (lane < 18u) {
                c = c * 17u + (b + 20u);
                b = b * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat), (float2(int2(uint2((lane * 16u + b), (lane * 7u + a)) & 15u) - 4) + 0.5f) / float((8u >> 3u)), gradient2d(float2(float(1u << 3u) / 8.0f, 0.0f), float2(0.0f, float(1u << 3u) / 8.0f))).x);
                a = a * 25u + (lane * 8u + c);
            } else {
                d = d * 51u + (b * 17u + a);
                a = a * 5u + uint(t1.read(uint2((d + 31u), (lane * 31u + a)) % (8u >> (((b + 2u) >> 4) % 4u)), (b + 2u) >> 8 & 1u, ((b + 2u) >> 4) % 4u).x);
                a = a * 69u + (b * 17u + c);
            }
            if (lane < 17u) {
                break;
            }
        }
    }
    c = c * 5u + uint(int(dfdy(float(mix(at.x + 3383u) & 255u) + float(mix(at.y + 3438u) & 255u))));
    return {uint4(c, d, a, b)};
}

struct pixel_7_told {
    uint4 c0 [[color(0)]];
    uint4 c1 [[color(1)]];
    uint4 c3 [[color(3)]];
};

fragment pixel_7_told pixel_7(Sent sent [[stage_in]],
    device atomic_uint *counts [[buffer(1)]],
    texture2d<uint> t0 [[texture(0)]],
    texture2d_array<float> t1 [[texture(1)]],
    texture2d<half> t2 [[texture(2)]]) {
    uint2 at = uint2(sent.position.xy);
    uint tag = sent.tag, lane = (at.y & 1u) * 2u + (at.x & 1u);
    uint a = at.x * 0x9e3779b9u, b = at.y * 7u + tag, c = (at.x ^ at.y) + 3u, d = tag;
    atomic_fetch_add_explicit(&counts[at.y * 16u + at.x], a, memory_order_relaxed);
    d = d * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(at.xy * 2u + uint2(4u, 4u) * 2u) + 1.0f) / 8.0f).x);
    d = d * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(at.xy * 2u + uint2(7u, 0u) * 2u) + 1.0f) / 8.0f, bias(0.0f)).x);
    if (((at.x >> 1) * 8u + (at.y >> 1) + tag >> 0u & 1u) != 0) {
        if (((c + 1u) & 31u) < 23u) {
            b = b * 81u + (b * 5u + b);
            for (uint k0 = 0; k0 < 3 && ((lane + 9u) % 6u == 0); k0++) {
                if (lane < 23u) {
                    d = d * 47u + (b ^ d >> 14u);
                    break;
                }
                a = a * 67u + (lane * 8u + a);
                if (((a * 20u + a) & 31u) < 26u) {
                    break;
                }
            }
        } else {
            a = a * 5u + uint(t0.read(uint2((b & b), (d & a)) % (8u >> (((c & b) >> 4) % 4u)), ((c & b) >> 4) % 4u).x);
            switch ((d * 15u + a) & 1u) {
                case 0: {
                    c = c * 59u + (c ^ c >> 13u);
                    break;
                }
                default: {
                    d = d * 47u + (lane * 17u + d);
                    break;
                }
            }
        }
        atomic_fetch_add_explicit(&counts[at.y * 16u + at.x], a, memory_order_relaxed);
        d = d * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat, lod_clamp(0.0f, 2.0f)), (float2(at.xy * 4u + uint2(3u, 4u) * 4u) + 2.0f) / 8.0f, at.x & 1u).x);
    } else {
        d = d * 59u + (b + 19u);
        d = d * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat), (float2(at.xy * 2u + uint2(6u, 1u) * 2u) + 1.0f) / 8.0f, bias(0.0f)).x);
        atomic_fetch_add_explicit(&counts[at.y * 16u + at.x], b, memory_order_relaxed);
    }
    for (uint k1 = 0; k1 < 3; k1++) {
        if (lane < 8u) {
            a = a * 87u + (b + 1u);
            break;
        }
        switch ((a ^ b >> 18u) & 1u) {
            case 0: {
                c = c * 79u + (b * 9u + a);
                c = c * 43u + (lane * 2u + a);
                break;
            }
            default: {
                d = d * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(int2(uint2((lane * 10u + d), a) & 15u) - 4) + 0.5f) / float((8u >> 1u)), gradient2d(float2(float(1u << 1u) / 8.0f, 0.0f), float2(0.0f, float(1u << 1u) / 8.0f))).x);
                c = c * 63u + (b ^ c >> 7u);
                break;
            }
        }
    }
    for (uint k2 = 0; k2 < 2; k2++) {
        if (((a ^ a >> 31u) & 31u) < 15u) {
            continue;
        }
        c = c * 63u + (b ^ d >> 1u);
        switch ((lane * 19u + c) & 3u) {
            case 0: {
                a = a * 25u + (d * 7u + d);
                break;
            }
            case 1: {
                b = b * 9u + c;
                d = d * 5u + uint(t0.read(uint2((c + 16u), (lane * 14u + a)) % (8u >> 2u), 2u).x);
                break;
            }
            case 2: {
                c = c * 5u + uint(t1.read(uint2((d * 9u + c), (a ^ a >> 31u)) % (8u >> 2u), (d + 17u) >> 8 & 1u, 2u).x);
                d = d * 7u + (b + 23u);
                break;
            }
            default: {
                b = b * 63u + b;
                d = d * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(int2(uint2(c, (lane * 4u + c)) & 15u) - 4) + 0.5f) / float((8u >> (((lane * 24u + d) >> 4) % 4u))), level(float(((lane * 24u + d) >> 4) % 4u))).x);
                break;
            }
        }
    }
    b = b * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat), (float2(at.yx * 1u + uint2(7u, 6u) * 1u) + 0.5f) / 8.0f).x);
    d = d * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat, lod_clamp(2.0f, 2.0f)), (float2(at.yx * 1u + uint2(4u, 3u) * 1u) + 0.5f) / 8.0f, at.x & 1u, bias(0.0f)).x);
    switch ((a + 5u) & 3u) {
        case 0: {
            c = c * 5u + d;
            a = a * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(int2(uint2((d & a), (d & a)) & 15u) - 4) + 0.5f) / float((8u >> 2u)), gradient2d(float2(float(1u << 2u) / 8.0f, 0.0f), float2(0.0f, float(1u << 2u) / 8.0f))).x);
            break;
        }
        case 1: {
            b = b * 63u + d;
            break;
        }
        default: {
            c = c * 15u + (d * 14u + a);
            b = b * 13u + (d ^ b >> 30u);
            break;
        }
    }
    c = c * 5u + uint(t0.read(uint2((a ^ b >> 20u), b) % (8u >> 3u), 3u).x);
    switch ((d & d) & 3u) {
        case 0: {
            b = b * 87u + (b ^ a >> 6u);
            b = b * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(int2(uint2((b + 26u), (a & d)) & 15u) - 4) + 0.5f) / float((8u >> 3u)), level(float(3u))).x);
            break;
        }
        case 1: {
            c = c * 81u + b;
            d = d * 83u + (d * 5u + b);
            break;
        }
        case 2: {
            d = d * 45u + (b & b);
            break;
        }
        default: {
            a = a * 5u + uint(t2.read(uint2(d, a) % (8u >> 3u), 3u).x);
            break;
        }
    }
    c = c * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(int2(uint2((b ^ d >> 3u), (a ^ d >> 15u)) & 15u) - 4) + 0.5f) / float((8u >> (((lane * 29u + a) >> 4) % 4u))), level(float(((lane * 29u + a) >> 4) % 4u))).x);
    atomic_fetch_add_explicit(&counts[at.y * 16u + at.x], (lane * 3u + b), memory_order_relaxed);
    a = a * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat, lod_clamp(0.0f, 2.0f)), (float2(at.xy * 2u + uint2(4u, 2u) * 2u) + 1.0f) / 8.0f, at.x & 1u, bias(0.0f)).x);
    return {uint4(a, b, c, d), uint4(b, c, d, a), uint4(c, d, a, b)};
}

struct pixel_8_told {
    uint4 c2 [[color(2)]];
};

fragment pixel_8_told pixel_8(Sent sent [[stage_in]],
    device atomic_uint *counts [[buffer(1)]],
    texture2d<uint> t0 [[texture(0)]],
    texture2d_array<float> t1 [[texture(1)]],
    texture2d<half> t2 [[texture(2)]]) {
    uint2 at = uint2(sent.position.xy);
    uint tag = sent.tag, lane = (at.y & 1u) * 2u + (at.x & 1u);
    uint a = at.x * 0x9e3779b9u, b = at.y * 7u + tag, c = (at.x ^ at.y) + 3u, d = tag;
    atomic_fetch_add_explicit(&counts[at.y * 16u + at.x], b, memory_order_relaxed);
    d = d * 55u + (c + 25u);
    switch ((a * 31u + a) & 3u) {
        case 0: {
            b = b * 65u + (d + 12u);
            break;
        }
        case 1: {
            b = b * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(int2(uint2((d ^ b >> 23u), (d + 2u)) & 15u) - 4) + 0.5f) / float((8u >> (((lane * 3u + a) >> 4) % 4u))), level(float(((lane * 3u + a) >> 4) % 4u))).x);
            break;
        }
        default: {
            d = d * 51u + (lane * 29u + d);
            a = a * 57u + (b & c);
            break;
        }
    }
    a = a * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(at.yx * 1u + uint2(3u, 6u) * 1u) + 0.5f) / 8.0f, at.x & 1u).x);
    b = b * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat, lod_clamp(0.0f, 2.0f)), (float2(at.xy * 4u + uint2(4u, 2u) * 4u) + 2.0f) / 8.0f, bias(0.0f)).x);
    atomic_fetch_add_explicit(&counts[at.y * 16u + at.x], (b * 27u + d), memory_order_relaxed);
    switch ((a ^ b >> 20u) & 1u) {
        case 0: {
            d = d * 55u + (b + 14u);
            break;
        }
        default: {
            c = c * 39u + (a & d);
            c = c * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(int2(uint2((a ^ a >> 13u), (c & a)) & 15u) - 4) + 0.5f) / float((8u >> (((d * 2u + c) >> 4) % 4u))), (d * 2u + c) >> 8 & 1u, gradient2d(float2(float(1u << (((d * 2u + c) >> 4) % 4u)) / 8.0f, 0.0f), float2(0.0f, float(1u << (((d * 2u + c) >> 4) % 4u)) / 8.0f))).x);
            break;
        }
    }
    if ((b & 31u) < 9u) {
        c = c * 81u + (a * 14u + b);
        for (uint k0 = 0; k0 < 2 && (lane < 27u); k0++) {
            if (lane < 17u) {
                c = c * 55u + (lane * 4u + a);
                continue;
            }
            a = a * 41u + (d ^ a >> 28u);
        }
    } else {
        a = a * 23u + (b ^ a >> 7u);
        d = d * 5u + uint(t2.read(uint2((b * 17u + a), (lane * 12u + a)) % (8u >> (((b & d) >> 4) % 4u)), ((b & d) >> 4) % 4u).x);
        if (((lane * 1u + a) & 31u) < 29u) {
            c = c * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(int2(uint2((lane * 30u + b), b) & 15u) - 4) + 0.5f) / float((8u >> 2u)), gradient2d(float2(float(1u << 2u) / 8.0f, 0.0f), float2(0.0f, float(1u << 2u) / 8.0f))).x);
            d = d * 55u + (c ^ c >> 30u);
            d = d * 23u + (d & c);
        }
    }
    atomic_fetch_add_explicit(&counts[at.y * 16u + at.x], (lane * 21u + d), memory_order_relaxed);
    d = d * 5u + uint(int(fwidth(float(mix(at.x + 1932u) & 255u) + float(mix(at.y + 2480u) & 255u))));
    d = d * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(at.yx * 2u + uint2(2u, 7u) * 2u) + 1.0f) / 8.0f, at.x & 1u, bias(1.0f)).x);
    return {uint4(d, a, b, c)};
}

struct pixel_9_told {
    uint4 c0 [[color(0)]];
    uint4 c1 [[color(1)]];
    uint4 c2 [[color(2)]];
    float depth [[depth(any)]];
};

fragment pixel_9_told pixel_9(Sent sent [[stage_in]],
    device atomic_uint *counts [[buffer(1)]],
    texture2d<uint> t0 [[texture(0)]],
    texture2d_array<float> t1 [[texture(1)]],
    texture2d<half> t2 [[texture(2)]]) {
    uint2 at = uint2(sent.position.xy);
    uint tag = sent.tag, lane = (at.y & 1u) * 2u + (at.x & 1u);
    uint a = at.x * 0x9e3779b9u, b = at.y * 7u + tag, c = (at.x ^ at.y) + 3u, d = tag;
    atomic_fetch_add_explicit(&counts[at.y * 16u + at.x], (d + 25u), memory_order_relaxed);
    for (uint k0 = 0; k0 < 3 && ((lane + 31u) % 2u == 0); k0++) {
        c = c * 39u + (c * 12u + d);
        if (((c ^ a >> 27u) >> 1u & 1u) != 0) {
            continue;
        }
        if (lane < 4u) {
            b = b * 21u + (c * 29u + a);
            continue;
        }
    }
    b = b * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat), (float2(at.xy * 2u + uint2(3u, 3u) * 2u) + 1.0f) / 8.0f, at.x & 1u, bias(0.0f)).x);
    if (((at.x >> 1) * 9u + (at.y >> 1) + tag >> 2u & 1u) != 0) {
        if (((d * 14u + c) & 31u) < 31u) {
            d = d * 45u + (c * 22u + a);
            d = d * 65u + (b ^ a >> 26u);
        } else {
            if (((a ^ d >> 20u) >> 4u & 1u) != 0) {
                d = d * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(int2(uint2((b * 4u + d), (b & b)) & 15u) - 4) + 0.5f) / float((8u >> (((lane * 3u + a) >> 4) % 4u))), level(float(((lane * 3u + a) >> 4) % 4u))).x);
                a = a * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(int2(uint2((d * 24u + c), (d & d)) & 15u) - 4) + 0.5f) / float((8u >> (((b * 20u + d) >> 4) % 4u))), (b * 20u + d) >> 8 & 1u, gradient2d(float2(float(1u << (((b * 20u + d) >> 4) % 4u)) / 8.0f, 0.0f), float2(0.0f, float(1u << (((b * 20u + d) >> 4) % 4u)) / 8.0f))).x);
                a = a * 25u + b;
            }
            b = b * 57u + a;
        }
        if (lane < 4u) {
            d = d * 87u + (b & b);
        } else {
            b = b * 73u + (c & b);
            a = a * 31u + (b + 24u);
        }
        if (((lane * 16u + d) >> 3u & 1u) != 0) {
            c = c * 17u + d;
            switch ((b + 9u) & 3u) {
                case 0: {
                    c = c * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(int2(uint2((a ^ a >> 23u), (d * 12u + d)) & 15u) - 4) + 0.5f) / float((8u >> (((d & d) >> 4) % 4u))), gradient2d(float2(float(1u << (((d & d) >> 4) % 4u)) / 8.0f, 0.0f), float2(0.0f, float(1u << (((d & d) >> 4) % 4u)) / 8.0f))).x);
                    a = a * 25u + (b ^ a >> 1u);
                    break;
                }
                case 1: {
                    a = a * 25u + (lane * 15u + b);
                    d = d * 5u + uint(t1.read(uint2(c, (c & d)) % (8u >> (((d + 27u) >> 4) % 4u)), (d + 27u) >> 8 & 1u, ((d + 27u) >> 4) % 4u).x);
                    break;
                }
                case 2: {
                    b = b * 53u + (b ^ c >> 3u);
                    break;
                }
                default: {
                    d = d * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat), (float2(int2(uint2((a ^ c >> 20u), (b & a)) & 15u) - 4) + 0.5f) / float((8u >> 3u)), gradient2d(float2(float(1u << 3u) / 8.0f, 0.0f), float2(0.0f, float(1u << 3u) / 8.0f))).x);
                    b = b * 27u + c;
                    break;
                }
            }
        } else {
            c = c * 31u + (a * 28u + a);
            if (((a + 20u) & 31u) < 31u) {
                a = a * 61u + (b ^ b >> 15u);
            }
            c = c * 5u + uint(t2.read(uint2(b, (d & d)) % (8u >> 1u), 1u).x);
        }
    }
    a = a * 5u + uint(int(dfdx(float(mix(at.x + 3916u) & 255u) + float(mix(at.y + 18u) & 255u))));
    b = b * 5u + uint(int(dfdx(float(mix(at.x + 1341u) & 255u) + float(mix(at.y + 652u) & 255u))));
    a = a * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(at.xy * 2u + uint2(0u, 4u) * 2u) + 1.0f) / 8.0f).x);
    a = a * 5u + uint(int(dfdx(float(mix(at.x + 718u) & 255u) + float(mix(at.y + 1439u) & 255u))));
    atomic_fetch_add_explicit(&counts[at.y * 16u + at.x], (a ^ c >> 5u), memory_order_relaxed);
    d = d * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat, lod_clamp(2.0f, 2.0f)), (float2(at.yx * 2u + uint2(1u, 3u) * 2u) + 1.0f) / 8.0f, at.x & 1u, bias(0.0f)).x);
    c = c * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(at.xy * 1u + uint2(4u, 1u) * 1u) + 0.5f) / 8.0f, bias(0.0f)).x);
    return {uint4(c, d, a, b), uint4(d, a, b, c), uint4(d, a, b, c), float(d & 4095u) / 4096.0f};
}

struct pixel_10_told {
    uint4 c3 [[color(3)]];
    float depth [[depth(any)]];
};

fragment pixel_10_told pixel_10(Sent sent [[stage_in]],
    device atomic_uint *counts [[buffer(1)]],
    texture2d<uint> t0 [[texture(0)]],
    texture2d_array<float> t1 [[texture(1)]],
    texture2d<half> t2 [[texture(2)]]) {
    uint2 at = uint2(sent.position.xy);
    uint tag = sent.tag, lane = (at.y & 1u) * 2u + (at.x & 1u);
    uint a = at.x * 0x9e3779b9u, b = at.y * 7u + tag, c = (at.x ^ at.y) + 3u, d = tag;
    atomic_fetch_add_explicit(&counts[at.y * 16u + at.x], (lane * 23u + b), memory_order_relaxed);
    a = a * 5u + uint(int(dfdx(float(mix(at.x + 2906u) & 255u) + float(mix(at.y + 1878u) & 255u))));
    d = d * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge, lod_clamp(1.0f, 2.0f)), (float2(at.xy * 4u + uint2(4u, 4u) * 4u) + 2.0f) / 8.0f, at.x & 1u).x);
    d = d * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat), (float2(at.xy * 1u + uint2(2u, 1u) * 1u) + 0.5f) / 8.0f, bias(1.0f)).x);
    if (((c + 20u) & 31u) < 25u) { discard_fragment(); }
    d = d * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(at.xy * 2u + uint2(4u, 0u) * 2u) + 1.0f) / 8.0f, at.x & 1u, bias(0.0f)).x);
    if (((at.x >> 1) * 30u + (at.y >> 1) + tag >> 2u & 1u) != 0) {
        d = d * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(at.xy * 1u + uint2(4u, 1u) * 1u) + 0.5f) / 8.0f, at.x & 1u).x);
        d = d * 81u + (a ^ b >> 29u);
    }
    c = c * 5u + uint(int(fwidth(float(mix(at.x + 2725u) & 255u) + float(mix(at.y + 3089u) & 255u))));
    b = b * 5u + uint(int(dfdy(float(mix(at.x + 563u) & 255u) + float(mix(at.y + 3083u) & 255u))));
    d = d * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(at.xy * 4u + uint2(3u, 3u) * 4u) + 2.0f) / 8.0f).x);
    a = a * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(at.xy * 4u + uint2(5u, 5u) * 4u) + 2.0f) / 8.0f, at.x & 1u, bias(0.0f)).x);
    d = d * 5u + uint(int(dfdx(float(mix(at.x + 922u) & 255u) + float(mix(at.y + 3718u) & 255u))));
    d = d * 51u + (c * 3u + c);
    a = a * 5u + uint(int(dfdy(float(mix(at.x + 1913u) & 255u) + float(mix(at.y + 2723u) & 255u))));
    return {uint4(b, c, d, a), float(d & 4095u) / 4096.0f};
}

struct pixel_11_told {
    uint4 c2 [[color(2)]];
};

fragment pixel_11_told pixel_11(Sent sent [[stage_in]],
    device atomic_uint *counts [[buffer(1)]],
    texture2d<uint> t0 [[texture(0)]],
    texture2d_array<float> t1 [[texture(1)]],
    texture2d<half> t2 [[texture(2)]]) {
    uint2 at = uint2(sent.position.xy);
    uint tag = sent.tag, lane = (at.y & 1u) * 2u + (at.x & 1u);
    uint a = at.x * 0x9e3779b9u, b = at.y * 7u + tag, c = (at.x ^ at.y) + 3u, d = tag;
    atomic_fetch_add_explicit(&counts[at.y * 16u + at.x], (c ^ c >> 26u), memory_order_relaxed);
    if ((lane + 4u) % 2u == 0) { discard_fragment(); }
    if (((at.x >> 1) * 10u + (at.y >> 1) + tag >> 0u & 1u) != 0) {
        if ((lane + 13u) % 5u == 0) {
            if (((d + 14u) >> 1u & 1u) != 0) {
                b = b * 59u + (a ^ a >> 3u);
                a = a * 63u + (b + 15u);
                d = d * 59u + (a + 16u);
            } else {
                a = a * 5u + uint(t1.read(uint2((a + 2u), (b * 25u + a)) % (8u >> (((lane * 11u + a) >> 4) % 4u)), (lane * 11u + a) >> 8 & 1u, ((lane * 11u + a) >> 4) % 4u).x);
            }
            switch ((d + 11u) & 3u) {
                case 0: {
                    a = a * 41u + d;
                    d = d * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(int2(uint2((d & a), (a * 3u + b)) & 15u) - 4) + 0.5f) / float((8u >> ((d >> 4) % 4u))), level(float((d >> 4) % 4u))).x);
                    break;
                }
                case 1: {
                    a = a * 67u + (a & b);
                    d = d * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(int2(uint2((b * 13u + c), (c ^ d >> 19u)) & 15u) - 4) + 0.5f) / float((8u >> 1u)), level(float(1u))).x);
                    break;
                }
                default: {
                    c = c * 33u + (a + 1u);
                    b = b * 5u + uint(t0.read(uint2((a ^ b >> 2u), (c ^ c >> 28u)) % (8u >> (((d + 25u) >> 4) % 4u)), ((d + 25u) >> 4) % 4u).x);
                    break;
                }
            }
        } else {
            d = d * 87u + (a + 12u);
        }
        d = d * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(at.yx * 4u + uint2(6u, 6u) * 4u) + 2.0f) / 8.0f).x);
    } else {
        b = b * 5u + uint(int(fwidth(float(mix(at.x + 1610u) & 255u) + float(mix(at.y + 2500u) & 255u))));
    }
    b = b * 5u + uint(int(fwidth(float(mix(at.x + 3130u) & 255u) + float(mix(at.y + 2723u) & 255u))));
    b = b * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge, lod_clamp(1.0f, 3.0f)), (float2(at.xy * 2u + uint2(7u, 2u) * 2u) + 1.0f) / 8.0f).x);
    b = b * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(at.xy * 4u + uint2(4u, 3u) * 4u) + 2.0f) / 8.0f).x);
    if (((at.x >> 1) * 23u + (at.y >> 1) + tag >> 1u & 1u) != 0) {
        d = d * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat), (float2(at.yx * 2u + uint2(7u, 5u) * 2u) + 1.0f) / 8.0f, at.x & 1u).x);
        d = d * 15u + (d * 17u + d);
        d = d * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(at.xy * 1u + uint2(6u, 7u) * 1u) + 0.5f) / 8.0f).x);
    }
    c = c * 5u + uint(int(dfdy(float(mix(at.x + 3505u) & 255u) + float(mix(at.y + 721u) & 255u))));
    if (lane < 9u) { discard_fragment(); }
    if (((at.x >> 1) * 8u + (at.y >> 1) + tag >> 1u & 1u) != 0) {
        a = a * 5u + uint(int(dfdy(float(mix(at.x + 1412u) & 255u) + float(mix(at.y + 1645u) & 255u))));
        if ((lane + 5u) % 3u == 0) {
            switch ((lane * 14u + c) & 3u) {
                case 0: {
                    c = c * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(int2(uint2((lane * 31u + d), (c + 19u)) & 15u) - 4) + 0.5f) / float((8u >> 3u)), (a ^ b >> 8u) >> 8 & 1u, level(float(3u))).x);
                    c = c * 11u + (a + 11u);
                    break;
                }
                case 1: {
                    a = a * 89u + (b & d);
                    break;
                }
                default: {
                    a = a * 53u + (a * 26u + b);
                    b = b * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(int2(uint2(d, (c & a)) & 15u) - 4) + 0.5f) / float((8u >> (((d * 25u + b) >> 4) % 4u))), gradient2d(float2(float(1u << (((d * 25u + b) >> 4) % 4u)) / 8.0f, 0.0f), float2(0.0f, float(1u << (((d * 25u + b) >> 4) % 4u)) / 8.0f))).x);
                    break;
                }
            }
            b = b * 73u + (c ^ b >> 16u);
            if ((lane + 27u) % 2u == 0) {
                b = b * 5u + uint(t0.read(uint2((a & d), (b + 5u)) % (8u >> (((lane * 26u + c) >> 4) % 4u)), ((lane * 26u + c) >> 4) % 4u).x);
                d = d * 45u + (b & a);
            }
        }
        d = d * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge, lod_clamp(3.0f, 3.0f)), (float2(at.xy * 1u + uint2(7u, 2u) * 1u) + 0.5f) / 8.0f).x);
    } else {
        for (uint k0 = 0; k0 < 2; k0++) {
            if (lane < 29u) {
                d = d * 19u + (lane * 16u + d);
                continue;
            }
            d = d * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat), (float2(int2(uint2((lane * 8u + d), (d * 12u + c)) & 15u) - 4) + 0.5f) / float((8u >> 2u)), level(float(2u))).x);
        }
        c = c * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(at.yx * 2u + uint2(0u, 0u) * 2u) + 1.0f) / 8.0f).x);
        if ((lane + 10u) % 3u == 0) { discard_fragment(); }
    }
    a = a * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge, lod_clamp(1.0f, 3.0f)), (float2(at.xy * 1u + uint2(4u, 7u) * 1u) + 0.5f) / 8.0f, bias(1.0f)).x);
    c = c * 5u + uint(int(dfdy(float(mix(at.x + 3408u) & 255u) + float(mix(at.y + 2405u) & 255u))));
    c = c * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(int2(uint2((lane * 17u + c), (b * 11u + a)) & 15u) - 4) + 0.5f) / float((8u >> (((a ^ a >> 14u) >> 4) % 4u))), level(float(((a ^ a >> 14u) >> 4) % 4u))).x);
    return {uint4(c, d, a, b)};
}

struct pixel_12_told {
    uint4 c0 [[color(0)]];
    uint4 c1 [[color(1)]];
    float depth [[depth(any)]];
};

fragment pixel_12_told pixel_12(Sent sent [[stage_in]],
    device atomic_uint *counts [[buffer(1)]],
    texture2d<uint> t0 [[texture(0)]],
    texture2d_array<float> t1 [[texture(1)]],
    texture2d<half> t2 [[texture(2)]]) {
    uint2 at = uint2(sent.position.xy);
    uint tag = sent.tag, lane = (at.y & 1u) * 2u + (at.x & 1u);
    uint a = at.x * 0x9e3779b9u, b = at.y * 7u + tag, c = (at.x ^ at.y) + 3u, d = tag;
    atomic_fetch_add_explicit(&counts[at.y * 16u + at.x], (b * 1u + c), memory_order_relaxed);
    atomic_fetch_add_explicit(&counts[at.y * 16u + at.x], (b ^ a >> 20u), memory_order_relaxed);
    a = a * 5u + uint(int(dfdy(float(mix(at.x + 1959u) & 255u) + float(mix(at.y + 3782u) & 255u))));
    for (uint k0 = 0; k0 < 2; k0++) {
        if ((lane + 11u) % 6u == 0) {
            b = b * 5u + uint(t2.read(uint2((lane * 22u + b), (lane * 21u + d)) % (8u >> 1u), 1u).x);
        } else {
            a = a * 57u + (d + 30u);
            a = a * 51u + (b * 29u + a);
        }
        switch ((lane * 17u + b) & 1u) {
            case 0: {
                a = a * 59u + (a * 8u + d);
                d = d * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(int2(uint2((c * 8u + c), d) & 15u) - 4) + 0.5f) / float((8u >> 1u)), level(float(1u))).x);
                break;
            }
            default: {
                c = c * 3u + (b * 16u + b);
                break;
            }
        }
        a = a * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat), (float2(int2(uint2((b + 28u), (a ^ c >> 9u)) & 15u) - 4) + 0.5f) / float((8u >> (((a + 5u) >> 4) % 4u))), (a + 5u) >> 8 & 1u, gradient2d(float2(float(1u << (((a + 5u) >> 4) % 4u)) / 8.0f, 0.0f), float2(0.0f, float(1u << (((a + 5u) >> 4) % 4u)) / 8.0f))).x);
        if (((c & b) >> 1u & 1u) != 0) {
            d = d * 87u + (a + 24u);
            d = d * 37u + b;
            d = d * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(int2(uint2((a ^ c >> 4u), b) & 15u) - 4) + 0.5f) / float((8u >> 3u)), (b * 21u + b) >> 8 & 1u, gradient2d(float2(float(1u << 3u) / 8.0f, 0.0f), float2(0.0f, float(1u << 3u) / 8.0f))).x);
        } else {
            b = b * 83u + (lane * 28u + b);
            a = a * 81u + (lane * 12u + d);
            c = c * 25u + (d & a);
        }
    }
    if ((lane + 31u) % 2u == 0) {
        switch ((lane * 18u + c) & 1u) {
            case 0: {
                a = a * 81u + (lane * 6u + b);
                a = a * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat), (float2(int2(uint2((lane * 2u + c), (a & d)) & 15u) - 4) + 0.5f) / float((8u >> (((a * 12u + c) >> 4) % 4u))), level(float(((a * 12u + c) >> 4) % 4u))).x);
                break;
            }
            default: {
                d = d * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(int2(uint2(b, c) & 15u) - 4) + 0.5f) / float((8u >> (((b ^ c >> 4u) >> 4) % 4u))), level(float(((b ^ c >> 4u) >> 4) % 4u))).x);
                break;
            }
        }
        d = d * 5u + uint(t2.read(uint2((c & d), (d + 19u)) % (8u >> 2u), 2u).x);
        if ((lane + 22u) % 4u == 0) {
            d = d * 5u + uint(t1.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat), (float2(int2(uint2((b & d), (a + 22u)) & 15u) - 4) + 0.5f) / float((8u >> 2u)), (c ^ a >> 22u) >> 8 & 1u, level(float(2u))).x);
        }
    } else {
        a = a * 69u + (d * 15u + c);
    }
    if ((lane + 19u) % 6u == 0) {
        if (((b * 28u + b) >> 0u & 1u) != 0) {
            b = b * 59u + (c + 11u);
            b = b * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat), (float2(int2(uint2((c ^ d >> 9u), b) & 15u) - 4) + 0.5f) / float((8u >> 1u)), gradient2d(float2(float(1u << 1u) / 8.0f, 0.0f), float2(0.0f, float(1u << 1u) / 8.0f))).x);
        } else {
            b = b * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::repeat), (float2(int2(uint2((c + 19u), a) & 15u) - 4) + 0.5f) / float((8u >> 2u)), level(float(2u))).x);
            d = d * 11u + (d + 14u);
        }
        if (((c & d) >> 4u & 1u) != 0) {
            d = d * 7u + (d ^ a >> 27u);
            d = d * 65u + (lane * 13u + c);
            b = b * 5u + uint(t2.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(int2(uint2((lane * 13u + a), d) & 15u) - 4) + 0.5f) / float((8u >> (((b * 3u + b) >> 4) % 4u))), gradient2d(float2(float(1u << (((b * 3u + b) >> 4) % 4u)) / 8.0f, 0.0f), float2(0.0f, float(1u << (((b * 3u + b) >> 4) % 4u)) / 8.0f))).x);
        }
        for (uint k1 = 0; k1 < 3 && (((d ^ d >> 1u) >> 0u & 1u) != 0); k1++) {
            c = c * 13u + (b * 17u + b);
            a = a * 87u + (b ^ d >> 6u);
            d = d * 15u + a;
        }
    }
    atomic_fetch_add_explicit(&counts[at.y * 16u + at.x], (d * 9u + d), memory_order_relaxed);
    if (((at.x >> 1) * 1u + (at.y >> 1) + tag >> 1u & 1u) != 0) {
        a = a * 5u + uint(int(dfdy(float(mix(at.x + 818u) & 255u) + float(mix(at.y + 1403u) & 255u))));
    } else {
        a = a * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(at.xy * 1u + uint2(5u, 7u) * 1u) + 0.5f) / 8.0f, bias(0.0f)).x);
    }
    if (((d & b) >> 1u & 1u) != 0) { discard_fragment(); }
    if ((lane + 20u) % 2u == 0) { discard_fragment(); }
    if (((d * 5u + b) >> 1u & 1u) != 0) { discard_fragment(); }
    if (((at.x >> 1) * 27u + (at.y >> 1) + tag >> 1u & 1u) != 0) {
        d = d * 5u + uint(int(dfdy(float(mix(at.x + 3151u) & 255u) + float(mix(at.y + 3573u) & 255u))));
    } else {
        b = b * 5u + uint(int(dfdy(float(mix(at.x + 289u) & 255u) + float(mix(at.y + 2936u) & 255u))));
        b = b * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::mirrored_repeat), (float2(int2(uint2((b * 2u + b), (c & b)) & 15u) - 4) + 0.5f) / float((8u >> ((b >> 4) % 4u))), gradient2d(float2(float(1u << ((b >> 4) % 4u)) / 8.0f, 0.0f), float2(0.0f, float(1u << ((b >> 4) % 4u)) / 8.0f))).x);
        d = d * 5u + uint(t0.sample(sampler(filter::nearest, mip_filter::nearest, address::clamp_to_edge), (float2(at.yx * 4u + uint2(5u, 4u) * 4u) + 2.0f) / 8.0f, bias(1.0f)).x);
    }
    for (uint k2 = 0; k2 < 3; k2++) {
        for (uint k3 = 0; k3 < 3 && ((lane + 31u) % 4u == 0); k3++) {
            a = a * 3u + a;
            b = b * 55u + a;
        }
        if (((a * 23u + c) & 31u) < 12u) {
            b = b * 27u + (b * 21u + a);
            continue;
        }
        if (((a & a) & 31u) < 1u) {
            break;
        }
    }
    d = d * 5u + uint(int(dfdx(float(mix(at.x + 3623u) & 255u) + float(mix(at.y + 3325u) & 255u))));
    return {uint4(b, c, d, a), uint4(d, a, b, c), float(d & 4095u) / 4096.0f};
}
