// Owned fixture: MSL's functions that give two results or take a whole number beside a real one, on
// one lane and on vectors of two, three and four, and the ones that pack a vector into a word.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// What a function gives on four lanes, on three and one, and on two.
template <typename T>
static void put(thread device vec<T, 4> *&out, T one, vec<T, 2> two, vec<T, 3> three, vec<T, 4> four) {
    out[0] = four;
    out[1] = vec<T, 4>(three, one);
    out[2] = vec<T, 4>(two, 0, 1);
    out += 3;
}

// `sincos` gives its values in 1/32: its error is far smaller, and the inputs are chosen so that
// each value lies near a whole number.
#define SPLIT(NAME, S, SPACE)                                                                        \
    kernel void NAME(constant S##4 *in [[buffer(0)]], constant int4 &power [[buffer(1)]],            \
                     device S##4 *out [[buffer(2)]], device int4 *whole [[buffer(3)]]) {             \
        S##4 x = in[0], y = in[1];                                                                   \
        put(out, SPACE::ldexp(x.x, power.x), SPACE::ldexp(x.xy, power.xy),                           \
            SPACE::ldexp(x.xyz, power.xyz), SPACE::ldexp(x, power));                                 \
        put(out, metal::nextafter(x.x, y.x), metal::nextafter(x.xy, y.xy),                           \
            metal::nextafter(x.xyz, y.xyz), metal::nextafter(x, y));                                 \
        int one; int2 two; int3 three; int4 four;                                                    \
        S##2 first = SPACE::frexp(x.xy, two); S##3 second = SPACE::frexp(x.xyz, three);              \
        put(out, SPACE::frexp(x.x, one), first, second, SPACE::frexp(x, four));                      \
        put(whole, one, two, three, four);                                                           \
        put(whole, SPACE::ilogb(x.x), SPACE::ilogb(x.xy), SPACE::ilogb(x.xyz), SPACE::ilogb(x));     \
        S##4 z = in[2];                                                                              \
        S c; S##2 c2; S##3 c3; S##4 c4;                                                              \
        S s = SPACE::sincos(z.x, c); S##2 s2 = SPACE::sincos(z.xy, c2);                              \
        S##3 s3 = SPACE::sincos(z.xyz, c3); S##4 s4 = SPACE::sincos(z, c4);                          \
        put(whole, int(rint(s * 32)), int2(rint(s2 * 32)), int3(rint(s3 * 32)), int4(rint(s4 * 32))); \
        put(whole, int(rint(c * 32)), int2(rint(c2 * 32)), int3(rint(c3 * 32)), int4(rint(c4 * 32))); \
    }
SPLIT(split_fast, float, metal::fast)
SPLIT(split_precise, float, metal::precise)
SPLIT(split_half, half, metal)

// `half` holds 16 bits of a number near 1 to within 16 of them: `small` is a word of two small
// numbers, each in the middle of 32.
//
// An unpacked lane is a whole number of 255ths, 127ths and so on: `rint` gives that number.
#define PACKED(NAME, S)                                                                              \
    kernel void NAME(constant uint *words [[buffer(0)]], device int4 *lanes [[buffer(1)]],           \
                     device uint *again [[buffer(2)]], uint t [[thread_position_in_grid]]) {         \
        uint w = words[t];                                                                           \
        lanes += 8 * t; again += 8 * t;                                                              \
        S##4 a = unpack_unorm4x8_to_##S(w), b = unpack_snorm4x8_to_##S(w);                           \
        S##2 c = unpack_unorm2x16_to_##S(w), d = unpack_snorm2x16_to_##S(w);                         \
        S##4 e = unpack_unorm10a2_to_##S(w), f = unpack_snorm10a2_to_##S(w);                         \
        S##3 g = unpack_unorm565_to_##S(ushort(w));                                                  \
        lanes[0] = int4(rint(float4(a) * 255));                                                      \
        lanes[1] = int4(rint(float4(b) * 127));                                                      \
        lanes[2] = int4(rint(float4(float2(c), float2(d)) * 64));                                    \
        lanes[3] = int4(rint(float4(e) * float4(1023, 1023, 1023, 3)));                              \
        lanes[4] = int4(rint(float4(f) * float4(511, 511, 511, 1)));                                 \
        lanes[5] = int4(int3(rint(float3(g) * float3(31, 63, 31))), 0);                              \
        lanes[6] = int4(rint(float4(unpack_unorm4x8_srgb_to_##S(w)) * 64));                          \
        again[0] = pack_##S##_to_unorm4x8(a);                                                        \
        again[1] = pack_##S##_to_snorm4x8(b);                                                        \
        again[2] = pack_##S##_to_unorm10a2(e);                                                       \
        again[3] = pack_##S##_to_snorm10a2(f);                                                       \
        again[4] = pack_##S##_to_unorm565(g);                                                        \
        again[5] = pack_##S##_to_srgb_unorm4x8(unpack_unorm4x8_srgb_to_##S(w));                      \
        uint small = (w & 0x1fe01fe0) | 0x00100010;                                                  \
        again[6] = pack_##S##_to_unorm2x16(unpack_unorm2x16_to_##S(small)) >> 5 & 0x07ff07ff;        \
        again[7] = pack_##S##_to_snorm2x16(unpack_snorm2x16_to_##S(small)) >> 5 & 0x07ff07ff;        \
    }
PACKED(packed_float, float)
PACKED(packed_half, half)
