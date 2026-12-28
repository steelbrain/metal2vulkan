// metal-std: metal4.0
//
// Owned fixture: visible functions that kernels link, drawn by lot by
// scripts/drawn-programs/linked_functions.py. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct Of0_0 {
    packed_half2 m0[2];
    uint m1[2];
    uint m2[2];
    uint3 m3;
    float m4;
};

static Of0_0 make_Of0_0(uint s) {
    Of0_0 v;
    v.m0[0] = half2(half(int(((s + 0u) * 3u + 0u) >> 5u & 1023u) - 512), half(int(((s + 0u) * 5u + 1u) >> 6u & 1023u) - 512));
    v.m0[1] = half2(half(int(((s + 1u) * 3u + 0u) >> 5u & 1023u) - 512), half(int(((s + 1u) * 5u + 1u) >> 6u & 1023u) - 512));
    v.m1[0] = uint(((s + 5u) * 3u + 0u));
    v.m1[1] = uint(((s + 6u) * 3u + 0u));
    v.m2[0] = uint(((s + 10u) * 3u + 0u));
    v.m2[1] = uint(((s + 11u) * 3u + 0u));
    v.m3 = uint3(uint(((s + 15u) * 3u + 0u)), uint(((s + 15u) * 5u + 1u)), uint(((s + 15u) * 7u + 2u)));
    v.m4 = float(int(((s + 20u) * 3u + 0u) >> 5u & 1048575u) - 524288);
    return v;
}

static uint fold_Of0_0(Of0_0 v) {
    uint h = 17u;
    h = h * 31u + uint(int(v.m0[0][0]));
    h = h * 31u + uint(int(v.m0[0][1]));
    h = h * 31u + uint(int(v.m0[1][0]));
    h = h * 31u + uint(int(v.m0[1][1]));
    h = h * 31u + uint(v.m1[0]);
    h = h * 31u + uint(v.m1[1]);
    h = h * 31u + uint(v.m2[0]);
    h = h * 31u + uint(v.m2[1]);
    h = h * 31u + uint(v.m3[0]);
    h = h * 31u + uint(v.m3[1]);
    h = h * 31u + uint(v.m3[2]);
    h = h * 31u + uint(int(v.m4));
    return h;
}

[[visible]] uchar4 linked_0_0(uint3 p0, float p1, ulong p2);
[[visible]] short linked_0_1(Of0_0 p0, texture2d<ushort> p1, float p2);

[[visible]] uchar4 linked_0_0(uint3 p0, float p1, ulong p2) {
    uint s = 51589u;
    s = s * 31u + uint(p0[0]);
    s = s * 31u + uint(p0[1]);
    s = s * 31u + uint(p0[2]);
    s = s * 31u + uint(int(p1));
    s = s * 31u + uint(p2 ^ p2 >> 32);
    if ((s >> 25u & 1u) != 0) {
        s = s * 31u + (s >> 25u) + 1u;
    } else {
        s ^= 1u;
    }
    if ((s >> 17u & 1u) != 0) {
        s = s * 31u + (s >> 17u) + 51u;
    } else {
        s ^= 51u;
    }
    for (uint k = 0; k < 2u; k++) {
        s = s * 37u + (s >> 18u) + 84u;
    }
    return uchar4(uchar((s * 3u + 0u) >> 5u), uchar((s * 5u + 1u) >> 6u), uchar((s * 7u + 2u) >> 7u), uchar((s * 9u + 3u) >> 8u));
}

[[visible]] short linked_0_1(Of0_0 p0, texture2d<ushort> p1, float p2) {
    uint s = 28676u;
    s = s * 31u + fold_Of0_0(p0);
    s = s * 31u + p1.read(uint2(s & 15u, s >> 4 & 3u)).x;
    s = s * 31u + uint(int(p2));
    s = s * 55u + (s >> 30u) + 71u;
    if ((s >> 4u & 1u) != 0) {
        s = s * 95u + (s >> 4u) + 37u;
    } else {
        s ^= 37u;
    }
    for (uint k = 0; k < 4u; k++) {
        s = s * 67u + (s >> 7u) + 85u;
    }
    if ((s >> 13u & 1u) != 0) {
        s = s * 65u + (s >> 13u) + 64u;
    } else {
        s ^= 64u;
    }
    s = s * 97u + (s >> 14u) + 51u;
    return short((s * 3u + 0u) >> 5u);
}

struct Of1_0 {
    char m0[3];
    half3 m1;
    uint m2;
    float2 m3;
};

static Of1_0 make_Of1_0(uint s) {
    Of1_0 v;
    v.m0[0] = char(((s + 0u) * 3u + 0u) >> 5u);
    v.m0[1] = char(((s + 1u) * 3u + 0u) >> 5u);
    v.m0[2] = char(((s + 2u) * 3u + 0u) >> 5u);
    v.m1 = half3(half(int(((s + 5u) * 3u + 0u) >> 5u & 1023u) - 512), half(int(((s + 5u) * 5u + 1u) >> 6u & 1023u) - 512), half(int(((s + 5u) * 7u + 2u) >> 7u & 1023u) - 512));
    v.m2 = uint(((s + 10u) * 3u + 0u));
    v.m3 = float2(float(int(((s + 15u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 15u) * 5u + 1u) >> 6u & 1048575u) - 524288));
    return v;
}

static uint fold_Of1_0(Of1_0 v) {
    uint h = 17u;
    h = h * 31u + uint(v.m0[0]);
    h = h * 31u + uint(v.m0[1]);
    h = h * 31u + uint(v.m0[2]);
    h = h * 31u + uint(int(v.m1[0]));
    h = h * 31u + uint(int(v.m1[1]));
    h = h * 31u + uint(int(v.m1[2]));
    h = h * 31u + uint(v.m2);
    h = h * 31u + uint(int(v.m3[0]));
    h = h * 31u + uint(int(v.m3[1]));
    return h;
}

struct Of1_1 {
    packed_half2 m0;
};

static Of1_1 make_Of1_1(uint s) {
    Of1_1 v;
    v.m0 = half2(half(int(((s + 0u) * 3u + 0u) >> 5u & 1023u) - 512), half(int(((s + 0u) * 5u + 1u) >> 6u & 1023u) - 512));
    return v;
}

static uint fold_Of1_1(Of1_1 v) {
    uint h = 17u;
    h = h * 31u + uint(int(v.m0[0]));
    h = h * 31u + uint(int(v.m0[1]));
    return h;
}

[[visible]] Of1_1 linked_1_0(Of1_1 p0, uint p1, ulong2 p2);
[[visible]] ushort linked_1_1(Of1_1 p0);
[[visible]] half4 linked_1_2(ushort p0, texture2d<ushort> p1);
[[visible]] void linked_1_3(uchar p0, texture2d<ushort> p1, constant uint *p2);
[[visible]] Of1_1 linked_1_4(threadgroup short *p0);

[[visible]] Of1_1 linked_1_0(Of1_1 p0, uint p1, ulong2 p2) {
    uint s = 10046u;
    s = s * 31u + fold_Of1_1(p0);
    s = s * 31u + uint(p1);
    s = s * 31u + uint(p2[0] ^ p2[0] >> 32);
    s = s * 31u + uint(p2[1] ^ p2[1] >> 32);
    for (uint k = 0; k < 2u; k++) {
        s = s * 49u + (s >> 19u) + 37u;
    }
    ushort r1 = linked_1_1(make_Of1_1((s + 110u)));
    s = s * 31u + uint(r1);
    for (uint k = 0; k < 2u; k++) {
        s = s * 3u + (s >> 22u) + 78u;
    }
    return make_Of1_1(s);
}

[[visible]] ushort linked_1_1(Of1_1 p0) {
    uint s = 27922u;
    s = s * 31u + fold_Of1_1(p0);
    for (uint k = 0; k < 5u; k++) {
        s = s * 73u + (s >> 30u) + 44u;
    }
    s = s * 11u + (s >> 2u) + 92u;
    s = s * 23u + (s >> 7u) + 68u;
    if ((s >> 12u & 1u) != 0) {
        s = s * 67u + (s >> 12u) + 32u;
    } else {
        s ^= 32u;
    }
    return ushort((s * 3u + 0u) >> 5u);
}

[[visible]] half4 linked_1_2(ushort p0, texture2d<ushort> p1) {
    uint s = 4905u;
    s = s * 31u + uint(p0);
    s = s * 31u + p1.read(uint2(s & 15u, s >> 4 & 3u)).x;
    if ((s >> 14u & 3u) == 0) {
        return half4(half(int((s * 3u + 0u) >> 5u & 1023u) - 512), half(int((s * 5u + 1u) >> 6u & 1023u) - 512), half(int((s * 7u + 2u) >> 7u & 1023u) - 512), half(int((s * 9u + 3u) >> 8u & 1023u) - 512));
    }
    s = s * 75u + (s >> 29u) + 86u;
    if ((s >> 18u & 3u) == 0) {
        return half4(half(int((s * 3u + 0u) >> 5u & 1023u) - 512), half(int((s * 5u + 1u) >> 6u & 1023u) - 512), half(int((s * 7u + 2u) >> 7u & 1023u) - 512), half(int((s * 9u + 3u) >> 8u & 1023u) - 512));
    }
    if ((s >> 17u & 1u) != 0) {
        s = s * 51u + (s >> 17u) + 37u;
    } else {
        s ^= 37u;
    }
    for (uint k = 0; k < 4u; k++) {
        s = s * 81u + (s >> 29u) + 51u;
    }
    return half4(half(int((s * 3u + 0u) >> 5u & 1023u) - 512), half(int((s * 5u + 1u) >> 6u & 1023u) - 512), half(int((s * 7u + 2u) >> 7u & 1023u) - 512), half(int((s * 9u + 3u) >> 8u & 1023u) - 512));
}

[[visible]] void linked_1_3(uchar p0, texture2d<ushort> p1, constant uint *p2) {
    uint s = 21001u;
    s = s * 31u + uint(p0);
    s = s * 31u + p1.read(uint2(s & 15u, s >> 4 & 3u)).x;
    s = s * 31u + uint(p2[0]);
    s = s * 31u + uint(p2[1]);
    if ((s >> 27u & 1u) != 0) {
        s = s * 57u + (s >> 27u) + 69u;
    } else {
        s ^= 69u;
    }
    for (uint k = 0; k < 2u; k++) {
        s = s * 31u + (s >> 21u) + 67u;
    }
    if ((s >> 22u & 1u) != 0) {
        s = s * 75u + (s >> 22u) + 41u;
    } else {
        s ^= 41u;
    }
    if ((s >> 7u & 1u) != 0) {
        s = s * 41u + (s >> 7u) + 16u;
    } else {
        s ^= 16u;
    }
    s = s * 11u + (s >> 30u) + 39u;
}

[[visible]] Of1_1 linked_1_4(threadgroup short *p0) {
    uint s = 9111u;
    s = s * 31u + uint(p0[0]);
    s = s * 31u + uint(p0[1]);
    for (uint k = 0; k < 4u; k++) {
        s = s * 69u + (s >> 22u) + 21u;
    }
    p0[s >> 22u & 1u] = short((s * 3u + 0u) >> 5u);
    s = s * 31u + uint(p0[1]);
    for (uint k = 0; k < 5u; k++) {
        s = s * 17u + (s >> 10u) + 3u;
    }
    return make_Of1_1(s);
}

struct Of2_0 {
    bool m0;
    ushort2 m1[2];
};

static Of2_0 make_Of2_0(uint s) {
    Of2_0 v;
    v.m0 = ((((s + 0u) * 3u + 0u) >> 5u & 1u) != 0);
    v.m1[0] = ushort2(ushort(((s + 5u) * 3u + 0u) >> 5u), ushort(((s + 5u) * 5u + 1u) >> 6u));
    v.m1[1] = ushort2(ushort(((s + 6u) * 3u + 0u) >> 5u), ushort(((s + 6u) * 5u + 1u) >> 6u));
    return v;
}

static uint fold_Of2_0(Of2_0 v) {
    uint h = 17u;
    h = h * 31u + uint(v.m0);
    h = h * 31u + uint(v.m1[0][0]);
    h = h * 31u + uint(v.m1[0][1]);
    h = h * 31u + uint(v.m1[1][0]);
    h = h * 31u + uint(v.m1[1][1]);
    return h;
}

struct Of2_1 {
    half m0;
    packed_float2 m1;
    uint m2;
    float3 m3[2];
    int m4;
};

static Of2_1 make_Of2_1(uint s) {
    Of2_1 v;
    v.m0 = half(int(((s + 0u) * 3u + 0u) >> 5u & 1023u) - 512);
    v.m1 = float2(float(int(((s + 5u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 5u) * 5u + 1u) >> 6u & 1048575u) - 524288));
    v.m2 = uint(((s + 10u) * 3u + 0u));
    v.m3[0] = float3(float(int(((s + 15u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 15u) * 5u + 1u) >> 6u & 1048575u) - 524288), float(int(((s + 15u) * 7u + 2u) >> 7u & 1048575u) - 524288));
    v.m3[1] = float3(float(int(((s + 16u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 16u) * 5u + 1u) >> 6u & 1048575u) - 524288), float(int(((s + 16u) * 7u + 2u) >> 7u & 1048575u) - 524288));
    v.m4 = int(((s + 20u) * 3u + 0u));
    return v;
}

static uint fold_Of2_1(Of2_1 v) {
    uint h = 17u;
    h = h * 31u + uint(int(v.m0));
    h = h * 31u + uint(int(v.m1[0]));
    h = h * 31u + uint(int(v.m1[1]));
    h = h * 31u + uint(v.m2);
    h = h * 31u + uint(int(v.m3[0][0]));
    h = h * 31u + uint(int(v.m3[0][1]));
    h = h * 31u + uint(int(v.m3[0][2]));
    h = h * 31u + uint(int(v.m3[1][0]));
    h = h * 31u + uint(int(v.m3[1][1]));
    h = h * 31u + uint(int(v.m3[1][2]));
    h = h * 31u + uint(v.m4);
    return h;
}

[[visible]] long4 linked_2_0(thread Of2_1 *p0, Of2_1 p1);
[[visible]] uint linked_2_1(bool p0, float p1);
[[visible]] Of2_0 linked_2_2(char p0);
[[visible]] Of2_0 linked_2_3(half3 p0, Of2_0 p1);
[[visible]] Of2_0 linked_2_4(Of2_1 p0);

[[visible]] long4 linked_2_0(thread Of2_1 *p0, Of2_1 p1) {
    uint s = 29586u;
    s = s * 31u + fold_Of2_1(p0[0]);
    s = s * 31u + fold_Of2_1(p0[1]);
    s = s * 31u + fold_Of2_1(p1);
    p0[s >> 21u & 1u] = make_Of2_1(s);
    s = s * 31u + fold_Of2_1(p0[1]);
    if ((s >> 25u & 3u) == 0) {
        return long4(long(ulong((s * 3u + 0u)) << 32 | ulong((s * 3u + 0u) ^ 0x5a5a5a5au)), long(ulong((s * 5u + 1u)) << 32 | ulong((s * 5u + 1u) ^ 0x5a5a5a5au)), long(ulong((s * 7u + 2u)) << 32 | ulong((s * 7u + 2u) ^ 0x5a5a5a5au)), long(ulong((s * 9u + 3u)) << 32 | ulong((s * 9u + 3u) ^ 0x5a5a5a5au)));
    }
    p0[s >> 17u & 1u] = make_Of2_1(s);
    s = s * 31u + fold_Of2_1(p0[1]);
    return long4(long(ulong((s * 3u + 0u)) << 32 | ulong((s * 3u + 0u) ^ 0x5a5a5a5au)), long(ulong((s * 5u + 1u)) << 32 | ulong((s * 5u + 1u) ^ 0x5a5a5a5au)), long(ulong((s * 7u + 2u)) << 32 | ulong((s * 7u + 2u) ^ 0x5a5a5a5au)), long(ulong((s * 9u + 3u)) << 32 | ulong((s * 9u + 3u) ^ 0x5a5a5a5au)));
}

[[visible]] uint linked_2_1(bool p0, float p1) {
    uint s = 44390u;
    s = s * 31u + uint(p0);
    s = s * 31u + uint(int(p1));
    for (uint k = 0; k < 5u; k++) {
        s = s * 5u + (s >> 30u) + 82u;
    }
    s = s * 91u + (s >> 19u) + 45u;
    s = s * 35u + (s >> 13u) + 35u;
    return uint((s * 3u + 0u));
}

[[visible]] Of2_0 linked_2_2(char p0) {
    uint s = 18551u;
    s = s * 31u + uint(p0);
    s = s * 93u + (s >> 27u) + 65u;
    s = s * 21u + (s >> 30u) + 69u;
    if ((s >> 27u & 1u) != 0) {
        s = s * 89u + (s >> 27u) + 70u;
    } else {
        s ^= 70u;
    }
    for (uint k = 0; k < 2u; k++) {
        s = s * 57u + (s >> 6u) + 68u;
    }
    return make_Of2_0(s);
}

[[visible]] Of2_0 linked_2_3(half3 p0, Of2_0 p1) {
    uint s = 52661u;
    s = s * 31u + uint(int(p0[0]));
    s = s * 31u + uint(int(p0[1]));
    s = s * 31u + uint(int(p0[2]));
    s = s * 31u + fold_Of2_0(p1);
    if ((s >> 3u & 1u) != 0) {
        s = s * 11u + (s >> 3u) + 93u;
    } else {
        s ^= 93u;
    }
    for (uint k = 0; k < 3u; k++) {
        s = s * 47u + (s >> 16u) + 63u;
    }
    return make_Of2_0(s);
}

[[visible]] Of2_0 linked_2_4(Of2_1 p0) {
    uint s = 40281u;
    s = s * 31u + fold_Of2_1(p0);
    if ((s >> 14u & 3u) == 0) {
        return make_Of2_0(s);
    }
    for (uint k = 0; k < 2u; k++) {
        s = s * 13u + (s >> 15u) + 96u;
    }
    s = s * 51u + (s >> 2u) + 39u;
    return make_Of2_0(s);
}

struct Of3_0 {
    uchar4 m0[2];
    half m1;
    half4 m2;
};

static Of3_0 make_Of3_0(uint s) {
    Of3_0 v;
    v.m0[0] = uchar4(uchar(((s + 0u) * 3u + 0u) >> 5u), uchar(((s + 0u) * 5u + 1u) >> 6u), uchar(((s + 0u) * 7u + 2u) >> 7u), uchar(((s + 0u) * 9u + 3u) >> 8u));
    v.m0[1] = uchar4(uchar(((s + 1u) * 3u + 0u) >> 5u), uchar(((s + 1u) * 5u + 1u) >> 6u), uchar(((s + 1u) * 7u + 2u) >> 7u), uchar(((s + 1u) * 9u + 3u) >> 8u));
    v.m1 = half(int(((s + 5u) * 3u + 0u) >> 5u & 1023u) - 512);
    v.m2 = half4(half(int(((s + 10u) * 3u + 0u) >> 5u & 1023u) - 512), half(int(((s + 10u) * 5u + 1u) >> 6u & 1023u) - 512), half(int(((s + 10u) * 7u + 2u) >> 7u & 1023u) - 512), half(int(((s + 10u) * 9u + 3u) >> 8u & 1023u) - 512));
    return v;
}

static uint fold_Of3_0(Of3_0 v) {
    uint h = 17u;
    h = h * 31u + uint(v.m0[0][0]);
    h = h * 31u + uint(v.m0[0][1]);
    h = h * 31u + uint(v.m0[0][2]);
    h = h * 31u + uint(v.m0[0][3]);
    h = h * 31u + uint(v.m0[1][0]);
    h = h * 31u + uint(v.m0[1][1]);
    h = h * 31u + uint(v.m0[1][2]);
    h = h * 31u + uint(v.m0[1][3]);
    h = h * 31u + uint(int(v.m1));
    h = h * 31u + uint(int(v.m2[0]));
    h = h * 31u + uint(int(v.m2[1]));
    h = h * 31u + uint(int(v.m2[2]));
    h = h * 31u + uint(int(v.m2[3]));
    return h;
}

[[visible]] char4 linked_3_0(float p0, Of3_0 p1);
[[visible]] void linked_3_1(half3 p0, uint2 p1);
[[visible]] Of3_0 linked_3_2(thread int3 *p0, Of3_0 p1, half p2, thread short2 &p3);
[[visible]] void linked_3_3(float2 p0, float3 p1, float2 p2, uint p3);

[[visible]] char4 linked_3_0(float p0, Of3_0 p1) {
    uint s = 8879u;
    s = s * 31u + uint(int(p0));
    s = s * 31u + fold_Of3_0(p1);
    if ((s >> 23u & 3u) == 0) {
        return char4(char((s * 3u + 0u) >> 5u), char((s * 5u + 1u) >> 6u), char((s * 7u + 2u) >> 7u), char((s * 9u + 3u) >> 8u));
    }
    if ((s >> 24u & 1u) != 0) {
        s = s * 5u + (s >> 24u) + 52u;
    } else {
        s ^= 52u;
    }
    for (uint k = 0; k < 2u; k++) {
        s = s * 25u + (s >> 3u) + 98u;
    }
    for (uint k = 0; k < 4u; k++) {
        s = s * 93u + (s >> 28u) + 52u;
    }
    for (uint k = 0; k < 5u; k++) {
        s = s * 35u + (s >> 6u) + 62u;
    }
    return char4(char((s * 3u + 0u) >> 5u), char((s * 5u + 1u) >> 6u), char((s * 7u + 2u) >> 7u), char((s * 9u + 3u) >> 8u));
}

[[visible]] void linked_3_1(half3 p0, uint2 p1) {
    uint s = 58923u;
    s = s * 31u + uint(int(p0[0]));
    s = s * 31u + uint(int(p0[1]));
    s = s * 31u + uint(int(p0[2]));
    s = s * 31u + uint(p1[0]);
    s = s * 31u + uint(p1[1]);
    if ((s >> 26u & 1u) != 0) {
        s = s * 53u + (s >> 26u) + 43u;
    } else {
        s ^= 43u;
    }
    if ((s >> 7u & 1u) != 0) {
        s = s * 51u + (s >> 7u) + 48u;
    } else {
        s ^= 48u;
    }
    if ((s >> 29u & 1u) != 0) {
        s = s * 79u + (s >> 29u) + 92u;
    } else {
        s ^= 92u;
    }
    linked_3_3(float2(float(int(((s + 959u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 959u) * 5u + 1u) >> 6u & 1048575u) - 524288)), float3(float(int(((s + 762u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 762u) * 5u + 1u) >> 6u & 1048575u) - 524288), float(int(((s + 762u) * 7u + 2u) >> 7u & 1048575u) - 524288)), float2(float(int(((s + 729u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 729u) * 5u + 1u) >> 6u & 1048575u) - 524288)), uint(((s + 312u) * 3u + 0u)));
}

[[visible]] Of3_0 linked_3_2(thread int3 *p0, Of3_0 p1, half p2, thread short2 &p3) {
    uint s = 35812u;
    s = s * 31u + uint(p0[0][0]);
    s = s * 31u + uint(p0[0][1]);
    s = s * 31u + uint(p0[0][2]);
    s = s * 31u + uint(p0[1][0]);
    s = s * 31u + uint(p0[1][1]);
    s = s * 31u + uint(p0[1][2]);
    s = s * 31u + fold_Of3_0(p1);
    s = s * 31u + uint(int(p2));
    s = s * 31u + uint(p3[0]);
    s = s * 31u + uint(p3[1]);
    p3 = short2(short((s * 3u + 0u) >> 5u), short((s * 5u + 1u) >> 6u));
    s = s * 31u + uint(p3[0]);
    s = s * 31u + uint(p3[1]);
    linked_3_3(float2(float(int(((s + 876u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 876u) * 5u + 1u) >> 6u & 1048575u) - 524288)), float3(float(int(((s + 124u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 124u) * 5u + 1u) >> 6u & 1048575u) - 524288), float(int(((s + 124u) * 7u + 2u) >> 7u & 1048575u) - 524288)), float2(float(int(((s + 787u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 787u) * 5u + 1u) >> 6u & 1048575u) - 524288)), uint(((s + 213u) * 3u + 0u)));
    p0[s >> 9u & 1u] = int3(int((s * 3u + 0u)), int((s * 5u + 1u)), int((s * 7u + 2u)));
    s = s * 31u + uint(p0[0][0]);
    s = s * 31u + uint(p0[0][1]);
    s = s * 31u + uint(p0[0][2]);
    s = s * 75u + (s >> 1u) + 95u;
    return make_Of3_0(s);
}

[[visible]] void linked_3_3(float2 p0, float3 p1, float2 p2, uint p3) {
    uint s = 10973u;
    s = s * 31u + uint(int(p0[0]));
    s = s * 31u + uint(int(p0[1]));
    s = s * 31u + uint(int(p1[0]));
    s = s * 31u + uint(int(p1[1]));
    s = s * 31u + uint(int(p1[2]));
    s = s * 31u + uint(int(p2[0]));
    s = s * 31u + uint(int(p2[1]));
    s = s * 31u + uint(p3);
    for (uint k = 0; k < 5u; k++) {
        s = s * 33u + (s >> 26u) + 48u;
    }
    s = s * 43u + (s >> 5u) + 56u;
    if ((s >> 6u & 3u) == 0) {
        return;
    }
}

struct Of4_0 {
    ulong3 m0[3];
};

static Of4_0 make_Of4_0(uint s) {
    Of4_0 v;
    v.m0[0] = ulong3(ulong(ulong(((s + 0u) * 3u + 0u)) << 32 | ulong(((s + 0u) * 3u + 0u) ^ 0x5a5a5a5au)), ulong(ulong(((s + 0u) * 5u + 1u)) << 32 | ulong(((s + 0u) * 5u + 1u) ^ 0x5a5a5a5au)), ulong(ulong(((s + 0u) * 7u + 2u)) << 32 | ulong(((s + 0u) * 7u + 2u) ^ 0x5a5a5a5au)));
    v.m0[1] = ulong3(ulong(ulong(((s + 1u) * 3u + 0u)) << 32 | ulong(((s + 1u) * 3u + 0u) ^ 0x5a5a5a5au)), ulong(ulong(((s + 1u) * 5u + 1u)) << 32 | ulong(((s + 1u) * 5u + 1u) ^ 0x5a5a5a5au)), ulong(ulong(((s + 1u) * 7u + 2u)) << 32 | ulong(((s + 1u) * 7u + 2u) ^ 0x5a5a5a5au)));
    v.m0[2] = ulong3(ulong(ulong(((s + 2u) * 3u + 0u)) << 32 | ulong(((s + 2u) * 3u + 0u) ^ 0x5a5a5a5au)), ulong(ulong(((s + 2u) * 5u + 1u)) << 32 | ulong(((s + 2u) * 5u + 1u) ^ 0x5a5a5a5au)), ulong(ulong(((s + 2u) * 7u + 2u)) << 32 | ulong(((s + 2u) * 7u + 2u) ^ 0x5a5a5a5au)));
    return v;
}

static uint fold_Of4_0(Of4_0 v) {
    uint h = 17u;
    h = h * 31u + uint(v.m0[0][0] ^ v.m0[0][0] >> 32);
    h = h * 31u + uint(v.m0[0][1] ^ v.m0[0][1] >> 32);
    h = h * 31u + uint(v.m0[0][2] ^ v.m0[0][2] >> 32);
    h = h * 31u + uint(v.m0[1][0] ^ v.m0[1][0] >> 32);
    h = h * 31u + uint(v.m0[1][1] ^ v.m0[1][1] >> 32);
    h = h * 31u + uint(v.m0[1][2] ^ v.m0[1][2] >> 32);
    h = h * 31u + uint(v.m0[2][0] ^ v.m0[2][0] >> 32);
    h = h * 31u + uint(v.m0[2][1] ^ v.m0[2][1] >> 32);
    h = h * 31u + uint(v.m0[2][2] ^ v.m0[2][2] >> 32);
    return h;
}

struct Of4_1 {
    short2 m0;
    int m1[3];
    bool m2;
};

static Of4_1 make_Of4_1(uint s) {
    Of4_1 v;
    v.m0 = short2(short(((s + 0u) * 3u + 0u) >> 5u), short(((s + 0u) * 5u + 1u) >> 6u));
    v.m1[0] = int(((s + 5u) * 3u + 0u));
    v.m1[1] = int(((s + 6u) * 3u + 0u));
    v.m1[2] = int(((s + 7u) * 3u + 0u));
    v.m2 = ((((s + 10u) * 3u + 0u) >> 5u & 1u) != 0);
    return v;
}

static uint fold_Of4_1(Of4_1 v) {
    uint h = 17u;
    h = h * 31u + uint(v.m0[0]);
    h = h * 31u + uint(v.m0[1]);
    h = h * 31u + uint(v.m1[0]);
    h = h * 31u + uint(v.m1[1]);
    h = h * 31u + uint(v.m1[2]);
    h = h * 31u + uint(v.m2);
    return h;
}

struct Of4_2 {
    packed_float2 m0[3];
    uchar m1;
    ulong2 m2[2];
    uint m3[3];
};

static Of4_2 make_Of4_2(uint s) {
    Of4_2 v;
    v.m0[0] = float2(float(int(((s + 0u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 0u) * 5u + 1u) >> 6u & 1048575u) - 524288));
    v.m0[1] = float2(float(int(((s + 1u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 1u) * 5u + 1u) >> 6u & 1048575u) - 524288));
    v.m0[2] = float2(float(int(((s + 2u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 2u) * 5u + 1u) >> 6u & 1048575u) - 524288));
    v.m1 = uchar(((s + 5u) * 3u + 0u) >> 5u);
    v.m2[0] = ulong2(ulong(ulong(((s + 10u) * 3u + 0u)) << 32 | ulong(((s + 10u) * 3u + 0u) ^ 0x5a5a5a5au)), ulong(ulong(((s + 10u) * 5u + 1u)) << 32 | ulong(((s + 10u) * 5u + 1u) ^ 0x5a5a5a5au)));
    v.m2[1] = ulong2(ulong(ulong(((s + 11u) * 3u + 0u)) << 32 | ulong(((s + 11u) * 3u + 0u) ^ 0x5a5a5a5au)), ulong(ulong(((s + 11u) * 5u + 1u)) << 32 | ulong(((s + 11u) * 5u + 1u) ^ 0x5a5a5a5au)));
    v.m3[0] = uint(((s + 15u) * 3u + 0u));
    v.m3[1] = uint(((s + 16u) * 3u + 0u));
    v.m3[2] = uint(((s + 17u) * 3u + 0u));
    return v;
}

static uint fold_Of4_2(Of4_2 v) {
    uint h = 17u;
    h = h * 31u + uint(int(v.m0[0][0]));
    h = h * 31u + uint(int(v.m0[0][1]));
    h = h * 31u + uint(int(v.m0[1][0]));
    h = h * 31u + uint(int(v.m0[1][1]));
    h = h * 31u + uint(int(v.m0[2][0]));
    h = h * 31u + uint(int(v.m0[2][1]));
    h = h * 31u + uint(v.m1);
    h = h * 31u + uint(v.m2[0][0] ^ v.m2[0][0] >> 32);
    h = h * 31u + uint(v.m2[0][1] ^ v.m2[0][1] >> 32);
    h = h * 31u + uint(v.m2[1][0] ^ v.m2[1][0] >> 32);
    h = h * 31u + uint(v.m2[1][1] ^ v.m2[1][1] >> 32);
    h = h * 31u + uint(v.m3[0]);
    h = h * 31u + uint(v.m3[1]);
    h = h * 31u + uint(v.m3[2]);
    return h;
}

[[visible]] uchar linked_4_0(Of4_2 p0);
[[visible]] short linked_4_1(Of4_1 p0);
[[visible]] void linked_4_2(Of4_0 p0, device int *p1, Of4_0 p2, Of4_2 p3);
[[visible]] uint linked_4_3(float p0, thread Of4_2 &p1);

[[visible]] uchar linked_4_0(Of4_2 p0) {
    uint s = 60671u;
    s = s * 31u + fold_Of4_2(p0);
    s = s * 71u + (s >> 17u) + 7u;
    for (uint k = 0; k < 3u; k++) {
        s = s * 17u + (s >> 3u) + 55u;
    }
    for (uint k = 0; k < 4u; k++) {
        s = s * 83u + (s >> 24u) + 16u;
    }
    if ((s >> 24u & 3u) == 0) {
        return uchar((s * 3u + 0u) >> 5u);
    }
    return uchar((s * 3u + 0u) >> 5u);
}

[[visible]] short linked_4_1(Of4_1 p0) {
    uint s = 37177u;
    s = s * 31u + fold_Of4_1(p0);
    Of4_2 v0_1[1];
    v0_1[0] = make_Of4_2((s + 462u));
    uint r0 = linked_4_3(float(int(((s + 216u) * 3u + 0u) >> 5u & 1048575u) - 524288), v0_1[0]);
    s = s * 31u + uint(r0);
    s = s * 31u + fold_Of4_2(v0_1[0]);
    for (uint k = 0; k < 3u; k++) {
        s = s * 65u + (s >> 4u) + 75u;
    }
    s = s * 3u + (s >> 28u) + 0u;
    for (uint k = 0; k < 3u; k++) {
        s = s * 77u + (s >> 30u) + 36u;
    }
    s = s * 85u + (s >> 26u) + 19u;
    return short((s * 3u + 0u) >> 5u);
}

[[visible]] void linked_4_2(Of4_0 p0, device int *p1, Of4_0 p2, Of4_2 p3) {
    uint s = 28384u;
    s = s * 31u + fold_Of4_0(p0);
    s = s * 31u + uint(p1[0]);
    s = s * 31u + uint(p1[1]);
    s = s * 31u + fold_Of4_0(p2);
    s = s * 31u + fold_Of4_2(p3);
    Of4_2 v0_1[1];
    v0_1[0] = make_Of4_2((s + 678u));
    uint r0 = linked_4_3(float(int(((s + 350u) * 3u + 0u) >> 5u & 1048575u) - 524288), v0_1[0]);
    s = s * 31u + uint(r0);
    s = s * 31u + fold_Of4_2(v0_1[0]);
    p1[s >> 19u & 1u] = int((s * 3u + 0u));
    s = s * 31u + uint(p1[0]);
}

[[visible]] uint linked_4_3(float p0, thread Of4_2 &p1) {
    uint s = 35270u;
    s = s * 31u + uint(int(p0));
    s = s * 31u + fold_Of4_2(p1);
    if ((s >> 28u & 1u) != 0) {
        s = s * 95u + (s >> 28u) + 21u;
    } else {
        s ^= 21u;
    }
    if ((s >> 17u & 1u) != 0) {
        s = s * 35u + (s >> 17u) + 58u;
    } else {
        s ^= 58u;
    }
    s = s * 93u + (s >> 12u) + 56u;
    return uint((s * 3u + 0u));
}

struct Of5_0 {
    bool m0[3];
    uint4 m1;
    float3 m2;
    float m3[3];
    packed_float2 m4;
};

static Of5_0 make_Of5_0(uint s) {
    Of5_0 v;
    v.m0[0] = ((((s + 0u) * 3u + 0u) >> 5u & 1u) != 0);
    v.m0[1] = ((((s + 1u) * 3u + 0u) >> 5u & 1u) != 0);
    v.m0[2] = ((((s + 2u) * 3u + 0u) >> 5u & 1u) != 0);
    v.m1 = uint4(uint(((s + 5u) * 3u + 0u)), uint(((s + 5u) * 5u + 1u)), uint(((s + 5u) * 7u + 2u)), uint(((s + 5u) * 9u + 3u)));
    v.m2 = float3(float(int(((s + 10u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 10u) * 5u + 1u) >> 6u & 1048575u) - 524288), float(int(((s + 10u) * 7u + 2u) >> 7u & 1048575u) - 524288));
    v.m3[0] = float(int(((s + 15u) * 3u + 0u) >> 5u & 1048575u) - 524288);
    v.m3[1] = float(int(((s + 16u) * 3u + 0u) >> 5u & 1048575u) - 524288);
    v.m3[2] = float(int(((s + 17u) * 3u + 0u) >> 5u & 1048575u) - 524288);
    v.m4 = float2(float(int(((s + 20u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 20u) * 5u + 1u) >> 6u & 1048575u) - 524288));
    return v;
}

static uint fold_Of5_0(Of5_0 v) {
    uint h = 17u;
    h = h * 31u + uint(v.m0[0]);
    h = h * 31u + uint(v.m0[1]);
    h = h * 31u + uint(v.m0[2]);
    h = h * 31u + uint(v.m1[0]);
    h = h * 31u + uint(v.m1[1]);
    h = h * 31u + uint(v.m1[2]);
    h = h * 31u + uint(v.m1[3]);
    h = h * 31u + uint(int(v.m2[0]));
    h = h * 31u + uint(int(v.m2[1]));
    h = h * 31u + uint(int(v.m2[2]));
    h = h * 31u + uint(int(v.m3[0]));
    h = h * 31u + uint(int(v.m3[1]));
    h = h * 31u + uint(int(v.m3[2]));
    h = h * 31u + uint(int(v.m4[0]));
    h = h * 31u + uint(int(v.m4[1]));
    return h;
}

struct Of5_1 {
    uint3 m0;
    bool m1;
};

static Of5_1 make_Of5_1(uint s) {
    Of5_1 v;
    v.m0 = uint3(uint(((s + 0u) * 3u + 0u)), uint(((s + 0u) * 5u + 1u)), uint(((s + 0u) * 7u + 2u)));
    v.m1 = ((((s + 5u) * 3u + 0u) >> 5u & 1u) != 0);
    return v;
}

static uint fold_Of5_1(Of5_1 v) {
    uint h = 17u;
    h = h * 31u + uint(v.m0[0]);
    h = h * 31u + uint(v.m0[1]);
    h = h * 31u + uint(v.m0[2]);
    h = h * 31u + uint(v.m1);
    return h;
}

struct Of5_2 {
    long2 m0;
    uint m1;
    long3 m2[2];
    packed_uint3 m3;
    int m4[2];
};

static Of5_2 make_Of5_2(uint s) {
    Of5_2 v;
    v.m0 = long2(long(ulong(((s + 0u) * 3u + 0u)) << 32 | ulong(((s + 0u) * 3u + 0u) ^ 0x5a5a5a5au)), long(ulong(((s + 0u) * 5u + 1u)) << 32 | ulong(((s + 0u) * 5u + 1u) ^ 0x5a5a5a5au)));
    v.m1 = uint(((s + 5u) * 3u + 0u));
    v.m2[0] = long3(long(ulong(((s + 10u) * 3u + 0u)) << 32 | ulong(((s + 10u) * 3u + 0u) ^ 0x5a5a5a5au)), long(ulong(((s + 10u) * 5u + 1u)) << 32 | ulong(((s + 10u) * 5u + 1u) ^ 0x5a5a5a5au)), long(ulong(((s + 10u) * 7u + 2u)) << 32 | ulong(((s + 10u) * 7u + 2u) ^ 0x5a5a5a5au)));
    v.m2[1] = long3(long(ulong(((s + 11u) * 3u + 0u)) << 32 | ulong(((s + 11u) * 3u + 0u) ^ 0x5a5a5a5au)), long(ulong(((s + 11u) * 5u + 1u)) << 32 | ulong(((s + 11u) * 5u + 1u) ^ 0x5a5a5a5au)), long(ulong(((s + 11u) * 7u + 2u)) << 32 | ulong(((s + 11u) * 7u + 2u) ^ 0x5a5a5a5au)));
    v.m3 = uint3(uint(((s + 15u) * 3u + 0u)), uint(((s + 15u) * 5u + 1u)), uint(((s + 15u) * 7u + 2u)));
    v.m4[0] = int(((s + 20u) * 3u + 0u));
    v.m4[1] = int(((s + 21u) * 3u + 0u));
    return v;
}

static uint fold_Of5_2(Of5_2 v) {
    uint h = 17u;
    h = h * 31u + uint(ulong(v.m0[0]) ^ ulong(v.m0[0]) >> 32);
    h = h * 31u + uint(ulong(v.m0[1]) ^ ulong(v.m0[1]) >> 32);
    h = h * 31u + uint(v.m1);
    h = h * 31u + uint(ulong(v.m2[0][0]) ^ ulong(v.m2[0][0]) >> 32);
    h = h * 31u + uint(ulong(v.m2[0][1]) ^ ulong(v.m2[0][1]) >> 32);
    h = h * 31u + uint(ulong(v.m2[0][2]) ^ ulong(v.m2[0][2]) >> 32);
    h = h * 31u + uint(ulong(v.m2[1][0]) ^ ulong(v.m2[1][0]) >> 32);
    h = h * 31u + uint(ulong(v.m2[1][1]) ^ ulong(v.m2[1][1]) >> 32);
    h = h * 31u + uint(ulong(v.m2[1][2]) ^ ulong(v.m2[1][2]) >> 32);
    h = h * 31u + uint(v.m3[0]);
    h = h * 31u + uint(v.m3[1]);
    h = h * 31u + uint(v.m3[2]);
    h = h * 31u + uint(v.m4[0]);
    h = h * 31u + uint(v.m4[1]);
    return h;
}

[[visible]] Of5_0 linked_5_0(Of5_2 p0, Of5_1 p1, Of5_1 p2, device float *p3, Of5_2 p4);
[[visible]] half2 linked_5_1(uchar2 p0, constant uint *p1, char4 p2);

[[visible]] Of5_0 linked_5_0(Of5_2 p0, Of5_1 p1, Of5_1 p2, device float *p3, Of5_2 p4) {
    uint s = 59220u;
    s = s * 31u + fold_Of5_2(p0);
    s = s * 31u + fold_Of5_1(p1);
    s = s * 31u + fold_Of5_1(p2);
    s = s * 31u + uint(int(p3[0]));
    s = s * 31u + uint(int(p3[1]));
    s = s * 31u + fold_Of5_2(p4);
    for (uint k = 0; k < 2u; k++) {
        s = s * 49u + (s >> 13u) + 94u;
    }
    s = s * 9u + (s >> 16u) + 67u;
    if ((s >> 25u & 3u) == 0) {
        return make_Of5_0(s);
    }
    p3[s >> 20u & 1u] = float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288);
    s = s * 31u + uint(int(p3[1]));
    return make_Of5_0(s);
}

[[visible]] half2 linked_5_1(uchar2 p0, constant uint *p1, char4 p2) {
    uint s = 58800u;
    s = s * 31u + uint(p0[0]);
    s = s * 31u + uint(p0[1]);
    s = s * 31u + uint(p1[0]);
    s = s * 31u + uint(p1[1]);
    s = s * 31u + uint(p2[0]);
    s = s * 31u + uint(p2[1]);
    s = s * 31u + uint(p2[2]);
    s = s * 31u + uint(p2[3]);
    if ((s >> 12u & 1u) != 0) {
        s = s * 23u + (s >> 12u) + 25u;
    } else {
        s ^= 25u;
    }
    for (uint k = 0; k < 3u; k++) {
        s = s * 15u + (s >> 12u) + 52u;
    }
    return half2(half(int((s * 3u + 0u) >> 5u & 1023u) - 512), half(int((s * 5u + 1u) >> 6u & 1023u) - 512));
}

struct Of6_0 {
    uint4 m0;
    short m1[3];
    float2 m2;
    bool m3;
    float2 m4[2];
};

static Of6_0 make_Of6_0(uint s) {
    Of6_0 v;
    v.m0 = uint4(uint(((s + 0u) * 3u + 0u)), uint(((s + 0u) * 5u + 1u)), uint(((s + 0u) * 7u + 2u)), uint(((s + 0u) * 9u + 3u)));
    v.m1[0] = short(((s + 5u) * 3u + 0u) >> 5u);
    v.m1[1] = short(((s + 6u) * 3u + 0u) >> 5u);
    v.m1[2] = short(((s + 7u) * 3u + 0u) >> 5u);
    v.m2 = float2(float(int(((s + 10u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 10u) * 5u + 1u) >> 6u & 1048575u) - 524288));
    v.m3 = ((((s + 15u) * 3u + 0u) >> 5u & 1u) != 0);
    v.m4[0] = float2(float(int(((s + 20u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 20u) * 5u + 1u) >> 6u & 1048575u) - 524288));
    v.m4[1] = float2(float(int(((s + 21u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 21u) * 5u + 1u) >> 6u & 1048575u) - 524288));
    return v;
}

static uint fold_Of6_0(Of6_0 v) {
    uint h = 17u;
    h = h * 31u + uint(v.m0[0]);
    h = h * 31u + uint(v.m0[1]);
    h = h * 31u + uint(v.m0[2]);
    h = h * 31u + uint(v.m0[3]);
    h = h * 31u + uint(v.m1[0]);
    h = h * 31u + uint(v.m1[1]);
    h = h * 31u + uint(v.m1[2]);
    h = h * 31u + uint(int(v.m2[0]));
    h = h * 31u + uint(int(v.m2[1]));
    h = h * 31u + uint(v.m3);
    h = h * 31u + uint(int(v.m4[0][0]));
    h = h * 31u + uint(int(v.m4[0][1]));
    h = h * 31u + uint(int(v.m4[1][0]));
    h = h * 31u + uint(int(v.m4[1][1]));
    return h;
}

struct Of6_1 {
    short4 m0;
    ulong3 m1[3];
    packed_short4 m2;
};

static Of6_1 make_Of6_1(uint s) {
    Of6_1 v;
    v.m0 = short4(short(((s + 0u) * 3u + 0u) >> 5u), short(((s + 0u) * 5u + 1u) >> 6u), short(((s + 0u) * 7u + 2u) >> 7u), short(((s + 0u) * 9u + 3u) >> 8u));
    v.m1[0] = ulong3(ulong(ulong(((s + 5u) * 3u + 0u)) << 32 | ulong(((s + 5u) * 3u + 0u) ^ 0x5a5a5a5au)), ulong(ulong(((s + 5u) * 5u + 1u)) << 32 | ulong(((s + 5u) * 5u + 1u) ^ 0x5a5a5a5au)), ulong(ulong(((s + 5u) * 7u + 2u)) << 32 | ulong(((s + 5u) * 7u + 2u) ^ 0x5a5a5a5au)));
    v.m1[1] = ulong3(ulong(ulong(((s + 6u) * 3u + 0u)) << 32 | ulong(((s + 6u) * 3u + 0u) ^ 0x5a5a5a5au)), ulong(ulong(((s + 6u) * 5u + 1u)) << 32 | ulong(((s + 6u) * 5u + 1u) ^ 0x5a5a5a5au)), ulong(ulong(((s + 6u) * 7u + 2u)) << 32 | ulong(((s + 6u) * 7u + 2u) ^ 0x5a5a5a5au)));
    v.m1[2] = ulong3(ulong(ulong(((s + 7u) * 3u + 0u)) << 32 | ulong(((s + 7u) * 3u + 0u) ^ 0x5a5a5a5au)), ulong(ulong(((s + 7u) * 5u + 1u)) << 32 | ulong(((s + 7u) * 5u + 1u) ^ 0x5a5a5a5au)), ulong(ulong(((s + 7u) * 7u + 2u)) << 32 | ulong(((s + 7u) * 7u + 2u) ^ 0x5a5a5a5au)));
    v.m2 = short4(short(((s + 10u) * 3u + 0u) >> 5u), short(((s + 10u) * 5u + 1u) >> 6u), short(((s + 10u) * 7u + 2u) >> 7u), short(((s + 10u) * 9u + 3u) >> 8u));
    return v;
}

static uint fold_Of6_1(Of6_1 v) {
    uint h = 17u;
    h = h * 31u + uint(v.m0[0]);
    h = h * 31u + uint(v.m0[1]);
    h = h * 31u + uint(v.m0[2]);
    h = h * 31u + uint(v.m0[3]);
    h = h * 31u + uint(v.m1[0][0] ^ v.m1[0][0] >> 32);
    h = h * 31u + uint(v.m1[0][1] ^ v.m1[0][1] >> 32);
    h = h * 31u + uint(v.m1[0][2] ^ v.m1[0][2] >> 32);
    h = h * 31u + uint(v.m1[1][0] ^ v.m1[1][0] >> 32);
    h = h * 31u + uint(v.m1[1][1] ^ v.m1[1][1] >> 32);
    h = h * 31u + uint(v.m1[1][2] ^ v.m1[1][2] >> 32);
    h = h * 31u + uint(v.m1[2][0] ^ v.m1[2][0] >> 32);
    h = h * 31u + uint(v.m1[2][1] ^ v.m1[2][1] >> 32);
    h = h * 31u + uint(v.m1[2][2] ^ v.m1[2][2] >> 32);
    h = h * 31u + uint(v.m2[0]);
    h = h * 31u + uint(v.m2[1]);
    h = h * 31u + uint(v.m2[2]);
    h = h * 31u + uint(v.m2[3]);
    return h;
}

[[visible]] ulong linked_6_0(constant uint2 *p0);
[[visible]] Of6_0 linked_6_1(uint4 p0);
[[visible]] Of6_1 linked_6_2(Of6_0 p0, half p1, constant uint2 *p2, uchar4 p3);
[[visible]] Of6_1 linked_6_3(thread float &p0, half4 p1, half p2, Of6_1 p3, thread Of6_0 *p4);
[[visible]] uint linked_6_4(uint p0, texture2d<ushort> p1);

[[visible]] ulong linked_6_0(constant uint2 *p0) {
    uint s = 62808u;
    s = s * 31u + uint(p0[0][0]);
    s = s * 31u + uint(p0[0][1]);
    s = s * 31u + uint(p0[1][0]);
    s = s * 31u + uint(p0[1][1]);
    for (uint k = 0; k < 3u; k++) {
        s = s * 81u + (s >> 7u) + 89u;
    }
    float v1_0[1];
    v1_0[0] = float(int(((s + 426u) * 3u + 0u) >> 5u & 1048575u) - 524288);
    Of6_0 v1_4[2];
    v1_4[0] = make_Of6_0((s + 549u));
    v1_4[1] = make_Of6_0((s + 550u));
    Of6_1 r1 = linked_6_3(v1_0[0], half4(half(int(((s + 761u) * 3u + 0u) >> 5u & 1023u) - 512), half(int(((s + 761u) * 5u + 1u) >> 6u & 1023u) - 512), half(int(((s + 761u) * 7u + 2u) >> 7u & 1023u) - 512), half(int(((s + 761u) * 9u + 3u) >> 8u & 1023u) - 512)), half(int(((s + 909u) * 3u + 0u) >> 5u & 1023u) - 512), make_Of6_1((s + 957u)), v1_4);
    s = s * 31u + fold_Of6_1(r1);
    s = s * 31u + uint(int(v1_0[0]));
    s = s * 31u + fold_Of6_0(v1_4[0]);
    s = s * 31u + fold_Of6_0(v1_4[1]);
    return ulong(ulong((s * 3u + 0u)) << 32 | ulong((s * 3u + 0u) ^ 0x5a5a5a5au));
}

[[visible]] Of6_0 linked_6_1(uint4 p0) {
    uint s = 55001u;
    s = s * 31u + uint(p0[0]);
    s = s * 31u + uint(p0[1]);
    s = s * 31u + uint(p0[2]);
    s = s * 31u + uint(p0[3]);
    if ((s >> 16u & 1u) != 0) {
        s = s * 37u + (s >> 16u) + 22u;
    } else {
        s ^= 22u;
    }
    if ((s >> 24u & 3u) == 0) {
        return make_Of6_0(s);
    }
    return make_Of6_0(s);
}

[[visible]] Of6_1 linked_6_2(Of6_0 p0, half p1, constant uint2 *p2, uchar4 p3) {
    uint s = 28241u;
    s = s * 31u + fold_Of6_0(p0);
    s = s * 31u + uint(int(p1));
    s = s * 31u + uint(p2[0][0]);
    s = s * 31u + uint(p2[0][1]);
    s = s * 31u + uint(p2[1][0]);
    s = s * 31u + uint(p2[1][1]);
    s = s * 31u + uint(p3[0]);
    s = s * 31u + uint(p3[1]);
    s = s * 31u + uint(p3[2]);
    s = s * 31u + uint(p3[3]);
    if ((s >> 3u & 1u) != 0) {
        s = s * 57u + (s >> 3u) + 11u;
    } else {
        s ^= 11u;
    }
    if ((s >> 7u & 3u) == 0) {
        return make_Of6_1(s);
    }
    if ((s >> 26u & 3u) == 0) {
        return make_Of6_1(s);
    }
    s = s * 35u + (s >> 16u) + 19u;
    if ((s >> 27u & 1u) != 0) {
        s = s * 95u + (s >> 27u) + 23u;
    } else {
        s ^= 23u;
    }
    return make_Of6_1(s);
}

[[visible]] Of6_1 linked_6_3(thread float &p0, half4 p1, half p2, Of6_1 p3, thread Of6_0 *p4) {
    uint s = 4751u;
    s = s * 31u + uint(int(p0));
    s = s * 31u + uint(int(p1[0]));
    s = s * 31u + uint(int(p1[1]));
    s = s * 31u + uint(int(p1[2]));
    s = s * 31u + uint(int(p1[3]));
    s = s * 31u + uint(int(p2));
    s = s * 31u + fold_Of6_1(p3);
    s = s * 31u + fold_Of6_0(p4[0]);
    s = s * 31u + fold_Of6_0(p4[1]);
    p4[s >> 9u & 1u] = make_Of6_0(s);
    s = s * 31u + fold_Of6_0(p4[0]);
    s = s * 3u + (s >> 9u) + 49u;
    p4[s >> 20u & 1u] = make_Of6_0(s);
    s = s * 31u + fold_Of6_0(p4[1]);
    p4[s >> 14u & 1u] = make_Of6_0(s);
    s = s * 31u + fold_Of6_0(p4[0]);
    return make_Of6_1(s);
}

[[visible]] uint linked_6_4(uint p0, texture2d<ushort> p1) {
    uint s = 60090u;
    s = s * 31u + uint(p0);
    s = s * 31u + p1.read(uint2(s & 15u, s >> 4 & 3u)).x;
    if ((s >> 12u & 3u) == 0) {
        return uint((s * 3u + 0u));
    }
    if ((s >> 17u & 1u) != 0) {
        s = s * 17u + (s >> 17u) + 38u;
    } else {
        s ^= 38u;
    }
    return uint((s * 3u + 0u));
}

struct Of7_0 {
    bool m0[2];
    packed_uchar2 m1;
    packed_uchar3 m2;
    short m3[3];
    uint4 m4[2];
};

static Of7_0 make_Of7_0(uint s) {
    Of7_0 v;
    v.m0[0] = ((((s + 0u) * 3u + 0u) >> 5u & 1u) != 0);
    v.m0[1] = ((((s + 1u) * 3u + 0u) >> 5u & 1u) != 0);
    v.m1 = uchar2(uchar(((s + 5u) * 3u + 0u) >> 5u), uchar(((s + 5u) * 5u + 1u) >> 6u));
    v.m2 = uchar3(uchar(((s + 10u) * 3u + 0u) >> 5u), uchar(((s + 10u) * 5u + 1u) >> 6u), uchar(((s + 10u) * 7u + 2u) >> 7u));
    v.m3[0] = short(((s + 15u) * 3u + 0u) >> 5u);
    v.m3[1] = short(((s + 16u) * 3u + 0u) >> 5u);
    v.m3[2] = short(((s + 17u) * 3u + 0u) >> 5u);
    v.m4[0] = uint4(uint(((s + 20u) * 3u + 0u)), uint(((s + 20u) * 5u + 1u)), uint(((s + 20u) * 7u + 2u)), uint(((s + 20u) * 9u + 3u)));
    v.m4[1] = uint4(uint(((s + 21u) * 3u + 0u)), uint(((s + 21u) * 5u + 1u)), uint(((s + 21u) * 7u + 2u)), uint(((s + 21u) * 9u + 3u)));
    return v;
}

static uint fold_Of7_0(Of7_0 v) {
    uint h = 17u;
    h = h * 31u + uint(v.m0[0]);
    h = h * 31u + uint(v.m0[1]);
    h = h * 31u + uint(v.m1[0]);
    h = h * 31u + uint(v.m1[1]);
    h = h * 31u + uint(v.m2[0]);
    h = h * 31u + uint(v.m2[1]);
    h = h * 31u + uint(v.m2[2]);
    h = h * 31u + uint(v.m3[0]);
    h = h * 31u + uint(v.m3[1]);
    h = h * 31u + uint(v.m3[2]);
    h = h * 31u + uint(v.m4[0][0]);
    h = h * 31u + uint(v.m4[0][1]);
    h = h * 31u + uint(v.m4[0][2]);
    h = h * 31u + uint(v.m4[0][3]);
    h = h * 31u + uint(v.m4[1][0]);
    h = h * 31u + uint(v.m4[1][1]);
    h = h * 31u + uint(v.m4[1][2]);
    h = h * 31u + uint(v.m4[1][3]);
    return h;
}

[[visible]] Of7_0 linked_7_0(texture2d<ushort> p0, thread float3 *p1, uchar4 p2, uint2 p3, Of7_0 p4);
[[visible]] Of7_0 linked_7_1(thread char &p0, device uchar *p1);
[[visible]] Of7_0 linked_7_2(float3 p0);
[[visible]] Of7_0 linked_7_3(uchar3 p0, short p1, thread float4 *p2);

[[visible]] Of7_0 linked_7_0(texture2d<ushort> p0, thread float3 *p1, uchar4 p2, uint2 p3, Of7_0 p4) {
    uint s = 34307u;
    s = s * 31u + p0.read(uint2(s & 15u, s >> 4 & 3u)).x;
    s = s * 31u + uint(int(p1[0][0]));
    s = s * 31u + uint(int(p1[0][1]));
    s = s * 31u + uint(int(p1[0][2]));
    s = s * 31u + uint(int(p1[1][0]));
    s = s * 31u + uint(int(p1[1][1]));
    s = s * 31u + uint(int(p1[1][2]));
    s = s * 31u + uint(p2[0]);
    s = s * 31u + uint(p2[1]);
    s = s * 31u + uint(p2[2]);
    s = s * 31u + uint(p2[3]);
    s = s * 31u + uint(p3[0]);
    s = s * 31u + uint(p3[1]);
    s = s * 31u + fold_Of7_0(p4);
    for (uint k = 0; k < 4u; k++) {
        s = s * 93u + (s >> 24u) + 13u;
    }
    if ((s >> 18u & 1u) != 0) {
        s = s * 71u + (s >> 18u) + 46u;
    } else {
        s ^= 46u;
    }
    p1[s >> 21u & 1u] = float3(float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288), float(int((s * 5u + 1u) >> 6u & 1048575u) - 524288), float(int((s * 7u + 2u) >> 7u & 1048575u) - 524288));
    s = s * 31u + uint(int(p1[0][0]));
    s = s * 31u + uint(int(p1[0][1]));
    s = s * 31u + uint(int(p1[0][2]));
    s = s * 77u + (s >> 22u) + 18u;
    float4 v4_2[2];
    v4_2[0] = float4(float(int(((s + 299u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 299u) * 5u + 1u) >> 6u & 1048575u) - 524288), float(int(((s + 299u) * 7u + 2u) >> 7u & 1048575u) - 524288), float(int(((s + 299u) * 9u + 3u) >> 8u & 1048575u) - 524288));
    v4_2[1] = float4(float(int(((s + 300u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 300u) * 5u + 1u) >> 6u & 1048575u) - 524288), float(int(((s + 300u) * 7u + 2u) >> 7u & 1048575u) - 524288), float(int(((s + 300u) * 9u + 3u) >> 8u & 1048575u) - 524288));
    Of7_0 r4 = linked_7_3(uchar3(uchar(((s + 373u) * 3u + 0u) >> 5u), uchar(((s + 373u) * 5u + 1u) >> 6u), uchar(((s + 373u) * 7u + 2u) >> 7u)), short(((s + 909u) * 3u + 0u) >> 5u), v4_2);
    s = s * 31u + fold_Of7_0(r4);
    s = s * 31u + uint(int(v4_2[0][0]));
    s = s * 31u + uint(int(v4_2[0][1]));
    s = s * 31u + uint(int(v4_2[0][2]));
    s = s * 31u + uint(int(v4_2[0][3]));
    s = s * 31u + uint(int(v4_2[1][0]));
    s = s * 31u + uint(int(v4_2[1][1]));
    s = s * 31u + uint(int(v4_2[1][2]));
    s = s * 31u + uint(int(v4_2[1][3]));
    return make_Of7_0(s);
}

[[visible]] Of7_0 linked_7_1(thread char &p0, device uchar *p1) {
    uint s = 10265u;
    s = s * 31u + uint(p0);
    s = s * 31u + uint(p1[0]);
    s = s * 31u + uint(p1[1]);
    p1[s >> 23u & 1u] = uchar((s * 3u + 0u) >> 5u);
    s = s * 31u + uint(p1[0]);
    if ((s >> 1u & 1u) != 0) {
        s = s * 45u + (s >> 1u) + 35u;
    } else {
        s ^= 35u;
    }
    for (uint k = 0; k < 3u; k++) {
        s = s * 85u + (s >> 27u) + 92u;
    }
    return make_Of7_0(s);
}

[[visible]] Of7_0 linked_7_2(float3 p0) {
    uint s = 40016u;
    s = s * 31u + uint(int(p0[0]));
    s = s * 31u + uint(int(p0[1]));
    s = s * 31u + uint(int(p0[2]));
    if ((s >> 22u & 1u) != 0) {
        s = s * 31u + (s >> 22u) + 35u;
    } else {
        s ^= 35u;
    }
    if ((s >> 13u & 1u) != 0) {
        s = s * 95u + (s >> 13u) + 66u;
    } else {
        s ^= 66u;
    }
    for (uint k = 0; k < 4u; k++) {
        s = s * 47u + (s >> 4u) + 17u;
    }
    return make_Of7_0(s);
}

[[visible]] Of7_0 linked_7_3(uchar3 p0, short p1, thread float4 *p2) {
    uint s = 17703u;
    s = s * 31u + uint(p0[0]);
    s = s * 31u + uint(p0[1]);
    s = s * 31u + uint(p0[2]);
    s = s * 31u + uint(p1);
    s = s * 31u + uint(int(p2[0][0]));
    s = s * 31u + uint(int(p2[0][1]));
    s = s * 31u + uint(int(p2[0][2]));
    s = s * 31u + uint(int(p2[0][3]));
    s = s * 31u + uint(int(p2[1][0]));
    s = s * 31u + uint(int(p2[1][1]));
    s = s * 31u + uint(int(p2[1][2]));
    s = s * 31u + uint(int(p2[1][3]));
    p2[s >> 15u & 1u] = float4(float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288), float(int((s * 5u + 1u) >> 6u & 1048575u) - 524288), float(int((s * 7u + 2u) >> 7u & 1048575u) - 524288), float(int((s * 9u + 3u) >> 8u & 1048575u) - 524288));
    s = s * 31u + uint(int(p2[1][0]));
    s = s * 31u + uint(int(p2[1][1]));
    s = s * 31u + uint(int(p2[1][2]));
    s = s * 31u + uint(int(p2[1][3]));
    s = s * 19u + (s >> 9u) + 89u;
    if ((s >> 2u & 1u) != 0) {
        s = s * 71u + (s >> 2u) + 89u;
    } else {
        s ^= 89u;
    }
    return make_Of7_0(s);
}

struct Of8_0 {
    uint2 m0;
    ulong2 m1[2];
    uint4 m2;
    char m3[3];
    long m4[2];
};

static Of8_0 make_Of8_0(uint s) {
    Of8_0 v;
    v.m0 = uint2(uint(((s + 0u) * 3u + 0u)), uint(((s + 0u) * 5u + 1u)));
    v.m1[0] = ulong2(ulong(ulong(((s + 5u) * 3u + 0u)) << 32 | ulong(((s + 5u) * 3u + 0u) ^ 0x5a5a5a5au)), ulong(ulong(((s + 5u) * 5u + 1u)) << 32 | ulong(((s + 5u) * 5u + 1u) ^ 0x5a5a5a5au)));
    v.m1[1] = ulong2(ulong(ulong(((s + 6u) * 3u + 0u)) << 32 | ulong(((s + 6u) * 3u + 0u) ^ 0x5a5a5a5au)), ulong(ulong(((s + 6u) * 5u + 1u)) << 32 | ulong(((s + 6u) * 5u + 1u) ^ 0x5a5a5a5au)));
    v.m2 = uint4(uint(((s + 10u) * 3u + 0u)), uint(((s + 10u) * 5u + 1u)), uint(((s + 10u) * 7u + 2u)), uint(((s + 10u) * 9u + 3u)));
    v.m3[0] = char(((s + 15u) * 3u + 0u) >> 5u);
    v.m3[1] = char(((s + 16u) * 3u + 0u) >> 5u);
    v.m3[2] = char(((s + 17u) * 3u + 0u) >> 5u);
    v.m4[0] = long(ulong(((s + 20u) * 3u + 0u)) << 32 | ulong(((s + 20u) * 3u + 0u) ^ 0x5a5a5a5au));
    v.m4[1] = long(ulong(((s + 21u) * 3u + 0u)) << 32 | ulong(((s + 21u) * 3u + 0u) ^ 0x5a5a5a5au));
    return v;
}

static uint fold_Of8_0(Of8_0 v) {
    uint h = 17u;
    h = h * 31u + uint(v.m0[0]);
    h = h * 31u + uint(v.m0[1]);
    h = h * 31u + uint(v.m1[0][0] ^ v.m1[0][0] >> 32);
    h = h * 31u + uint(v.m1[0][1] ^ v.m1[0][1] >> 32);
    h = h * 31u + uint(v.m1[1][0] ^ v.m1[1][0] >> 32);
    h = h * 31u + uint(v.m1[1][1] ^ v.m1[1][1] >> 32);
    h = h * 31u + uint(v.m2[0]);
    h = h * 31u + uint(v.m2[1]);
    h = h * 31u + uint(v.m2[2]);
    h = h * 31u + uint(v.m2[3]);
    h = h * 31u + uint(v.m3[0]);
    h = h * 31u + uint(v.m3[1]);
    h = h * 31u + uint(v.m3[2]);
    h = h * 31u + uint(ulong(v.m4[0]) ^ ulong(v.m4[0]) >> 32);
    h = h * 31u + uint(ulong(v.m4[1]) ^ ulong(v.m4[1]) >> 32);
    return h;
}

struct Of8_1 {
    bool m0;
};

static Of8_1 make_Of8_1(uint s) {
    Of8_1 v;
    v.m0 = ((((s + 0u) * 3u + 0u) >> 5u & 1u) != 0);
    return v;
}

static uint fold_Of8_1(Of8_1 v) {
    uint h = 17u;
    h = h * 31u + uint(v.m0);
    return h;
}

struct Of8_2 {
    half m0;
};

static Of8_2 make_Of8_2(uint s) {
    Of8_2 v;
    v.m0 = half(int(((s + 0u) * 3u + 0u) >> 5u & 1023u) - 512);
    return v;
}

static uint fold_Of8_2(Of8_2 v) {
    uint h = 17u;
    h = h * 31u + uint(int(v.m0));
    return h;
}

[[visible]] void linked_8_0(ulong p0, float p1, bool p2, Of8_1 p3, threadgroup half3 *p4);
[[visible]] uchar linked_8_1(bool p0, uchar2 p1);
[[visible]] short linked_8_2(thread ushort &p0, Of8_1 p1, uint4 p2, Of8_2 p3);
[[visible]] uint3 linked_8_3(half4 p0, half4 p1, Of8_1 p2, constant uint2 *p3, char p4);

[[visible]] void linked_8_0(ulong p0, float p1, bool p2, Of8_1 p3, threadgroup half3 *p4) {
    uint s = 12398u;
    s = s * 31u + uint(p0 ^ p0 >> 32);
    s = s * 31u + uint(int(p1));
    s = s * 31u + uint(p2);
    s = s * 31u + fold_Of8_1(p3);
    s = s * 31u + uint(int(p4[0][0]));
    s = s * 31u + uint(int(p4[0][1]));
    s = s * 31u + uint(int(p4[0][2]));
    s = s * 31u + uint(int(p4[1][0]));
    s = s * 31u + uint(int(p4[1][1]));
    s = s * 31u + uint(int(p4[1][2]));
    if ((s >> 1u & 1u) != 0) {
        s = s * 33u + (s >> 1u) + 1u;
    } else {
        s ^= 1u;
    }
    ushort v1_0[1];
    v1_0[0] = ushort(((s + 740u) * 3u + 0u) >> 5u);
    short r1 = linked_8_2(v1_0[0], make_Of8_1((s + 425u)), uint4(uint(((s + 170u) * 3u + 0u)), uint(((s + 170u) * 5u + 1u)), uint(((s + 170u) * 7u + 2u)), uint(((s + 170u) * 9u + 3u))), make_Of8_2((s + 609u)));
    s = s * 31u + uint(r1);
    s = s * 31u + uint(v1_0[0]);
    if ((s >> 25u & 1u) != 0) {
        s = s * 93u + (s >> 25u) + 40u;
    } else {
        s ^= 40u;
    }
    ushort v3_0[1];
    v3_0[0] = ushort(((s + 567u) * 3u + 0u) >> 5u);
    short r3 = linked_8_2(v3_0[0], make_Of8_1((s + 171u)), uint4(uint(((s + 715u) * 3u + 0u)), uint(((s + 715u) * 5u + 1u)), uint(((s + 715u) * 7u + 2u)), uint(((s + 715u) * 9u + 3u))), make_Of8_2((s + 404u)));
    s = s * 31u + uint(r3);
    s = s * 31u + uint(v3_0[0]);
    p4[s >> 15u & 1u] = half3(half(int((s * 3u + 0u) >> 5u & 1023u) - 512), half(int((s * 5u + 1u) >> 6u & 1023u) - 512), half(int((s * 7u + 2u) >> 7u & 1023u) - 512));
    s = s * 31u + uint(int(p4[1][0]));
    s = s * 31u + uint(int(p4[1][1]));
    s = s * 31u + uint(int(p4[1][2]));
}

[[visible]] uchar linked_8_1(bool p0, uchar2 p1) {
    uint s = 51976u;
    s = s * 31u + uint(p0);
    s = s * 31u + uint(p1[0]);
    s = s * 31u + uint(p1[1]);
    ushort v0_0[1];
    v0_0[0] = ushort(((s + 5u) * 3u + 0u) >> 5u);
    short r0 = linked_8_2(v0_0[0], make_Of8_1((s + 557u)), uint4(uint(((s + 823u) * 3u + 0u)), uint(((s + 823u) * 5u + 1u)), uint(((s + 823u) * 7u + 2u)), uint(((s + 823u) * 9u + 3u))), make_Of8_2((s + 255u)));
    s = s * 31u + uint(r0);
    s = s * 31u + uint(v0_0[0]);
    s = s * 87u + (s >> 11u) + 22u;
    if ((s >> 6u & 1u) != 0) {
        s = s * 73u + (s >> 6u) + 20u;
    } else {
        s ^= 20u;
    }
    return uchar((s * 3u + 0u) >> 5u);
}

[[visible]] short linked_8_2(thread ushort &p0, Of8_1 p1, uint4 p2, Of8_2 p3) {
    uint s = 52279u;
    s = s * 31u + uint(p0);
    s = s * 31u + fold_Of8_1(p1);
    s = s * 31u + uint(p2[0]);
    s = s * 31u + uint(p2[1]);
    s = s * 31u + uint(p2[2]);
    s = s * 31u + uint(p2[3]);
    s = s * 31u + fold_Of8_2(p3);
    for (uint k = 0; k < 5u; k++) {
        s = s * 19u + (s >> 1u) + 19u;
    }
    p0 = ushort((s * 3u + 0u) >> 5u);
    s = s * 31u + uint(p0);
    return short((s * 3u + 0u) >> 5u);
}

[[visible]] uint3 linked_8_3(half4 p0, half4 p1, Of8_1 p2, constant uint2 *p3, char p4) {
    uint s = 49322u;
    s = s * 31u + uint(int(p0[0]));
    s = s * 31u + uint(int(p0[1]));
    s = s * 31u + uint(int(p0[2]));
    s = s * 31u + uint(int(p0[3]));
    s = s * 31u + uint(int(p1[0]));
    s = s * 31u + uint(int(p1[1]));
    s = s * 31u + uint(int(p1[2]));
    s = s * 31u + uint(int(p1[3]));
    s = s * 31u + fold_Of8_1(p2);
    s = s * 31u + uint(p3[0][0]);
    s = s * 31u + uint(p3[0][1]);
    s = s * 31u + uint(p3[1][0]);
    s = s * 31u + uint(p3[1][1]);
    s = s * 31u + uint(p4);
    for (uint k = 0; k < 3u; k++) {
        s = s * 59u + (s >> 8u) + 89u;
    }
    for (uint k = 0; k < 3u; k++) {
        s = s * 89u + (s >> 29u) + 14u;
    }
    if ((s >> 29u & 1u) != 0) {
        s = s * 83u + (s >> 29u) + 62u;
    } else {
        s ^= 62u;
    }
    if ((s >> 29u & 1u) != 0) {
        s = s * 5u + (s >> 29u) + 61u;
    } else {
        s ^= 61u;
    }
    return uint3(uint((s * 3u + 0u)), uint((s * 5u + 1u)), uint((s * 7u + 2u)));
}

struct Of9_0 {
    packed_ushort3 m0;
};

static Of9_0 make_Of9_0(uint s) {
    Of9_0 v;
    v.m0 = ushort3(ushort(((s + 0u) * 3u + 0u) >> 5u), ushort(((s + 0u) * 5u + 1u) >> 6u), ushort(((s + 0u) * 7u + 2u) >> 7u));
    return v;
}

static uint fold_Of9_0(Of9_0 v) {
    uint h = 17u;
    h = h * 31u + uint(v.m0[0]);
    h = h * 31u + uint(v.m0[1]);
    h = h * 31u + uint(v.m0[2]);
    return h;
}

struct Of9_1 {
    float4 m0;
    half m1[2];
    ulong2 m2;
    packed_ushort2 m3[2];
    ulong m4;
};

static Of9_1 make_Of9_1(uint s) {
    Of9_1 v;
    v.m0 = float4(float(int(((s + 0u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 0u) * 5u + 1u) >> 6u & 1048575u) - 524288), float(int(((s + 0u) * 7u + 2u) >> 7u & 1048575u) - 524288), float(int(((s + 0u) * 9u + 3u) >> 8u & 1048575u) - 524288));
    v.m1[0] = half(int(((s + 5u) * 3u + 0u) >> 5u & 1023u) - 512);
    v.m1[1] = half(int(((s + 6u) * 3u + 0u) >> 5u & 1023u) - 512);
    v.m2 = ulong2(ulong(ulong(((s + 10u) * 3u + 0u)) << 32 | ulong(((s + 10u) * 3u + 0u) ^ 0x5a5a5a5au)), ulong(ulong(((s + 10u) * 5u + 1u)) << 32 | ulong(((s + 10u) * 5u + 1u) ^ 0x5a5a5a5au)));
    v.m3[0] = ushort2(ushort(((s + 15u) * 3u + 0u) >> 5u), ushort(((s + 15u) * 5u + 1u) >> 6u));
    v.m3[1] = ushort2(ushort(((s + 16u) * 3u + 0u) >> 5u), ushort(((s + 16u) * 5u + 1u) >> 6u));
    v.m4 = ulong(ulong(((s + 20u) * 3u + 0u)) << 32 | ulong(((s + 20u) * 3u + 0u) ^ 0x5a5a5a5au));
    return v;
}

static uint fold_Of9_1(Of9_1 v) {
    uint h = 17u;
    h = h * 31u + uint(int(v.m0[0]));
    h = h * 31u + uint(int(v.m0[1]));
    h = h * 31u + uint(int(v.m0[2]));
    h = h * 31u + uint(int(v.m0[3]));
    h = h * 31u + uint(int(v.m1[0]));
    h = h * 31u + uint(int(v.m1[1]));
    h = h * 31u + uint(v.m2[0] ^ v.m2[0] >> 32);
    h = h * 31u + uint(v.m2[1] ^ v.m2[1] >> 32);
    h = h * 31u + uint(v.m3[0][0]);
    h = h * 31u + uint(v.m3[0][1]);
    h = h * 31u + uint(v.m3[1][0]);
    h = h * 31u + uint(v.m3[1][1]);
    h = h * 31u + uint(v.m4 ^ v.m4 >> 32);
    return h;
}

[[visible]] Of9_1 linked_9_0(Of9_1 p0, texture2d<ushort> p1, thread half &p2, Of9_0 p3);
[[visible]] void linked_9_1(Of9_0 p0, constant uint *p1, constant uint *p2, threadgroup Of9_1 *p3, thread half &p4);
[[visible]] Of9_1 linked_9_2(Of9_0 p0, constant uint *p1, thread ulong &p2, constant uint *p3, uchar p4);

[[visible]] Of9_1 linked_9_0(Of9_1 p0, texture2d<ushort> p1, thread half &p2, Of9_0 p3) {
    uint s = 47257u;
    s = s * 31u + fold_Of9_1(p0);
    s = s * 31u + p1.read(uint2(s & 15u, s >> 4 & 3u)).x;
    s = s * 31u + uint(int(p2));
    s = s * 31u + fold_Of9_0(p3);
    if ((s >> 14u & 3u) == 0) {
        return make_Of9_1(s);
    }
    for (uint k = 0; k < 3u; k++) {
        s = s * 9u + (s >> 2u) + 58u;
    }
    for (uint k = 0; k < 2u; k++) {
        s = s * 63u + (s >> 19u) + 5u;
    }
    return make_Of9_1(s);
}

[[visible]] void linked_9_1(Of9_0 p0, constant uint *p1, constant uint *p2, threadgroup Of9_1 *p3, thread half &p4) {
    uint s = 21990u;
    s = s * 31u + fold_Of9_0(p0);
    s = s * 31u + uint(p1[0]);
    s = s * 31u + uint(p1[1]);
    s = s * 31u + uint(p2[0]);
    s = s * 31u + uint(p2[1]);
    s = s * 31u + fold_Of9_1(p3[0]);
    s = s * 31u + fold_Of9_1(p3[1]);
    s = s * 31u + uint(int(p4));
    p4 = half(int((s * 3u + 0u) >> 5u & 1023u) - 512);
    s = s * 31u + uint(int(p4));
    p4 = half(int((s * 3u + 0u) >> 5u & 1023u) - 512);
    s = s * 31u + uint(int(p4));
    s = s * 73u + (s >> 15u) + 2u;
}

[[visible]] Of9_1 linked_9_2(Of9_0 p0, constant uint *p1, thread ulong &p2, constant uint *p3, uchar p4) {
    uint s = 2870u;
    s = s * 31u + fold_Of9_0(p0);
    s = s * 31u + uint(p1[0]);
    s = s * 31u + uint(p1[1]);
    s = s * 31u + uint(p2 ^ p2 >> 32);
    s = s * 31u + uint(p3[0]);
    s = s * 31u + uint(p3[1]);
    s = s * 31u + uint(p4);
    if ((s >> 15u & 1u) != 0) {
        s = s * 49u + (s >> 15u) + 96u;
    } else {
        s ^= 96u;
    }
    s = s * 43u + (s >> 26u) + 20u;
    s = s * 57u + (s >> 19u) + 81u;
    if ((s >> 19u & 3u) == 0) {
        return make_Of9_1(s);
    }
    return make_Of9_1(s);
}

struct Of10_0 {
    float m0;
    packed_half3 m1[3];
    uint3 m2[3];
    uint m3[3];
    int m4[3];
};

static Of10_0 make_Of10_0(uint s) {
    Of10_0 v;
    v.m0 = float(int(((s + 0u) * 3u + 0u) >> 5u & 1048575u) - 524288);
    v.m1[0] = half3(half(int(((s + 5u) * 3u + 0u) >> 5u & 1023u) - 512), half(int(((s + 5u) * 5u + 1u) >> 6u & 1023u) - 512), half(int(((s + 5u) * 7u + 2u) >> 7u & 1023u) - 512));
    v.m1[1] = half3(half(int(((s + 6u) * 3u + 0u) >> 5u & 1023u) - 512), half(int(((s + 6u) * 5u + 1u) >> 6u & 1023u) - 512), half(int(((s + 6u) * 7u + 2u) >> 7u & 1023u) - 512));
    v.m1[2] = half3(half(int(((s + 7u) * 3u + 0u) >> 5u & 1023u) - 512), half(int(((s + 7u) * 5u + 1u) >> 6u & 1023u) - 512), half(int(((s + 7u) * 7u + 2u) >> 7u & 1023u) - 512));
    v.m2[0] = uint3(uint(((s + 10u) * 3u + 0u)), uint(((s + 10u) * 5u + 1u)), uint(((s + 10u) * 7u + 2u)));
    v.m2[1] = uint3(uint(((s + 11u) * 3u + 0u)), uint(((s + 11u) * 5u + 1u)), uint(((s + 11u) * 7u + 2u)));
    v.m2[2] = uint3(uint(((s + 12u) * 3u + 0u)), uint(((s + 12u) * 5u + 1u)), uint(((s + 12u) * 7u + 2u)));
    v.m3[0] = uint(((s + 15u) * 3u + 0u));
    v.m3[1] = uint(((s + 16u) * 3u + 0u));
    v.m3[2] = uint(((s + 17u) * 3u + 0u));
    v.m4[0] = int(((s + 20u) * 3u + 0u));
    v.m4[1] = int(((s + 21u) * 3u + 0u));
    v.m4[2] = int(((s + 22u) * 3u + 0u));
    return v;
}

static uint fold_Of10_0(Of10_0 v) {
    uint h = 17u;
    h = h * 31u + uint(int(v.m0));
    h = h * 31u + uint(int(v.m1[0][0]));
    h = h * 31u + uint(int(v.m1[0][1]));
    h = h * 31u + uint(int(v.m1[0][2]));
    h = h * 31u + uint(int(v.m1[1][0]));
    h = h * 31u + uint(int(v.m1[1][1]));
    h = h * 31u + uint(int(v.m1[1][2]));
    h = h * 31u + uint(int(v.m1[2][0]));
    h = h * 31u + uint(int(v.m1[2][1]));
    h = h * 31u + uint(int(v.m1[2][2]));
    h = h * 31u + uint(v.m2[0][0]);
    h = h * 31u + uint(v.m2[0][1]);
    h = h * 31u + uint(v.m2[0][2]);
    h = h * 31u + uint(v.m2[1][0]);
    h = h * 31u + uint(v.m2[1][1]);
    h = h * 31u + uint(v.m2[1][2]);
    h = h * 31u + uint(v.m2[2][0]);
    h = h * 31u + uint(v.m2[2][1]);
    h = h * 31u + uint(v.m2[2][2]);
    h = h * 31u + uint(v.m3[0]);
    h = h * 31u + uint(v.m3[1]);
    h = h * 31u + uint(v.m3[2]);
    h = h * 31u + uint(v.m4[0]);
    h = h * 31u + uint(v.m4[1]);
    h = h * 31u + uint(v.m4[2]);
    return h;
}

struct Of10_1 {
    int3 m0[3];
};

static Of10_1 make_Of10_1(uint s) {
    Of10_1 v;
    v.m0[0] = int3(int(((s + 0u) * 3u + 0u)), int(((s + 0u) * 5u + 1u)), int(((s + 0u) * 7u + 2u)));
    v.m0[1] = int3(int(((s + 1u) * 3u + 0u)), int(((s + 1u) * 5u + 1u)), int(((s + 1u) * 7u + 2u)));
    v.m0[2] = int3(int(((s + 2u) * 3u + 0u)), int(((s + 2u) * 5u + 1u)), int(((s + 2u) * 7u + 2u)));
    return v;
}

static uint fold_Of10_1(Of10_1 v) {
    uint h = 17u;
    h = h * 31u + uint(v.m0[0][0]);
    h = h * 31u + uint(v.m0[0][1]);
    h = h * 31u + uint(v.m0[0][2]);
    h = h * 31u + uint(v.m0[1][0]);
    h = h * 31u + uint(v.m0[1][1]);
    h = h * 31u + uint(v.m0[1][2]);
    h = h * 31u + uint(v.m0[2][0]);
    h = h * 31u + uint(v.m0[2][1]);
    h = h * 31u + uint(v.m0[2][2]);
    return h;
}

[[visible]] Of10_1 linked_10_0(Of10_1 p0, Of10_1 p1, device float2 *p2, constant uint2 *p3);
[[visible]] Of10_0 linked_10_1(thread Of10_0 *p0, constant uint *p1, texture2d<ushort> p2);

[[visible]] Of10_1 linked_10_0(Of10_1 p0, Of10_1 p1, device float2 *p2, constant uint2 *p3) {
    uint s = 47702u;
    s = s * 31u + fold_Of10_1(p0);
    s = s * 31u + fold_Of10_1(p1);
    s = s * 31u + uint(int(p2[0][0]));
    s = s * 31u + uint(int(p2[0][1]));
    s = s * 31u + uint(int(p2[1][0]));
    s = s * 31u + uint(int(p2[1][1]));
    s = s * 31u + uint(p3[0][0]);
    s = s * 31u + uint(p3[0][1]);
    s = s * 31u + uint(p3[1][0]);
    s = s * 31u + uint(p3[1][1]);
    for (uint k = 0; k < 2u; k++) {
        s = s * 55u + (s >> 6u) + 95u;
    }
    for (uint k = 0; k < 2u; k++) {
        s = s * 25u + (s >> 8u) + 25u;
    }
    return make_Of10_1(s);
}

[[visible]] Of10_0 linked_10_1(thread Of10_0 *p0, constant uint *p1, texture2d<ushort> p2) {
    uint s = 14140u;
    s = s * 31u + fold_Of10_0(p0[0]);
    s = s * 31u + fold_Of10_0(p0[1]);
    s = s * 31u + uint(p1[0]);
    s = s * 31u + uint(p1[1]);
    s = s * 31u + p2.read(uint2(s & 15u, s >> 4 & 3u)).x;
    p0[s >> 11u & 1u] = make_Of10_0(s);
    s = s * 31u + fold_Of10_0(p0[1]);
    p0[s >> 1u & 1u] = make_Of10_0(s);
    s = s * 31u + fold_Of10_0(p0[0]);
    if ((s >> 29u & 3u) == 0) {
        return make_Of10_0(s);
    }
    p0[s >> 17u & 1u] = make_Of10_0(s);
    s = s * 31u + fold_Of10_0(p0[1]);
    s = s * 93u + (s >> 29u) + 21u;
    return make_Of10_0(s);
}

struct Of11_0 {
    packed_short4 m0[2];
    uint m1[3];
    uint m2;
};

static Of11_0 make_Of11_0(uint s) {
    Of11_0 v;
    v.m0[0] = short4(short(((s + 0u) * 3u + 0u) >> 5u), short(((s + 0u) * 5u + 1u) >> 6u), short(((s + 0u) * 7u + 2u) >> 7u), short(((s + 0u) * 9u + 3u) >> 8u));
    v.m0[1] = short4(short(((s + 1u) * 3u + 0u) >> 5u), short(((s + 1u) * 5u + 1u) >> 6u), short(((s + 1u) * 7u + 2u) >> 7u), short(((s + 1u) * 9u + 3u) >> 8u));
    v.m1[0] = uint(((s + 5u) * 3u + 0u));
    v.m1[1] = uint(((s + 6u) * 3u + 0u));
    v.m1[2] = uint(((s + 7u) * 3u + 0u));
    v.m2 = uint(((s + 10u) * 3u + 0u));
    return v;
}

static uint fold_Of11_0(Of11_0 v) {
    uint h = 17u;
    h = h * 31u + uint(v.m0[0][0]);
    h = h * 31u + uint(v.m0[0][1]);
    h = h * 31u + uint(v.m0[0][2]);
    h = h * 31u + uint(v.m0[0][3]);
    h = h * 31u + uint(v.m0[1][0]);
    h = h * 31u + uint(v.m0[1][1]);
    h = h * 31u + uint(v.m0[1][2]);
    h = h * 31u + uint(v.m0[1][3]);
    h = h * 31u + uint(v.m1[0]);
    h = h * 31u + uint(v.m1[1]);
    h = h * 31u + uint(v.m1[2]);
    h = h * 31u + uint(v.m2);
    return h;
}

struct Of11_1 {
    half m0[3];
    short m1;
    short3 m2;
    short2 m3;
    half m4[2];
};

static Of11_1 make_Of11_1(uint s) {
    Of11_1 v;
    v.m0[0] = half(int(((s + 0u) * 3u + 0u) >> 5u & 1023u) - 512);
    v.m0[1] = half(int(((s + 1u) * 3u + 0u) >> 5u & 1023u) - 512);
    v.m0[2] = half(int(((s + 2u) * 3u + 0u) >> 5u & 1023u) - 512);
    v.m1 = short(((s + 5u) * 3u + 0u) >> 5u);
    v.m2 = short3(short(((s + 10u) * 3u + 0u) >> 5u), short(((s + 10u) * 5u + 1u) >> 6u), short(((s + 10u) * 7u + 2u) >> 7u));
    v.m3 = short2(short(((s + 15u) * 3u + 0u) >> 5u), short(((s + 15u) * 5u + 1u) >> 6u));
    v.m4[0] = half(int(((s + 20u) * 3u + 0u) >> 5u & 1023u) - 512);
    v.m4[1] = half(int(((s + 21u) * 3u + 0u) >> 5u & 1023u) - 512);
    return v;
}

static uint fold_Of11_1(Of11_1 v) {
    uint h = 17u;
    h = h * 31u + uint(int(v.m0[0]));
    h = h * 31u + uint(int(v.m0[1]));
    h = h * 31u + uint(int(v.m0[2]));
    h = h * 31u + uint(v.m1);
    h = h * 31u + uint(v.m2[0]);
    h = h * 31u + uint(v.m2[1]);
    h = h * 31u + uint(v.m2[2]);
    h = h * 31u + uint(v.m3[0]);
    h = h * 31u + uint(v.m3[1]);
    h = h * 31u + uint(int(v.m4[0]));
    h = h * 31u + uint(int(v.m4[1]));
    return h;
}

struct Of11_2 {
    uint2 m0[3];
    bool m1[3];
    half m2[3];
};

static Of11_2 make_Of11_2(uint s) {
    Of11_2 v;
    v.m0[0] = uint2(uint(((s + 0u) * 3u + 0u)), uint(((s + 0u) * 5u + 1u)));
    v.m0[1] = uint2(uint(((s + 1u) * 3u + 0u)), uint(((s + 1u) * 5u + 1u)));
    v.m0[2] = uint2(uint(((s + 2u) * 3u + 0u)), uint(((s + 2u) * 5u + 1u)));
    v.m1[0] = ((((s + 5u) * 3u + 0u) >> 5u & 1u) != 0);
    v.m1[1] = ((((s + 6u) * 3u + 0u) >> 5u & 1u) != 0);
    v.m1[2] = ((((s + 7u) * 3u + 0u) >> 5u & 1u) != 0);
    v.m2[0] = half(int(((s + 10u) * 3u + 0u) >> 5u & 1023u) - 512);
    v.m2[1] = half(int(((s + 11u) * 3u + 0u) >> 5u & 1023u) - 512);
    v.m2[2] = half(int(((s + 12u) * 3u + 0u) >> 5u & 1023u) - 512);
    return v;
}

static uint fold_Of11_2(Of11_2 v) {
    uint h = 17u;
    h = h * 31u + uint(v.m0[0][0]);
    h = h * 31u + uint(v.m0[0][1]);
    h = h * 31u + uint(v.m0[1][0]);
    h = h * 31u + uint(v.m0[1][1]);
    h = h * 31u + uint(v.m0[2][0]);
    h = h * 31u + uint(v.m0[2][1]);
    h = h * 31u + uint(v.m1[0]);
    h = h * 31u + uint(v.m1[1]);
    h = h * 31u + uint(v.m1[2]);
    h = h * 31u + uint(int(v.m2[0]));
    h = h * 31u + uint(int(v.m2[1]));
    h = h * 31u + uint(int(v.m2[2]));
    return h;
}

[[visible]] ushort linked_11_0(uchar4 p0, half p1, int4 p2, device uchar *p3, threadgroup Of11_0 *p4);
[[visible]] Of11_2 linked_11_1(short4 p0);
[[visible]] Of11_0 linked_11_2(constant uint *p0, Of11_1 p1, Of11_0 p2);
[[visible]] Of11_1 linked_11_3(short3 p0, constant uint2 *p1, thread half3 *p2);

[[visible]] ushort linked_11_0(uchar4 p0, half p1, int4 p2, device uchar *p3, threadgroup Of11_0 *p4) {
    uint s = 6334u;
    s = s * 31u + uint(p0[0]);
    s = s * 31u + uint(p0[1]);
    s = s * 31u + uint(p0[2]);
    s = s * 31u + uint(p0[3]);
    s = s * 31u + uint(int(p1));
    s = s * 31u + uint(p2[0]);
    s = s * 31u + uint(p2[1]);
    s = s * 31u + uint(p2[2]);
    s = s * 31u + uint(p2[3]);
    s = s * 31u + uint(p3[0]);
    s = s * 31u + uint(p3[1]);
    s = s * 31u + fold_Of11_0(p4[0]);
    s = s * 31u + fold_Of11_0(p4[1]);
    if ((s >> 3u & 3u) == 0) {
        return ushort((s * 3u + 0u) >> 5u);
    }
    for (uint k = 0; k < 2u; k++) {
        s = s * 95u + (s >> 28u) + 91u;
    }
    return ushort((s * 3u + 0u) >> 5u);
}

[[visible]] Of11_2 linked_11_1(short4 p0) {
    uint s = 51731u;
    s = s * 31u + uint(p0[0]);
    s = s * 31u + uint(p0[1]);
    s = s * 31u + uint(p0[2]);
    s = s * 31u + uint(p0[3]);
    if ((s >> 22u & 3u) == 0) {
        return make_Of11_2(s);
    }
    if ((s >> 24u & 1u) != 0) {
        s = s * 41u + (s >> 24u) + 95u;
    } else {
        s ^= 95u;
    }
    if ((s >> 10u & 1u) != 0) {
        s = s * 93u + (s >> 10u) + 87u;
    } else {
        s ^= 87u;
    }
    s = s * 89u + (s >> 1u) + 18u;
    if ((s >> 16u & 1u) != 0) {
        s = s * 45u + (s >> 16u) + 65u;
    } else {
        s ^= 65u;
    }
    return make_Of11_2(s);
}

[[visible]] Of11_0 linked_11_2(constant uint *p0, Of11_1 p1, Of11_0 p2) {
    uint s = 8686u;
    s = s * 31u + uint(p0[0]);
    s = s * 31u + uint(p0[1]);
    s = s * 31u + fold_Of11_1(p1);
    s = s * 31u + fold_Of11_0(p2);
    for (uint k = 0; k < 2u; k++) {
        s = s * 79u + (s >> 8u) + 43u;
    }
    if ((s >> 21u & 1u) != 0) {
        s = s * 97u + (s >> 21u) + 73u;
    } else {
        s ^= 73u;
    }
    for (uint k = 0; k < 5u; k++) {
        s = s * 51u + (s >> 30u) + 53u;
    }
    return make_Of11_0(s);
}

[[visible]] Of11_1 linked_11_3(short3 p0, constant uint2 *p1, thread half3 *p2) {
    uint s = 39521u;
    s = s * 31u + uint(p0[0]);
    s = s * 31u + uint(p0[1]);
    s = s * 31u + uint(p0[2]);
    s = s * 31u + uint(p1[0][0]);
    s = s * 31u + uint(p1[0][1]);
    s = s * 31u + uint(p1[1][0]);
    s = s * 31u + uint(p1[1][1]);
    s = s * 31u + uint(int(p2[0][0]));
    s = s * 31u + uint(int(p2[0][1]));
    s = s * 31u + uint(int(p2[0][2]));
    s = s * 31u + uint(int(p2[1][0]));
    s = s * 31u + uint(int(p2[1][1]));
    s = s * 31u + uint(int(p2[1][2]));
    for (uint k = 0; k < 2u; k++) {
        s = s * 35u + (s >> 1u) + 39u;
    }
    for (uint k = 0; k < 5u; k++) {
        s = s * 47u + (s >> 17u) + 29u;
    }
    if ((s >> 25u & 3u) == 0) {
        return make_Of11_1(s);
    }
    for (uint k = 0; k < 5u; k++) {
        s = s * 91u + (s >> 5u) + 80u;
    }
    p2[s >> 20u & 1u] = half3(half(int((s * 3u + 0u) >> 5u & 1023u) - 512), half(int((s * 5u + 1u) >> 6u & 1023u) - 512), half(int((s * 7u + 2u) >> 7u & 1023u) - 512));
    s = s * 31u + uint(int(p2[0][0]));
    s = s * 31u + uint(int(p2[0][1]));
    s = s * 31u + uint(int(p2[0][2]));
    return make_Of11_1(s);
}

struct Of12_0 {
    packed_short3 m0[3];
    float m1;
    ushort m2;
    short4 m3;
    char m4;
};

static Of12_0 make_Of12_0(uint s) {
    Of12_0 v;
    v.m0[0] = short3(short(((s + 0u) * 3u + 0u) >> 5u), short(((s + 0u) * 5u + 1u) >> 6u), short(((s + 0u) * 7u + 2u) >> 7u));
    v.m0[1] = short3(short(((s + 1u) * 3u + 0u) >> 5u), short(((s + 1u) * 5u + 1u) >> 6u), short(((s + 1u) * 7u + 2u) >> 7u));
    v.m0[2] = short3(short(((s + 2u) * 3u + 0u) >> 5u), short(((s + 2u) * 5u + 1u) >> 6u), short(((s + 2u) * 7u + 2u) >> 7u));
    v.m1 = float(int(((s + 5u) * 3u + 0u) >> 5u & 1048575u) - 524288);
    v.m2 = ushort(((s + 10u) * 3u + 0u) >> 5u);
    v.m3 = short4(short(((s + 15u) * 3u + 0u) >> 5u), short(((s + 15u) * 5u + 1u) >> 6u), short(((s + 15u) * 7u + 2u) >> 7u), short(((s + 15u) * 9u + 3u) >> 8u));
    v.m4 = char(((s + 20u) * 3u + 0u) >> 5u);
    return v;
}

static uint fold_Of12_0(Of12_0 v) {
    uint h = 17u;
    h = h * 31u + uint(v.m0[0][0]);
    h = h * 31u + uint(v.m0[0][1]);
    h = h * 31u + uint(v.m0[0][2]);
    h = h * 31u + uint(v.m0[1][0]);
    h = h * 31u + uint(v.m0[1][1]);
    h = h * 31u + uint(v.m0[1][2]);
    h = h * 31u + uint(v.m0[2][0]);
    h = h * 31u + uint(v.m0[2][1]);
    h = h * 31u + uint(v.m0[2][2]);
    h = h * 31u + uint(int(v.m1));
    h = h * 31u + uint(v.m2);
    h = h * 31u + uint(v.m3[0]);
    h = h * 31u + uint(v.m3[1]);
    h = h * 31u + uint(v.m3[2]);
    h = h * 31u + uint(v.m3[3]);
    h = h * 31u + uint(v.m4);
    return h;
}

[[visible]] Of12_0 linked_12_0(uchar p0, thread Of12_0 &p1);
[[visible]] half2 linked_12_1(float p0, char p1, bool p2, constant uint2 *p3, texture2d<ushort> p4);
[[visible]] Of12_0 linked_12_2(thread Of12_0 &p0, Of12_0 p1, texture2d<ushort> p2, Of12_0 p3, Of12_0 p4);

[[visible]] Of12_0 linked_12_0(uchar p0, thread Of12_0 &p1) {
    uint s = 20187u;
    s = s * 31u + uint(p0);
    s = s * 31u + fold_Of12_0(p1);
    s = s * 21u + (s >> 11u) + 87u;
    for (uint k = 0; k < 3u; k++) {
        s = s * 71u + (s >> 2u) + 4u;
    }
    p1 = make_Of12_0(s);
    s = s * 31u + fold_Of12_0(p1);
    if ((s >> 11u & 1u) != 0) {
        s = s * 87u + (s >> 11u) + 47u;
    } else {
        s ^= 47u;
    }
    return make_Of12_0(s);
}

[[visible]] half2 linked_12_1(float p0, char p1, bool p2, constant uint2 *p3, texture2d<ushort> p4) {
    uint s = 9472u;
    s = s * 31u + uint(int(p0));
    s = s * 31u + uint(p1);
    s = s * 31u + uint(p2);
    s = s * 31u + uint(p3[0][0]);
    s = s * 31u + uint(p3[0][1]);
    s = s * 31u + uint(p3[1][0]);
    s = s * 31u + uint(p3[1][1]);
    s = s * 31u + p4.read(uint2(s & 15u, s >> 4 & 3u)).x;
    if ((s >> 25u & 1u) != 0) {
        s = s * 41u + (s >> 25u) + 42u;
    } else {
        s ^= 42u;
    }
    for (uint k = 0; k < 5u; k++) {
        s = s * 49u + (s >> 11u) + 45u;
    }
    if ((s >> 5u & 1u) != 0) {
        s = s * 5u + (s >> 5u) + 47u;
    } else {
        s ^= 47u;
    }
    for (uint k = 0; k < 3u; k++) {
        s = s * 75u + (s >> 28u) + 16u;
    }
    for (uint k = 0; k < 3u; k++) {
        s = s * 85u + (s >> 5u) + 80u;
    }
    return half2(half(int((s * 3u + 0u) >> 5u & 1023u) - 512), half(int((s * 5u + 1u) >> 6u & 1023u) - 512));
}

[[visible]] Of12_0 linked_12_2(thread Of12_0 &p0, Of12_0 p1, texture2d<ushort> p2, Of12_0 p3, Of12_0 p4) {
    uint s = 58002u;
    s = s * 31u + fold_Of12_0(p0);
    s = s * 31u + fold_Of12_0(p1);
    s = s * 31u + p2.read(uint2(s & 15u, s >> 4 & 3u)).x;
    s = s * 31u + fold_Of12_0(p3);
    s = s * 31u + fold_Of12_0(p4);
    if ((s >> 24u & 3u) == 0) {
        return make_Of12_0(s);
    }
    s = s * 9u + (s >> 2u) + 25u;
    if ((s >> 23u & 1u) != 0) {
        s = s * 31u + (s >> 23u) + 36u;
    } else {
        s ^= 36u;
    }
    return make_Of12_0(s);
}

struct Of13_0 {
    short4 m0;
};

static Of13_0 make_Of13_0(uint s) {
    Of13_0 v;
    v.m0 = short4(short(((s + 0u) * 3u + 0u) >> 5u), short(((s + 0u) * 5u + 1u) >> 6u), short(((s + 0u) * 7u + 2u) >> 7u), short(((s + 0u) * 9u + 3u) >> 8u));
    return v;
}

static uint fold_Of13_0(Of13_0 v) {
    uint h = 17u;
    h = h * 31u + uint(v.m0[0]);
    h = h * 31u + uint(v.m0[1]);
    h = h * 31u + uint(v.m0[2]);
    h = h * 31u + uint(v.m0[3]);
    return h;
}

struct Of13_1 {
    ushort m0[3];
};

static Of13_1 make_Of13_1(uint s) {
    Of13_1 v;
    v.m0[0] = ushort(((s + 0u) * 3u + 0u) >> 5u);
    v.m0[1] = ushort(((s + 1u) * 3u + 0u) >> 5u);
    v.m0[2] = ushort(((s + 2u) * 3u + 0u) >> 5u);
    return v;
}

static uint fold_Of13_1(Of13_1 v) {
    uint h = 17u;
    h = h * 31u + uint(v.m0[0]);
    h = h * 31u + uint(v.m0[1]);
    h = h * 31u + uint(v.m0[2]);
    return h;
}

[[visible]] float4 linked_13_0(char p0, Of13_0 p1, ushort4 p2, Of13_0 p3, uint3 p4);
[[visible]] Of13_0 linked_13_1(thread half &p0, threadgroup long *p1, constant uint2 *p2, char p3, uchar3 p4);
[[visible]] short linked_13_2(bool p0, ushort4 p1);
[[visible]] long3 linked_13_3(Of13_1 p0, thread float4 *p1);

[[visible]] float4 linked_13_0(char p0, Of13_0 p1, ushort4 p2, Of13_0 p3, uint3 p4) {
    uint s = 65165u;
    s = s * 31u + uint(p0);
    s = s * 31u + fold_Of13_0(p1);
    s = s * 31u + uint(p2[0]);
    s = s * 31u + uint(p2[1]);
    s = s * 31u + uint(p2[2]);
    s = s * 31u + uint(p2[3]);
    s = s * 31u + fold_Of13_0(p3);
    s = s * 31u + uint(p4[0]);
    s = s * 31u + uint(p4[1]);
    s = s * 31u + uint(p4[2]);
    for (uint k = 0; k < 5u; k++) {
        s = s * 73u + (s >> 18u) + 92u;
    }
    if ((s >> 2u & 1u) != 0) {
        s = s * 77u + (s >> 2u) + 47u;
    } else {
        s ^= 47u;
    }
    for (uint k = 0; k < 4u; k++) {
        s = s * 33u + (s >> 21u) + 88u;
    }
    for (uint k = 0; k < 3u; k++) {
        s = s * 47u + (s >> 6u) + 24u;
    }
    short r4 = linked_13_2(((((s + 977u) * 3u + 0u) >> 5u & 1u) != 0), ushort4(ushort(((s + 372u) * 3u + 0u) >> 5u), ushort(((s + 372u) * 5u + 1u) >> 6u), ushort(((s + 372u) * 7u + 2u) >> 7u), ushort(((s + 372u) * 9u + 3u) >> 8u)));
    s = s * 31u + uint(r4);
    return float4(float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288), float(int((s * 5u + 1u) >> 6u & 1048575u) - 524288), float(int((s * 7u + 2u) >> 7u & 1048575u) - 524288), float(int((s * 9u + 3u) >> 8u & 1048575u) - 524288));
}

[[visible]] Of13_0 linked_13_1(thread half &p0, threadgroup long *p1, constant uint2 *p2, char p3, uchar3 p4) {
    uint s = 38113u;
    s = s * 31u + uint(int(p0));
    s = s * 31u + uint(ulong(p1[0]) ^ ulong(p1[0]) >> 32);
    s = s * 31u + uint(ulong(p1[1]) ^ ulong(p1[1]) >> 32);
    s = s * 31u + uint(p2[0][0]);
    s = s * 31u + uint(p2[0][1]);
    s = s * 31u + uint(p2[1][0]);
    s = s * 31u + uint(p2[1][1]);
    s = s * 31u + uint(p3);
    s = s * 31u + uint(p4[0]);
    s = s * 31u + uint(p4[1]);
    s = s * 31u + uint(p4[2]);
    for (uint k = 0; k < 4u; k++) {
        s = s * 57u + (s >> 7u) + 78u;
    }
    p1[s >> 18u & 1u] = long(ulong((s * 3u + 0u)) << 32 | ulong((s * 3u + 0u) ^ 0x5a5a5a5au));
    s = s * 31u + uint(ulong(p1[1]) ^ ulong(p1[1]) >> 32);
    return make_Of13_0(s);
}

[[visible]] short linked_13_2(bool p0, ushort4 p1) {
    uint s = 62962u;
    s = s * 31u + uint(p0);
    s = s * 31u + uint(p1[0]);
    s = s * 31u + uint(p1[1]);
    s = s * 31u + uint(p1[2]);
    s = s * 31u + uint(p1[3]);
    for (uint k = 0; k < 3u; k++) {
        s = s * 65u + (s >> 12u) + 71u;
    }
    float4 v1_1[2];
    v1_1[0] = float4(float(int(((s + 326u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 326u) * 5u + 1u) >> 6u & 1048575u) - 524288), float(int(((s + 326u) * 7u + 2u) >> 7u & 1048575u) - 524288), float(int(((s + 326u) * 9u + 3u) >> 8u & 1048575u) - 524288));
    v1_1[1] = float4(float(int(((s + 327u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 327u) * 5u + 1u) >> 6u & 1048575u) - 524288), float(int(((s + 327u) * 7u + 2u) >> 7u & 1048575u) - 524288), float(int(((s + 327u) * 9u + 3u) >> 8u & 1048575u) - 524288));
    long3 r1 = linked_13_3(make_Of13_1((s + 523u)), v1_1);
    s = s * 31u + uint(ulong(r1[0]) ^ ulong(r1[0]) >> 32);
    s = s * 31u + uint(ulong(r1[1]) ^ ulong(r1[1]) >> 32);
    s = s * 31u + uint(ulong(r1[2]) ^ ulong(r1[2]) >> 32);
    s = s * 31u + uint(int(v1_1[0][0]));
    s = s * 31u + uint(int(v1_1[0][1]));
    s = s * 31u + uint(int(v1_1[0][2]));
    s = s * 31u + uint(int(v1_1[0][3]));
    s = s * 31u + uint(int(v1_1[1][0]));
    s = s * 31u + uint(int(v1_1[1][1]));
    s = s * 31u + uint(int(v1_1[1][2]));
    s = s * 31u + uint(int(v1_1[1][3]));
    return short((s * 3u + 0u) >> 5u);
}

[[visible]] long3 linked_13_3(Of13_1 p0, thread float4 *p1) {
    uint s = 23970u;
    s = s * 31u + fold_Of13_1(p0);
    s = s * 31u + uint(int(p1[0][0]));
    s = s * 31u + uint(int(p1[0][1]));
    s = s * 31u + uint(int(p1[0][2]));
    s = s * 31u + uint(int(p1[0][3]));
    s = s * 31u + uint(int(p1[1][0]));
    s = s * 31u + uint(int(p1[1][1]));
    s = s * 31u + uint(int(p1[1][2]));
    s = s * 31u + uint(int(p1[1][3]));
    if ((s >> 16u & 3u) == 0) {
        return long3(long(ulong((s * 3u + 0u)) << 32 | ulong((s * 3u + 0u) ^ 0x5a5a5a5au)), long(ulong((s * 5u + 1u)) << 32 | ulong((s * 5u + 1u) ^ 0x5a5a5a5au)), long(ulong((s * 7u + 2u)) << 32 | ulong((s * 7u + 2u) ^ 0x5a5a5a5au)));
    }
    for (uint k = 0; k < 3u; k++) {
        s = s * 29u + (s >> 25u) + 29u;
    }
    s = s * 5u + (s >> 16u) + 20u;
    s = s * 49u + (s >> 20u) + 10u;
    return long3(long(ulong((s * 3u + 0u)) << 32 | ulong((s * 3u + 0u) ^ 0x5a5a5a5au)), long(ulong((s * 5u + 1u)) << 32 | ulong((s * 5u + 1u) ^ 0x5a5a5a5au)), long(ulong((s * 7u + 2u)) << 32 | ulong((s * 7u + 2u) ^ 0x5a5a5a5au)));
}

struct Of14_0 {
    ushort m0;
    uint4 m1;
};

static Of14_0 make_Of14_0(uint s) {
    Of14_0 v;
    v.m0 = ushort(((s + 0u) * 3u + 0u) >> 5u);
    v.m1 = uint4(uint(((s + 5u) * 3u + 0u)), uint(((s + 5u) * 5u + 1u)), uint(((s + 5u) * 7u + 2u)), uint(((s + 5u) * 9u + 3u)));
    return v;
}

static uint fold_Of14_0(Of14_0 v) {
    uint h = 17u;
    h = h * 31u + uint(v.m0);
    h = h * 31u + uint(v.m1[0]);
    h = h * 31u + uint(v.m1[1]);
    h = h * 31u + uint(v.m1[2]);
    h = h * 31u + uint(v.m1[3]);
    return h;
}

struct Of14_1 {
    float m0[2];
    float2 m1[3];
    packed_uchar2 m2;
    bool m3;
    half2 m4[3];
};

static Of14_1 make_Of14_1(uint s) {
    Of14_1 v;
    v.m0[0] = float(int(((s + 0u) * 3u + 0u) >> 5u & 1048575u) - 524288);
    v.m0[1] = float(int(((s + 1u) * 3u + 0u) >> 5u & 1048575u) - 524288);
    v.m1[0] = float2(float(int(((s + 5u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 5u) * 5u + 1u) >> 6u & 1048575u) - 524288));
    v.m1[1] = float2(float(int(((s + 6u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 6u) * 5u + 1u) >> 6u & 1048575u) - 524288));
    v.m1[2] = float2(float(int(((s + 7u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 7u) * 5u + 1u) >> 6u & 1048575u) - 524288));
    v.m2 = uchar2(uchar(((s + 10u) * 3u + 0u) >> 5u), uchar(((s + 10u) * 5u + 1u) >> 6u));
    v.m3 = ((((s + 15u) * 3u + 0u) >> 5u & 1u) != 0);
    v.m4[0] = half2(half(int(((s + 20u) * 3u + 0u) >> 5u & 1023u) - 512), half(int(((s + 20u) * 5u + 1u) >> 6u & 1023u) - 512));
    v.m4[1] = half2(half(int(((s + 21u) * 3u + 0u) >> 5u & 1023u) - 512), half(int(((s + 21u) * 5u + 1u) >> 6u & 1023u) - 512));
    v.m4[2] = half2(half(int(((s + 22u) * 3u + 0u) >> 5u & 1023u) - 512), half(int(((s + 22u) * 5u + 1u) >> 6u & 1023u) - 512));
    return v;
}

static uint fold_Of14_1(Of14_1 v) {
    uint h = 17u;
    h = h * 31u + uint(int(v.m0[0]));
    h = h * 31u + uint(int(v.m0[1]));
    h = h * 31u + uint(int(v.m1[0][0]));
    h = h * 31u + uint(int(v.m1[0][1]));
    h = h * 31u + uint(int(v.m1[1][0]));
    h = h * 31u + uint(int(v.m1[1][1]));
    h = h * 31u + uint(int(v.m1[2][0]));
    h = h * 31u + uint(int(v.m1[2][1]));
    h = h * 31u + uint(v.m2[0]);
    h = h * 31u + uint(v.m2[1]);
    h = h * 31u + uint(v.m3);
    h = h * 31u + uint(int(v.m4[0][0]));
    h = h * 31u + uint(int(v.m4[0][1]));
    h = h * 31u + uint(int(v.m4[1][0]));
    h = h * 31u + uint(int(v.m4[1][1]));
    h = h * 31u + uint(int(v.m4[2][0]));
    h = h * 31u + uint(int(v.m4[2][1]));
    return h;
}

[[visible]] long linked_14_0(float p0, Of14_1 p1, uchar3 p2, thread char3 &p3);
[[visible]] void linked_14_1(ulong4 p0, device float *p1);
[[visible]] Of14_1 linked_14_2(texture2d<ushort> p0, constant uint *p1, ushort p2, float2 p3, thread Of14_1 *p4);

[[visible]] long linked_14_0(float p0, Of14_1 p1, uchar3 p2, thread char3 &p3) {
    uint s = 13825u;
    s = s * 31u + uint(int(p0));
    s = s * 31u + fold_Of14_1(p1);
    s = s * 31u + uint(p2[0]);
    s = s * 31u + uint(p2[1]);
    s = s * 31u + uint(p2[2]);
    s = s * 31u + uint(p3[0]);
    s = s * 31u + uint(p3[1]);
    s = s * 31u + uint(p3[2]);
    for (uint k = 0; k < 4u; k++) {
        s = s * 43u + (s >> 22u) + 63u;
    }
    p3 = char3(char((s * 3u + 0u) >> 5u), char((s * 5u + 1u) >> 6u), char((s * 7u + 2u) >> 7u));
    s = s * 31u + uint(p3[0]);
    s = s * 31u + uint(p3[1]);
    s = s * 31u + uint(p3[2]);
    return long(ulong((s * 3u + 0u)) << 32 | ulong((s * 3u + 0u) ^ 0x5a5a5a5au));
}

[[visible]] void linked_14_1(ulong4 p0, device float *p1) {
    uint s = 17985u;
    s = s * 31u + uint(p0[0] ^ p0[0] >> 32);
    s = s * 31u + uint(p0[1] ^ p0[1] >> 32);
    s = s * 31u + uint(p0[2] ^ p0[2] >> 32);
    s = s * 31u + uint(p0[3] ^ p0[3] >> 32);
    s = s * 31u + uint(int(p1[0]));
    s = s * 31u + uint(int(p1[1]));
    if ((s >> 28u & 3u) == 0) {
        return;
    }
    if ((s >> 17u & 3u) == 0) {
        return;
    }
    s = s * 91u + (s >> 14u) + 13u;
}

[[visible]] Of14_1 linked_14_2(texture2d<ushort> p0, constant uint *p1, ushort p2, float2 p3, thread Of14_1 *p4) {
    uint s = 22744u;
    s = s * 31u + p0.read(uint2(s & 15u, s >> 4 & 3u)).x;
    s = s * 31u + uint(p1[0]);
    s = s * 31u + uint(p1[1]);
    s = s * 31u + uint(p2);
    s = s * 31u + uint(int(p3[0]));
    s = s * 31u + uint(int(p3[1]));
    s = s * 31u + fold_Of14_1(p4[0]);
    s = s * 31u + fold_Of14_1(p4[1]);
    s = s * 73u + (s >> 26u) + 7u;
    s = s * 59u + (s >> 15u) + 40u;
    for (uint k = 0; k < 4u; k++) {
        s = s * 9u + (s >> 15u) + 95u;
    }
    p4[s >> 10u & 1u] = make_Of14_1(s);
    s = s * 31u + fold_Of14_1(p4[0]);
    return make_Of14_1(s);
}

struct Of15_0 {
    ulong3 m0;
    char4 m1;
    uint3 m2;
};

static Of15_0 make_Of15_0(uint s) {
    Of15_0 v;
    v.m0 = ulong3(ulong(ulong(((s + 0u) * 3u + 0u)) << 32 | ulong(((s + 0u) * 3u + 0u) ^ 0x5a5a5a5au)), ulong(ulong(((s + 0u) * 5u + 1u)) << 32 | ulong(((s + 0u) * 5u + 1u) ^ 0x5a5a5a5au)), ulong(ulong(((s + 0u) * 7u + 2u)) << 32 | ulong(((s + 0u) * 7u + 2u) ^ 0x5a5a5a5au)));
    v.m1 = char4(char(((s + 5u) * 3u + 0u) >> 5u), char(((s + 5u) * 5u + 1u) >> 6u), char(((s + 5u) * 7u + 2u) >> 7u), char(((s + 5u) * 9u + 3u) >> 8u));
    v.m2 = uint3(uint(((s + 10u) * 3u + 0u)), uint(((s + 10u) * 5u + 1u)), uint(((s + 10u) * 7u + 2u)));
    return v;
}

static uint fold_Of15_0(Of15_0 v) {
    uint h = 17u;
    h = h * 31u + uint(v.m0[0] ^ v.m0[0] >> 32);
    h = h * 31u + uint(v.m0[1] ^ v.m0[1] >> 32);
    h = h * 31u + uint(v.m0[2] ^ v.m0[2] >> 32);
    h = h * 31u + uint(v.m1[0]);
    h = h * 31u + uint(v.m1[1]);
    h = h * 31u + uint(v.m1[2]);
    h = h * 31u + uint(v.m1[3]);
    h = h * 31u + uint(v.m2[0]);
    h = h * 31u + uint(v.m2[1]);
    h = h * 31u + uint(v.m2[2]);
    return h;
}

[[visible]] void linked_15_0(char p0, Of15_0 p1, Of15_0 p2, texture2d<ushort> p3);
[[visible]] Of15_0 linked_15_1(Of15_0 p0, uint p1, float3 p2, texture2d<ushort> p3, float3 p4);
[[visible]] short linked_15_2(Of15_0 p0, constant uint2 *p1, Of15_0 p2, thread Of15_0 &p3, uint p4);
[[visible]] uint2 linked_15_3(thread ulong *p0, float3 p1, thread Of15_0 *p2, threadgroup Of15_0 *p3);
[[visible]] void linked_15_4(thread uint &p0, texture2d<ushort> p1, constant uint2 *p2, Of15_0 p3);

[[visible]] void linked_15_0(char p0, Of15_0 p1, Of15_0 p2, texture2d<ushort> p3) {
    uint s = 56601u;
    s = s * 31u + uint(p0);
    s = s * 31u + fold_Of15_0(p1);
    s = s * 31u + fold_Of15_0(p2);
    s = s * 31u + p3.read(uint2(s & 15u, s >> 4 & 3u)).x;
    for (uint k = 0; k < 5u; k++) {
        s = s * 65u + (s >> 2u) + 78u;
    }
    for (uint k = 0; k < 2u; k++) {
        s = s * 53u + (s >> 2u) + 80u;
    }
    if ((s >> 8u & 1u) != 0) {
        s = s * 63u + (s >> 8u) + 56u;
    } else {
        s ^= 56u;
    }
}

[[visible]] Of15_0 linked_15_1(Of15_0 p0, uint p1, float3 p2, texture2d<ushort> p3, float3 p4) {
    uint s = 16324u;
    s = s * 31u + fold_Of15_0(p0);
    s = s * 31u + uint(p1);
    s = s * 31u + uint(int(p2[0]));
    s = s * 31u + uint(int(p2[1]));
    s = s * 31u + uint(int(p2[2]));
    s = s * 31u + p3.read(uint2(s & 15u, s >> 4 & 3u)).x;
    s = s * 31u + uint(int(p4[0]));
    s = s * 31u + uint(int(p4[1]));
    s = s * 31u + uint(int(p4[2]));
    s = s * 49u + (s >> 5u) + 16u;
    for (uint k = 0; k < 2u; k++) {
        s = s * 83u + (s >> 16u) + 3u;
    }
    s = s * 63u + (s >> 20u) + 69u;
    if ((s >> 13u & 1u) != 0) {
        s = s * 89u + (s >> 13u) + 90u;
    } else {
        s ^= 90u;
    }
    if ((s >> 19u & 3u) == 0) {
        return make_Of15_0(s);
    }
    return make_Of15_0(s);
}

[[visible]] short linked_15_2(Of15_0 p0, constant uint2 *p1, Of15_0 p2, thread Of15_0 &p3, uint p4) {
    uint s = 18982u;
    s = s * 31u + fold_Of15_0(p0);
    s = s * 31u + uint(p1[0][0]);
    s = s * 31u + uint(p1[0][1]);
    s = s * 31u + uint(p1[1][0]);
    s = s * 31u + uint(p1[1][1]);
    s = s * 31u + fold_Of15_0(p2);
    s = s * 31u + fold_Of15_0(p3);
    s = s * 31u + uint(p4);
    if ((s >> 3u & 3u) == 0) {
        return short((s * 3u + 0u) >> 5u);
    }
    if ((s >> 24u & 3u) == 0) {
        return short((s * 3u + 0u) >> 5u);
    }
    p3 = make_Of15_0(s);
    s = s * 31u + fold_Of15_0(p3);
    return short((s * 3u + 0u) >> 5u);
}

[[visible]] uint2 linked_15_3(thread ulong *p0, float3 p1, thread Of15_0 *p2, threadgroup Of15_0 *p3) {
    uint s = 17507u;
    s = s * 31u + uint(p0[0] ^ p0[0] >> 32);
    s = s * 31u + uint(p0[1] ^ p0[1] >> 32);
    s = s * 31u + uint(int(p1[0]));
    s = s * 31u + uint(int(p1[1]));
    s = s * 31u + uint(int(p1[2]));
    s = s * 31u + fold_Of15_0(p2[0]);
    s = s * 31u + fold_Of15_0(p2[1]);
    s = s * 31u + fold_Of15_0(p3[0]);
    s = s * 31u + fold_Of15_0(p3[1]);
    s = s * 49u + (s >> 5u) + 90u;
    p0[s >> 12u & 1u] = ulong(ulong((s * 3u + 0u)) << 32 | ulong((s * 3u + 0u) ^ 0x5a5a5a5au));
    s = s * 31u + uint(p0[1] ^ p0[1] >> 32);
    if ((s >> 24u & 1u) != 0) {
        s = s * 61u + (s >> 24u) + 25u;
    } else {
        s ^= 25u;
    }
    if ((s >> 25u & 3u) == 0) {
        return uint2(uint((s * 3u + 0u)), uint((s * 5u + 1u)));
    }
    if ((s >> 2u & 1u) != 0) {
        s = s * 91u + (s >> 2u) + 38u;
    } else {
        s ^= 38u;
    }
    return uint2(uint((s * 3u + 0u)), uint((s * 5u + 1u)));
}

[[visible]] void linked_15_4(thread uint &p0, texture2d<ushort> p1, constant uint2 *p2, Of15_0 p3) {
    uint s = 518u;
    s = s * 31u + uint(p0);
    s = s * 31u + p1.read(uint2(s & 15u, s >> 4 & 3u)).x;
    s = s * 31u + uint(p2[0][0]);
    s = s * 31u + uint(p2[0][1]);
    s = s * 31u + uint(p2[1][0]);
    s = s * 31u + uint(p2[1][1]);
    s = s * 31u + fold_Of15_0(p3);
    for (uint k = 0; k < 3u; k++) {
        s = s * 21u + (s >> 18u) + 14u;
    }
    p0 = uint((s * 3u + 0u));
    s = s * 31u + uint(p0);
    p0 = uint((s * 3u + 0u));
    s = s * 31u + uint(p0);
    s = s * 71u + (s >> 5u) + 20u;
}

struct Of16_0 {
    bool m0[3];
    half m1;
    uchar m2;
    long2 m3;
};

static Of16_0 make_Of16_0(uint s) {
    Of16_0 v;
    v.m0[0] = ((((s + 0u) * 3u + 0u) >> 5u & 1u) != 0);
    v.m0[1] = ((((s + 1u) * 3u + 0u) >> 5u & 1u) != 0);
    v.m0[2] = ((((s + 2u) * 3u + 0u) >> 5u & 1u) != 0);
    v.m1 = half(int(((s + 5u) * 3u + 0u) >> 5u & 1023u) - 512);
    v.m2 = uchar(((s + 10u) * 3u + 0u) >> 5u);
    v.m3 = long2(long(ulong(((s + 15u) * 3u + 0u)) << 32 | ulong(((s + 15u) * 3u + 0u) ^ 0x5a5a5a5au)), long(ulong(((s + 15u) * 5u + 1u)) << 32 | ulong(((s + 15u) * 5u + 1u) ^ 0x5a5a5a5au)));
    return v;
}

static uint fold_Of16_0(Of16_0 v) {
    uint h = 17u;
    h = h * 31u + uint(v.m0[0]);
    h = h * 31u + uint(v.m0[1]);
    h = h * 31u + uint(v.m0[2]);
    h = h * 31u + uint(int(v.m1));
    h = h * 31u + uint(v.m2);
    h = h * 31u + uint(ulong(v.m3[0]) ^ ulong(v.m3[0]) >> 32);
    h = h * 31u + uint(ulong(v.m3[1]) ^ ulong(v.m3[1]) >> 32);
    return h;
}

struct Of16_1 {
    half4 m0;
    int2 m1;
    long4 m2;
};

static Of16_1 make_Of16_1(uint s) {
    Of16_1 v;
    v.m0 = half4(half(int(((s + 0u) * 3u + 0u) >> 5u & 1023u) - 512), half(int(((s + 0u) * 5u + 1u) >> 6u & 1023u) - 512), half(int(((s + 0u) * 7u + 2u) >> 7u & 1023u) - 512), half(int(((s + 0u) * 9u + 3u) >> 8u & 1023u) - 512));
    v.m1 = int2(int(((s + 5u) * 3u + 0u)), int(((s + 5u) * 5u + 1u)));
    v.m2 = long4(long(ulong(((s + 10u) * 3u + 0u)) << 32 | ulong(((s + 10u) * 3u + 0u) ^ 0x5a5a5a5au)), long(ulong(((s + 10u) * 5u + 1u)) << 32 | ulong(((s + 10u) * 5u + 1u) ^ 0x5a5a5a5au)), long(ulong(((s + 10u) * 7u + 2u)) << 32 | ulong(((s + 10u) * 7u + 2u) ^ 0x5a5a5a5au)), long(ulong(((s + 10u) * 9u + 3u)) << 32 | ulong(((s + 10u) * 9u + 3u) ^ 0x5a5a5a5au)));
    return v;
}

static uint fold_Of16_1(Of16_1 v) {
    uint h = 17u;
    h = h * 31u + uint(int(v.m0[0]));
    h = h * 31u + uint(int(v.m0[1]));
    h = h * 31u + uint(int(v.m0[2]));
    h = h * 31u + uint(int(v.m0[3]));
    h = h * 31u + uint(v.m1[0]);
    h = h * 31u + uint(v.m1[1]);
    h = h * 31u + uint(ulong(v.m2[0]) ^ ulong(v.m2[0]) >> 32);
    h = h * 31u + uint(ulong(v.m2[1]) ^ ulong(v.m2[1]) >> 32);
    h = h * 31u + uint(ulong(v.m2[2]) ^ ulong(v.m2[2]) >> 32);
    h = h * 31u + uint(ulong(v.m2[3]) ^ ulong(v.m2[3]) >> 32);
    return h;
}

struct Of16_2 {
    char m0;
    float m1;
    packed_half3 m2;
    packed_float4 m3[2];
    int m4;
};

static Of16_2 make_Of16_2(uint s) {
    Of16_2 v;
    v.m0 = char(((s + 0u) * 3u + 0u) >> 5u);
    v.m1 = float(int(((s + 5u) * 3u + 0u) >> 5u & 1048575u) - 524288);
    v.m2 = half3(half(int(((s + 10u) * 3u + 0u) >> 5u & 1023u) - 512), half(int(((s + 10u) * 5u + 1u) >> 6u & 1023u) - 512), half(int(((s + 10u) * 7u + 2u) >> 7u & 1023u) - 512));
    v.m3[0] = float4(float(int(((s + 15u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 15u) * 5u + 1u) >> 6u & 1048575u) - 524288), float(int(((s + 15u) * 7u + 2u) >> 7u & 1048575u) - 524288), float(int(((s + 15u) * 9u + 3u) >> 8u & 1048575u) - 524288));
    v.m3[1] = float4(float(int(((s + 16u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 16u) * 5u + 1u) >> 6u & 1048575u) - 524288), float(int(((s + 16u) * 7u + 2u) >> 7u & 1048575u) - 524288), float(int(((s + 16u) * 9u + 3u) >> 8u & 1048575u) - 524288));
    v.m4 = int(((s + 20u) * 3u + 0u));
    return v;
}

static uint fold_Of16_2(Of16_2 v) {
    uint h = 17u;
    h = h * 31u + uint(v.m0);
    h = h * 31u + uint(int(v.m1));
    h = h * 31u + uint(int(v.m2[0]));
    h = h * 31u + uint(int(v.m2[1]));
    h = h * 31u + uint(int(v.m2[2]));
    h = h * 31u + uint(int(v.m3[0][0]));
    h = h * 31u + uint(int(v.m3[0][1]));
    h = h * 31u + uint(int(v.m3[0][2]));
    h = h * 31u + uint(int(v.m3[0][3]));
    h = h * 31u + uint(int(v.m3[1][0]));
    h = h * 31u + uint(int(v.m3[1][1]));
    h = h * 31u + uint(int(v.m3[1][2]));
    h = h * 31u + uint(int(v.m3[1][3]));
    h = h * 31u + uint(v.m4);
    return h;
}

[[visible]] Of16_2 linked_16_0(device uchar4 *p0, float3 p1, Of16_0 p2, Of16_0 p3, ulong p4);
[[visible]] Of16_0 linked_16_1(Of16_0 p0, ushort4 p1, thread bool &p2, texture2d<ushort> p3, constant uint2 *p4);
[[visible]] float linked_16_2(uint3 p0);
[[visible]] ushort linked_16_3(Of16_0 p0, float3 p1, uchar2 p2, uchar p3, uchar3 p4);
[[visible]] void linked_16_4(thread char4 *p0);

[[visible]] Of16_2 linked_16_0(device uchar4 *p0, float3 p1, Of16_0 p2, Of16_0 p3, ulong p4) {
    uint s = 51296u;
    s = s * 31u + uint(p0[0][0]);
    s = s * 31u + uint(p0[0][1]);
    s = s * 31u + uint(p0[0][2]);
    s = s * 31u + uint(p0[0][3]);
    s = s * 31u + uint(p0[1][0]);
    s = s * 31u + uint(p0[1][1]);
    s = s * 31u + uint(p0[1][2]);
    s = s * 31u + uint(p0[1][3]);
    s = s * 31u + uint(int(p1[0]));
    s = s * 31u + uint(int(p1[1]));
    s = s * 31u + uint(int(p1[2]));
    s = s * 31u + fold_Of16_0(p2);
    s = s * 31u + fold_Of16_0(p3);
    s = s * 31u + uint(p4 ^ p4 >> 32);
    if ((s >> 19u & 3u) == 0) {
        return make_Of16_2(s);
    }
    for (uint k = 0; k < 2u; k++) {
        s = s * 9u + (s >> 20u) + 52u;
    }
    if ((s >> 24u & 3u) == 0) {
        return make_Of16_2(s);
    }
    for (uint k = 0; k < 2u; k++) {
        s = s * 13u + (s >> 20u) + 37u;
    }
    p0[s >> 2u & 1u] = uchar4(uchar((s * 3u + 0u) >> 5u), uchar((s * 5u + 1u) >> 6u), uchar((s * 7u + 2u) >> 7u), uchar((s * 9u + 3u) >> 8u));
    s = s * 31u + uint(p0[0][0]);
    s = s * 31u + uint(p0[0][1]);
    s = s * 31u + uint(p0[0][2]);
    s = s * 31u + uint(p0[0][3]);
    return make_Of16_2(s);
}

[[visible]] Of16_0 linked_16_1(Of16_0 p0, ushort4 p1, thread bool &p2, texture2d<ushort> p3, constant uint2 *p4) {
    uint s = 7949u;
    s = s * 31u + fold_Of16_0(p0);
    s = s * 31u + uint(p1[0]);
    s = s * 31u + uint(p1[1]);
    s = s * 31u + uint(p1[2]);
    s = s * 31u + uint(p1[3]);
    s = s * 31u + uint(p2);
    s = s * 31u + p3.read(uint2(s & 15u, s >> 4 & 3u)).x;
    s = s * 31u + uint(p4[0][0]);
    s = s * 31u + uint(p4[0][1]);
    s = s * 31u + uint(p4[1][0]);
    s = s * 31u + uint(p4[1][1]);
    p2 = (((s * 3u + 0u) >> 5u & 1u) != 0);
    s = s * 31u + uint(p2);
    if ((s >> 22u & 3u) == 0) {
        return make_Of16_0(s);
    }
    p2 = (((s * 3u + 0u) >> 5u & 1u) != 0);
    s = s * 31u + uint(p2);
    p2 = (((s * 3u + 0u) >> 5u & 1u) != 0);
    s = s * 31u + uint(p2);
    return make_Of16_0(s);
}

[[visible]] float linked_16_2(uint3 p0) {
    uint s = 27334u;
    s = s * 31u + uint(p0[0]);
    s = s * 31u + uint(p0[1]);
    s = s * 31u + uint(p0[2]);
    if ((s >> 13u & 1u) != 0) {
        s = s * 7u + (s >> 13u) + 98u;
    } else {
        s ^= 98u;
    }
    ushort r1 = linked_16_3(make_Of16_0((s + 134u)), float3(float(int(((s + 237u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 237u) * 5u + 1u) >> 6u & 1048575u) - 524288), float(int(((s + 237u) * 7u + 2u) >> 7u & 1048575u) - 524288)), uchar2(uchar(((s + 877u) * 3u + 0u) >> 5u), uchar(((s + 877u) * 5u + 1u) >> 6u)), uchar(((s + 505u) * 3u + 0u) >> 5u), uchar3(uchar(((s + 660u) * 3u + 0u) >> 5u), uchar(((s + 660u) * 5u + 1u) >> 6u), uchar(((s + 660u) * 7u + 2u) >> 7u)));
    s = s * 31u + uint(r1);
    for (uint k = 0; k < 3u; k++) {
        s = s * 91u + (s >> 14u) + 79u;
    }
    return float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288);
}

[[visible]] ushort linked_16_3(Of16_0 p0, float3 p1, uchar2 p2, uchar p3, uchar3 p4) {
    uint s = 4462u;
    s = s * 31u + fold_Of16_0(p0);
    s = s * 31u + uint(int(p1[0]));
    s = s * 31u + uint(int(p1[1]));
    s = s * 31u + uint(int(p1[2]));
    s = s * 31u + uint(p2[0]);
    s = s * 31u + uint(p2[1]);
    s = s * 31u + uint(p3);
    s = s * 31u + uint(p4[0]);
    s = s * 31u + uint(p4[1]);
    s = s * 31u + uint(p4[2]);
    for (uint k = 0; k < 3u; k++) {
        s = s * 47u + (s >> 30u) + 65u;
    }
    s = s * 31u + (s >> 12u) + 7u;
    char4 v2_0[2];
    v2_0[0] = char4(char(((s + 833u) * 3u + 0u) >> 5u), char(((s + 833u) * 5u + 1u) >> 6u), char(((s + 833u) * 7u + 2u) >> 7u), char(((s + 833u) * 9u + 3u) >> 8u));
    v2_0[1] = char4(char(((s + 834u) * 3u + 0u) >> 5u), char(((s + 834u) * 5u + 1u) >> 6u), char(((s + 834u) * 7u + 2u) >> 7u), char(((s + 834u) * 9u + 3u) >> 8u));
    linked_16_4(v2_0);
    s = s * 31u + uint(v2_0[0][0]);
    s = s * 31u + uint(v2_0[0][1]);
    s = s * 31u + uint(v2_0[0][2]);
    s = s * 31u + uint(v2_0[0][3]);
    s = s * 31u + uint(v2_0[1][0]);
    s = s * 31u + uint(v2_0[1][1]);
    s = s * 31u + uint(v2_0[1][2]);
    s = s * 31u + uint(v2_0[1][3]);
    if ((s >> 10u & 3u) == 0) {
        return ushort((s * 3u + 0u) >> 5u);
    }
    s = s * 91u + (s >> 17u) + 90u;
    return ushort((s * 3u + 0u) >> 5u);
}

[[visible]] void linked_16_4(thread char4 *p0) {
    uint s = 22231u;
    s = s * 31u + uint(p0[0][0]);
    s = s * 31u + uint(p0[0][1]);
    s = s * 31u + uint(p0[0][2]);
    s = s * 31u + uint(p0[0][3]);
    s = s * 31u + uint(p0[1][0]);
    s = s * 31u + uint(p0[1][1]);
    s = s * 31u + uint(p0[1][2]);
    s = s * 31u + uint(p0[1][3]);
    s = s * 17u + (s >> 17u) + 71u;
    if ((s >> 8u & 3u) == 0) {
        return;
    }
}

struct Of17_0 {
    char2 m0;
    float m1[3];
    short4 m2;
    uchar3 m3;
    float m4;
};

static Of17_0 make_Of17_0(uint s) {
    Of17_0 v;
    v.m0 = char2(char(((s + 0u) * 3u + 0u) >> 5u), char(((s + 0u) * 5u + 1u) >> 6u));
    v.m1[0] = float(int(((s + 5u) * 3u + 0u) >> 5u & 1048575u) - 524288);
    v.m1[1] = float(int(((s + 6u) * 3u + 0u) >> 5u & 1048575u) - 524288);
    v.m1[2] = float(int(((s + 7u) * 3u + 0u) >> 5u & 1048575u) - 524288);
    v.m2 = short4(short(((s + 10u) * 3u + 0u) >> 5u), short(((s + 10u) * 5u + 1u) >> 6u), short(((s + 10u) * 7u + 2u) >> 7u), short(((s + 10u) * 9u + 3u) >> 8u));
    v.m3 = uchar3(uchar(((s + 15u) * 3u + 0u) >> 5u), uchar(((s + 15u) * 5u + 1u) >> 6u), uchar(((s + 15u) * 7u + 2u) >> 7u));
    v.m4 = float(int(((s + 20u) * 3u + 0u) >> 5u & 1048575u) - 524288);
    return v;
}

static uint fold_Of17_0(Of17_0 v) {
    uint h = 17u;
    h = h * 31u + uint(v.m0[0]);
    h = h * 31u + uint(v.m0[1]);
    h = h * 31u + uint(int(v.m1[0]));
    h = h * 31u + uint(int(v.m1[1]));
    h = h * 31u + uint(int(v.m1[2]));
    h = h * 31u + uint(v.m2[0]);
    h = h * 31u + uint(v.m2[1]);
    h = h * 31u + uint(v.m2[2]);
    h = h * 31u + uint(v.m2[3]);
    h = h * 31u + uint(v.m3[0]);
    h = h * 31u + uint(v.m3[1]);
    h = h * 31u + uint(v.m3[2]);
    h = h * 31u + uint(int(v.m4));
    return h;
}

struct Of17_1 {
    packed_uchar2 m0;
    half m1;
    ulong m2;
    packed_half4 m3[2];
};

static Of17_1 make_Of17_1(uint s) {
    Of17_1 v;
    v.m0 = uchar2(uchar(((s + 0u) * 3u + 0u) >> 5u), uchar(((s + 0u) * 5u + 1u) >> 6u));
    v.m1 = half(int(((s + 5u) * 3u + 0u) >> 5u & 1023u) - 512);
    v.m2 = ulong(ulong(((s + 10u) * 3u + 0u)) << 32 | ulong(((s + 10u) * 3u + 0u) ^ 0x5a5a5a5au));
    v.m3[0] = half4(half(int(((s + 15u) * 3u + 0u) >> 5u & 1023u) - 512), half(int(((s + 15u) * 5u + 1u) >> 6u & 1023u) - 512), half(int(((s + 15u) * 7u + 2u) >> 7u & 1023u) - 512), half(int(((s + 15u) * 9u + 3u) >> 8u & 1023u) - 512));
    v.m3[1] = half4(half(int(((s + 16u) * 3u + 0u) >> 5u & 1023u) - 512), half(int(((s + 16u) * 5u + 1u) >> 6u & 1023u) - 512), half(int(((s + 16u) * 7u + 2u) >> 7u & 1023u) - 512), half(int(((s + 16u) * 9u + 3u) >> 8u & 1023u) - 512));
    return v;
}

static uint fold_Of17_1(Of17_1 v) {
    uint h = 17u;
    h = h * 31u + uint(v.m0[0]);
    h = h * 31u + uint(v.m0[1]);
    h = h * 31u + uint(int(v.m1));
    h = h * 31u + uint(v.m2 ^ v.m2 >> 32);
    h = h * 31u + uint(int(v.m3[0][0]));
    h = h * 31u + uint(int(v.m3[0][1]));
    h = h * 31u + uint(int(v.m3[0][2]));
    h = h * 31u + uint(int(v.m3[0][3]));
    h = h * 31u + uint(int(v.m3[1][0]));
    h = h * 31u + uint(int(v.m3[1][1]));
    h = h * 31u + uint(int(v.m3[1][2]));
    h = h * 31u + uint(int(v.m3[1][3]));
    return h;
}

[[visible]] Of17_1 linked_17_0(thread bool *p0, float p1, ushort2 p2, Of17_0 p3, constant uint2 *p4);
[[visible]] half2 linked_17_1(Of17_0 p0, Of17_1 p1, texture2d<ushort> p2, Of17_0 p3);
[[visible]] Of17_1 linked_17_2(ulong4 p0, texture2d<ushort> p1);

[[visible]] Of17_1 linked_17_0(thread bool *p0, float p1, ushort2 p2, Of17_0 p3, constant uint2 *p4) {
    uint s = 46126u;
    s = s * 31u + uint(p0[0]);
    s = s * 31u + uint(p0[1]);
    s = s * 31u + uint(int(p1));
    s = s * 31u + uint(p2[0]);
    s = s * 31u + uint(p2[1]);
    s = s * 31u + fold_Of17_0(p3);
    s = s * 31u + uint(p4[0][0]);
    s = s * 31u + uint(p4[0][1]);
    s = s * 31u + uint(p4[1][0]);
    s = s * 31u + uint(p4[1][1]);
    for (uint k = 0; k < 5u; k++) {
        s = s * 53u + (s >> 17u) + 67u;
    }
    p0[s >> 5u & 1u] = (((s * 3u + 0u) >> 5u & 1u) != 0);
    s = s * 31u + uint(p0[1]);
    p0[s >> 19u & 1u] = (((s * 3u + 0u) >> 5u & 1u) != 0);
    s = s * 31u + uint(p0[0]);
    s = s * 69u + (s >> 28u) + 6u;
    return make_Of17_1(s);
}

[[visible]] half2 linked_17_1(Of17_0 p0, Of17_1 p1, texture2d<ushort> p2, Of17_0 p3) {
    uint s = 27038u;
    s = s * 31u + fold_Of17_0(p0);
    s = s * 31u + fold_Of17_1(p1);
    s = s * 31u + p2.read(uint2(s & 15u, s >> 4 & 3u)).x;
    s = s * 31u + fold_Of17_0(p3);
    for (uint k = 0; k < 3u; k++) {
        s = s * 87u + (s >> 4u) + 38u;
    }
    s = s * 5u + (s >> 21u) + 24u;
    return half2(half(int((s * 3u + 0u) >> 5u & 1023u) - 512), half(int((s * 5u + 1u) >> 6u & 1023u) - 512));
}

[[visible]] Of17_1 linked_17_2(ulong4 p0, texture2d<ushort> p1) {
    uint s = 44105u;
    s = s * 31u + uint(p0[0] ^ p0[0] >> 32);
    s = s * 31u + uint(p0[1] ^ p0[1] >> 32);
    s = s * 31u + uint(p0[2] ^ p0[2] >> 32);
    s = s * 31u + uint(p0[3] ^ p0[3] >> 32);
    s = s * 31u + p1.read(uint2(s & 15u, s >> 4 & 3u)).x;
    s = s * 31u + (s >> 17u) + 15u;
    for (uint k = 0; k < 5u; k++) {
        s = s * 3u + (s >> 6u) + 76u;
    }
    return make_Of17_1(s);
}

struct Of18_0 {
    ushort4 m0;
};

static Of18_0 make_Of18_0(uint s) {
    Of18_0 v;
    v.m0 = ushort4(ushort(((s + 0u) * 3u + 0u) >> 5u), ushort(((s + 0u) * 5u + 1u) >> 6u), ushort(((s + 0u) * 7u + 2u) >> 7u), ushort(((s + 0u) * 9u + 3u) >> 8u));
    return v;
}

static uint fold_Of18_0(Of18_0 v) {
    uint h = 17u;
    h = h * 31u + uint(v.m0[0]);
    h = h * 31u + uint(v.m0[1]);
    h = h * 31u + uint(v.m0[2]);
    h = h * 31u + uint(v.m0[3]);
    return h;
}

[[visible]] float3 linked_18_0(constant uint *p0);
[[visible]] float2 linked_18_1(Of18_0 p0, uint3 p1);

[[visible]] float3 linked_18_0(constant uint *p0) {
    uint s = 32515u;
    s = s * 31u + uint(p0[0]);
    s = s * 31u + uint(p0[1]);
    for (uint k = 0; k < 3u; k++) {
        s = s * 47u + (s >> 26u) + 49u;
    }
    if ((s >> 22u & 1u) != 0) {
        s = s * 15u + (s >> 22u) + 23u;
    } else {
        s ^= 23u;
    }
    s = s * 55u + (s >> 16u) + 75u;
    float2 r3 = linked_18_1(make_Of18_0((s + 640u)), uint3(uint(((s + 663u) * 3u + 0u)), uint(((s + 663u) * 5u + 1u)), uint(((s + 663u) * 7u + 2u))));
    s = s * 31u + uint(int(r3[0]));
    s = s * 31u + uint(int(r3[1]));
    if ((s >> 17u & 3u) == 0) {
        return float3(float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288), float(int((s * 5u + 1u) >> 6u & 1048575u) - 524288), float(int((s * 7u + 2u) >> 7u & 1048575u) - 524288));
    }
    return float3(float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288), float(int((s * 5u + 1u) >> 6u & 1048575u) - 524288), float(int((s * 7u + 2u) >> 7u & 1048575u) - 524288));
}

[[visible]] float2 linked_18_1(Of18_0 p0, uint3 p1) {
    uint s = 11525u;
    s = s * 31u + fold_Of18_0(p0);
    s = s * 31u + uint(p1[0]);
    s = s * 31u + uint(p1[1]);
    s = s * 31u + uint(p1[2]);
    s = s * 9u + (s >> 27u) + 84u;
    s = s * 21u + (s >> 27u) + 12u;
    for (uint k = 0; k < 5u; k++) {
        s = s * 25u + (s >> 19u) + 27u;
    }
    return float2(float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288), float(int((s * 5u + 1u) >> 6u & 1048575u) - 524288));
}

struct Of19_0 {
    float m0;
    long2 m1[3];
    uchar m2;
};

static Of19_0 make_Of19_0(uint s) {
    Of19_0 v;
    v.m0 = float(int(((s + 0u) * 3u + 0u) >> 5u & 1048575u) - 524288);
    v.m1[0] = long2(long(ulong(((s + 5u) * 3u + 0u)) << 32 | ulong(((s + 5u) * 3u + 0u) ^ 0x5a5a5a5au)), long(ulong(((s + 5u) * 5u + 1u)) << 32 | ulong(((s + 5u) * 5u + 1u) ^ 0x5a5a5a5au)));
    v.m1[1] = long2(long(ulong(((s + 6u) * 3u + 0u)) << 32 | ulong(((s + 6u) * 3u + 0u) ^ 0x5a5a5a5au)), long(ulong(((s + 6u) * 5u + 1u)) << 32 | ulong(((s + 6u) * 5u + 1u) ^ 0x5a5a5a5au)));
    v.m1[2] = long2(long(ulong(((s + 7u) * 3u + 0u)) << 32 | ulong(((s + 7u) * 3u + 0u) ^ 0x5a5a5a5au)), long(ulong(((s + 7u) * 5u + 1u)) << 32 | ulong(((s + 7u) * 5u + 1u) ^ 0x5a5a5a5au)));
    v.m2 = uchar(((s + 10u) * 3u + 0u) >> 5u);
    return v;
}

static uint fold_Of19_0(Of19_0 v) {
    uint h = 17u;
    h = h * 31u + uint(int(v.m0));
    h = h * 31u + uint(ulong(v.m1[0][0]) ^ ulong(v.m1[0][0]) >> 32);
    h = h * 31u + uint(ulong(v.m1[0][1]) ^ ulong(v.m1[0][1]) >> 32);
    h = h * 31u + uint(ulong(v.m1[1][0]) ^ ulong(v.m1[1][0]) >> 32);
    h = h * 31u + uint(ulong(v.m1[1][1]) ^ ulong(v.m1[1][1]) >> 32);
    h = h * 31u + uint(ulong(v.m1[2][0]) ^ ulong(v.m1[2][0]) >> 32);
    h = h * 31u + uint(ulong(v.m1[2][1]) ^ ulong(v.m1[2][1]) >> 32);
    h = h * 31u + uint(v.m2);
    return h;
}

struct Of19_1 {
    half m0[3];
};

static Of19_1 make_Of19_1(uint s) {
    Of19_1 v;
    v.m0[0] = half(int(((s + 0u) * 3u + 0u) >> 5u & 1023u) - 512);
    v.m0[1] = half(int(((s + 1u) * 3u + 0u) >> 5u & 1023u) - 512);
    v.m0[2] = half(int(((s + 2u) * 3u + 0u) >> 5u & 1023u) - 512);
    return v;
}

static uint fold_Of19_1(Of19_1 v) {
    uint h = 17u;
    h = h * 31u + uint(int(v.m0[0]));
    h = h * 31u + uint(int(v.m0[1]));
    h = h * 31u + uint(int(v.m0[2]));
    return h;
}

struct Of19_2 {
    short m0;
    ushort3 m1[2];
};

static Of19_2 make_Of19_2(uint s) {
    Of19_2 v;
    v.m0 = short(((s + 0u) * 3u + 0u) >> 5u);
    v.m1[0] = ushort3(ushort(((s + 5u) * 3u + 0u) >> 5u), ushort(((s + 5u) * 5u + 1u) >> 6u), ushort(((s + 5u) * 7u + 2u) >> 7u));
    v.m1[1] = ushort3(ushort(((s + 6u) * 3u + 0u) >> 5u), ushort(((s + 6u) * 5u + 1u) >> 6u), ushort(((s + 6u) * 7u + 2u) >> 7u));
    return v;
}

static uint fold_Of19_2(Of19_2 v) {
    uint h = 17u;
    h = h * 31u + uint(v.m0);
    h = h * 31u + uint(v.m1[0][0]);
    h = h * 31u + uint(v.m1[0][1]);
    h = h * 31u + uint(v.m1[0][2]);
    h = h * 31u + uint(v.m1[1][0]);
    h = h * 31u + uint(v.m1[1][1]);
    h = h * 31u + uint(v.m1[1][2]);
    return h;
}

[[visible]] short linked_19_0(Of19_0 p0, Of19_0 p1, float2 p2, Of19_2 p3);
[[visible]] float linked_19_1(uchar4 p0, float p1, Of19_2 p2);
[[visible]] Of19_1 linked_19_2(thread ulong *p0);
[[visible]] Of19_1 linked_19_3(constant uint *p0, short p1);
[[visible]] void linked_19_4(thread int2 *p0);

[[visible]] short linked_19_0(Of19_0 p0, Of19_0 p1, float2 p2, Of19_2 p3) {
    uint s = 57387u;
    s = s * 31u + fold_Of19_0(p0);
    s = s * 31u + fold_Of19_0(p1);
    s = s * 31u + uint(int(p2[0]));
    s = s * 31u + uint(int(p2[1]));
    s = s * 31u + fold_Of19_2(p3);
    for (uint k = 0; k < 4u; k++) {
        s = s * 51u + (s >> 13u) + 83u;
    }
    s = s * 95u + (s >> 18u) + 56u;
    return short((s * 3u + 0u) >> 5u);
}

[[visible]] float linked_19_1(uchar4 p0, float p1, Of19_2 p2) {
    uint s = 2629u;
    s = s * 31u + uint(p0[0]);
    s = s * 31u + uint(p0[1]);
    s = s * 31u + uint(p0[2]);
    s = s * 31u + uint(p0[3]);
    s = s * 31u + uint(int(p1));
    s = s * 31u + fold_Of19_2(p2);
    if ((s >> 9u & 1u) != 0) {
        s = s * 51u + (s >> 9u) + 20u;
    } else {
        s ^= 20u;
    }
    ulong v1_0[2];
    v1_0[0] = ulong(ulong(((s + 163u) * 3u + 0u)) << 32 | ulong(((s + 163u) * 3u + 0u) ^ 0x5a5a5a5au));
    v1_0[1] = ulong(ulong(((s + 164u) * 3u + 0u)) << 32 | ulong(((s + 164u) * 3u + 0u) ^ 0x5a5a5a5au));
    Of19_1 r1 = linked_19_2(v1_0);
    s = s * 31u + fold_Of19_1(r1);
    s = s * 31u + uint(v1_0[0] ^ v1_0[0] >> 32);
    s = s * 31u + uint(v1_0[1] ^ v1_0[1] >> 32);
    return float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288);
}

[[visible]] Of19_1 linked_19_2(thread ulong *p0) {
    uint s = 3134u;
    s = s * 31u + uint(p0[0] ^ p0[0] >> 32);
    s = s * 31u + uint(p0[1] ^ p0[1] >> 32);
    int2 v0_0[2];
    v0_0[0] = int2(int(((s + 165u) * 3u + 0u)), int(((s + 165u) * 5u + 1u)));
    v0_0[1] = int2(int(((s + 166u) * 3u + 0u)), int(((s + 166u) * 5u + 1u)));
    linked_19_4(v0_0);
    s = s * 31u + uint(v0_0[0][0]);
    s = s * 31u + uint(v0_0[0][1]);
    s = s * 31u + uint(v0_0[1][0]);
    s = s * 31u + uint(v0_0[1][1]);
    p0[s >> 17u & 1u] = ulong(ulong((s * 3u + 0u)) << 32 | ulong((s * 3u + 0u) ^ 0x5a5a5a5au));
    s = s * 31u + uint(p0[0] ^ p0[0] >> 32);
    return make_Of19_1(s);
}

[[visible]] Of19_1 linked_19_3(constant uint *p0, short p1) {
    uint s = 5348u;
    s = s * 31u + uint(p0[0]);
    s = s * 31u + uint(p0[1]);
    s = s * 31u + uint(p1);
    s = s * 61u + (s >> 27u) + 68u;
    for (uint k = 0; k < 5u; k++) {
        s = s * 31u + (s >> 22u) + 32u;
    }
    if ((s >> 29u & 3u) == 0) {
        return make_Of19_1(s);
    }
    return make_Of19_1(s);
}

[[visible]] void linked_19_4(thread int2 *p0) {
    uint s = 36536u;
    s = s * 31u + uint(p0[0][0]);
    s = s * 31u + uint(p0[0][1]);
    s = s * 31u + uint(p0[1][0]);
    s = s * 31u + uint(p0[1][1]);
    p0[s >> 5u & 1u] = int2(int((s * 3u + 0u)), int((s * 5u + 1u)));
    s = s * 31u + uint(p0[1][0]);
    s = s * 31u + uint(p0[1][1]);
    p0[s >> 14u & 1u] = int2(int((s * 3u + 0u)), int((s * 5u + 1u)));
    s = s * 31u + uint(p0[1][0]);
    s = s * 31u + uint(p0[1][1]);
}
