// metal-std: metal4.0
//
// Owned fixture: visible functions that kernels link, drawn by lot by
// scripts/drawn-programs/linked_functions.py. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

[[visible]] char2 linked_0_0(float4 p0, int p1, int4 p2);
[[visible]] float4 linked_0_1(uint p0, texture2d<ushort> p1, bool p2, device half *p3);
[[visible]] uchar2 linked_0_2(constant uint *p0, uint p1, thread ulong2 &p2, uint3 p3, half2 p4);

[[visible]] char2 linked_0_0(float4 p0, int p1, int4 p2) {
    uint s = 61514u;
    s = s * 31u + uint(int(p0[0]));
    s = s * 31u + uint(int(p0[1]));
    s = s * 31u + uint(int(p0[2]));
    s = s * 31u + uint(int(p0[3]));
    s = s * 31u + uint(p1);
    s = s * 31u + uint(p2[0]);
    s = s * 31u + uint(p2[1]);
    s = s * 31u + uint(p2[2]);
    s = s * 31u + uint(p2[3]);
    if ((s >> 19u & 1u) != 0) {
        s = s * 81u + (s >> 19u) + 75u;
    } else {
        s ^= 75u;
    }
    s = s * 67u + (s >> 1u) + 29u;
    return char2(char((s * 3u + 0u) >> 5u), char((s * 5u + 1u) >> 6u));
}

[[visible]] float4 linked_0_1(uint p0, texture2d<ushort> p1, bool p2, device half *p3) {
    uint s = 55326u;
    s = s * 31u + uint(p0);
    s = s * 31u + p1.read(uint2(s & 15u, s >> 4 & 3u)).x;
    s = s * 31u + uint(p2);
    s = s * 31u + uint(int(p3[0]));
    s = s * 31u + uint(int(p3[1]));
    p3[s >> 18u & 1u] = half(int((s * 3u + 0u) >> 5u & 1023u) - 512);
    s = s * 31u + uint(int(p3[1]));
    for (uint k = 0; k < 3u; k++) {
        s = s * 77u + (s >> 16u) + 4u;
    }
    p3[s >> 21u & 1u] = half(int((s * 3u + 0u) >> 5u & 1023u) - 512);
    s = s * 31u + uint(int(p3[0]));
    return float4(float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288), float(int((s * 5u + 1u) >> 6u & 1048575u) - 524288), float(int((s * 7u + 2u) >> 7u & 1048575u) - 524288), float(int((s * 9u + 3u) >> 8u & 1048575u) - 524288));
}

[[visible]] uchar2 linked_0_2(constant uint *p0, uint p1, thread ulong2 &p2, uint3 p3, half2 p4) {
    uint s = 13399u;
    s = s * 31u + uint(p0[0]);
    s = s * 31u + uint(p0[1]);
    s = s * 31u + uint(p1);
    s = s * 31u + uint(p2[0] ^ p2[0] >> 32);
    s = s * 31u + uint(p2[1] ^ p2[1] >> 32);
    s = s * 31u + uint(p3[0]);
    s = s * 31u + uint(p3[1]);
    s = s * 31u + uint(p3[2]);
    s = s * 31u + uint(int(p4[0]));
    s = s * 31u + uint(int(p4[1]));
    s = s * 5u + (s >> 18u) + 83u;
    p2 = ulong2(ulong(ulong((s * 3u + 0u)) << 32 | ulong((s * 3u + 0u) ^ 0x5a5a5a5au)), ulong(ulong((s * 5u + 1u)) << 32 | ulong((s * 5u + 1u) ^ 0x5a5a5a5au)));
    s = s * 31u + uint(p2[0] ^ p2[0] >> 32);
    s = s * 31u + uint(p2[1] ^ p2[1] >> 32);
    s = s * 59u + (s >> 18u) + 63u;
    p2 = ulong2(ulong(ulong((s * 3u + 0u)) << 32 | ulong((s * 3u + 0u) ^ 0x5a5a5a5au)), ulong(ulong((s * 5u + 1u)) << 32 | ulong((s * 5u + 1u) ^ 0x5a5a5a5au)));
    s = s * 31u + uint(p2[0] ^ p2[0] >> 32);
    s = s * 31u + uint(p2[1] ^ p2[1] >> 32);
    return uchar2(uchar((s * 3u + 0u) >> 5u), uchar((s * 5u + 1u) >> 6u));
}

[[visible]] float linked_1_0(constant uint2 *p0);
[[visible]] void linked_1_1(int p0, thread ulong3 &p1);
[[visible]] half linked_1_2(constant uint2 *p0, float3 p1, thread half4 &p2, thread ulong &p3, ushort2 p4);
[[visible]] int linked_1_3(char p0, ushort p1, bool p2, bool p3, device uchar3 *p4);
[[visible]] char2 linked_1_4(threadgroup ushort4 *p0, ulong3 p1, constant uint2 *p2, half p3, uint4 p4);

[[visible]] float linked_1_0(constant uint2 *p0) {
    uint s = 5295u;
    s = s * 31u + uint(p0[0][0]);
    s = s * 31u + uint(p0[0][1]);
    s = s * 31u + uint(p0[1][0]);
    s = s * 31u + uint(p0[1][1]);
    s = s * 23u + (s >> 7u) + 68u;
    if ((s >> 12u & 1u) != 0) {
        s = s * 67u + (s >> 12u) + 32u;
    } else {
        s ^= 32u;
    }
    return float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288);
}

[[visible]] void linked_1_1(int p0, thread ulong3 &p1) {
    uint s = 51126u;
    s = s * 31u + uint(p0);
    s = s * 31u + uint(p1[0] ^ p1[0] >> 32);
    s = s * 31u + uint(p1[1] ^ p1[1] >> 32);
    s = s * 31u + uint(p1[2] ^ p1[2] >> 32);
    for (uint k = 0; k < 5u; k++) {
        s = s * 5u + (s >> 20u) + 41u;
    }
    p1 = ulong3(ulong(ulong((s * 3u + 0u)) << 32 | ulong((s * 3u + 0u) ^ 0x5a5a5a5au)), ulong(ulong((s * 5u + 1u)) << 32 | ulong((s * 5u + 1u) ^ 0x5a5a5a5au)), ulong(ulong((s * 7u + 2u)) << 32 | ulong((s * 7u + 2u) ^ 0x5a5a5a5au)));
    s = s * 31u + uint(p1[0] ^ p1[0] >> 32);
    s = s * 31u + uint(p1[1] ^ p1[1] >> 32);
    s = s * 31u + uint(p1[2] ^ p1[2] >> 32);
    p1 = ulong3(ulong(ulong((s * 3u + 0u)) << 32 | ulong((s * 3u + 0u) ^ 0x5a5a5a5au)), ulong(ulong((s * 5u + 1u)) << 32 | ulong((s * 5u + 1u) ^ 0x5a5a5a5au)), ulong(ulong((s * 7u + 2u)) << 32 | ulong((s * 7u + 2u) ^ 0x5a5a5a5au)));
    s = s * 31u + uint(p1[0] ^ p1[0] >> 32);
    s = s * 31u + uint(p1[1] ^ p1[1] >> 32);
    s = s * 31u + uint(p1[2] ^ p1[2] >> 32);
    if ((s >> 11u & 3u) == 0) {
        return;
    }
}

[[visible]] half linked_1_2(constant uint2 *p0, float3 p1, thread half4 &p2, thread ulong &p3, ushort2 p4) {
    uint s = 39043u;
    s = s * 31u + uint(p0[0][0]);
    s = s * 31u + uint(p0[0][1]);
    s = s * 31u + uint(p0[1][0]);
    s = s * 31u + uint(p0[1][1]);
    s = s * 31u + uint(int(p1[0]));
    s = s * 31u + uint(int(p1[1]));
    s = s * 31u + uint(int(p1[2]));
    s = s * 31u + uint(int(p2[0]));
    s = s * 31u + uint(int(p2[1]));
    s = s * 31u + uint(int(p2[2]));
    s = s * 31u + uint(int(p2[3]));
    s = s * 31u + uint(p3 ^ p3 >> 32);
    s = s * 31u + uint(p4[0]);
    s = s * 31u + uint(p4[1]);
    p3 = ulong(ulong((s * 3u + 0u)) << 32 | ulong((s * 3u + 0u) ^ 0x5a5a5a5au));
    s = s * 31u + uint(p3 ^ p3 >> 32);
    s = s * 77u + (s >> 29u) + 27u;
    if ((s >> 2u & 1u) != 0) {
        s = s * 81u + (s >> 2u) + 65u;
    } else {
        s ^= 65u;
    }
    return half(int((s * 3u + 0u) >> 5u & 1023u) - 512);
}

[[visible]] int linked_1_3(char p0, ushort p1, bool p2, bool p3, device uchar3 *p4) {
    uint s = 50666u;
    s = s * 31u + uint(p0);
    s = s * 31u + uint(p1);
    s = s * 31u + uint(p2);
    s = s * 31u + uint(p3);
    s = s * 31u + uint(p4[0][0]);
    s = s * 31u + uint(p4[0][1]);
    s = s * 31u + uint(p4[0][2]);
    s = s * 31u + uint(p4[1][0]);
    s = s * 31u + uint(p4[1][1]);
    s = s * 31u + uint(p4[1][2]);
    p4[s >> 8u & 1u] = uchar3(uchar((s * 3u + 0u) >> 5u), uchar((s * 5u + 1u) >> 6u), uchar((s * 7u + 2u) >> 7u));
    s = s * 31u + uint(p4[0][0]);
    s = s * 31u + uint(p4[0][1]);
    s = s * 31u + uint(p4[0][2]);
    p4[s >> 19u & 1u] = uchar3(uchar((s * 3u + 0u) >> 5u), uchar((s * 5u + 1u) >> 6u), uchar((s * 7u + 2u) >> 7u));
    s = s * 31u + uint(p4[1][0]);
    s = s * 31u + uint(p4[1][1]);
    s = s * 31u + uint(p4[1][2]);
    s = s * 5u + (s >> 5u) + 50u;
    for (uint k = 0; k < 5u; k++) {
        s = s * 93u + (s >> 22u) + 64u;
    }
    return int((s * 3u + 0u));
}

[[visible]] char2 linked_1_4(threadgroup ushort4 *p0, ulong3 p1, constant uint2 *p2, half p3, uint4 p4) {
    uint s = 30094u;
    s = s * 31u + uint(p0[0][0]);
    s = s * 31u + uint(p0[0][1]);
    s = s * 31u + uint(p0[0][2]);
    s = s * 31u + uint(p0[0][3]);
    s = s * 31u + uint(p0[1][0]);
    s = s * 31u + uint(p0[1][1]);
    s = s * 31u + uint(p0[1][2]);
    s = s * 31u + uint(p0[1][3]);
    s = s * 31u + uint(p1[0] ^ p1[0] >> 32);
    s = s * 31u + uint(p1[1] ^ p1[1] >> 32);
    s = s * 31u + uint(p1[2] ^ p1[2] >> 32);
    s = s * 31u + uint(p2[0][0]);
    s = s * 31u + uint(p2[0][1]);
    s = s * 31u + uint(p2[1][0]);
    s = s * 31u + uint(p2[1][1]);
    s = s * 31u + uint(int(p3));
    s = s * 31u + uint(p4[0]);
    s = s * 31u + uint(p4[1]);
    s = s * 31u + uint(p4[2]);
    s = s * 31u + uint(p4[3]);
    if ((s >> 26u & 1u) != 0) {
        s = s * 25u + (s >> 26u) + 11u;
    } else {
        s ^= 11u;
    }
    if ((s >> 28u & 1u) != 0) {
        s = s * 11u + (s >> 28u) + 10u;
    } else {
        s ^= 10u;
    }
    s = s * 37u + (s >> 9u) + 31u;
    return char2(char((s * 3u + 0u) >> 5u), char((s * 5u + 1u) >> 6u));
}

[[visible]] long2 linked_2_0(thread uint &p0);
[[visible]] void linked_2_1(half4 p0);
[[visible]] short linked_2_2(threadgroup half4 *p0, constant uint2 *p1);
[[visible]] float3 linked_2_3(thread short &p0, constant uint2 *p1);
[[visible]] void linked_2_4(thread float *p0);

[[visible]] long2 linked_2_0(thread uint &p0) {
    uint s = 13229u;
    s = s * 31u + uint(p0);
    if ((s >> 6u & 1u) != 0) {
        s = s * 87u + (s >> 6u) + 22u;
    } else {
        s ^= 22u;
    }
    for (uint k = 0; k < 4u; k++) {
        s = s * 41u + (s >> 23u) + 13u;
    }
    s = s * 21u + (s >> 30u) + 69u;
    p0 = uint((s * 3u + 0u));
    s = s * 31u + uint(p0);
    return long2(long(ulong((s * 3u + 0u)) << 32 | ulong((s * 3u + 0u) ^ 0x5a5a5a5au)), long(ulong((s * 5u + 1u)) << 32 | ulong((s * 5u + 1u) ^ 0x5a5a5a5au)));
}

[[visible]] void linked_2_1(half4 p0) {
    uint s = 28856u;
    s = s * 31u + uint(int(p0[0]));
    s = s * 31u + uint(int(p0[1]));
    s = s * 31u + uint(int(p0[2]));
    s = s * 31u + uint(int(p0[3]));
    if ((s >> 15u & 3u) == 0) {
        return;
    }
    for (uint k = 0; k < 2u; k++) {
        s = s * 73u + (s >> 24u) + 9u;
    }
}

[[visible]] short linked_2_2(threadgroup half4 *p0, constant uint2 *p1) {
    uint s = 32293u;
    s = s * 31u + uint(int(p0[0][0]));
    s = s * 31u + uint(int(p0[0][1]));
    s = s * 31u + uint(int(p0[0][2]));
    s = s * 31u + uint(int(p0[0][3]));
    s = s * 31u + uint(int(p0[1][0]));
    s = s * 31u + uint(int(p0[1][1]));
    s = s * 31u + uint(int(p0[1][2]));
    s = s * 31u + uint(int(p0[1][3]));
    s = s * 31u + uint(p1[0][0]);
    s = s * 31u + uint(p1[0][1]);
    s = s * 31u + uint(p1[1][0]);
    s = s * 31u + uint(p1[1][1]);
    for (uint k = 0; k < 2u; k++) {
        s = s * 13u + (s >> 15u) + 96u;
    }
    p0[s >> 12u & 1u] = half4(half(int((s * 3u + 0u) >> 5u & 1023u) - 512), half(int((s * 5u + 1u) >> 6u & 1023u) - 512), half(int((s * 7u + 2u) >> 7u & 1023u) - 512), half(int((s * 9u + 3u) >> 8u & 1023u) - 512));
    s = s * 31u + uint(int(p0[1][0]));
    s = s * 31u + uint(int(p0[1][1]));
    s = s * 31u + uint(int(p0[1][2]));
    s = s * 31u + uint(int(p0[1][3]));
    for (uint k = 0; k < 4u; k++) {
        s = s * 25u + (s >> 26u) + 40u;
    }
    if ((s >> 13u & 3u) == 0) {
        return short((s * 3u + 0u) >> 5u);
    }
    return short((s * 3u + 0u) >> 5u);
}

[[visible]] float3 linked_2_3(thread short &p0, constant uint2 *p1) {
    uint s = 33214u;
    s = s * 31u + uint(p0);
    s = s * 31u + uint(p1[0][0]);
    s = s * 31u + uint(p1[0][1]);
    s = s * 31u + uint(p1[1][0]);
    s = s * 31u + uint(p1[1][1]);
    p0 = short((s * 3u + 0u) >> 5u);
    s = s * 31u + uint(p0);
    s = s * 3u + (s >> 24u) + 37u;
    float v2_0[2];
    v2_0[0] = float(int(((s + 320u) * 3u + 0u) >> 5u & 1048575u) - 524288);
    v2_0[1] = float(int(((s + 321u) * 3u + 0u) >> 5u & 1048575u) - 524288);
    linked_2_4(v2_0);
    s = s * 31u + uint(int(v2_0[0]));
    s = s * 31u + uint(int(v2_0[1]));
    p0 = short((s * 3u + 0u) >> 5u);
    s = s * 31u + uint(p0);
    float v4_0[2];
    v4_0[0] = float(int(((s + 256u) * 3u + 0u) >> 5u & 1048575u) - 524288);
    v4_0[1] = float(int(((s + 257u) * 3u + 0u) >> 5u & 1048575u) - 524288);
    linked_2_4(v4_0);
    s = s * 31u + uint(int(v4_0[0]));
    s = s * 31u + uint(int(v4_0[1]));
    return float3(float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288), float(int((s * 5u + 1u) >> 6u & 1048575u) - 524288), float(int((s * 7u + 2u) >> 7u & 1048575u) - 524288));
}

[[visible]] void linked_2_4(thread float *p0) {
    uint s = 34960u;
    s = s * 31u + uint(int(p0[0]));
    s = s * 31u + uint(int(p0[1]));
    p0[s >> 14u & 1u] = float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288);
    s = s * 31u + uint(int(p0[1]));
    s = s * 39u + (s >> 20u) + 1u;
    for (uint k = 0; k < 3u; k++) {
        s = s * 17u + (s >> 7u) + 5u;
    }
    p0[s >> 3u & 1u] = float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288);
    s = s * 31u + uint(int(p0[1]));
}

[[visible]] short3 linked_3_0(threadgroup half4 *p0, thread float &p1);
[[visible]] float2 linked_3_1(device float4 *p0, half p1);
[[visible]] float3 linked_3_2(char3 p0, float p1);
[[visible]] void linked_3_3(half2 p0, half p1, long p2, thread ulong2 &p3, float p4);

[[visible]] short3 linked_3_0(threadgroup half4 *p0, thread float &p1) {
    uint s = 56743u;
    s = s * 31u + uint(int(p0[0][0]));
    s = s * 31u + uint(int(p0[0][1]));
    s = s * 31u + uint(int(p0[0][2]));
    s = s * 31u + uint(int(p0[0][3]));
    s = s * 31u + uint(int(p0[1][0]));
    s = s * 31u + uint(int(p0[1][1]));
    s = s * 31u + uint(int(p0[1][2]));
    s = s * 31u + uint(int(p0[1][3]));
    s = s * 31u + uint(int(p1));
    for (uint k = 0; k < 5u; k++) {
        s = s * 59u + (s >> 20u) + 16u;
    }
    if ((s >> 6u & 3u) == 0) {
        return short3(short((s * 3u + 0u) >> 5u), short((s * 5u + 1u) >> 6u), short((s * 7u + 2u) >> 7u));
    }
    p1 = float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288);
    s = s * 31u + uint(int(p1));
    p0[s >> 12u & 1u] = half4(half(int((s * 3u + 0u) >> 5u & 1023u) - 512), half(int((s * 5u + 1u) >> 6u & 1023u) - 512), half(int((s * 7u + 2u) >> 7u & 1023u) - 512), half(int((s * 9u + 3u) >> 8u & 1023u) - 512));
    s = s * 31u + uint(int(p0[0][0]));
    s = s * 31u + uint(int(p0[0][1]));
    s = s * 31u + uint(int(p0[0][2]));
    s = s * 31u + uint(int(p0[0][3]));
    if ((s >> 19u & 3u) == 0) {
        return short3(short((s * 3u + 0u) >> 5u), short((s * 5u + 1u) >> 6u), short((s * 7u + 2u) >> 7u));
    }
    return short3(short((s * 3u + 0u) >> 5u), short((s * 5u + 1u) >> 6u), short((s * 7u + 2u) >> 7u));
}

[[visible]] float2 linked_3_1(device float4 *p0, half p1) {
    uint s = 20418u;
    s = s * 31u + uint(int(p0[0][0]));
    s = s * 31u + uint(int(p0[0][1]));
    s = s * 31u + uint(int(p0[0][2]));
    s = s * 31u + uint(int(p0[0][3]));
    s = s * 31u + uint(int(p0[1][0]));
    s = s * 31u + uint(int(p0[1][1]));
    s = s * 31u + uint(int(p0[1][2]));
    s = s * 31u + uint(int(p0[1][3]));
    s = s * 31u + uint(int(p1));
    p0[s >> 18u & 1u] = float4(float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288), float(int((s * 5u + 1u) >> 6u & 1048575u) - 524288), float(int((s * 7u + 2u) >> 7u & 1048575u) - 524288), float(int((s * 9u + 3u) >> 8u & 1048575u) - 524288));
    s = s * 31u + uint(int(p0[0][0]));
    s = s * 31u + uint(int(p0[0][1]));
    s = s * 31u + uint(int(p0[0][2]));
    s = s * 31u + uint(int(p0[0][3]));
    ulong2 v1_3[1];
    v1_3[0] = ulong2(ulong(ulong(((s + 393u) * 3u + 0u)) << 32 | ulong(((s + 393u) * 3u + 0u) ^ 0x5a5a5a5au)), ulong(ulong(((s + 393u) * 5u + 1u)) << 32 | ulong(((s + 393u) * 5u + 1u) ^ 0x5a5a5a5au)));
    linked_3_3(half2(half(int(((s + 734u) * 3u + 0u) >> 5u & 1023u) - 512), half(int(((s + 734u) * 5u + 1u) >> 6u & 1023u) - 512)), half(int(((s + 652u) * 3u + 0u) >> 5u & 1023u) - 512), long(ulong(((s + 356u) * 3u + 0u)) << 32 | ulong(((s + 356u) * 3u + 0u) ^ 0x5a5a5a5au)), v1_3[0], float(int(((s + 527u) * 3u + 0u) >> 5u & 1048575u) - 524288));
    s = s * 31u + uint(v1_3[0][0] ^ v1_3[0][0] >> 32);
    s = s * 31u + uint(v1_3[0][1] ^ v1_3[0][1] >> 32);
    if ((s >> 17u & 1u) != 0) {
        s = s * 95u + (s >> 17u) + 5u;
    } else {
        s ^= 5u;
    }
    p0[s >> 8u & 1u] = float4(float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288), float(int((s * 5u + 1u) >> 6u & 1048575u) - 524288), float(int((s * 7u + 2u) >> 7u & 1048575u) - 524288), float(int((s * 9u + 3u) >> 8u & 1048575u) - 524288));
    s = s * 31u + uint(int(p0[0][0]));
    s = s * 31u + uint(int(p0[0][1]));
    s = s * 31u + uint(int(p0[0][2]));
    s = s * 31u + uint(int(p0[0][3]));
    return float2(float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288), float(int((s * 5u + 1u) >> 6u & 1048575u) - 524288));
}

[[visible]] float3 linked_3_2(char3 p0, float p1) {
    uint s = 28766u;
    s = s * 31u + uint(p0[0]);
    s = s * 31u + uint(p0[1]);
    s = s * 31u + uint(p0[2]);
    s = s * 31u + uint(int(p1));
    if ((s >> 6u & 1u) != 0) {
        s = s * 85u + (s >> 6u) + 47u;
    } else {
        s ^= 47u;
    }
    for (uint k = 0; k < 4u; k++) {
        s = s * 91u + (s >> 28u) + 38u;
    }
    return float3(float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288), float(int((s * 5u + 1u) >> 6u & 1048575u) - 524288), float(int((s * 7u + 2u) >> 7u & 1048575u) - 524288));
}

[[visible]] void linked_3_3(half2 p0, half p1, long p2, thread ulong2 &p3, float p4) {
    uint s = 16400u;
    s = s * 31u + uint(int(p0[0]));
    s = s * 31u + uint(int(p0[1]));
    s = s * 31u + uint(int(p1));
    s = s * 31u + uint(ulong(p2) ^ ulong(p2) >> 32);
    s = s * 31u + uint(p3[0] ^ p3[0] >> 32);
    s = s * 31u + uint(p3[1] ^ p3[1] >> 32);
    s = s * 31u + uint(int(p4));
    p3 = ulong2(ulong(ulong((s * 3u + 0u)) << 32 | ulong((s * 3u + 0u) ^ 0x5a5a5a5au)), ulong(ulong((s * 5u + 1u)) << 32 | ulong((s * 5u + 1u) ^ 0x5a5a5a5au)));
    s = s * 31u + uint(p3[0] ^ p3[0] >> 32);
    s = s * 31u + uint(p3[1] ^ p3[1] >> 32);
    if ((s >> 16u & 1u) != 0) {
        s = s * 13u + (s >> 16u) + 29u;
    } else {
        s ^= 29u;
    }
    if ((s >> 29u & 1u) != 0) {
        s = s * 43u + (s >> 29u) + 64u;
    } else {
        s ^= 64u;
    }
}

[[visible]] char linked_4_0(int p0, thread long &p1, float4 p2, ulong3 p3, thread uchar *p4);
[[visible]] void linked_4_1(ulong p0, thread half4 *p1, texture2d<ushort> p2, device short4 *p3, bool p4);
[[visible]] ulong linked_4_2(float p0, threadgroup float3 *p1, bool p2);
[[visible]] bool linked_4_3(thread float *p0);

[[visible]] char linked_4_0(int p0, thread long &p1, float4 p2, ulong3 p3, thread uchar *p4) {
    uint s = 9815u;
    s = s * 31u + uint(p0);
    s = s * 31u + uint(ulong(p1) ^ ulong(p1) >> 32);
    s = s * 31u + uint(int(p2[0]));
    s = s * 31u + uint(int(p2[1]));
    s = s * 31u + uint(int(p2[2]));
    s = s * 31u + uint(int(p2[3]));
    s = s * 31u + uint(p3[0] ^ p3[0] >> 32);
    s = s * 31u + uint(p3[1] ^ p3[1] >> 32);
    s = s * 31u + uint(p3[2] ^ p3[2] >> 32);
    s = s * 31u + uint(p4[0]);
    s = s * 31u + uint(p4[1]);
    float v0_0[2];
    v0_0[0] = float(int(((s + 172u) * 3u + 0u) >> 5u & 1048575u) - 524288);
    v0_0[1] = float(int(((s + 173u) * 3u + 0u) >> 5u & 1048575u) - 524288);
    bool r0 = linked_4_3(v0_0);
    s = s * 31u + uint(r0);
    s = s * 31u + uint(int(v0_0[0]));
    s = s * 31u + uint(int(v0_0[1]));
    p4[s >> 11u & 1u] = uchar((s * 3u + 0u) >> 5u);
    s = s * 31u + uint(p4[0]);
    p4[s >> 5u & 1u] = uchar((s * 3u + 0u) >> 5u);
    s = s * 31u + uint(p4[1]);
    p4[s >> 22u & 1u] = uchar((s * 3u + 0u) >> 5u);
    s = s * 31u + uint(p4[0]);
    return char((s * 3u + 0u) >> 5u);
}

[[visible]] void linked_4_1(ulong p0, thread half4 *p1, texture2d<ushort> p2, device short4 *p3, bool p4) {
    uint s = 20458u;
    s = s * 31u + uint(p0 ^ p0 >> 32);
    s = s * 31u + uint(int(p1[0][0]));
    s = s * 31u + uint(int(p1[0][1]));
    s = s * 31u + uint(int(p1[0][2]));
    s = s * 31u + uint(int(p1[0][3]));
    s = s * 31u + uint(int(p1[1][0]));
    s = s * 31u + uint(int(p1[1][1]));
    s = s * 31u + uint(int(p1[1][2]));
    s = s * 31u + uint(int(p1[1][3]));
    s = s * 31u + p2.read(uint2(s & 15u, s >> 4 & 3u)).x;
    s = s * 31u + uint(p3[0][0]);
    s = s * 31u + uint(p3[0][1]);
    s = s * 31u + uint(p3[0][2]);
    s = s * 31u + uint(p3[0][3]);
    s = s * 31u + uint(p3[1][0]);
    s = s * 31u + uint(p3[1][1]);
    s = s * 31u + uint(p3[1][2]);
    s = s * 31u + uint(p3[1][3]);
    s = s * 31u + uint(p4);
    p1[s >> 2u & 1u] = half4(half(int((s * 3u + 0u) >> 5u & 1023u) - 512), half(int((s * 5u + 1u) >> 6u & 1023u) - 512), half(int((s * 7u + 2u) >> 7u & 1023u) - 512), half(int((s * 9u + 3u) >> 8u & 1023u) - 512));
    s = s * 31u + uint(int(p1[0][0]));
    s = s * 31u + uint(int(p1[0][1]));
    s = s * 31u + uint(int(p1[0][2]));
    s = s * 31u + uint(int(p1[0][3]));
    p3[s >> 22u & 1u] = short4(short((s * 3u + 0u) >> 5u), short((s * 5u + 1u) >> 6u), short((s * 7u + 2u) >> 7u), short((s * 9u + 3u) >> 8u));
    s = s * 31u + uint(p3[1][0]);
    s = s * 31u + uint(p3[1][1]);
    s = s * 31u + uint(p3[1][2]);
    s = s * 31u + uint(p3[1][3]);
    float v2_0[2];
    v2_0[0] = float(int(((s + 155u) * 3u + 0u) >> 5u & 1048575u) - 524288);
    v2_0[1] = float(int(((s + 156u) * 3u + 0u) >> 5u & 1048575u) - 524288);
    bool r2 = linked_4_3(v2_0);
    s = s * 31u + uint(r2);
    s = s * 31u + uint(int(v2_0[0]));
    s = s * 31u + uint(int(v2_0[1]));
    float v3_0[2];
    v3_0[0] = float(int(((s + 496u) * 3u + 0u) >> 5u & 1048575u) - 524288);
    v3_0[1] = float(int(((s + 497u) * 3u + 0u) >> 5u & 1048575u) - 524288);
    bool r3 = linked_4_3(v3_0);
    s = s * 31u + uint(r3);
    s = s * 31u + uint(int(v3_0[0]));
    s = s * 31u + uint(int(v3_0[1]));
    for (uint k = 0; k < 2u; k++) {
        s = s * 67u + (s >> 9u) + 5u;
    }
}

[[visible]] ulong linked_4_2(float p0, threadgroup float3 *p1, bool p2) {
    uint s = 507u;
    s = s * 31u + uint(int(p0));
    s = s * 31u + uint(int(p1[0][0]));
    s = s * 31u + uint(int(p1[0][1]));
    s = s * 31u + uint(int(p1[0][2]));
    s = s * 31u + uint(int(p1[1][0]));
    s = s * 31u + uint(int(p1[1][1]));
    s = s * 31u + uint(int(p1[1][2]));
    s = s * 31u + uint(p2);
    float v0_0[2];
    v0_0[0] = float(int(((s + 945u) * 3u + 0u) >> 5u & 1048575u) - 524288);
    v0_0[1] = float(int(((s + 946u) * 3u + 0u) >> 5u & 1048575u) - 524288);
    bool r0 = linked_4_3(v0_0);
    s = s * 31u + uint(r0);
    s = s * 31u + uint(int(v0_0[0]));
    s = s * 31u + uint(int(v0_0[1]));
    float v1_0[2];
    v1_0[0] = float(int(((s + 959u) * 3u + 0u) >> 5u & 1048575u) - 524288);
    v1_0[1] = float(int(((s + 960u) * 3u + 0u) >> 5u & 1048575u) - 524288);
    bool r1 = linked_4_3(v1_0);
    s = s * 31u + uint(r1);
    s = s * 31u + uint(int(v1_0[0]));
    s = s * 31u + uint(int(v1_0[1]));
    p1[s >> 14u & 1u] = float3(float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288), float(int((s * 5u + 1u) >> 6u & 1048575u) - 524288), float(int((s * 7u + 2u) >> 7u & 1048575u) - 524288));
    s = s * 31u + uint(int(p1[0][0]));
    s = s * 31u + uint(int(p1[0][1]));
    s = s * 31u + uint(int(p1[0][2]));
    p1[s >> 21u & 1u] = float3(float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288), float(int((s * 5u + 1u) >> 6u & 1048575u) - 524288), float(int((s * 7u + 2u) >> 7u & 1048575u) - 524288));
    s = s * 31u + uint(int(p1[1][0]));
    s = s * 31u + uint(int(p1[1][1]));
    s = s * 31u + uint(int(p1[1][2]));
    return ulong(ulong((s * 3u + 0u)) << 32 | ulong((s * 3u + 0u) ^ 0x5a5a5a5au));
}

[[visible]] bool linked_4_3(thread float *p0) {
    uint s = 17903u;
    s = s * 31u + uint(int(p0[0]));
    s = s * 31u + uint(int(p0[1]));
    for (uint k = 0; k < 4u; k++) {
        s = s * 75u + (s >> 14u) + 39u;
    }
    for (uint k = 0; k < 5u; k++) {
        s = s * 3u + (s >> 15u) + 15u;
    }
    return (((s * 3u + 0u) >> 5u & 1u) != 0);
}

[[visible]] uchar3 linked_5_0(uint p0, half3 p1);
[[visible]] uint linked_5_1(thread half &p0, thread float *p1, ulong p2);
[[visible]] char2 linked_5_2(long2 p0, threadgroup ushort3 *p1, uchar2 p2, float p3, thread uchar &p4);

[[visible]] uchar3 linked_5_0(uint p0, half3 p1) {
    uint s = 20980u;
    s = s * 31u + uint(p0);
    s = s * 31u + uint(int(p1[0]));
    s = s * 31u + uint(int(p1[1]));
    s = s * 31u + uint(int(p1[2]));
    s = s * 51u + (s >> 29u) + 18u;
    for (uint k = 0; k < 4u; k++) {
        s = s * 19u + (s >> 15u) + 10u;
    }
    s = s * 71u + (s >> 17u) + 7u;
    return uchar3(uchar((s * 3u + 0u) >> 5u), uchar((s * 5u + 1u) >> 6u), uchar((s * 7u + 2u) >> 7u));
}

[[visible]] uint linked_5_1(thread half &p0, thread float *p1, ulong p2) {
    uint s = 30371u;
    s = s * 31u + uint(int(p0));
    s = s * 31u + uint(int(p1[0]));
    s = s * 31u + uint(int(p1[1]));
    s = s * 31u + uint(p2 ^ p2 >> 32);
    p1[s >> 17u & 1u] = float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288);
    s = s * 31u + uint(int(p1[1]));
    if ((s >> 17u & 3u) == 0) {
        return uint((s * 3u + 0u));
    }
    p1[s >> 15u & 1u] = float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288);
    s = s * 31u + uint(int(p1[0]));
    return uint((s * 3u + 0u));
}

[[visible]] char2 linked_5_2(long2 p0, threadgroup ushort3 *p1, uchar2 p2, float p3, thread uchar &p4) {
    uint s = 24479u;
    s = s * 31u + uint(ulong(p0[0]) ^ ulong(p0[0]) >> 32);
    s = s * 31u + uint(ulong(p0[1]) ^ ulong(p0[1]) >> 32);
    s = s * 31u + uint(p1[0][0]);
    s = s * 31u + uint(p1[0][1]);
    s = s * 31u + uint(p1[0][2]);
    s = s * 31u + uint(p1[1][0]);
    s = s * 31u + uint(p1[1][1]);
    s = s * 31u + uint(p1[1][2]);
    s = s * 31u + uint(p2[0]);
    s = s * 31u + uint(p2[1]);
    s = s * 31u + uint(int(p3));
    s = s * 31u + uint(p4);
    if ((s >> 7u & 1u) != 0) {
        s = s * 5u + (s >> 7u) + 96u;
    } else {
        s ^= 96u;
    }
    if ((s >> 29u & 1u) != 0) {
        s = s * 69u + (s >> 29u) + 92u;
    } else {
        s ^= 92u;
    }
    return char2(char((s * 3u + 0u) >> 5u), char((s * 5u + 1u) >> 6u));
}

[[visible]] float4 linked_6_0(bool p0);
[[visible]] ushort linked_6_1(constant uint2 *p0);
[[visible]] void linked_6_2(bool p0);
[[visible]] short linked_6_3(thread long &p0, thread uchar4 &p1);

[[visible]] float4 linked_6_0(bool p0) {
    uint s = 3967u;
    s = s * 31u + uint(p0);
    s = s * 49u + (s >> 17u) + 49u;
    for (uint k = 0; k < 2u; k++) {
        s = s * 47u + (s >> 19u) + 16u;
    }
    for (uint k = 0; k < 5u; k++) {
        s = s * 85u + (s >> 11u) + 68u;
    }
    for (uint k = 0; k < 2u; k++) {
        s = s * 47u + (s >> 11u) + 34u;
    }
    return float4(float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288), float(int((s * 5u + 1u) >> 6u & 1048575u) - 524288), float(int((s * 7u + 2u) >> 7u & 1048575u) - 524288), float(int((s * 9u + 3u) >> 8u & 1048575u) - 524288));
}

[[visible]] ushort linked_6_1(constant uint2 *p0) {
    uint s = 49831u;
    s = s * 31u + uint(p0[0][0]);
    s = s * 31u + uint(p0[0][1]);
    s = s * 31u + uint(p0[1][0]);
    s = s * 31u + uint(p0[1][1]);
    s = s * 57u + (s >> 17u) + 31u;
    for (uint k = 0; k < 5u; k++) {
        s = s * 67u + (s >> 29u) + 50u;
    }
    return ushort((s * 3u + 0u) >> 5u);
}

[[visible]] void linked_6_2(bool p0) {
    uint s = 61494u;
    s = s * 31u + uint(p0);
    for (uint k = 0; k < 2u; k++) {
        s = s * 7u + (s >> 18u) + 16u;
    }
    long v1_0[1];
    v1_0[0] = long(ulong(((s + 916u) * 3u + 0u)) << 32 | ulong(((s + 916u) * 3u + 0u) ^ 0x5a5a5a5au));
    uchar4 v1_1[1];
    v1_1[0] = uchar4(uchar(((s + 404u) * 3u + 0u) >> 5u), uchar(((s + 404u) * 5u + 1u) >> 6u), uchar(((s + 404u) * 7u + 2u) >> 7u), uchar(((s + 404u) * 9u + 3u) >> 8u));
    short r1 = linked_6_3(v1_0[0], v1_1[0]);
    s = s * 31u + uint(r1);
    s = s * 31u + uint(ulong(v1_0[0]) ^ ulong(v1_0[0]) >> 32);
    s = s * 31u + uint(v1_1[0][0]);
    s = s * 31u + uint(v1_1[0][1]);
    s = s * 31u + uint(v1_1[0][2]);
    s = s * 31u + uint(v1_1[0][3]);
    long v2_0[1];
    v2_0[0] = long(ulong(((s + 754u) * 3u + 0u)) << 32 | ulong(((s + 754u) * 3u + 0u) ^ 0x5a5a5a5au));
    uchar4 v2_1[1];
    v2_1[0] = uchar4(uchar(((s + 537u) * 3u + 0u) >> 5u), uchar(((s + 537u) * 5u + 1u) >> 6u), uchar(((s + 537u) * 7u + 2u) >> 7u), uchar(((s + 537u) * 9u + 3u) >> 8u));
    short r2 = linked_6_3(v2_0[0], v2_1[0]);
    s = s * 31u + uint(r2);
    s = s * 31u + uint(ulong(v2_0[0]) ^ ulong(v2_0[0]) >> 32);
    s = s * 31u + uint(v2_1[0][0]);
    s = s * 31u + uint(v2_1[0][1]);
    s = s * 31u + uint(v2_1[0][2]);
    s = s * 31u + uint(v2_1[0][3]);
    s = s * 35u + (s >> 3u) + 41u;
}

[[visible]] short linked_6_3(thread long &p0, thread uchar4 &p1) {
    uint s = 22973u;
    s = s * 31u + uint(ulong(p0) ^ ulong(p0) >> 32);
    s = s * 31u + uint(p1[0]);
    s = s * 31u + uint(p1[1]);
    s = s * 31u + uint(p1[2]);
    s = s * 31u + uint(p1[3]);
    p0 = long(ulong((s * 3u + 0u)) << 32 | ulong((s * 3u + 0u) ^ 0x5a5a5a5au));
    s = s * 31u + uint(ulong(p0) ^ ulong(p0) >> 32);
    s = s * 93u + (s >> 14u) + 68u;
    p0 = long(ulong((s * 3u + 0u)) << 32 | ulong((s * 3u + 0u) ^ 0x5a5a5a5au));
    s = s * 31u + uint(ulong(p0) ^ ulong(p0) >> 32);
    s = s * 9u + (s >> 28u) + 26u;
    return short((s * 3u + 0u) >> 5u);
}

[[visible]] int linked_7_0(bool p0);
[[visible]] uchar3 linked_7_1(device half3 *p0, threadgroup bool *p1);

[[visible]] int linked_7_0(bool p0) {
    uint s = 8752u;
    s = s * 31u + uint(p0);
    s = s * 85u + (s >> 17u) + 22u;
    if ((s >> 23u & 1u) != 0) {
        s = s * 49u + (s >> 23u) + 62u;
    } else {
        s ^= 62u;
    }
    return int((s * 3u + 0u));
}

[[visible]] uchar3 linked_7_1(device half3 *p0, threadgroup bool *p1) {
    uint s = 21993u;
    s = s * 31u + uint(int(p0[0][0]));
    s = s * 31u + uint(int(p0[0][1]));
    s = s * 31u + uint(int(p0[0][2]));
    s = s * 31u + uint(int(p0[1][0]));
    s = s * 31u + uint(int(p0[1][1]));
    s = s * 31u + uint(int(p0[1][2]));
    s = s * 31u + uint(p1[0]);
    s = s * 31u + uint(p1[1]);
    for (uint k = 0; k < 3u; k++) {
        s = s * 89u + (s >> 19u) + 28u;
    }
    s = s * 55u + (s >> 20u) + 93u;
    return uchar3(uchar((s * 3u + 0u) >> 5u), uchar((s * 5u + 1u) >> 6u), uchar((s * 7u + 2u) >> 7u));
}

[[visible]] ulong linked_8_0(threadgroup uint *p0, device half3 *p1, long3 p2);
[[visible]] float linked_8_1(float p0, threadgroup float4 *p1, float p2);
[[visible]] float4 linked_8_2(device int3 *p0, short p1, uint p2, texture2d<ushort> p3);

[[visible]] ulong linked_8_0(threadgroup uint *p0, device half3 *p1, long3 p2) {
    uint s = 22554u;
    s = s * 31u + uint(p0[0]);
    s = s * 31u + uint(p0[1]);
    s = s * 31u + uint(int(p1[0][0]));
    s = s * 31u + uint(int(p1[0][1]));
    s = s * 31u + uint(int(p1[0][2]));
    s = s * 31u + uint(int(p1[1][0]));
    s = s * 31u + uint(int(p1[1][1]));
    s = s * 31u + uint(int(p1[1][2]));
    s = s * 31u + uint(ulong(p2[0]) ^ ulong(p2[0]) >> 32);
    s = s * 31u + uint(ulong(p2[1]) ^ ulong(p2[1]) >> 32);
    s = s * 31u + uint(ulong(p2[2]) ^ ulong(p2[2]) >> 32);
    p0[s >> 18u & 1u] = uint((s * 3u + 0u));
    s = s * 31u + uint(p0[1]);
    p1[s >> 16u & 1u] = half3(half(int((s * 3u + 0u) >> 5u & 1023u) - 512), half(int((s * 5u + 1u) >> 6u & 1023u) - 512), half(int((s * 7u + 2u) >> 7u & 1023u) - 512));
    s = s * 31u + uint(int(p1[1][0]));
    s = s * 31u + uint(int(p1[1][1]));
    s = s * 31u + uint(int(p1[1][2]));
    p1[s >> 13u & 1u] = half3(half(int((s * 3u + 0u) >> 5u & 1023u) - 512), half(int((s * 5u + 1u) >> 6u & 1023u) - 512), half(int((s * 7u + 2u) >> 7u & 1023u) - 512));
    s = s * 31u + uint(int(p1[1][0]));
    s = s * 31u + uint(int(p1[1][1]));
    s = s * 31u + uint(int(p1[1][2]));
    s = s * 93u + (s >> 13u) + 62u;
    return ulong(ulong((s * 3u + 0u)) << 32 | ulong((s * 3u + 0u) ^ 0x5a5a5a5au));
}

[[visible]] float linked_8_1(float p0, threadgroup float4 *p1, float p2) {
    uint s = 40338u;
    s = s * 31u + uint(int(p0));
    s = s * 31u + uint(int(p1[0][0]));
    s = s * 31u + uint(int(p1[0][1]));
    s = s * 31u + uint(int(p1[0][2]));
    s = s * 31u + uint(int(p1[0][3]));
    s = s * 31u + uint(int(p1[1][0]));
    s = s * 31u + uint(int(p1[1][1]));
    s = s * 31u + uint(int(p1[1][2]));
    s = s * 31u + uint(int(p1[1][3]));
    s = s * 31u + uint(int(p2));
    p1[s >> 16u & 1u] = float4(float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288), float(int((s * 5u + 1u) >> 6u & 1048575u) - 524288), float(int((s * 7u + 2u) >> 7u & 1048575u) - 524288), float(int((s * 9u + 3u) >> 8u & 1048575u) - 524288));
    s = s * 31u + uint(int(p1[1][0]));
    s = s * 31u + uint(int(p1[1][1]));
    s = s * 31u + uint(int(p1[1][2]));
    s = s * 31u + uint(int(p1[1][3]));
    if ((s >> 21u & 1u) != 0) {
        s = s * 23u + (s >> 21u) + 32u;
    } else {
        s ^= 32u;
    }
    p1[s >> 11u & 1u] = float4(float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288), float(int((s * 5u + 1u) >> 6u & 1048575u) - 524288), float(int((s * 7u + 2u) >> 7u & 1048575u) - 524288), float(int((s * 9u + 3u) >> 8u & 1048575u) - 524288));
    s = s * 31u + uint(int(p1[1][0]));
    s = s * 31u + uint(int(p1[1][1]));
    s = s * 31u + uint(int(p1[1][2]));
    s = s * 31u + uint(int(p1[1][3]));
    p1[s >> 21u & 1u] = float4(float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288), float(int((s * 5u + 1u) >> 6u & 1048575u) - 524288), float(int((s * 7u + 2u) >> 7u & 1048575u) - 524288), float(int((s * 9u + 3u) >> 8u & 1048575u) - 524288));
    s = s * 31u + uint(int(p1[0][0]));
    s = s * 31u + uint(int(p1[0][1]));
    s = s * 31u + uint(int(p1[0][2]));
    s = s * 31u + uint(int(p1[0][3]));
    s = s * 3u + (s >> 9u) + 49u;
    return float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288);
}

[[visible]] float4 linked_8_2(device int3 *p0, short p1, uint p2, texture2d<ushort> p3) {
    uint s = 55783u;
    s = s * 31u + uint(p0[0][0]);
    s = s * 31u + uint(p0[0][1]);
    s = s * 31u + uint(p0[0][2]);
    s = s * 31u + uint(p0[1][0]);
    s = s * 31u + uint(p0[1][1]);
    s = s * 31u + uint(p0[1][2]);
    s = s * 31u + uint(p1);
    s = s * 31u + uint(p2);
    s = s * 31u + p3.read(uint2(s & 15u, s >> 4 & 3u)).x;
    p0[s >> 0u & 1u] = int3(int((s * 3u + 0u)), int((s * 5u + 1u)), int((s * 7u + 2u)));
    s = s * 31u + uint(p0[0][0]);
    s = s * 31u + uint(p0[0][1]);
    s = s * 31u + uint(p0[0][2]);
    p0[s >> 17u & 1u] = int3(int((s * 3u + 0u)), int((s * 5u + 1u)), int((s * 7u + 2u)));
    s = s * 31u + uint(p0[0][0]);
    s = s * 31u + uint(p0[0][1]);
    s = s * 31u + uint(p0[0][2]);
    return float4(float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288), float(int((s * 5u + 1u) >> 6u & 1048575u) - 524288), float(int((s * 7u + 2u) >> 7u & 1048575u) - 524288), float(int((s * 9u + 3u) >> 8u & 1048575u) - 524288));
}

[[visible]] long4 linked_9_0(bool p0);
[[visible]] float linked_9_1(ushort2 p0);

[[visible]] long4 linked_9_0(bool p0) {
    uint s = 6248u;
    s = s * 31u + uint(p0);
    for (uint k = 0; k < 4u; k++) {
        s = s * 17u + (s >> 15u) + 85u;
    }
    float r1 = linked_9_1(ushort2(ushort(((s + 926u) * 3u + 0u) >> 5u), ushort(((s + 926u) * 5u + 1u) >> 6u)));
    s = s * 31u + uint(int(r1));
    s = s * 79u + (s >> 4u) + 61u;
    return long4(long(ulong((s * 3u + 0u)) << 32 | ulong((s * 3u + 0u) ^ 0x5a5a5a5au)), long(ulong((s * 5u + 1u)) << 32 | ulong((s * 5u + 1u) ^ 0x5a5a5a5au)), long(ulong((s * 7u + 2u)) << 32 | ulong((s * 7u + 2u) ^ 0x5a5a5a5au)), long(ulong((s * 9u + 3u)) << 32 | ulong((s * 9u + 3u) ^ 0x5a5a5a5au)));
}

[[visible]] float linked_9_1(ushort2 p0) {
    uint s = 392u;
    s = s * 31u + uint(p0[0]);
    s = s * 31u + uint(p0[1]);
    if ((s >> 7u & 1u) != 0) {
        s = s * 9u + (s >> 7u) + 70u;
    } else {
        s ^= 70u;
    }
    s = s * 85u + (s >> 24u) + 13u;
    return float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288);
}

[[visible]] float linked_10_0(threadgroup uint4 *p0);
[[visible]] bool linked_10_1(half3 p0, half4 p1, texture2d<ushort> p2, uint4 p3);
[[visible]] ulong linked_10_2(half2 p0, threadgroup float4 *p1, uint3 p2, uint2 p3, float p4);

[[visible]] float linked_10_0(threadgroup uint4 *p0) {
    uint s = 44705u;
    s = s * 31u + uint(p0[0][0]);
    s = s * 31u + uint(p0[0][1]);
    s = s * 31u + uint(p0[0][2]);
    s = s * 31u + uint(p0[0][3]);
    s = s * 31u + uint(p0[1][0]);
    s = s * 31u + uint(p0[1][1]);
    s = s * 31u + uint(p0[1][2]);
    s = s * 31u + uint(p0[1][3]);
    for (uint k = 0; k < 4u; k++) {
        s = s * 5u + (s >> 11u) + 15u;
    }
    s = s * 35u + (s >> 5u) + 98u;
    p0[s >> 2u & 1u] = uint4(uint((s * 3u + 0u)), uint((s * 5u + 1u)), uint((s * 7u + 2u)), uint((s * 9u + 3u)));
    s = s * 31u + uint(p0[0][0]);
    s = s * 31u + uint(p0[0][1]);
    s = s * 31u + uint(p0[0][2]);
    s = s * 31u + uint(p0[0][3]);
    p0[s >> 7u & 1u] = uint4(uint((s * 3u + 0u)), uint((s * 5u + 1u)), uint((s * 7u + 2u)), uint((s * 9u + 3u)));
    s = s * 31u + uint(p0[1][0]);
    s = s * 31u + uint(p0[1][1]);
    s = s * 31u + uint(p0[1][2]);
    s = s * 31u + uint(p0[1][3]);
    return float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288);
}

[[visible]] bool linked_10_1(half3 p0, half4 p1, texture2d<ushort> p2, uint4 p3) {
    uint s = 27942u;
    s = s * 31u + uint(int(p0[0]));
    s = s * 31u + uint(int(p0[1]));
    s = s * 31u + uint(int(p0[2]));
    s = s * 31u + uint(int(p1[0]));
    s = s * 31u + uint(int(p1[1]));
    s = s * 31u + uint(int(p1[2]));
    s = s * 31u + uint(int(p1[3]));
    s = s * 31u + p2.read(uint2(s & 15u, s >> 4 & 3u)).x;
    s = s * 31u + uint(p3[0]);
    s = s * 31u + uint(p3[1]);
    s = s * 31u + uint(p3[2]);
    s = s * 31u + uint(p3[3]);
    for (uint k = 0; k < 3u; k++) {
        s = s * 45u + (s >> 5u) + 15u;
    }
    s = s * 13u + (s >> 18u) + 81u;
    if ((s >> 19u & 1u) != 0) {
        s = s * 17u + (s >> 19u) + 28u;
    } else {
        s ^= 28u;
    }
    if ((s >> 14u & 1u) != 0) {
        s = s * 87u + (s >> 14u) + 39u;
    } else {
        s ^= 39u;
    }
    return (((s * 3u + 0u) >> 5u & 1u) != 0);
}

[[visible]] ulong linked_10_2(half2 p0, threadgroup float4 *p1, uint3 p2, uint2 p3, float p4) {
    uint s = 33595u;
    s = s * 31u + uint(int(p0[0]));
    s = s * 31u + uint(int(p0[1]));
    s = s * 31u + uint(int(p1[0][0]));
    s = s * 31u + uint(int(p1[0][1]));
    s = s * 31u + uint(int(p1[0][2]));
    s = s * 31u + uint(int(p1[0][3]));
    s = s * 31u + uint(int(p1[1][0]));
    s = s * 31u + uint(int(p1[1][1]));
    s = s * 31u + uint(int(p1[1][2]));
    s = s * 31u + uint(int(p1[1][3]));
    s = s * 31u + uint(p2[0]);
    s = s * 31u + uint(p2[1]);
    s = s * 31u + uint(p2[2]);
    s = s * 31u + uint(p3[0]);
    s = s * 31u + uint(p3[1]);
    s = s * 31u + uint(int(p4));
    p1[s >> 17u & 1u] = float4(float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288), float(int((s * 5u + 1u) >> 6u & 1048575u) - 524288), float(int((s * 7u + 2u) >> 7u & 1048575u) - 524288), float(int((s * 9u + 3u) >> 8u & 1048575u) - 524288));
    s = s * 31u + uint(int(p1[0][0]));
    s = s * 31u + uint(int(p1[0][1]));
    s = s * 31u + uint(int(p1[0][2]));
    s = s * 31u + uint(int(p1[0][3]));
    p1[s >> 8u & 1u] = float4(float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288), float(int((s * 5u + 1u) >> 6u & 1048575u) - 524288), float(int((s * 7u + 2u) >> 7u & 1048575u) - 524288), float(int((s * 9u + 3u) >> 8u & 1048575u) - 524288));
    s = s * 31u + uint(int(p1[1][0]));
    s = s * 31u + uint(int(p1[1][1]));
    s = s * 31u + uint(int(p1[1][2]));
    s = s * 31u + uint(int(p1[1][3]));
    p1[s >> 15u & 1u] = float4(float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288), float(int((s * 5u + 1u) >> 6u & 1048575u) - 524288), float(int((s * 7u + 2u) >> 7u & 1048575u) - 524288), float(int((s * 9u + 3u) >> 8u & 1048575u) - 524288));
    s = s * 31u + uint(int(p1[0][0]));
    s = s * 31u + uint(int(p1[0][1]));
    s = s * 31u + uint(int(p1[0][2]));
    s = s * 31u + uint(int(p1[0][3]));
    return ulong(ulong((s * 3u + 0u)) << 32 | ulong((s * 3u + 0u) ^ 0x5a5a5a5au));
}

[[visible]] int3 linked_11_0(int2 p0, uchar4 p1, thread uint2 *p2, texture2d<ushort> p3);
[[visible]] float linked_11_1(short3 p0, uint p1);
[[visible]] char2 linked_11_2(thread char &p0);

[[visible]] int3 linked_11_0(int2 p0, uchar4 p1, thread uint2 *p2, texture2d<ushort> p3) {
    uint s = 55348u;
    s = s * 31u + uint(p0[0]);
    s = s * 31u + uint(p0[1]);
    s = s * 31u + uint(p1[0]);
    s = s * 31u + uint(p1[1]);
    s = s * 31u + uint(p1[2]);
    s = s * 31u + uint(p1[3]);
    s = s * 31u + uint(p2[0][0]);
    s = s * 31u + uint(p2[0][1]);
    s = s * 31u + uint(p2[1][0]);
    s = s * 31u + uint(p2[1][1]);
    s = s * 31u + p3.read(uint2(s & 15u, s >> 4 & 3u)).x;
    p2[s >> 12u & 1u] = uint2(uint((s * 3u + 0u)), uint((s * 5u + 1u)));
    s = s * 31u + uint(p2[1][0]);
    s = s * 31u + uint(p2[1][1]);
    s = s * 63u + (s >> 21u) + 4u;
    s = s * 77u + (s >> 17u) + 17u;
    char v3_0[1];
    v3_0[0] = char(((s + 801u) * 3u + 0u) >> 5u);
    char2 r3 = linked_11_2(v3_0[0]);
    s = s * 31u + uint(r3[0]);
    s = s * 31u + uint(r3[1]);
    s = s * 31u + uint(v3_0[0]);
    return int3(int((s * 3u + 0u)), int((s * 5u + 1u)), int((s * 7u + 2u)));
}

[[visible]] float linked_11_1(short3 p0, uint p1) {
    uint s = 16524u;
    s = s * 31u + uint(p0[0]);
    s = s * 31u + uint(p0[1]);
    s = s * 31u + uint(p0[2]);
    s = s * 31u + uint(p1);
    if ((s >> 21u & 1u) != 0) {
        s = s * 49u + (s >> 21u) + 8u;
    } else {
        s ^= 8u;
    }
    char v1_0[1];
    v1_0[0] = char(((s + 633u) * 3u + 0u) >> 5u);
    char2 r1 = linked_11_2(v1_0[0]);
    s = s * 31u + uint(r1[0]);
    s = s * 31u + uint(r1[1]);
    s = s * 31u + uint(v1_0[0]);
    for (uint k = 0; k < 2u; k++) {
        s = s * 89u + (s >> 5u) + 16u;
    }
    if ((s >> 27u & 1u) != 0) {
        s = s * 29u + (s >> 27u) + 61u;
    } else {
        s ^= 61u;
    }
    for (uint k = 0; k < 5u; k++) {
        s = s * 23u + (s >> 28u) + 19u;
    }
    return float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288);
}

[[visible]] char2 linked_11_2(thread char &p0) {
    uint s = 46184u;
    s = s * 31u + uint(p0);
    p0 = char((s * 3u + 0u) >> 5u);
    s = s * 31u + uint(p0);
    p0 = char((s * 3u + 0u) >> 5u);
    s = s * 31u + uint(p0);
    p0 = char((s * 3u + 0u) >> 5u);
    s = s * 31u + uint(p0);
    return char2(char((s * 3u + 0u) >> 5u), char((s * 5u + 1u) >> 6u));
}

[[visible]] ulong4 linked_12_0(device short *p0, char4 p1, float3 p2, thread uint2 &p3);
[[visible]] ulong linked_12_1(float p0, thread bool &p1, texture2d<ushort> p2);

[[visible]] ulong4 linked_12_0(device short *p0, char4 p1, float3 p2, thread uint2 &p3) {
    uint s = 63999u;
    s = s * 31u + uint(p0[0]);
    s = s * 31u + uint(p0[1]);
    s = s * 31u + uint(p1[0]);
    s = s * 31u + uint(p1[1]);
    s = s * 31u + uint(p1[2]);
    s = s * 31u + uint(p1[3]);
    s = s * 31u + uint(int(p2[0]));
    s = s * 31u + uint(int(p2[1]));
    s = s * 31u + uint(int(p2[2]));
    s = s * 31u + uint(p3[0]);
    s = s * 31u + uint(p3[1]);
    s = s * 3u + (s >> 14u) + 48u;
    if ((s >> 15u & 1u) != 0) {
        s = s * 11u + (s >> 15u) + 23u;
    } else {
        s ^= 23u;
    }
    for (uint k = 0; k < 2u; k++) {
        s = s * 21u + (s >> 17u) + 19u;
    }
    p0[s >> 14u & 1u] = short((s * 3u + 0u) >> 5u);
    s = s * 31u + uint(p0[1]);
    return ulong4(ulong(ulong((s * 3u + 0u)) << 32 | ulong((s * 3u + 0u) ^ 0x5a5a5a5au)), ulong(ulong((s * 5u + 1u)) << 32 | ulong((s * 5u + 1u) ^ 0x5a5a5a5au)), ulong(ulong((s * 7u + 2u)) << 32 | ulong((s * 7u + 2u) ^ 0x5a5a5a5au)), ulong(ulong((s * 9u + 3u)) << 32 | ulong((s * 9u + 3u) ^ 0x5a5a5a5au)));
}

[[visible]] ulong linked_12_1(float p0, thread bool &p1, texture2d<ushort> p2) {
    uint s = 44726u;
    s = s * 31u + uint(int(p0));
    s = s * 31u + uint(p1);
    s = s * 31u + p2.read(uint2(s & 15u, s >> 4 & 3u)).x;
    if ((s >> 23u & 3u) == 0) {
        return ulong(ulong((s * 3u + 0u)) << 32 | ulong((s * 3u + 0u) ^ 0x5a5a5a5au));
    }
    s = s * 9u + (s >> 22u) + 43u;
    s = s * 71u + (s >> 21u) + 82u;
    p1 = (((s * 3u + 0u) >> 5u & 1u) != 0);
    s = s * 31u + uint(p1);
    s = s * 51u + (s >> 27u) + 80u;
    return ulong(ulong((s * 3u + 0u)) << 32 | ulong((s * 3u + 0u) ^ 0x5a5a5a5au));
}

[[visible]] float4 linked_13_0(thread long3 &p0, ushort4 p1, uint p2, constant uint *p3, half p4);
[[visible]] void linked_13_1(int3 p0);
[[visible]] void linked_13_2(half p0, ulong p1);

[[visible]] float4 linked_13_0(thread long3 &p0, ushort4 p1, uint p2, constant uint *p3, half p4) {
    uint s = 47254u;
    s = s * 31u + uint(ulong(p0[0]) ^ ulong(p0[0]) >> 32);
    s = s * 31u + uint(ulong(p0[1]) ^ ulong(p0[1]) >> 32);
    s = s * 31u + uint(ulong(p0[2]) ^ ulong(p0[2]) >> 32);
    s = s * 31u + uint(p1[0]);
    s = s * 31u + uint(p1[1]);
    s = s * 31u + uint(p1[2]);
    s = s * 31u + uint(p1[3]);
    s = s * 31u + uint(p2);
    s = s * 31u + uint(p3[0]);
    s = s * 31u + uint(p3[1]);
    s = s * 31u + uint(int(p4));
    for (uint k = 0; k < 5u; k++) {
        s = s * 35u + (s >> 12u) + 32u;
    }
    p0 = long3(long(ulong((s * 3u + 0u)) << 32 | ulong((s * 3u + 0u) ^ 0x5a5a5a5au)), long(ulong((s * 5u + 1u)) << 32 | ulong((s * 5u + 1u) ^ 0x5a5a5a5au)), long(ulong((s * 7u + 2u)) << 32 | ulong((s * 7u + 2u) ^ 0x5a5a5a5au)));
    s = s * 31u + uint(ulong(p0[0]) ^ ulong(p0[0]) >> 32);
    s = s * 31u + uint(ulong(p0[1]) ^ ulong(p0[1]) >> 32);
    s = s * 31u + uint(ulong(p0[2]) ^ ulong(p0[2]) >> 32);
    for (uint k = 0; k < 3u; k++) {
        s = s * 31u + (s >> 3u) + 25u;
    }
    linked_13_2(half(int(((s + 733u) * 3u + 0u) >> 5u & 1023u) - 512), ulong(ulong(((s + 892u) * 3u + 0u)) << 32 | ulong(((s + 892u) * 3u + 0u) ^ 0x5a5a5a5au)));
    return float4(float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288), float(int((s * 5u + 1u) >> 6u & 1048575u) - 524288), float(int((s * 7u + 2u) >> 7u & 1048575u) - 524288), float(int((s * 9u + 3u) >> 8u & 1048575u) - 524288));
}

[[visible]] void linked_13_1(int3 p0) {
    uint s = 31351u;
    s = s * 31u + uint(p0[0]);
    s = s * 31u + uint(p0[1]);
    s = s * 31u + uint(p0[2]);
    for (uint k = 0; k < 5u; k++) {
        s = s * 61u + (s >> 24u) + 35u;
    }
    if ((s >> 23u & 1u) != 0) {
        s = s * 19u + (s >> 23u) + 71u;
    } else {
        s ^= 71u;
    }
}

[[visible]] void linked_13_2(half p0, ulong p1) {
    uint s = 24935u;
    s = s * 31u + uint(int(p0));
    s = s * 31u + uint(p1 ^ p1 >> 32);
    if ((s >> 15u & 3u) == 0) {
        return;
    }
    s = s * 75u + (s >> 2u) + 82u;
}

[[visible]] uint linked_14_0(long2 p0, half p1);
[[visible]] half4 linked_14_1(device ulong *p0);

[[visible]] uint linked_14_0(long2 p0, half p1) {
    uint s = 13505u;
    s = s * 31u + uint(ulong(p0[0]) ^ ulong(p0[0]) >> 32);
    s = s * 31u + uint(ulong(p0[1]) ^ ulong(p0[1]) >> 32);
    s = s * 31u + uint(int(p1));
    for (uint k = 0; k < 4u; k++) {
        s = s * 81u + (s >> 2u) + 7u;
    }
    s = s * 83u + (s >> 4u) + 13u;
    if ((s >> 26u & 3u) == 0) {
        return uint((s * 3u + 0u));
    }
    if ((s >> 19u & 3u) == 0) {
        return uint((s * 3u + 0u));
    }
    return uint((s * 3u + 0u));
}

[[visible]] half4 linked_14_1(device ulong *p0) {
    uint s = 9721u;
    s = s * 31u + uint(p0[0] ^ p0[0] >> 32);
    s = s * 31u + uint(p0[1] ^ p0[1] >> 32);
    p0[s >> 9u & 1u] = ulong(ulong((s * 3u + 0u)) << 32 | ulong((s * 3u + 0u) ^ 0x5a5a5a5au));
    s = s * 31u + uint(p0[0] ^ p0[0] >> 32);
    p0[s >> 23u & 1u] = ulong(ulong((s * 3u + 0u)) << 32 | ulong((s * 3u + 0u) ^ 0x5a5a5a5au));
    s = s * 31u + uint(p0[0] ^ p0[0] >> 32);
    if ((s >> 12u & 3u) == 0) {
        return half4(half(int((s * 3u + 0u) >> 5u & 1023u) - 512), half(int((s * 5u + 1u) >> 6u & 1023u) - 512), half(int((s * 7u + 2u) >> 7u & 1023u) - 512), half(int((s * 9u + 3u) >> 8u & 1023u) - 512));
    }
    return half4(half(int((s * 3u + 0u) >> 5u & 1023u) - 512), half(int((s * 5u + 1u) >> 6u & 1023u) - 512), half(int((s * 7u + 2u) >> 7u & 1023u) - 512), half(int((s * 9u + 3u) >> 8u & 1023u) - 512));
}

[[visible]] uint4 linked_15_0(int p0, uint3 p1);
[[visible]] void linked_15_1(uint2 p0, texture2d<ushort> p1, half p2);
[[visible]] half3 linked_15_2(uchar3 p0);
[[visible]] half4 linked_15_3(float p0, char4 p1, threadgroup uint3 *p2, texture2d<ushort> p3, ushort3 p4);
[[visible]] uint3 linked_15_4(half p0, bool p1, bool p2, thread float3 &p3);

[[visible]] uint4 linked_15_0(int p0, uint3 p1) {
    uint s = 9846u;
    s = s * 31u + uint(p0);
    s = s * 31u + uint(p1[0]);
    s = s * 31u + uint(p1[1]);
    s = s * 31u + uint(p1[2]);
    for (uint k = 0; k < 5u; k++) {
        s = s * 69u + (s >> 2u) + 17u;
    }
    if ((s >> 11u & 1u) != 0) {
        s = s * 7u + (s >> 11u) + 3u;
    } else {
        s ^= 3u;
    }
    if ((s >> 19u & 1u) != 0) {
        s = s * 7u + (s >> 19u) + 90u;
    } else {
        s ^= 90u;
    }
    s = s * 31u + (s >> 19u) + 14u;
    return uint4(uint((s * 3u + 0u)), uint((s * 5u + 1u)), uint((s * 7u + 2u)), uint((s * 9u + 3u)));
}

[[visible]] void linked_15_1(uint2 p0, texture2d<ushort> p1, half p2) {
    uint s = 41576u;
    s = s * 31u + uint(p0[0]);
    s = s * 31u + uint(p0[1]);
    s = s * 31u + p1.read(uint2(s & 15u, s >> 4 & 3u)).x;
    s = s * 31u + uint(int(p2));
    for (uint k = 0; k < 2u; k++) {
        s = s * 35u + (s >> 12u) + 77u;
    }
    if ((s >> 25u & 1u) != 0) {
        s = s * 33u + (s >> 25u) + 33u;
    } else {
        s ^= 33u;
    }
    float3 v2_3[1];
    v2_3[0] = float3(float(int(((s + 85u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 85u) * 5u + 1u) >> 6u & 1048575u) - 524288), float(int(((s + 85u) * 7u + 2u) >> 7u & 1048575u) - 524288));
    uint3 r2 = linked_15_4(half(int(((s + 587u) * 3u + 0u) >> 5u & 1023u) - 512), ((((s + 804u) * 3u + 0u) >> 5u & 1u) != 0), ((((s + 633u) * 3u + 0u) >> 5u & 1u) != 0), v2_3[0]);
    s = s * 31u + uint(r2[0]);
    s = s * 31u + uint(r2[1]);
    s = s * 31u + uint(r2[2]);
    s = s * 31u + uint(int(v2_3[0][0]));
    s = s * 31u + uint(int(v2_3[0][1]));
    s = s * 31u + uint(int(v2_3[0][2]));
    if ((s >> 14u & 1u) != 0) {
        s = s * 23u + (s >> 14u) + 34u;
    } else {
        s ^= 34u;
    }
    for (uint k = 0; k < 4u; k++) {
        s = s * 73u + (s >> 21u) + 92u;
    }
}

[[visible]] half3 linked_15_2(uchar3 p0) {
    uint s = 8633u;
    s = s * 31u + uint(p0[0]);
    s = s * 31u + uint(p0[1]);
    s = s * 31u + uint(p0[2]);
    for (uint k = 0; k < 2u; k++) {
        s = s * 69u + (s >> 19u) + 3u;
    }
    if ((s >> 4u & 1u) != 0) {
        s = s * 69u + (s >> 4u) + 1u;
    } else {
        s ^= 1u;
    }
    for (uint k = 0; k < 4u; k++) {
        s = s * 73u + (s >> 21u) + 4u;
    }
    for (uint k = 0; k < 5u; k++) {
        s = s * 83u + (s >> 28u) + 10u;
    }
    return half3(half(int((s * 3u + 0u) >> 5u & 1023u) - 512), half(int((s * 5u + 1u) >> 6u & 1023u) - 512), half(int((s * 7u + 2u) >> 7u & 1023u) - 512));
}

[[visible]] half4 linked_15_3(float p0, char4 p1, threadgroup uint3 *p2, texture2d<ushort> p3, ushort3 p4) {
    uint s = 51943u;
    s = s * 31u + uint(int(p0));
    s = s * 31u + uint(p1[0]);
    s = s * 31u + uint(p1[1]);
    s = s * 31u + uint(p1[2]);
    s = s * 31u + uint(p1[3]);
    s = s * 31u + uint(p2[0][0]);
    s = s * 31u + uint(p2[0][1]);
    s = s * 31u + uint(p2[0][2]);
    s = s * 31u + uint(p2[1][0]);
    s = s * 31u + uint(p2[1][1]);
    s = s * 31u + uint(p2[1][2]);
    s = s * 31u + p3.read(uint2(s & 15u, s >> 4 & 3u)).x;
    s = s * 31u + uint(p4[0]);
    s = s * 31u + uint(p4[1]);
    s = s * 31u + uint(p4[2]);
    p2[s >> 12u & 1u] = uint3(uint((s * 3u + 0u)), uint((s * 5u + 1u)), uint((s * 7u + 2u)));
    s = s * 31u + uint(p2[1][0]);
    s = s * 31u + uint(p2[1][1]);
    s = s * 31u + uint(p2[1][2]);
    p2[s >> 1u & 1u] = uint3(uint((s * 3u + 0u)), uint((s * 5u + 1u)), uint((s * 7u + 2u)));
    s = s * 31u + uint(p2[1][0]);
    s = s * 31u + uint(p2[1][1]);
    s = s * 31u + uint(p2[1][2]);
    return half4(half(int((s * 3u + 0u) >> 5u & 1023u) - 512), half(int((s * 5u + 1u) >> 6u & 1023u) - 512), half(int((s * 7u + 2u) >> 7u & 1023u) - 512), half(int((s * 9u + 3u) >> 8u & 1023u) - 512));
}

[[visible]] uint3 linked_15_4(half p0, bool p1, bool p2, thread float3 &p3) {
    uint s = 35648u;
    s = s * 31u + uint(int(p0));
    s = s * 31u + uint(p1);
    s = s * 31u + uint(p2);
    s = s * 31u + uint(int(p3[0]));
    s = s * 31u + uint(int(p3[1]));
    s = s * 31u + uint(int(p3[2]));
    if ((s >> 18u & 1u) != 0) {
        s = s * 19u + (s >> 18u) + 23u;
    } else {
        s ^= 23u;
    }
    s = s * 65u + (s >> 13u) + 27u;
    if ((s >> 6u & 3u) == 0) {
        return uint3(uint((s * 3u + 0u)), uint((s * 5u + 1u)), uint((s * 7u + 2u)));
    }
    if ((s >> 28u & 1u) != 0) {
        s = s * 97u + (s >> 28u) + 5u;
    } else {
        s ^= 5u;
    }
    s = s * 25u + (s >> 17u) + 76u;
    return uint3(uint((s * 3u + 0u)), uint((s * 5u + 1u)), uint((s * 7u + 2u)));
}

[[visible]] void linked_16_0(int4 p0);
[[visible]] char4 linked_16_1(half3 p0, thread float *p1, uint2 p2, threadgroup long3 *p3, float p4);
[[visible]] ulong3 linked_16_2(bool p0, short2 p1, thread half &p2);
[[visible]] float linked_16_3(texture2d<ushort> p0, uint2 p1);

[[visible]] void linked_16_0(int4 p0) {
    uint s = 38573u;
    s = s * 31u + uint(p0[0]);
    s = s * 31u + uint(p0[1]);
    s = s * 31u + uint(p0[2]);
    s = s * 31u + uint(p0[3]);
    s = s * 5u + (s >> 23u) + 82u;
    half v1_2[1];
    v1_2[0] = half(int(((s + 387u) * 3u + 0u) >> 5u & 1023u) - 512);
    ulong3 r1 = linked_16_2(((((s + 309u) * 3u + 0u) >> 5u & 1u) != 0), short2(short(((s + 300u) * 3u + 0u) >> 5u), short(((s + 300u) * 5u + 1u) >> 6u)), v1_2[0]);
    s = s * 31u + uint(r1[0] ^ r1[0] >> 32);
    s = s * 31u + uint(r1[1] ^ r1[1] >> 32);
    s = s * 31u + uint(r1[2] ^ r1[2] >> 32);
    s = s * 31u + uint(int(v1_2[0]));
    if ((s >> 7u & 1u) != 0) {
        s = s * 61u + (s >> 7u) + 9u;
    } else {
        s ^= 9u;
    }
    if ((s >> 22u & 3u) == 0) {
        return;
    }
    if ((s >> 8u & 1u) != 0) {
        s = s * 33u + (s >> 8u) + 80u;
    } else {
        s ^= 80u;
    }
}

[[visible]] char4 linked_16_1(half3 p0, thread float *p1, uint2 p2, threadgroup long3 *p3, float p4) {
    uint s = 18983u;
    s = s * 31u + uint(int(p0[0]));
    s = s * 31u + uint(int(p0[1]));
    s = s * 31u + uint(int(p0[2]));
    s = s * 31u + uint(int(p1[0]));
    s = s * 31u + uint(int(p1[1]));
    s = s * 31u + uint(p2[0]);
    s = s * 31u + uint(p2[1]);
    s = s * 31u + uint(ulong(p3[0][0]) ^ ulong(p3[0][0]) >> 32);
    s = s * 31u + uint(ulong(p3[0][1]) ^ ulong(p3[0][1]) >> 32);
    s = s * 31u + uint(ulong(p3[0][2]) ^ ulong(p3[0][2]) >> 32);
    s = s * 31u + uint(ulong(p3[1][0]) ^ ulong(p3[1][0]) >> 32);
    s = s * 31u + uint(ulong(p3[1][1]) ^ ulong(p3[1][1]) >> 32);
    s = s * 31u + uint(ulong(p3[1][2]) ^ ulong(p3[1][2]) >> 32);
    s = s * 31u + uint(int(p4));
    p1[s >> 20u & 1u] = float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288);
    s = s * 31u + uint(int(p1[0]));
    p1[s >> 8u & 1u] = float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288);
    s = s * 31u + uint(int(p1[0]));
    p3[s >> 0u & 1u] = long3(long(ulong((s * 3u + 0u)) << 32 | ulong((s * 3u + 0u) ^ 0x5a5a5a5au)), long(ulong((s * 5u + 1u)) << 32 | ulong((s * 5u + 1u) ^ 0x5a5a5a5au)), long(ulong((s * 7u + 2u)) << 32 | ulong((s * 7u + 2u) ^ 0x5a5a5a5au)));
    s = s * 31u + uint(ulong(p3[1][0]) ^ ulong(p3[1][0]) >> 32);
    s = s * 31u + uint(ulong(p3[1][1]) ^ ulong(p3[1][1]) >> 32);
    s = s * 31u + uint(ulong(p3[1][2]) ^ ulong(p3[1][2]) >> 32);
    p3[s >> 18u & 1u] = long3(long(ulong((s * 3u + 0u)) << 32 | ulong((s * 3u + 0u) ^ 0x5a5a5a5au)), long(ulong((s * 5u + 1u)) << 32 | ulong((s * 5u + 1u) ^ 0x5a5a5a5au)), long(ulong((s * 7u + 2u)) << 32 | ulong((s * 7u + 2u) ^ 0x5a5a5a5au)));
    s = s * 31u + uint(ulong(p3[0][0]) ^ ulong(p3[0][0]) >> 32);
    s = s * 31u + uint(ulong(p3[0][1]) ^ ulong(p3[0][1]) >> 32);
    s = s * 31u + uint(ulong(p3[0][2]) ^ ulong(p3[0][2]) >> 32);
    if ((s >> 25u & 3u) == 0) {
        return char4(char((s * 3u + 0u) >> 5u), char((s * 5u + 1u) >> 6u), char((s * 7u + 2u) >> 7u), char((s * 9u + 3u) >> 8u));
    }
    return char4(char((s * 3u + 0u) >> 5u), char((s * 5u + 1u) >> 6u), char((s * 7u + 2u) >> 7u), char((s * 9u + 3u) >> 8u));
}

[[visible]] ulong3 linked_16_2(bool p0, short2 p1, thread half &p2) {
    uint s = 3036u;
    s = s * 31u + uint(p0);
    s = s * 31u + uint(p1[0]);
    s = s * 31u + uint(p1[1]);
    s = s * 31u + uint(int(p2));
    s = s * 87u + (s >> 19u) + 80u;
    p2 = half(int((s * 3u + 0u) >> 5u & 1023u) - 512);
    s = s * 31u + uint(int(p2));
    if ((s >> 25u & 3u) == 0) {
        return ulong3(ulong(ulong((s * 3u + 0u)) << 32 | ulong((s * 3u + 0u) ^ 0x5a5a5a5au)), ulong(ulong((s * 5u + 1u)) << 32 | ulong((s * 5u + 1u) ^ 0x5a5a5a5au)), ulong(ulong((s * 7u + 2u)) << 32 | ulong((s * 7u + 2u) ^ 0x5a5a5a5au)));
    }
    for (uint k = 0; k < 5u; k++) {
        s = s * 79u + (s >> 22u) + 72u;
    }
    if ((s >> 27u & 1u) != 0) {
        s = s * 63u + (s >> 27u) + 21u;
    } else {
        s ^= 21u;
    }
    return ulong3(ulong(ulong((s * 3u + 0u)) << 32 | ulong((s * 3u + 0u) ^ 0x5a5a5a5au)), ulong(ulong((s * 5u + 1u)) << 32 | ulong((s * 5u + 1u) ^ 0x5a5a5a5au)), ulong(ulong((s * 7u + 2u)) << 32 | ulong((s * 7u + 2u) ^ 0x5a5a5a5au)));
}

[[visible]] float linked_16_3(texture2d<ushort> p0, uint2 p1) {
    uint s = 30158u;
    s = s * 31u + p0.read(uint2(s & 15u, s >> 4 & 3u)).x;
    s = s * 31u + uint(p1[0]);
    s = s * 31u + uint(p1[1]);
    s = s * 7u + (s >> 7u) + 67u;
    for (uint k = 0; k < 4u; k++) {
        s = s * 33u + (s >> 17u) + 62u;
    }
    return float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288);
}

[[visible]] char linked_17_0(uint3 p0, uchar3 p1);
[[visible]] uint3 linked_17_1(uint p0, device float *p1);
[[visible]] long linked_17_2(float p0, uchar p1, float p2, ushort p3, texture2d<ushort> p4);
[[visible]] half4 linked_17_3(char2 p0, thread bool *p1, uint3 p2, uint2 p3, thread long &p4);

[[visible]] char linked_17_0(uint3 p0, uchar3 p1) {
    uint s = 47758u;
    s = s * 31u + uint(p0[0]);
    s = s * 31u + uint(p0[1]);
    s = s * 31u + uint(p0[2]);
    s = s * 31u + uint(p1[0]);
    s = s * 31u + uint(p1[1]);
    s = s * 31u + uint(p1[2]);
    for (uint k = 0; k < 4u; k++) {
        s = s * 63u + (s >> 1u) + 65u;
    }
    for (uint k = 0; k < 3u; k++) {
        s = s * 23u + (s >> 19u) + 38u;
    }
    bool v2_1[2];
    v2_1[0] = ((((s + 468u) * 3u + 0u) >> 5u & 1u) != 0);
    v2_1[1] = ((((s + 469u) * 3u + 0u) >> 5u & 1u) != 0);
    long v2_4[1];
    v2_4[0] = long(ulong(((s + 155u) * 3u + 0u)) << 32 | ulong(((s + 155u) * 3u + 0u) ^ 0x5a5a5a5au));
    half4 r2 = linked_17_3(char2(char(((s + 170u) * 3u + 0u) >> 5u), char(((s + 170u) * 5u + 1u) >> 6u)), v2_1, uint3(uint(((s + 660u) * 3u + 0u)), uint(((s + 660u) * 5u + 1u)), uint(((s + 660u) * 7u + 2u))), uint2(uint(((s + 642u) * 3u + 0u)), uint(((s + 642u) * 5u + 1u))), v2_4[0]);
    s = s * 31u + uint(int(r2[0]));
    s = s * 31u + uint(int(r2[1]));
    s = s * 31u + uint(int(r2[2]));
    s = s * 31u + uint(int(r2[3]));
    s = s * 31u + uint(v2_1[0]);
    s = s * 31u + uint(v2_1[1]);
    s = s * 31u + uint(ulong(v2_4[0]) ^ ulong(v2_4[0]) >> 32);
    s = s * 13u + (s >> 9u) + 78u;
    return char((s * 3u + 0u) >> 5u);
}

[[visible]] uint3 linked_17_1(uint p0, device float *p1) {
    uint s = 33046u;
    s = s * 31u + uint(p0);
    s = s * 31u + uint(int(p1[0]));
    s = s * 31u + uint(int(p1[1]));
    if ((s >> 26u & 3u) == 0) {
        return uint3(uint((s * 3u + 0u)), uint((s * 5u + 1u)), uint((s * 7u + 2u)));
    }
    if ((s >> 7u & 1u) != 0) {
        s = s * 35u + (s >> 7u) + 97u;
    } else {
        s ^= 97u;
    }
    p1[s >> 14u & 1u] = float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288);
    s = s * 31u + uint(int(p1[1]));
    p1[s >> 13u & 1u] = float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288);
    s = s * 31u + uint(int(p1[0]));
    bool v4_1[2];
    v4_1[0] = ((((s + 182u) * 3u + 0u) >> 5u & 1u) != 0);
    v4_1[1] = ((((s + 183u) * 3u + 0u) >> 5u & 1u) != 0);
    long v4_4[1];
    v4_4[0] = long(ulong(((s + 116u) * 3u + 0u)) << 32 | ulong(((s + 116u) * 3u + 0u) ^ 0x5a5a5a5au));
    half4 r4 = linked_17_3(char2(char(((s + 932u) * 3u + 0u) >> 5u), char(((s + 932u) * 5u + 1u) >> 6u)), v4_1, uint3(uint(((s + 619u) * 3u + 0u)), uint(((s + 619u) * 5u + 1u)), uint(((s + 619u) * 7u + 2u))), uint2(uint(((s + 664u) * 3u + 0u)), uint(((s + 664u) * 5u + 1u))), v4_4[0]);
    s = s * 31u + uint(int(r4[0]));
    s = s * 31u + uint(int(r4[1]));
    s = s * 31u + uint(int(r4[2]));
    s = s * 31u + uint(int(r4[3]));
    s = s * 31u + uint(v4_1[0]);
    s = s * 31u + uint(v4_1[1]);
    s = s * 31u + uint(ulong(v4_4[0]) ^ ulong(v4_4[0]) >> 32);
    return uint3(uint((s * 3u + 0u)), uint((s * 5u + 1u)), uint((s * 7u + 2u)));
}

[[visible]] long linked_17_2(float p0, uchar p1, float p2, ushort p3, texture2d<ushort> p4) {
    uint s = 42819u;
    s = s * 31u + uint(int(p0));
    s = s * 31u + uint(p1);
    s = s * 31u + uint(int(p2));
    s = s * 31u + uint(p3);
    s = s * 31u + p4.read(uint2(s & 15u, s >> 4 & 3u)).x;
    s = s * 75u + (s >> 17u) + 23u;
    s = s * 31u + (s >> 10u) + 22u;
    for (uint k = 0; k < 5u; k++) {
        s = s * 95u + (s >> 3u) + 18u;
    }
    s = s * 7u + (s >> 10u) + 95u;
    if ((s >> 7u & 1u) != 0) {
        s = s * 13u + (s >> 7u) + 56u;
    } else {
        s ^= 56u;
    }
    return long(ulong((s * 3u + 0u)) << 32 | ulong((s * 3u + 0u) ^ 0x5a5a5a5au));
}

[[visible]] half4 linked_17_3(char2 p0, thread bool *p1, uint3 p2, uint2 p3, thread long &p4) {
    uint s = 34691u;
    s = s * 31u + uint(p0[0]);
    s = s * 31u + uint(p0[1]);
    s = s * 31u + uint(p1[0]);
    s = s * 31u + uint(p1[1]);
    s = s * 31u + uint(p2[0]);
    s = s * 31u + uint(p2[1]);
    s = s * 31u + uint(p2[2]);
    s = s * 31u + uint(p3[0]);
    s = s * 31u + uint(p3[1]);
    s = s * 31u + uint(ulong(p4) ^ ulong(p4) >> 32);
    p1[s >> 1u & 1u] = (((s * 3u + 0u) >> 5u & 1u) != 0);
    s = s * 31u + uint(p1[0]);
    if ((s >> 5u & 1u) != 0) {
        s = s * 67u + (s >> 5u) + 20u;
    } else {
        s ^= 20u;
    }
    s = s * 29u + (s >> 22u) + 0u;
    p1[s >> 2u & 1u] = (((s * 3u + 0u) >> 5u & 1u) != 0);
    s = s * 31u + uint(p1[0]);
    s = s * 71u + (s >> 11u) + 43u;
    return half4(half(int((s * 3u + 0u) >> 5u & 1023u) - 512), half(int((s * 5u + 1u) >> 6u & 1023u) - 512), half(int((s * 7u + 2u) >> 7u & 1023u) - 512), half(int((s * 9u + 3u) >> 8u & 1023u) - 512));
}

[[visible]] uchar4 linked_18_0(ushort p0, uchar p1);
[[visible]] char3 linked_18_1(float p0, float4 p1);

[[visible]] uchar4 linked_18_0(ushort p0, uchar p1) {
    uint s = 56639u;
    s = s * 31u + uint(p0);
    s = s * 31u + uint(p1);
    char3 r0 = linked_18_1(float(int(((s + 187u) * 3u + 0u) >> 5u & 1048575u) - 524288), float4(float(int(((s + 524u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 524u) * 5u + 1u) >> 6u & 1048575u) - 524288), float(int(((s + 524u) * 7u + 2u) >> 7u & 1048575u) - 524288), float(int(((s + 524u) * 9u + 3u) >> 8u & 1048575u) - 524288)));
    s = s * 31u + uint(r0[0]);
    s = s * 31u + uint(r0[1]);
    s = s * 31u + uint(r0[2]);
    s = s * 57u + (s >> 9u) + 9u;
    if ((s >> 27u & 3u) == 0) {
        return uchar4(uchar((s * 3u + 0u) >> 5u), uchar((s * 5u + 1u) >> 6u), uchar((s * 7u + 2u) >> 7u), uchar((s * 9u + 3u) >> 8u));
    }
    s = s * 29u + (s >> 6u) + 2u;
    s = s * 9u + (s >> 3u) + 46u;
    return uchar4(uchar((s * 3u + 0u) >> 5u), uchar((s * 5u + 1u) >> 6u), uchar((s * 7u + 2u) >> 7u), uchar((s * 9u + 3u) >> 8u));
}

[[visible]] char3 linked_18_1(float p0, float4 p1) {
    uint s = 49090u;
    s = s * 31u + uint(int(p0));
    s = s * 31u + uint(int(p1[0]));
    s = s * 31u + uint(int(p1[1]));
    s = s * 31u + uint(int(p1[2]));
    s = s * 31u + uint(int(p1[3]));
    s = s * 51u + (s >> 9u) + 4u;
    s = s * 41u + (s >> 19u) + 41u;
    if ((s >> 14u & 3u) == 0) {
        return char3(char((s * 3u + 0u) >> 5u), char((s * 5u + 1u) >> 6u), char((s * 7u + 2u) >> 7u));
    }
    s = s * 39u + (s >> 19u) + 89u;
    return char3(char((s * 3u + 0u) >> 5u), char((s * 5u + 1u) >> 6u), char((s * 7u + 2u) >> 7u));
}

[[visible]] uint4 linked_19_0(thread uchar &p0, ulong2 p1);
[[visible]] float linked_19_1(long2 p0, constant uint *p1);

[[visible]] uint4 linked_19_0(thread uchar &p0, ulong2 p1) {
    uint s = 64769u;
    s = s * 31u + uint(p0);
    s = s * 31u + uint(p1[0] ^ p1[0] >> 32);
    s = s * 31u + uint(p1[1] ^ p1[1] >> 32);
    p0 = uchar((s * 3u + 0u) >> 5u);
    s = s * 31u + uint(p0);
    p0 = uchar((s * 3u + 0u) >> 5u);
    s = s * 31u + uint(p0);
    if ((s >> 28u & 1u) != 0) {
        s = s * 75u + (s >> 28u) + 89u;
    } else {
        s ^= 89u;
    }
    p0 = uchar((s * 3u + 0u) >> 5u);
    s = s * 31u + uint(p0);
    return uint4(uint((s * 3u + 0u)), uint((s * 5u + 1u)), uint((s * 7u + 2u)), uint((s * 9u + 3u)));
}

[[visible]] float linked_19_1(long2 p0, constant uint *p1) {
    uint s = 40837u;
    s = s * 31u + uint(ulong(p0[0]) ^ ulong(p0[0]) >> 32);
    s = s * 31u + uint(ulong(p0[1]) ^ ulong(p0[1]) >> 32);
    s = s * 31u + uint(p1[0]);
    s = s * 31u + uint(p1[1]);
    for (uint k = 0; k < 2u; k++) {
        s = s * 45u + (s >> 28u) + 53u;
    }
    s = s * 87u + (s >> 28u) + 82u;
    s = s * 43u + (s >> 11u) + 28u;
    for (uint k = 0; k < 4u; k++) {
        s = s * 65u + (s >> 1u) + 53u;
    }
    return float(int((s * 3u + 0u) >> 5u & 1048575u) - 524288);
}
