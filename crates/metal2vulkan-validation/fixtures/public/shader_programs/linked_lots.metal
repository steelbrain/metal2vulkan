// metal-std: metal4.0
//
// Owned fixture: kernels that link visible functions, drawn by lot by
// scripts/drawn-programs/linked_functions.py. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

[[visible]] float4 linked_0_1(uint p0, texture2d<ushort> p1, bool p2, device half *p3);
[[visible]] uchar2 linked_0_2(constant uint *p0, uint p1, thread ulong2 &p2, uint3 p3, half2 p4);
kernel void links_0(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    texture2d<ushort> image [[texture(0)]],
    device ulong4 *rooms [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    device ulong4 *room = rooms + i * 32u;
    uint s = given[i & 7u] ^ i * 377u, told[4] = {};
    {
        device half *v0_3 = (device half *)room;
        v0_3[0] = half(int(((s + 275u) * 3u + 0u) >> 5u & 1023u) - 512);
        v0_3[1] = half(int(((s + 276u) * 3u + 0u) >> 5u & 1023u) - 512);
        float4 r0 = linked_0_1(uint(((s + 361u) * 3u + 0u)), image, ((((s + 931u) * 3u + 0u) >> 5u & 1u) != 0), v0_3);
        s = s * 31u + uint(int(r0[0]));
        s = s * 31u + uint(int(r0[1]));
        s = s * 31u + uint(int(r0[2]));
        s = s * 31u + uint(int(r0[3]));
        s = s * 31u + uint(int(v0_3[0]));
        s = s * 31u + uint(int(v0_3[1]));
    }
    told[0] ^= s;
    {
        ulong2 v1_2[1];
        v1_2[0] = ulong2(ulong(ulong(((s + 623u) * 3u + 0u)) << 32 | ulong(((s + 623u) * 3u + 0u) ^ 0x5a5a5a5au)), ulong(ulong(((s + 623u) * 5u + 1u)) << 32 | ulong(((s + 623u) * 5u + 1u) ^ 0x5a5a5a5au)));
        uchar2 r1 = linked_0_2((constant uint *)given, uint(((s + 561u) * 3u + 0u)), v1_2[0], uint3(uint(((s + 980u) * 3u + 0u)), uint(((s + 980u) * 5u + 1u)), uint(((s + 980u) * 7u + 2u))), half2(half(int(((s + 746u) * 3u + 0u) >> 5u & 1023u) - 512), half(int(((s + 746u) * 5u + 1u) >> 6u & 1023u) - 512)));
        s = s * 31u + uint(r1[0]);
        s = s * 31u + uint(r1[1]);
        s = s * 31u + uint(v1_2[0][0] ^ v1_2[0][0] >> 32);
        s = s * 31u + uint(v1_2[0][1] ^ v1_2[0][1] >> 32);
    }
    told[1] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

[[visible]] float linked_1_0(constant uint2 *p0);
[[visible]] half linked_1_2(constant uint2 *p0, float3 p1, thread half4 &p2, thread ulong &p3, ushort2 p4);
[[visible]] void linked_1_1(int p0, thread ulong3 &p1);
[[visible]] char2 linked_1_4(threadgroup ushort4 *p0, ulong3 p1, constant uint2 *p2, half p3, uint4 p4);
[[visible]] int linked_1_3(char p0, ushort p1, bool p2, bool p3, device uchar3 *p4);
kernel void links_1(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    device ulong4 *rooms [[buffer(2)]],
    uint i [[thread_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]]) {
    threadgroup ulong4 all[512];
    threadgroup ulong4 *shared = all + lane * 32u;
    device ulong4 *room = rooms + i * 32u;
    uint s = given[i & 7u] ^ i * 38499u, told[4] = {};
    {
        float r0 = linked_1_0((constant uint2 *)given);
        s = s * 31u + uint(int(r0));
    }
    told[0] ^= s;
    {
        half4 v1_2[1];
        v1_2[0] = half4(half(int(((s + 788u) * 3u + 0u) >> 5u & 1023u) - 512), half(int(((s + 788u) * 5u + 1u) >> 6u & 1023u) - 512), half(int(((s + 788u) * 7u + 2u) >> 7u & 1023u) - 512), half(int(((s + 788u) * 9u + 3u) >> 8u & 1023u) - 512));
        ulong v1_3[1];
        v1_3[0] = ulong(ulong(((s + 106u) * 3u + 0u)) << 32 | ulong(((s + 106u) * 3u + 0u) ^ 0x5a5a5a5au));
        half r1 = linked_1_2((constant uint2 *)given, float3(float(int(((s + 564u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 564u) * 5u + 1u) >> 6u & 1048575u) - 524288), float(int(((s + 564u) * 7u + 2u) >> 7u & 1048575u) - 524288)), v1_2[0], v1_3[0], ushort2(ushort(((s + 328u) * 3u + 0u) >> 5u), ushort(((s + 328u) * 5u + 1u) >> 6u)));
        s = s * 31u + uint(int(r1));
        s = s * 31u + uint(int(v1_2[0][0]));
        s = s * 31u + uint(int(v1_2[0][1]));
        s = s * 31u + uint(int(v1_2[0][2]));
        s = s * 31u + uint(int(v1_2[0][3]));
        s = s * 31u + uint(v1_3[0] ^ v1_3[0] >> 32);
    }
    told[1] ^= s;
    {
        ulong3 v2_1[1];
        v2_1[0] = ulong3(ulong(ulong(((s + 416u) * 3u + 0u)) << 32 | ulong(((s + 416u) * 3u + 0u) ^ 0x5a5a5a5au)), ulong(ulong(((s + 416u) * 5u + 1u)) << 32 | ulong(((s + 416u) * 5u + 1u) ^ 0x5a5a5a5au)), ulong(ulong(((s + 416u) * 7u + 2u)) << 32 | ulong(((s + 416u) * 7u + 2u) ^ 0x5a5a5a5au)));
        linked_1_1(int(((s + 40u) * 3u + 0u)), v2_1[0]);
        s = s * 31u + uint(v2_1[0][0] ^ v2_1[0][0] >> 32);
        s = s * 31u + uint(v2_1[0][1] ^ v2_1[0][1] >> 32);
        s = s * 31u + uint(v2_1[0][2] ^ v2_1[0][2] >> 32);
    }
    told[2] ^= s;
    {
        threadgroup ushort4 *v3_0 = (threadgroup ushort4 *)shared;
        v3_0[0] = ushort4(ushort(((s + 74u) * 3u + 0u) >> 5u), ushort(((s + 74u) * 5u + 1u) >> 6u), ushort(((s + 74u) * 7u + 2u) >> 7u), ushort(((s + 74u) * 9u + 3u) >> 8u));
        v3_0[1] = ushort4(ushort(((s + 75u) * 3u + 0u) >> 5u), ushort(((s + 75u) * 5u + 1u) >> 6u), ushort(((s + 75u) * 7u + 2u) >> 7u), ushort(((s + 75u) * 9u + 3u) >> 8u));
        char2 r3 = linked_1_4(v3_0, ulong3(ulong(ulong(((s + 389u) * 3u + 0u)) << 32 | ulong(((s + 389u) * 3u + 0u) ^ 0x5a5a5a5au)), ulong(ulong(((s + 389u) * 5u + 1u)) << 32 | ulong(((s + 389u) * 5u + 1u) ^ 0x5a5a5a5au)), ulong(ulong(((s + 389u) * 7u + 2u)) << 32 | ulong(((s + 389u) * 7u + 2u) ^ 0x5a5a5a5au))), (constant uint2 *)given, half(int(((s + 807u) * 3u + 0u) >> 5u & 1023u) - 512), uint4(uint(((s + 150u) * 3u + 0u)), uint(((s + 150u) * 5u + 1u)), uint(((s + 150u) * 7u + 2u)), uint(((s + 150u) * 9u + 3u))));
        s = s * 31u + uint(r3[0]);
        s = s * 31u + uint(r3[1]);
        s = s * 31u + uint(v3_0[0][0]);
        s = s * 31u + uint(v3_0[0][1]);
        s = s * 31u + uint(v3_0[0][2]);
        s = s * 31u + uint(v3_0[0][3]);
        s = s * 31u + uint(v3_0[1][0]);
        s = s * 31u + uint(v3_0[1][1]);
        s = s * 31u + uint(v3_0[1][2]);
        s = s * 31u + uint(v3_0[1][3]);
    }
    told[3] ^= s;
    {
        device uchar3 *v4_4 = (device uchar3 *)room;
        v4_4[0] = uchar3(uchar(((s + 629u) * 3u + 0u) >> 5u), uchar(((s + 629u) * 5u + 1u) >> 6u), uchar(((s + 629u) * 7u + 2u) >> 7u));
        v4_4[1] = uchar3(uchar(((s + 630u) * 3u + 0u) >> 5u), uchar(((s + 630u) * 5u + 1u) >> 6u), uchar(((s + 630u) * 7u + 2u) >> 7u));
        int r4 = linked_1_3(char(((s + 848u) * 3u + 0u) >> 5u), ushort(((s + 128u) * 3u + 0u) >> 5u), ((((s + 349u) * 3u + 0u) >> 5u & 1u) != 0), ((((s + 117u) * 3u + 0u) >> 5u & 1u) != 0), v4_4);
        s = s * 31u + uint(r4);
        s = s * 31u + uint(v4_4[0][0]);
        s = s * 31u + uint(v4_4[0][1]);
        s = s * 31u + uint(v4_4[0][2]);
        s = s * 31u + uint(v4_4[1][0]);
        s = s * 31u + uint(v4_4[1][1]);
        s = s * 31u + uint(v4_4[1][2]);
    }
    told[0] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

[[visible]] void linked_2_4(thread float *p0);
[[visible]] void linked_2_1(half4 p0);
[[visible]] long2 linked_2_0(thread uint &p0);
[[visible]] short linked_2_2(threadgroup half4 *p0, constant uint2 *p1);
kernel void links_2(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    uint i [[thread_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]]) {
    threadgroup ulong4 all[512];
    threadgroup ulong4 *shared = all + lane * 32u;
    uint s = given[i & 7u] ^ i * 35999u, told[4] = {};
    {
        float v0_0[2];
        v0_0[0] = float(int(((s + 698u) * 3u + 0u) >> 5u & 1048575u) - 524288);
        v0_0[1] = float(int(((s + 699u) * 3u + 0u) >> 5u & 1048575u) - 524288);
        linked_2_4(v0_0);
        s = s * 31u + uint(int(v0_0[0]));
        s = s * 31u + uint(int(v0_0[1]));
    }
    told[0] ^= s;
    {
        linked_2_1(half4(half(int(((s + 986u) * 3u + 0u) >> 5u & 1023u) - 512), half(int(((s + 986u) * 5u + 1u) >> 6u & 1023u) - 512), half(int(((s + 986u) * 7u + 2u) >> 7u & 1023u) - 512), half(int(((s + 986u) * 9u + 3u) >> 8u & 1023u) - 512)));
    }
    told[1] ^= s;
    {
        uint v2_0[1];
        v2_0[0] = uint(((s + 457u) * 3u + 0u));
        long2 r2 = linked_2_0(v2_0[0]);
        s = s * 31u + uint(ulong(r2[0]) ^ ulong(r2[0]) >> 32);
        s = s * 31u + uint(ulong(r2[1]) ^ ulong(r2[1]) >> 32);
        s = s * 31u + uint(v2_0[0]);
    }
    told[2] ^= s;
    {
        threadgroup half4 *v3_0 = (threadgroup half4 *)shared;
        v3_0[0] = half4(half(int(((s + 827u) * 3u + 0u) >> 5u & 1023u) - 512), half(int(((s + 827u) * 5u + 1u) >> 6u & 1023u) - 512), half(int(((s + 827u) * 7u + 2u) >> 7u & 1023u) - 512), half(int(((s + 827u) * 9u + 3u) >> 8u & 1023u) - 512));
        v3_0[1] = half4(half(int(((s + 828u) * 3u + 0u) >> 5u & 1023u) - 512), half(int(((s + 828u) * 5u + 1u) >> 6u & 1023u) - 512), half(int(((s + 828u) * 7u + 2u) >> 7u & 1023u) - 512), half(int(((s + 828u) * 9u + 3u) >> 8u & 1023u) - 512));
        short r3 = linked_2_2(v3_0, (constant uint2 *)given);
        s = s * 31u + uint(r3);
        s = s * 31u + uint(int(v3_0[0][0]));
        s = s * 31u + uint(int(v3_0[0][1]));
        s = s * 31u + uint(int(v3_0[0][2]));
        s = s * 31u + uint(int(v3_0[0][3]));
        s = s * 31u + uint(int(v3_0[1][0]));
        s = s * 31u + uint(int(v3_0[1][1]));
        s = s * 31u + uint(int(v3_0[1][2]));
        s = s * 31u + uint(int(v3_0[1][3]));
    }
    told[3] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

[[visible]] short3 linked_3_0(threadgroup half4 *p0, thread float &p1);
[[visible]] float2 linked_3_1(device float4 *p0, half p1);
[[visible]] float3 linked_3_2(char3 p0, float p1);
kernel void links_3(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    device ulong4 *rooms [[buffer(2)]],
    uint i [[thread_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]]) {
    threadgroup ulong4 all[512];
    threadgroup ulong4 *shared = all + lane * 32u;
    device ulong4 *room = rooms + i * 32u;
    uint s = given[i & 7u] ^ i * 38389u, told[4] = {};
    {
        threadgroup half4 *v0_0 = (threadgroup half4 *)shared;
        v0_0[0] = half4(half(int(((s + 291u) * 3u + 0u) >> 5u & 1023u) - 512), half(int(((s + 291u) * 5u + 1u) >> 6u & 1023u) - 512), half(int(((s + 291u) * 7u + 2u) >> 7u & 1023u) - 512), half(int(((s + 291u) * 9u + 3u) >> 8u & 1023u) - 512));
        v0_0[1] = half4(half(int(((s + 292u) * 3u + 0u) >> 5u & 1023u) - 512), half(int(((s + 292u) * 5u + 1u) >> 6u & 1023u) - 512), half(int(((s + 292u) * 7u + 2u) >> 7u & 1023u) - 512), half(int(((s + 292u) * 9u + 3u) >> 8u & 1023u) - 512));
        float v0_1[1];
        v0_1[0] = float(int(((s + 151u) * 3u + 0u) >> 5u & 1048575u) - 524288);
        short3 r0 = linked_3_0(v0_0, v0_1[0]);
        s = s * 31u + uint(r0[0]);
        s = s * 31u + uint(r0[1]);
        s = s * 31u + uint(r0[2]);
        s = s * 31u + uint(int(v0_0[0][0]));
        s = s * 31u + uint(int(v0_0[0][1]));
        s = s * 31u + uint(int(v0_0[0][2]));
        s = s * 31u + uint(int(v0_0[0][3]));
        s = s * 31u + uint(int(v0_0[1][0]));
        s = s * 31u + uint(int(v0_0[1][1]));
        s = s * 31u + uint(int(v0_0[1][2]));
        s = s * 31u + uint(int(v0_0[1][3]));
        s = s * 31u + uint(int(v0_1[0]));
    }
    told[0] ^= s;
    {
        device float4 *v1_0 = (device float4 *)room;
        v1_0[0] = float4(float(int(((s + 555u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 555u) * 5u + 1u) >> 6u & 1048575u) - 524288), float(int(((s + 555u) * 7u + 2u) >> 7u & 1048575u) - 524288), float(int(((s + 555u) * 9u + 3u) >> 8u & 1048575u) - 524288));
        v1_0[1] = float4(float(int(((s + 556u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 556u) * 5u + 1u) >> 6u & 1048575u) - 524288), float(int(((s + 556u) * 7u + 2u) >> 7u & 1048575u) - 524288), float(int(((s + 556u) * 9u + 3u) >> 8u & 1048575u) - 524288));
        float2 r1 = linked_3_1(v1_0, half(int(((s + 205u) * 3u + 0u) >> 5u & 1023u) - 512));
        s = s * 31u + uint(int(r1[0]));
        s = s * 31u + uint(int(r1[1]));
        s = s * 31u + uint(int(v1_0[0][0]));
        s = s * 31u + uint(int(v1_0[0][1]));
        s = s * 31u + uint(int(v1_0[0][2]));
        s = s * 31u + uint(int(v1_0[0][3]));
        s = s * 31u + uint(int(v1_0[1][0]));
        s = s * 31u + uint(int(v1_0[1][1]));
        s = s * 31u + uint(int(v1_0[1][2]));
        s = s * 31u + uint(int(v1_0[1][3]));
    }
    told[1] ^= s;
    {
        float3 r2 = linked_3_2(char3(char(((s + 279u) * 3u + 0u) >> 5u), char(((s + 279u) * 5u + 1u) >> 6u), char(((s + 279u) * 7u + 2u) >> 7u)), float(int(((s + 318u) * 3u + 0u) >> 5u & 1048575u) - 524288));
        s = s * 31u + uint(int(r2[0]));
        s = s * 31u + uint(int(r2[1]));
        s = s * 31u + uint(int(r2[2]));
    }
    told[2] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

[[visible]] void linked_4_1(ulong p0, thread half4 *p1, texture2d<ushort> p2, device short4 *p3, bool p4);
[[visible]] char linked_4_0(int p0, thread long &p1, float4 p2, ulong3 p3, thread uchar *p4);
[[visible]] bool linked_4_3(thread float *p0);
[[visible]] ulong linked_4_2(float p0, threadgroup float3 *p1, bool p2);
kernel void links_4(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    texture2d<ushort> image [[texture(0)]],
    device ulong4 *rooms [[buffer(2)]],
    uint i [[thread_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]]) {
    threadgroup ulong4 all[512];
    threadgroup ulong4 *shared = all + lane * 32u;
    device ulong4 *room = rooms + i * 32u;
    uint s = given[i & 7u] ^ i * 38107u, told[4] = {};
    {
        half4 v0_1[2];
        v0_1[0] = half4(half(int(((s + 779u) * 3u + 0u) >> 5u & 1023u) - 512), half(int(((s + 779u) * 5u + 1u) >> 6u & 1023u) - 512), half(int(((s + 779u) * 7u + 2u) >> 7u & 1023u) - 512), half(int(((s + 779u) * 9u + 3u) >> 8u & 1023u) - 512));
        v0_1[1] = half4(half(int(((s + 780u) * 3u + 0u) >> 5u & 1023u) - 512), half(int(((s + 780u) * 5u + 1u) >> 6u & 1023u) - 512), half(int(((s + 780u) * 7u + 2u) >> 7u & 1023u) - 512), half(int(((s + 780u) * 9u + 3u) >> 8u & 1023u) - 512));
        device short4 *v0_3 = (device short4 *)room;
        v0_3[0] = short4(short(((s + 804u) * 3u + 0u) >> 5u), short(((s + 804u) * 5u + 1u) >> 6u), short(((s + 804u) * 7u + 2u) >> 7u), short(((s + 804u) * 9u + 3u) >> 8u));
        v0_3[1] = short4(short(((s + 805u) * 3u + 0u) >> 5u), short(((s + 805u) * 5u + 1u) >> 6u), short(((s + 805u) * 7u + 2u) >> 7u), short(((s + 805u) * 9u + 3u) >> 8u));
        linked_4_1(ulong(ulong(((s + 955u) * 3u + 0u)) << 32 | ulong(((s + 955u) * 3u + 0u) ^ 0x5a5a5a5au)), v0_1, image, v0_3, ((((s + 275u) * 3u + 0u) >> 5u & 1u) != 0));
        s = s * 31u + uint(int(v0_1[0][0]));
        s = s * 31u + uint(int(v0_1[0][1]));
        s = s * 31u + uint(int(v0_1[0][2]));
        s = s * 31u + uint(int(v0_1[0][3]));
        s = s * 31u + uint(int(v0_1[1][0]));
        s = s * 31u + uint(int(v0_1[1][1]));
        s = s * 31u + uint(int(v0_1[1][2]));
        s = s * 31u + uint(int(v0_1[1][3]));
        s = s * 31u + uint(v0_3[0][0]);
        s = s * 31u + uint(v0_3[0][1]);
        s = s * 31u + uint(v0_3[0][2]);
        s = s * 31u + uint(v0_3[0][3]);
        s = s * 31u + uint(v0_3[1][0]);
        s = s * 31u + uint(v0_3[1][1]);
        s = s * 31u + uint(v0_3[1][2]);
        s = s * 31u + uint(v0_3[1][3]);
    }
    told[0] ^= s;
    {
        long v1_1[1];
        v1_1[0] = long(ulong(((s + 74u) * 3u + 0u)) << 32 | ulong(((s + 74u) * 3u + 0u) ^ 0x5a5a5a5au));
        uchar v1_4[2];
        v1_4[0] = uchar(((s + 169u) * 3u + 0u) >> 5u);
        v1_4[1] = uchar(((s + 170u) * 3u + 0u) >> 5u);
        char r1 = linked_4_0(int(((s + 194u) * 3u + 0u)), v1_1[0], float4(float(int(((s + 640u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 640u) * 5u + 1u) >> 6u & 1048575u) - 524288), float(int(((s + 640u) * 7u + 2u) >> 7u & 1048575u) - 524288), float(int(((s + 640u) * 9u + 3u) >> 8u & 1048575u) - 524288)), ulong3(ulong(ulong(((s + 749u) * 3u + 0u)) << 32 | ulong(((s + 749u) * 3u + 0u) ^ 0x5a5a5a5au)), ulong(ulong(((s + 749u) * 5u + 1u)) << 32 | ulong(((s + 749u) * 5u + 1u) ^ 0x5a5a5a5au)), ulong(ulong(((s + 749u) * 7u + 2u)) << 32 | ulong(((s + 749u) * 7u + 2u) ^ 0x5a5a5a5au))), v1_4);
        s = s * 31u + uint(r1);
        s = s * 31u + uint(ulong(v1_1[0]) ^ ulong(v1_1[0]) >> 32);
        s = s * 31u + uint(v1_4[0]);
        s = s * 31u + uint(v1_4[1]);
    }
    told[1] ^= s;
    {
        float v2_0[2];
        v2_0[0] = float(int(((s + 891u) * 3u + 0u) >> 5u & 1048575u) - 524288);
        v2_0[1] = float(int(((s + 892u) * 3u + 0u) >> 5u & 1048575u) - 524288);
        bool r2 = linked_4_3(v2_0);
        s = s * 31u + uint(r2);
        s = s * 31u + uint(int(v2_0[0]));
        s = s * 31u + uint(int(v2_0[1]));
    }
    told[2] ^= s;
    {
        threadgroup float3 *v3_1 = (threadgroup float3 *)shared;
        v3_1[0] = float3(float(int(((s + 593u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 593u) * 5u + 1u) >> 6u & 1048575u) - 524288), float(int(((s + 593u) * 7u + 2u) >> 7u & 1048575u) - 524288));
        v3_1[1] = float3(float(int(((s + 594u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 594u) * 5u + 1u) >> 6u & 1048575u) - 524288), float(int(((s + 594u) * 7u + 2u) >> 7u & 1048575u) - 524288));
        ulong r3 = linked_4_2(float(int(((s + 996u) * 3u + 0u) >> 5u & 1048575u) - 524288), v3_1, ((((s + 454u) * 3u + 0u) >> 5u & 1u) != 0));
        s = s * 31u + uint(r3 ^ r3 >> 32);
        s = s * 31u + uint(int(v3_1[0][0]));
        s = s * 31u + uint(int(v3_1[0][1]));
        s = s * 31u + uint(int(v3_1[0][2]));
        s = s * 31u + uint(int(v3_1[1][0]));
        s = s * 31u + uint(int(v3_1[1][1]));
        s = s * 31u + uint(int(v3_1[1][2]));
    }
    told[3] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

[[visible]] uint linked_5_1(thread half &p0, thread float *p1, ulong p2);
[[visible]] uchar3 linked_5_0(uint p0, half3 p1);
kernel void links_5(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 8543u, told[4] = {};
    {
        half v0_0[1];
        v0_0[0] = half(int(((s + 93u) * 3u + 0u) >> 5u & 1023u) - 512);
        float v0_1[2];
        v0_1[0] = float(int(((s + 194u) * 3u + 0u) >> 5u & 1048575u) - 524288);
        v0_1[1] = float(int(((s + 195u) * 3u + 0u) >> 5u & 1048575u) - 524288);
        uint r0 = linked_5_1(v0_0[0], v0_1, ulong(ulong(((s + 28u) * 3u + 0u)) << 32 | ulong(((s + 28u) * 3u + 0u) ^ 0x5a5a5a5au)));
        s = s * 31u + uint(r0);
        s = s * 31u + uint(int(v0_0[0]));
        s = s * 31u + uint(int(v0_1[0]));
        s = s * 31u + uint(int(v0_1[1]));
    }
    told[0] ^= s;
    {
        uchar3 r1 = linked_5_0(uint(((s + 511u) * 3u + 0u)), half3(half(int(((s + 652u) * 3u + 0u) >> 5u & 1023u) - 512), half(int(((s + 652u) * 5u + 1u) >> 6u & 1023u) - 512), half(int(((s + 652u) * 7u + 2u) >> 7u & 1023u) - 512)));
        s = s * 31u + uint(r1[0]);
        s = s * 31u + uint(r1[1]);
        s = s * 31u + uint(r1[2]);
    }
    told[1] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

[[visible]] ushort linked_6_1(constant uint2 *p0);
[[visible]] void linked_6_2(bool p0);
kernel void links_6(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 37561u, told[4] = {};
    {
        ushort r0 = linked_6_1((constant uint2 *)given);
        s = s * 31u + uint(r0);
    }
    told[0] ^= s;
    {
        linked_6_2(((((s + 335u) * 3u + 0u) >> 5u & 1u) != 0));
    }
    told[1] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

[[visible]] int linked_7_0(bool p0);
[[visible]] uchar3 linked_7_1(device half3 *p0, threadgroup bool *p1);
kernel void links_7(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    device ulong4 *rooms [[buffer(2)]],
    uint i [[thread_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]]) {
    threadgroup ulong4 all[512];
    threadgroup ulong4 *shared = all + lane * 32u;
    device ulong4 *room = rooms + i * 32u;
    uint s = given[i & 7u] ^ i * 35685u, told[4] = {};
    {
        int r0 = linked_7_0(((((s + 463u) * 3u + 0u) >> 5u & 1u) != 0));
        s = s * 31u + uint(r0);
    }
    told[0] ^= s;
    {
        device half3 *v1_0 = (device half3 *)room;
        v1_0[0] = half3(half(int(((s + 691u) * 3u + 0u) >> 5u & 1023u) - 512), half(int(((s + 691u) * 5u + 1u) >> 6u & 1023u) - 512), half(int(((s + 691u) * 7u + 2u) >> 7u & 1023u) - 512));
        v1_0[1] = half3(half(int(((s + 692u) * 3u + 0u) >> 5u & 1023u) - 512), half(int(((s + 692u) * 5u + 1u) >> 6u & 1023u) - 512), half(int(((s + 692u) * 7u + 2u) >> 7u & 1023u) - 512));
        threadgroup bool *v1_1 = (threadgroup bool *)shared;
        v1_1[0] = ((((s + 375u) * 3u + 0u) >> 5u & 1u) != 0);
        v1_1[1] = ((((s + 376u) * 3u + 0u) >> 5u & 1u) != 0);
        uchar3 r1 = linked_7_1(v1_0, v1_1);
        s = s * 31u + uint(r1[0]);
        s = s * 31u + uint(r1[1]);
        s = s * 31u + uint(r1[2]);
        s = s * 31u + uint(int(v1_0[0][0]));
        s = s * 31u + uint(int(v1_0[0][1]));
        s = s * 31u + uint(int(v1_0[0][2]));
        s = s * 31u + uint(int(v1_0[1][0]));
        s = s * 31u + uint(int(v1_0[1][1]));
        s = s * 31u + uint(int(v1_0[1][2]));
        s = s * 31u + uint(v1_1[0]);
        s = s * 31u + uint(v1_1[1]);
    }
    told[1] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

[[visible]] ulong linked_8_0(threadgroup uint *p0, device half3 *p1, long3 p2);
kernel void links_8(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    device ulong4 *rooms [[buffer(2)]],
    uint i [[thread_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]]) {
    threadgroup ulong4 all[512];
    threadgroup ulong4 *shared = all + lane * 32u;
    device ulong4 *room = rooms + i * 32u;
    uint s = given[i & 7u] ^ i * 47855u, told[4] = {};
    {
        threadgroup uint *v0_0 = (threadgroup uint *)shared;
        v0_0[0] = uint(((s + 989u) * 3u + 0u));
        v0_0[1] = uint(((s + 990u) * 3u + 0u));
        device half3 *v0_1 = (device half3 *)room;
        v0_1[0] = half3(half(int(((s + 153u) * 3u + 0u) >> 5u & 1023u) - 512), half(int(((s + 153u) * 5u + 1u) >> 6u & 1023u) - 512), half(int(((s + 153u) * 7u + 2u) >> 7u & 1023u) - 512));
        v0_1[1] = half3(half(int(((s + 154u) * 3u + 0u) >> 5u & 1023u) - 512), half(int(((s + 154u) * 5u + 1u) >> 6u & 1023u) - 512), half(int(((s + 154u) * 7u + 2u) >> 7u & 1023u) - 512));
        ulong r0 = linked_8_0(v0_0, v0_1, long3(long(ulong(((s + 234u) * 3u + 0u)) << 32 | ulong(((s + 234u) * 3u + 0u) ^ 0x5a5a5a5au)), long(ulong(((s + 234u) * 5u + 1u)) << 32 | ulong(((s + 234u) * 5u + 1u) ^ 0x5a5a5a5au)), long(ulong(((s + 234u) * 7u + 2u)) << 32 | ulong(((s + 234u) * 7u + 2u) ^ 0x5a5a5a5au))));
        s = s * 31u + uint(r0 ^ r0 >> 32);
        s = s * 31u + uint(v0_0[0]);
        s = s * 31u + uint(v0_0[1]);
        s = s * 31u + uint(int(v0_1[0][0]));
        s = s * 31u + uint(int(v0_1[0][1]));
        s = s * 31u + uint(int(v0_1[0][2]));
        s = s * 31u + uint(int(v0_1[1][0]));
        s = s * 31u + uint(int(v0_1[1][1]));
        s = s * 31u + uint(int(v0_1[1][2]));
    }
    told[0] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

[[visible]] long4 linked_9_0(bool p0);
[[visible]] float linked_9_1(ushort2 p0);
kernel void links_9(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 53099u, told[4] = {};
    {
        long4 r0 = linked_9_0(((((s + 648u) * 3u + 0u) >> 5u & 1u) != 0));
        s = s * 31u + uint(ulong(r0[0]) ^ ulong(r0[0]) >> 32);
        s = s * 31u + uint(ulong(r0[1]) ^ ulong(r0[1]) >> 32);
        s = s * 31u + uint(ulong(r0[2]) ^ ulong(r0[2]) >> 32);
        s = s * 31u + uint(ulong(r0[3]) ^ ulong(r0[3]) >> 32);
    }
    told[0] ^= s;
    {
        float r1 = linked_9_1(ushort2(ushort(((s + 916u) * 3u + 0u) >> 5u), ushort(((s + 916u) * 5u + 1u) >> 6u)));
        s = s * 31u + uint(int(r1));
    }
    told[1] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

[[visible]] bool linked_10_1(half3 p0, half4 p1, texture2d<ushort> p2, uint4 p3);
[[visible]] float linked_10_0(threadgroup uint4 *p0);
kernel void links_10(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    texture2d<ushort> image [[texture(0)]],
    uint i [[thread_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]]) {
    threadgroup ulong4 all[512];
    threadgroup ulong4 *shared = all + lane * 32u;
    uint s = given[i & 7u] ^ i * 47191u, told[4] = {};
    {
        bool r0 = linked_10_1(half3(half(int(((s + 142u) * 3u + 0u) >> 5u & 1023u) - 512), half(int(((s + 142u) * 5u + 1u) >> 6u & 1023u) - 512), half(int(((s + 142u) * 7u + 2u) >> 7u & 1023u) - 512)), half4(half(int(((s + 947u) * 3u + 0u) >> 5u & 1023u) - 512), half(int(((s + 947u) * 5u + 1u) >> 6u & 1023u) - 512), half(int(((s + 947u) * 7u + 2u) >> 7u & 1023u) - 512), half(int(((s + 947u) * 9u + 3u) >> 8u & 1023u) - 512)), image, uint4(uint(((s + 380u) * 3u + 0u)), uint(((s + 380u) * 5u + 1u)), uint(((s + 380u) * 7u + 2u)), uint(((s + 380u) * 9u + 3u))));
        s = s * 31u + uint(r0);
    }
    told[0] ^= s;
    {
        threadgroup uint4 *v1_0 = (threadgroup uint4 *)shared;
        v1_0[0] = uint4(uint(((s + 956u) * 3u + 0u)), uint(((s + 956u) * 5u + 1u)), uint(((s + 956u) * 7u + 2u)), uint(((s + 956u) * 9u + 3u)));
        v1_0[1] = uint4(uint(((s + 957u) * 3u + 0u)), uint(((s + 957u) * 5u + 1u)), uint(((s + 957u) * 7u + 2u)), uint(((s + 957u) * 9u + 3u)));
        float r1 = linked_10_0(v1_0);
        s = s * 31u + uint(int(r1));
        s = s * 31u + uint(v1_0[0][0]);
        s = s * 31u + uint(v1_0[0][1]);
        s = s * 31u + uint(v1_0[0][2]);
        s = s * 31u + uint(v1_0[0][3]);
        s = s * 31u + uint(v1_0[1][0]);
        s = s * 31u + uint(v1_0[1][1]);
        s = s * 31u + uint(v1_0[1][2]);
        s = s * 31u + uint(v1_0[1][3]);
    }
    told[1] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

[[visible]] float linked_11_1(short3 p0, uint p1);
[[visible]] char2 linked_11_2(thread char &p0);
[[visible]] int3 linked_11_0(int2 p0, uchar4 p1, thread uint2 *p2, texture2d<ushort> p3);
kernel void links_11(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    texture2d<ushort> image [[texture(0)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 50913u, told[4] = {};
    {
        float r0 = linked_11_1(short3(short(((s + 108u) * 3u + 0u) >> 5u), short(((s + 108u) * 5u + 1u) >> 6u), short(((s + 108u) * 7u + 2u) >> 7u)), uint(((s + 575u) * 3u + 0u)));
        s = s * 31u + uint(int(r0));
    }
    told[0] ^= s;
    {
        char v1_0[1];
        v1_0[0] = char(((s + 974u) * 3u + 0u) >> 5u);
        char2 r1 = linked_11_2(v1_0[0]);
        s = s * 31u + uint(r1[0]);
        s = s * 31u + uint(r1[1]);
        s = s * 31u + uint(v1_0[0]);
    }
    told[1] ^= s;
    {
        uint2 v2_2[2];
        v2_2[0] = uint2(uint(((s + 162u) * 3u + 0u)), uint(((s + 162u) * 5u + 1u)));
        v2_2[1] = uint2(uint(((s + 163u) * 3u + 0u)), uint(((s + 163u) * 5u + 1u)));
        int3 r2 = linked_11_0(int2(int(((s + 366u) * 3u + 0u)), int(((s + 366u) * 5u + 1u))), uchar4(uchar(((s + 892u) * 3u + 0u) >> 5u), uchar(((s + 892u) * 5u + 1u) >> 6u), uchar(((s + 892u) * 7u + 2u) >> 7u), uchar(((s + 892u) * 9u + 3u) >> 8u)), v2_2, image);
        s = s * 31u + uint(r2[0]);
        s = s * 31u + uint(r2[1]);
        s = s * 31u + uint(r2[2]);
        s = s * 31u + uint(v2_2[0][0]);
        s = s * 31u + uint(v2_2[0][1]);
        s = s * 31u + uint(v2_2[1][0]);
        s = s * 31u + uint(v2_2[1][1]);
    }
    told[2] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

[[visible]] ulong linked_12_1(float p0, thread bool &p1, texture2d<ushort> p2);
[[visible]] ulong4 linked_12_0(device short *p0, char4 p1, float3 p2, thread uint2 &p3);
kernel void links_12(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    texture2d<ushort> image [[texture(0)]],
    device ulong4 *rooms [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    device ulong4 *room = rooms + i * 32u;
    uint s = given[i & 7u] ^ i * 4987u, told[4] = {};
    {
        bool v0_1[1];
        v0_1[0] = ((((s + 162u) * 3u + 0u) >> 5u & 1u) != 0);
        ulong r0 = linked_12_1(float(int(((s + 929u) * 3u + 0u) >> 5u & 1048575u) - 524288), v0_1[0], image);
        s = s * 31u + uint(r0 ^ r0 >> 32);
        s = s * 31u + uint(v0_1[0]);
    }
    told[0] ^= s;
    {
        device short *v1_0 = (device short *)room;
        v1_0[0] = short(((s + 183u) * 3u + 0u) >> 5u);
        v1_0[1] = short(((s + 184u) * 3u + 0u) >> 5u);
        uint2 v1_3[1];
        v1_3[0] = uint2(uint(((s + 244u) * 3u + 0u)), uint(((s + 244u) * 5u + 1u)));
        ulong4 r1 = linked_12_0(v1_0, char4(char(((s + 350u) * 3u + 0u) >> 5u), char(((s + 350u) * 5u + 1u) >> 6u), char(((s + 350u) * 7u + 2u) >> 7u), char(((s + 350u) * 9u + 3u) >> 8u)), float3(float(int(((s + 678u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 678u) * 5u + 1u) >> 6u & 1048575u) - 524288), float(int(((s + 678u) * 7u + 2u) >> 7u & 1048575u) - 524288)), v1_3[0]);
        s = s * 31u + uint(r1[0] ^ r1[0] >> 32);
        s = s * 31u + uint(r1[1] ^ r1[1] >> 32);
        s = s * 31u + uint(r1[2] ^ r1[2] >> 32);
        s = s * 31u + uint(r1[3] ^ r1[3] >> 32);
        s = s * 31u + uint(v1_0[0]);
        s = s * 31u + uint(v1_0[1]);
        s = s * 31u + uint(v1_3[0][0]);
        s = s * 31u + uint(v1_3[0][1]);
    }
    told[1] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

[[visible]] void linked_13_2(half p0, ulong p1);
[[visible]] float4 linked_13_0(thread long3 &p0, ushort4 p1, uint p2, constant uint *p3, half p4);
[[visible]] void linked_13_1(int3 p0);
kernel void links_13(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 51525u, told[4] = {};
    {
        linked_13_2(half(int(((s + 400u) * 3u + 0u) >> 5u & 1023u) - 512), ulong(ulong(((s + 728u) * 3u + 0u)) << 32 | ulong(((s + 728u) * 3u + 0u) ^ 0x5a5a5a5au)));
    }
    told[0] ^= s;
    {
        long3 v1_0[1];
        v1_0[0] = long3(long(ulong(((s + 200u) * 3u + 0u)) << 32 | ulong(((s + 200u) * 3u + 0u) ^ 0x5a5a5a5au)), long(ulong(((s + 200u) * 5u + 1u)) << 32 | ulong(((s + 200u) * 5u + 1u) ^ 0x5a5a5a5au)), long(ulong(((s + 200u) * 7u + 2u)) << 32 | ulong(((s + 200u) * 7u + 2u) ^ 0x5a5a5a5au)));
        float4 r1 = linked_13_0(v1_0[0], ushort4(ushort(((s + 84u) * 3u + 0u) >> 5u), ushort(((s + 84u) * 5u + 1u) >> 6u), ushort(((s + 84u) * 7u + 2u) >> 7u), ushort(((s + 84u) * 9u + 3u) >> 8u)), uint(((s + 640u) * 3u + 0u)), (constant uint *)given, half(int(((s + 79u) * 3u + 0u) >> 5u & 1023u) - 512));
        s = s * 31u + uint(int(r1[0]));
        s = s * 31u + uint(int(r1[1]));
        s = s * 31u + uint(int(r1[2]));
        s = s * 31u + uint(int(r1[3]));
        s = s * 31u + uint(ulong(v1_0[0][0]) ^ ulong(v1_0[0][0]) >> 32);
        s = s * 31u + uint(ulong(v1_0[0][1]) ^ ulong(v1_0[0][1]) >> 32);
        s = s * 31u + uint(ulong(v1_0[0][2]) ^ ulong(v1_0[0][2]) >> 32);
    }
    told[1] ^= s;
    {
        linked_13_1(int3(int(((s + 156u) * 3u + 0u)), int(((s + 156u) * 5u + 1u)), int(((s + 156u) * 7u + 2u))));
    }
    told[2] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

[[visible]] uint linked_14_0(long2 p0, half p1);
[[visible]] half4 linked_14_1(device ulong *p0);
kernel void links_14(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    device ulong4 *rooms [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    device ulong4 *room = rooms + i * 32u;
    uint s = given[i & 7u] ^ i * 13211u, told[4] = {};
    {
        uint r0 = linked_14_0(long2(long(ulong(((s + 734u) * 3u + 0u)) << 32 | ulong(((s + 734u) * 3u + 0u) ^ 0x5a5a5a5au)), long(ulong(((s + 734u) * 5u + 1u)) << 32 | ulong(((s + 734u) * 5u + 1u) ^ 0x5a5a5a5au))), half(int(((s + 123u) * 3u + 0u) >> 5u & 1023u) - 512));
        s = s * 31u + uint(r0);
    }
    told[0] ^= s;
    {
        device ulong *v1_0 = (device ulong *)room;
        v1_0[0] = ulong(ulong(((s + 828u) * 3u + 0u)) << 32 | ulong(((s + 828u) * 3u + 0u) ^ 0x5a5a5a5au));
        v1_0[1] = ulong(ulong(((s + 829u) * 3u + 0u)) << 32 | ulong(((s + 829u) * 3u + 0u) ^ 0x5a5a5a5au));
        half4 r1 = linked_14_1(v1_0);
        s = s * 31u + uint(int(r1[0]));
        s = s * 31u + uint(int(r1[1]));
        s = s * 31u + uint(int(r1[2]));
        s = s * 31u + uint(int(r1[3]));
        s = s * 31u + uint(v1_0[0] ^ v1_0[0] >> 32);
        s = s * 31u + uint(v1_0[1] ^ v1_0[1] >> 32);
    }
    told[1] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

[[visible]] half3 linked_15_2(uchar3 p0);
[[visible]] half4 linked_15_3(float p0, char4 p1, threadgroup uint3 *p2, texture2d<ushort> p3, ushort3 p4);
[[visible]] void linked_15_1(uint2 p0, texture2d<ushort> p1, half p2);
kernel void links_15(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    texture2d<ushort> image [[texture(0)]],
    uint i [[thread_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]]) {
    threadgroup ulong4 all[512];
    threadgroup ulong4 *shared = all + lane * 32u;
    uint s = given[i & 7u] ^ i * 47399u, told[4] = {};
    {
        half3 r0 = linked_15_2(uchar3(uchar(((s + 800u) * 3u + 0u) >> 5u), uchar(((s + 800u) * 5u + 1u) >> 6u), uchar(((s + 800u) * 7u + 2u) >> 7u)));
        s = s * 31u + uint(int(r0[0]));
        s = s * 31u + uint(int(r0[1]));
        s = s * 31u + uint(int(r0[2]));
    }
    told[0] ^= s;
    {
        threadgroup uint3 *v1_2 = (threadgroup uint3 *)shared;
        v1_2[0] = uint3(uint(((s + 985u) * 3u + 0u)), uint(((s + 985u) * 5u + 1u)), uint(((s + 985u) * 7u + 2u)));
        v1_2[1] = uint3(uint(((s + 986u) * 3u + 0u)), uint(((s + 986u) * 5u + 1u)), uint(((s + 986u) * 7u + 2u)));
        half4 r1 = linked_15_3(float(int(((s + 56u) * 3u + 0u) >> 5u & 1048575u) - 524288), char4(char(((s + 369u) * 3u + 0u) >> 5u), char(((s + 369u) * 5u + 1u) >> 6u), char(((s + 369u) * 7u + 2u) >> 7u), char(((s + 369u) * 9u + 3u) >> 8u)), v1_2, image, ushort3(ushort(((s + 342u) * 3u + 0u) >> 5u), ushort(((s + 342u) * 5u + 1u) >> 6u), ushort(((s + 342u) * 7u + 2u) >> 7u)));
        s = s * 31u + uint(int(r1[0]));
        s = s * 31u + uint(int(r1[1]));
        s = s * 31u + uint(int(r1[2]));
        s = s * 31u + uint(int(r1[3]));
        s = s * 31u + uint(v1_2[0][0]);
        s = s * 31u + uint(v1_2[0][1]);
        s = s * 31u + uint(v1_2[0][2]);
        s = s * 31u + uint(v1_2[1][0]);
        s = s * 31u + uint(v1_2[1][1]);
        s = s * 31u + uint(v1_2[1][2]);
    }
    told[1] ^= s;
    {
        linked_15_1(uint2(uint(((s + 949u) * 3u + 0u)), uint(((s + 949u) * 5u + 1u))), image, half(int(((s + 629u) * 3u + 0u) >> 5u & 1023u) - 512));
    }
    told[2] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

[[visible]] float linked_16_3(texture2d<ushort> p0, uint2 p1);
[[visible]] char4 linked_16_1(half3 p0, thread float *p1, uint2 p2, threadgroup long3 *p3, float p4);
[[visible]] ulong3 linked_16_2(bool p0, short2 p1, thread half &p2);
[[visible]] void linked_16_0(int4 p0);
kernel void links_16(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    texture2d<ushort> image [[texture(0)]],
    uint i [[thread_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]]) {
    threadgroup ulong4 all[512];
    threadgroup ulong4 *shared = all + lane * 32u;
    uint s = given[i & 7u] ^ i * 28641u, told[4] = {};
    {
        float r0 = linked_16_3(image, uint2(uint(((s + 721u) * 3u + 0u)), uint(((s + 721u) * 5u + 1u))));
        s = s * 31u + uint(int(r0));
    }
    told[0] ^= s;
    {
        float v1_1[2];
        v1_1[0] = float(int(((s + 314u) * 3u + 0u) >> 5u & 1048575u) - 524288);
        v1_1[1] = float(int(((s + 315u) * 3u + 0u) >> 5u & 1048575u) - 524288);
        threadgroup long3 *v1_3 = (threadgroup long3 *)shared;
        v1_3[0] = long3(long(ulong(((s + 509u) * 3u + 0u)) << 32 | ulong(((s + 509u) * 3u + 0u) ^ 0x5a5a5a5au)), long(ulong(((s + 509u) * 5u + 1u)) << 32 | ulong(((s + 509u) * 5u + 1u) ^ 0x5a5a5a5au)), long(ulong(((s + 509u) * 7u + 2u)) << 32 | ulong(((s + 509u) * 7u + 2u) ^ 0x5a5a5a5au)));
        v1_3[1] = long3(long(ulong(((s + 510u) * 3u + 0u)) << 32 | ulong(((s + 510u) * 3u + 0u) ^ 0x5a5a5a5au)), long(ulong(((s + 510u) * 5u + 1u)) << 32 | ulong(((s + 510u) * 5u + 1u) ^ 0x5a5a5a5au)), long(ulong(((s + 510u) * 7u + 2u)) << 32 | ulong(((s + 510u) * 7u + 2u) ^ 0x5a5a5a5au)));
        char4 r1 = linked_16_1(half3(half(int(((s + 703u) * 3u + 0u) >> 5u & 1023u) - 512), half(int(((s + 703u) * 5u + 1u) >> 6u & 1023u) - 512), half(int(((s + 703u) * 7u + 2u) >> 7u & 1023u) - 512)), v1_1, uint2(uint(((s + 454u) * 3u + 0u)), uint(((s + 454u) * 5u + 1u))), v1_3, float(int(((s + 174u) * 3u + 0u) >> 5u & 1048575u) - 524288));
        s = s * 31u + uint(r1[0]);
        s = s * 31u + uint(r1[1]);
        s = s * 31u + uint(r1[2]);
        s = s * 31u + uint(r1[3]);
        s = s * 31u + uint(int(v1_1[0]));
        s = s * 31u + uint(int(v1_1[1]));
        s = s * 31u + uint(ulong(v1_3[0][0]) ^ ulong(v1_3[0][0]) >> 32);
        s = s * 31u + uint(ulong(v1_3[0][1]) ^ ulong(v1_3[0][1]) >> 32);
        s = s * 31u + uint(ulong(v1_3[0][2]) ^ ulong(v1_3[0][2]) >> 32);
        s = s * 31u + uint(ulong(v1_3[1][0]) ^ ulong(v1_3[1][0]) >> 32);
        s = s * 31u + uint(ulong(v1_3[1][1]) ^ ulong(v1_3[1][1]) >> 32);
        s = s * 31u + uint(ulong(v1_3[1][2]) ^ ulong(v1_3[1][2]) >> 32);
    }
    told[1] ^= s;
    {
        half v2_2[1];
        v2_2[0] = half(int(((s + 31u) * 3u + 0u) >> 5u & 1023u) - 512);
        ulong3 r2 = linked_16_2(((((s + 691u) * 3u + 0u) >> 5u & 1u) != 0), short2(short(((s + 149u) * 3u + 0u) >> 5u), short(((s + 149u) * 5u + 1u) >> 6u)), v2_2[0]);
        s = s * 31u + uint(r2[0] ^ r2[0] >> 32);
        s = s * 31u + uint(r2[1] ^ r2[1] >> 32);
        s = s * 31u + uint(r2[2] ^ r2[2] >> 32);
        s = s * 31u + uint(int(v2_2[0]));
    }
    told[2] ^= s;
    {
        linked_16_0(int4(int(((s + 379u) * 3u + 0u)), int(((s + 379u) * 5u + 1u)), int(((s + 379u) * 7u + 2u)), int(((s + 379u) * 9u + 3u))));
    }
    told[3] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

[[visible]] long linked_17_2(float p0, uchar p1, float p2, ushort p3, texture2d<ushort> p4);
[[visible]] uint3 linked_17_1(uint p0, device float *p1);
[[visible]] half4 linked_17_3(char2 p0, thread bool *p1, uint3 p2, uint2 p3, thread long &p4);
kernel void links_17(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    texture2d<ushort> image [[texture(0)]],
    device ulong4 *rooms [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    device ulong4 *room = rooms + i * 32u;
    uint s = given[i & 7u] ^ i * 20701u, told[4] = {};
    {
        long r0 = linked_17_2(float(int(((s + 79u) * 3u + 0u) >> 5u & 1048575u) - 524288), uchar(((s + 438u) * 3u + 0u) >> 5u), float(int(((s + 157u) * 3u + 0u) >> 5u & 1048575u) - 524288), ushort(((s + 563u) * 3u + 0u) >> 5u), image);
        s = s * 31u + uint(ulong(r0) ^ ulong(r0) >> 32);
    }
    told[0] ^= s;
    {
        device float *v1_1 = (device float *)room;
        v1_1[0] = float(int(((s + 460u) * 3u + 0u) >> 5u & 1048575u) - 524288);
        v1_1[1] = float(int(((s + 461u) * 3u + 0u) >> 5u & 1048575u) - 524288);
        uint3 r1 = linked_17_1(uint(((s + 907u) * 3u + 0u)), v1_1);
        s = s * 31u + uint(r1[0]);
        s = s * 31u + uint(r1[1]);
        s = s * 31u + uint(r1[2]);
        s = s * 31u + uint(int(v1_1[0]));
        s = s * 31u + uint(int(v1_1[1]));
    }
    told[1] ^= s;
    {
        bool v2_1[2];
        v2_1[0] = ((((s + 110u) * 3u + 0u) >> 5u & 1u) != 0);
        v2_1[1] = ((((s + 111u) * 3u + 0u) >> 5u & 1u) != 0);
        long v2_4[1];
        v2_4[0] = long(ulong(((s + 700u) * 3u + 0u)) << 32 | ulong(((s + 700u) * 3u + 0u) ^ 0x5a5a5a5au));
        half4 r2 = linked_17_3(char2(char(((s + 938u) * 3u + 0u) >> 5u), char(((s + 938u) * 5u + 1u) >> 6u)), v2_1, uint3(uint(((s + 865u) * 3u + 0u)), uint(((s + 865u) * 5u + 1u)), uint(((s + 865u) * 7u + 2u))), uint2(uint(((s + 159u) * 3u + 0u)), uint(((s + 159u) * 5u + 1u))), v2_4[0]);
        s = s * 31u + uint(int(r2[0]));
        s = s * 31u + uint(int(r2[1]));
        s = s * 31u + uint(int(r2[2]));
        s = s * 31u + uint(int(r2[3]));
        s = s * 31u + uint(v2_1[0]);
        s = s * 31u + uint(v2_1[1]);
        s = s * 31u + uint(ulong(v2_4[0]) ^ ulong(v2_4[0]) >> 32);
    }
    told[2] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

[[visible]] uchar4 linked_18_0(ushort p0, uchar p1);
[[visible]] char3 linked_18_1(float p0, float4 p1);
kernel void links_18(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 54763u, told[4] = {};
    {
        uchar4 r0 = linked_18_0(ushort(((s + 168u) * 3u + 0u) >> 5u), uchar(((s + 588u) * 3u + 0u) >> 5u));
        s = s * 31u + uint(r0[0]);
        s = s * 31u + uint(r0[1]);
        s = s * 31u + uint(r0[2]);
        s = s * 31u + uint(r0[3]);
    }
    told[0] ^= s;
    {
        char3 r1 = linked_18_1(float(int(((s + 707u) * 3u + 0u) >> 5u & 1048575u) - 524288), float4(float(int(((s + 858u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 858u) * 5u + 1u) >> 6u & 1048575u) - 524288), float(int(((s + 858u) * 7u + 2u) >> 7u & 1048575u) - 524288), float(int(((s + 858u) * 9u + 3u) >> 8u & 1048575u) - 524288)));
        s = s * 31u + uint(r1[0]);
        s = s * 31u + uint(r1[1]);
        s = s * 31u + uint(r1[2]);
    }
    told[1] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}

[[visible]] uint4 linked_19_0(thread uchar &p0, ulong2 p1);
kernel void links_19(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 33237u, told[4] = {};
    {
        uchar v0_0[1];
        v0_0[0] = uchar(((s + 39u) * 3u + 0u) >> 5u);
        uint4 r0 = linked_19_0(v0_0[0], ulong2(ulong(ulong(((s + 531u) * 3u + 0u)) << 32 | ulong(((s + 531u) * 3u + 0u) ^ 0x5a5a5a5au)), ulong(ulong(((s + 531u) * 5u + 1u)) << 32 | ulong(((s + 531u) * 5u + 1u) ^ 0x5a5a5a5au))));
        s = s * 31u + uint(r0[0]);
        s = s * 31u + uint(r0[1]);
        s = s * 31u + uint(r0[2]);
        s = s * 31u + uint(r0[3]);
        s = s * 31u + uint(v0_0[0]);
    }
    told[0] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}
