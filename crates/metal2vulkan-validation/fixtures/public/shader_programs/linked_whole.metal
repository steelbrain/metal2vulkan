// metal-std: metal4.0
//
// Owned fixture: kernels that link visible functions, drawn by lot by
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
kernel void wholes_0(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    texture2d<ushort> image [[texture(0)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 31783u, told[4] = {};
    {
        uchar4 r0 = linked_0_0(uint3(uint(((s + 583u) * 3u + 0u)), uint(((s + 583u) * 5u + 1u)), uint(((s + 583u) * 7u + 2u))), float(int(((s + 567u) * 3u + 0u) >> 5u & 1048575u) - 524288), ulong(ulong(((s + 204u) * 3u + 0u)) << 32 | ulong(((s + 204u) * 3u + 0u) ^ 0x5a5a5a5au)));
        s = s * 31u + uint(r0[0]);
        s = s * 31u + uint(r0[1]);
        s = s * 31u + uint(r0[2]);
        s = s * 31u + uint(r0[3]);
    }
    told[0] ^= s;
    {
        short r1 = linked_0_1(make_Of0_0((s + 963u)), image, float(int(((s + 423u) * 3u + 0u) >> 5u & 1048575u) - 524288));
        s = s * 31u + uint(r1);
    }
    told[1] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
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

[[visible]] void linked_1_3(uchar p0, texture2d<ushort> p1, constant uint *p2);
[[visible]] Of1_1 linked_1_0(Of1_1 p0, uint p1, ulong2 p2);
kernel void wholes_1(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    texture2d<ushort> image [[texture(0)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 7575u, told[4] = {};
    {
        linked_1_3(uchar(((s + 192u) * 3u + 0u) >> 5u), image, (constant uint *)given);
    }
    told[0] ^= s;
    {
        Of1_1 r1 = linked_1_0(make_Of1_1((s + 600u)), uint(((s + 431u) * 3u + 0u)), ulong2(ulong(ulong(((s + 165u) * 3u + 0u)) << 32 | ulong(((s + 165u) * 3u + 0u) ^ 0x5a5a5a5au)), ulong(ulong(((s + 165u) * 5u + 1u)) << 32 | ulong(((s + 165u) * 5u + 1u) ^ 0x5a5a5a5au))));
        s = s * 31u + fold_Of1_1(r1);
    }
    told[1] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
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
[[visible]] Of2_0 linked_2_4(Of2_1 p0);
[[visible]] Of2_0 linked_2_2(char p0);
kernel void wholes_2(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 57871u, told[4] = {};
    {
        Of2_1 v0_0[2];
        v0_0[0] = make_Of2_1((s + 163u));
        v0_0[1] = make_Of2_1((s + 164u));
        long4 r0 = linked_2_0(v0_0, make_Of2_1((s + 523u)));
        s = s * 31u + uint(ulong(r0[0]) ^ ulong(r0[0]) >> 32);
        s = s * 31u + uint(ulong(r0[1]) ^ ulong(r0[1]) >> 32);
        s = s * 31u + uint(ulong(r0[2]) ^ ulong(r0[2]) >> 32);
        s = s * 31u + uint(ulong(r0[3]) ^ ulong(r0[3]) >> 32);
        s = s * 31u + fold_Of2_1(v0_0[0]);
        s = s * 31u + fold_Of2_1(v0_0[1]);
    }
    told[0] ^= s;
    {
        Of2_0 r1 = linked_2_4(make_Of2_1((s + 784u)));
        s = s * 31u + fold_Of2_0(r1);
    }
    told[1] ^= s;
    {
        Of2_0 r2 = linked_2_2(char(((s + 811u) * 3u + 0u) >> 5u));
        s = s * 31u + fold_Of2_0(r2);
    }
    told[2] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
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

[[visible]] Of3_0 linked_3_2(thread int3 *p0, Of3_0 p1, half p2, thread short2 &p3);
[[visible]] char4 linked_3_0(float p0, Of3_0 p1);
[[visible]] void linked_3_3(float2 p0, float3 p1, float2 p2, uint p3);
kernel void wholes_3(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 10595u, told[4] = {};
    {
        int3 v0_0[2];
        v0_0[0] = int3(int(((s + 71u) * 3u + 0u)), int(((s + 71u) * 5u + 1u)), int(((s + 71u) * 7u + 2u)));
        v0_0[1] = int3(int(((s + 72u) * 3u + 0u)), int(((s + 72u) * 5u + 1u)), int(((s + 72u) * 7u + 2u)));
        short2 v0_3[1];
        v0_3[0] = short2(short(((s + 672u) * 3u + 0u) >> 5u), short(((s + 672u) * 5u + 1u) >> 6u));
        Of3_0 r0 = linked_3_2(v0_0, make_Of3_0((s + 363u)), half(int(((s + 68u) * 3u + 0u) >> 5u & 1023u) - 512), v0_3[0]);
        s = s * 31u + fold_Of3_0(r0);
        s = s * 31u + uint(v0_0[0][0]);
        s = s * 31u + uint(v0_0[0][1]);
        s = s * 31u + uint(v0_0[0][2]);
        s = s * 31u + uint(v0_0[1][0]);
        s = s * 31u + uint(v0_0[1][1]);
        s = s * 31u + uint(v0_0[1][2]);
        s = s * 31u + uint(v0_3[0][0]);
        s = s * 31u + uint(v0_3[0][1]);
    }
    told[0] ^= s;
    {
        char4 r1 = linked_3_0(float(int(((s + 453u) * 3u + 0u) >> 5u & 1048575u) - 524288), make_Of3_0((s + 20u)));
        s = s * 31u + uint(r1[0]);
        s = s * 31u + uint(r1[1]);
        s = s * 31u + uint(r1[2]);
        s = s * 31u + uint(r1[3]);
    }
    told[1] ^= s;
    {
        linked_3_3(float2(float(int(((s + 168u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 168u) * 5u + 1u) >> 6u & 1048575u) - 524288)), float3(float(int(((s + 519u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 519u) * 5u + 1u) >> 6u & 1048575u) - 524288), float(int(((s + 519u) * 7u + 2u) >> 7u & 1048575u) - 524288)), float2(float(int(((s + 727u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 727u) * 5u + 1u) >> 6u & 1048575u) - 524288)), uint(((s + 968u) * 3u + 0u)));
    }
    told[2] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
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

[[visible]] uint linked_4_3(float p0, thread Of4_2 &p1);
[[visible]] void linked_4_2(Of4_0 p0, device int *p1, Of4_0 p2, Of4_2 p3);
[[visible]] short linked_4_1(Of4_1 p0);
kernel void wholes_4(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    device ulong4 *rooms [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    device ulong4 *room = rooms + i * 32u;
    uint s = given[i & 7u] ^ i * 28083u, told[4] = {};
    {
        Of4_2 v0_1[1];
        v0_1[0] = make_Of4_2((s + 602u));
        uint r0 = linked_4_3(float(int(((s + 61u) * 3u + 0u) >> 5u & 1048575u) - 524288), v0_1[0]);
        s = s * 31u + uint(r0);
        s = s * 31u + fold_Of4_2(v0_1[0]);
    }
    told[0] ^= s;
    {
        device int *v1_1 = (device int *)room;
        v1_1[0] = int(((s + 806u) * 3u + 0u));
        v1_1[1] = int(((s + 807u) * 3u + 0u));
        linked_4_2(make_Of4_0((s + 957u)), v1_1, make_Of4_0((s + 604u)), make_Of4_2((s + 179u)));
        s = s * 31u + uint(v1_1[0]);
        s = s * 31u + uint(v1_1[1]);
    }
    told[1] ^= s;
    {
        short r2 = linked_4_1(make_Of4_1((s + 358u)));
        s = s * 31u + uint(r2);
    }
    told[2] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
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

[[visible]] half2 linked_5_1(uchar2 p0, constant uint *p1, char4 p2);
[[visible]] Of5_0 linked_5_0(Of5_2 p0, Of5_1 p1, Of5_1 p2, device float *p3, Of5_2 p4);
kernel void wholes_5(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    device ulong4 *rooms [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    device ulong4 *room = rooms + i * 32u;
    uint s = given[i & 7u] ^ i * 50223u, told[4] = {};
    {
        half2 r0 = linked_5_1(uchar2(uchar(((s + 256u) * 3u + 0u) >> 5u), uchar(((s + 256u) * 5u + 1u) >> 6u)), (constant uint *)given, char4(char(((s + 226u) * 3u + 0u) >> 5u), char(((s + 226u) * 5u + 1u) >> 6u), char(((s + 226u) * 7u + 2u) >> 7u), char(((s + 226u) * 9u + 3u) >> 8u)));
        s = s * 31u + uint(int(r0[0]));
        s = s * 31u + uint(int(r0[1]));
    }
    told[0] ^= s;
    {
        device float *v1_3 = (device float *)room;
        v1_3[0] = float(int(((s + 115u) * 3u + 0u) >> 5u & 1048575u) - 524288);
        v1_3[1] = float(int(((s + 116u) * 3u + 0u) >> 5u & 1048575u) - 524288);
        Of5_0 r1 = linked_5_0(make_Of5_2((s + 576u)), make_Of5_1((s + 136u)), make_Of5_1((s + 928u)), v1_3, make_Of5_2((s + 189u)));
        s = s * 31u + fold_Of5_0(r1);
        s = s * 31u + uint(int(v1_3[0]));
        s = s * 31u + uint(int(v1_3[1]));
    }
    told[1] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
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

[[visible]] Of6_1 linked_6_3(thread float &p0, half4 p1, half p2, Of6_1 p3, thread Of6_0 *p4);
[[visible]] uint linked_6_4(uint p0, texture2d<ushort> p1);
[[visible]] Of6_0 linked_6_1(uint4 p0);
[[visible]] Of6_1 linked_6_2(Of6_0 p0, half p1, constant uint2 *p2, uchar4 p3);
kernel void wholes_6(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    texture2d<ushort> image [[texture(0)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 17535u, told[4] = {};
    {
        float v0_0[1];
        v0_0[0] = float(int(((s + 881u) * 3u + 0u) >> 5u & 1048575u) - 524288);
        Of6_0 v0_4[2];
        v0_4[0] = make_Of6_0((s + 775u));
        v0_4[1] = make_Of6_0((s + 776u));
        Of6_1 r0 = linked_6_3(v0_0[0], half4(half(int(((s + 497u) * 3u + 0u) >> 5u & 1023u) - 512), half(int(((s + 497u) * 5u + 1u) >> 6u & 1023u) - 512), half(int(((s + 497u) * 7u + 2u) >> 7u & 1023u) - 512), half(int(((s + 497u) * 9u + 3u) >> 8u & 1023u) - 512)), half(int(((s + 105u) * 3u + 0u) >> 5u & 1023u) - 512), make_Of6_1((s + 8u)), v0_4);
        s = s * 31u + fold_Of6_1(r0);
        s = s * 31u + uint(int(v0_0[0]));
        s = s * 31u + fold_Of6_0(v0_4[0]);
        s = s * 31u + fold_Of6_0(v0_4[1]);
    }
    told[0] ^= s;
    {
        uint r1 = linked_6_4(uint(((s + 746u) * 3u + 0u)), image);
        s = s * 31u + uint(r1);
    }
    told[1] ^= s;
    {
        Of6_0 r2 = linked_6_1(uint4(uint(((s + 355u) * 3u + 0u)), uint(((s + 355u) * 5u + 1u)), uint(((s + 355u) * 7u + 2u)), uint(((s + 355u) * 9u + 3u))));
        s = s * 31u + fold_Of6_0(r2);
    }
    told[2] ^= s;
    {
        Of6_1 r3 = linked_6_2(make_Of6_0((s + 948u)), half(int(((s + 906u) * 3u + 0u) >> 5u & 1023u) - 512), (constant uint2 *)given, uchar4(uchar(((s + 725u) * 3u + 0u) >> 5u), uchar(((s + 725u) * 5u + 1u) >> 6u), uchar(((s + 725u) * 7u + 2u) >> 7u), uchar(((s + 725u) * 9u + 3u) >> 8u)));
        s = s * 31u + fold_Of6_1(r3);
    }
    told[3] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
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

[[visible]] Of7_0 linked_7_1(thread char &p0, device uchar *p1);
[[visible]] Of7_0 linked_7_3(uchar3 p0, short p1, thread float4 *p2);
kernel void wholes_7(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    device ulong4 *rooms [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    device ulong4 *room = rooms + i * 32u;
    uint s = given[i & 7u] ^ i * 43707u, told[4] = {};
    {
        char v0_0[1];
        v0_0[0] = char(((s + 120u) * 3u + 0u) >> 5u);
        device uchar *v0_1 = (device uchar *)room;
        v0_1[0] = uchar(((s + 615u) * 3u + 0u) >> 5u);
        v0_1[1] = uchar(((s + 616u) * 3u + 0u) >> 5u);
        Of7_0 r0 = linked_7_1(v0_0[0], v0_1);
        s = s * 31u + fold_Of7_0(r0);
        s = s * 31u + uint(v0_0[0]);
        s = s * 31u + uint(v0_1[0]);
        s = s * 31u + uint(v0_1[1]);
    }
    told[0] ^= s;
    {
        float4 v1_2[2];
        v1_2[0] = float4(float(int(((s + 302u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 302u) * 5u + 1u) >> 6u & 1048575u) - 524288), float(int(((s + 302u) * 7u + 2u) >> 7u & 1048575u) - 524288), float(int(((s + 302u) * 9u + 3u) >> 8u & 1048575u) - 524288));
        v1_2[1] = float4(float(int(((s + 303u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 303u) * 5u + 1u) >> 6u & 1048575u) - 524288), float(int(((s + 303u) * 7u + 2u) >> 7u & 1048575u) - 524288), float(int(((s + 303u) * 9u + 3u) >> 8u & 1048575u) - 524288));
        Of7_0 r1 = linked_7_3(uchar3(uchar(((s + 148u) * 3u + 0u) >> 5u), uchar(((s + 148u) * 5u + 1u) >> 6u), uchar(((s + 148u) * 7u + 2u) >> 7u)), short(((s + 276u) * 3u + 0u) >> 5u), v1_2);
        s = s * 31u + fold_Of7_0(r1);
        s = s * 31u + uint(int(v1_2[0][0]));
        s = s * 31u + uint(int(v1_2[0][1]));
        s = s * 31u + uint(int(v1_2[0][2]));
        s = s * 31u + uint(int(v1_2[0][3]));
        s = s * 31u + uint(int(v1_2[1][0]));
        s = s * 31u + uint(int(v1_2[1][1]));
        s = s * 31u + uint(int(v1_2[1][2]));
        s = s * 31u + uint(int(v1_2[1][3]));
    }
    told[1] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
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

[[visible]] uchar linked_8_1(bool p0, uchar2 p1);
[[visible]] short linked_8_2(thread ushort &p0, Of8_1 p1, uint4 p2, Of8_2 p3);
[[visible]] void linked_8_0(ulong p0, float p1, bool p2, Of8_1 p3, threadgroup half3 *p4);
kernel void wholes_8(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    uint i [[thread_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]]) {
    threadgroup ulong4 all[512];
    threadgroup ulong4 *shared = all + lane * 32u;
    uint s = given[i & 7u] ^ i * 37061u, told[4] = {};
    {
        uchar r0 = linked_8_1(((((s + 748u) * 3u + 0u) >> 5u & 1u) != 0), uchar2(uchar(((s + 369u) * 3u + 0u) >> 5u), uchar(((s + 369u) * 5u + 1u) >> 6u)));
        s = s * 31u + uint(r0);
    }
    told[0] ^= s;
    {
        ushort v1_0[1];
        v1_0[0] = ushort(((s + 344u) * 3u + 0u) >> 5u);
        short r1 = linked_8_2(v1_0[0], make_Of8_1((s + 950u)), uint4(uint(((s + 146u) * 3u + 0u)), uint(((s + 146u) * 5u + 1u)), uint(((s + 146u) * 7u + 2u)), uint(((s + 146u) * 9u + 3u))), make_Of8_2((s + 264u)));
        s = s * 31u + uint(r1);
        s = s * 31u + uint(v1_0[0]);
    }
    told[1] ^= s;
    {
        threadgroup half3 *v2_4 = (threadgroup half3 *)shared;
        v2_4[0] = half3(half(int(((s + 285u) * 3u + 0u) >> 5u & 1023u) - 512), half(int(((s + 285u) * 5u + 1u) >> 6u & 1023u) - 512), half(int(((s + 285u) * 7u + 2u) >> 7u & 1023u) - 512));
        v2_4[1] = half3(half(int(((s + 286u) * 3u + 0u) >> 5u & 1023u) - 512), half(int(((s + 286u) * 5u + 1u) >> 6u & 1023u) - 512), half(int(((s + 286u) * 7u + 2u) >> 7u & 1023u) - 512));
        linked_8_0(ulong(ulong(((s + 261u) * 3u + 0u)) << 32 | ulong(((s + 261u) * 3u + 0u) ^ 0x5a5a5a5au)), float(int(((s + 258u) * 3u + 0u) >> 5u & 1048575u) - 524288), ((((s + 357u) * 3u + 0u) >> 5u & 1u) != 0), make_Of8_1((s + 393u)), v2_4);
        s = s * 31u + uint(int(v2_4[0][0]));
        s = s * 31u + uint(int(v2_4[0][1]));
        s = s * 31u + uint(int(v2_4[0][2]));
        s = s * 31u + uint(int(v2_4[1][0]));
        s = s * 31u + uint(int(v2_4[1][1]));
        s = s * 31u + uint(int(v2_4[1][2]));
    }
    told[2] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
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
kernel void wholes_9(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    texture2d<ushort> image [[texture(0)]],
    uint i [[thread_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]]) {
    threadgroup ulong4 all[512];
    threadgroup ulong4 *shared = all + lane * 32u;
    uint s = given[i & 7u] ^ i * 27975u, told[4] = {};
    {
        half v0_2[1];
        v0_2[0] = half(int(((s + 927u) * 3u + 0u) >> 5u & 1023u) - 512);
        Of9_1 r0 = linked_9_0(make_Of9_1((s + 403u)), image, v0_2[0], make_Of9_0((s + 360u)));
        s = s * 31u + fold_Of9_1(r0);
        s = s * 31u + uint(int(v0_2[0]));
    }
    told[0] ^= s;
    {
        threadgroup Of9_1 *v1_3 = (threadgroup Of9_1 *)shared;
        v1_3[0] = make_Of9_1((s + 50u));
        v1_3[1] = make_Of9_1((s + 51u));
        half v1_4[1];
        v1_4[0] = half(int(((s + 565u) * 3u + 0u) >> 5u & 1023u) - 512);
        linked_9_1(make_Of9_0((s + 481u)), (constant uint *)given, (constant uint *)given, v1_3, v1_4[0]);
        s = s * 31u + fold_Of9_1(v1_3[0]);
        s = s * 31u + fold_Of9_1(v1_3[1]);
        s = s * 31u + uint(int(v1_4[0]));
    }
    told[1] ^= s;
    {
        ulong v2_2[1];
        v2_2[0] = ulong(ulong(((s + 892u) * 3u + 0u)) << 32 | ulong(((s + 892u) * 3u + 0u) ^ 0x5a5a5a5au));
        Of9_1 r2 = linked_9_2(make_Of9_0((s + 970u)), (constant uint *)given, v2_2[0], (constant uint *)given, uchar(((s + 17u) * 3u + 0u) >> 5u));
        s = s * 31u + fold_Of9_1(r2);
        s = s * 31u + uint(v2_2[0] ^ v2_2[0] >> 32);
    }
    told[2] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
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
kernel void wholes_10(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    texture2d<ushort> image [[texture(0)]],
    device ulong4 *rooms [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    device ulong4 *room = rooms + i * 32u;
    uint s = given[i & 7u] ^ i * 63179u, told[4] = {};
    {
        device float2 *v0_2 = (device float2 *)room;
        v0_2[0] = float2(float(int(((s + 369u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 369u) * 5u + 1u) >> 6u & 1048575u) - 524288));
        v0_2[1] = float2(float(int(((s + 370u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 370u) * 5u + 1u) >> 6u & 1048575u) - 524288));
        Of10_1 r0 = linked_10_0(make_Of10_1((s + 800u)), make_Of10_1((s + 56u)), v0_2, (constant uint2 *)given);
        s = s * 31u + fold_Of10_1(r0);
        s = s * 31u + uint(int(v0_2[0][0]));
        s = s * 31u + uint(int(v0_2[0][1]));
        s = s * 31u + uint(int(v0_2[1][0]));
        s = s * 31u + uint(int(v0_2[1][1]));
    }
    told[0] ^= s;
    {
        Of10_0 v1_0[2];
        v1_0[0] = make_Of10_0((s + 467u));
        v1_0[1] = make_Of10_0((s + 468u));
        Of10_0 r1 = linked_10_1(v1_0, (constant uint *)given, image);
        s = s * 31u + fold_Of10_0(r1);
        s = s * 31u + fold_Of10_0(v1_0[0]);
        s = s * 31u + fold_Of10_0(v1_0[1]);
    }
    told[1] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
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
kernel void wholes_11(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    device ulong4 *rooms [[buffer(2)]],
    uint i [[thread_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]]) {
    threadgroup ulong4 all[512];
    threadgroup ulong4 *shared = all + lane * 32u;
    device ulong4 *room = rooms + i * 32u;
    uint s = given[i & 7u] ^ i * 40079u, told[4] = {};
    {
        device uchar *v0_3 = (device uchar *)room;
        v0_3[0] = uchar(((s + 803u) * 3u + 0u) >> 5u);
        v0_3[1] = uchar(((s + 804u) * 3u + 0u) >> 5u);
        threadgroup Of11_0 *v0_4 = (threadgroup Of11_0 *)shared;
        v0_4[0] = make_Of11_0((s + 19u));
        v0_4[1] = make_Of11_0((s + 20u));
        ushort r0 = linked_11_0(uchar4(uchar(((s + 550u) * 3u + 0u) >> 5u), uchar(((s + 550u) * 5u + 1u) >> 6u), uchar(((s + 550u) * 7u + 2u) >> 7u), uchar(((s + 550u) * 9u + 3u) >> 8u)), half(int(((s + 347u) * 3u + 0u) >> 5u & 1023u) - 512), int4(int(((s + 340u) * 3u + 0u)), int(((s + 340u) * 5u + 1u)), int(((s + 340u) * 7u + 2u)), int(((s + 340u) * 9u + 3u))), v0_3, v0_4);
        s = s * 31u + uint(r0);
        s = s * 31u + uint(v0_3[0]);
        s = s * 31u + uint(v0_3[1]);
        s = s * 31u + fold_Of11_0(v0_4[0]);
        s = s * 31u + fold_Of11_0(v0_4[1]);
    }
    told[0] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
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

[[visible]] half2 linked_12_1(float p0, char p1, bool p2, constant uint2 *p3, texture2d<ushort> p4);
[[visible]] Of12_0 linked_12_0(uchar p0, thread Of12_0 &p1);
[[visible]] Of12_0 linked_12_2(thread Of12_0 &p0, Of12_0 p1, texture2d<ushort> p2, Of12_0 p3, Of12_0 p4);
kernel void wholes_12(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    texture2d<ushort> image [[texture(0)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 16015u, told[4] = {};
    {
        half2 r0 = linked_12_1(float(int(((s + 728u) * 3u + 0u) >> 5u & 1048575u) - 524288), char(((s + 988u) * 3u + 0u) >> 5u), ((((s + 817u) * 3u + 0u) >> 5u & 1u) != 0), (constant uint2 *)given, image);
        s = s * 31u + uint(int(r0[0]));
        s = s * 31u + uint(int(r0[1]));
    }
    told[0] ^= s;
    {
        Of12_0 v1_1[1];
        v1_1[0] = make_Of12_0((s + 857u));
        Of12_0 r1 = linked_12_0(uchar(((s + 252u) * 3u + 0u) >> 5u), v1_1[0]);
        s = s * 31u + fold_Of12_0(r1);
        s = s * 31u + fold_Of12_0(v1_1[0]);
    }
    told[1] ^= s;
    {
        Of12_0 v2_0[1];
        v2_0[0] = make_Of12_0((s + 868u));
        Of12_0 r2 = linked_12_2(v2_0[0], make_Of12_0((s + 311u)), image, make_Of12_0((s + 576u)), make_Of12_0((s + 412u)));
        s = s * 31u + fold_Of12_0(r2);
        s = s * 31u + fold_Of12_0(v2_0[0]);
    }
    told[2] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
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

[[visible]] Of13_0 linked_13_1(thread half &p0, threadgroup long *p1, constant uint2 *p2, char p3, uchar3 p4);
[[visible]] long3 linked_13_3(Of13_1 p0, thread float4 *p1);
[[visible]] float4 linked_13_0(char p0, Of13_0 p1, ushort4 p2, Of13_0 p3, uint3 p4);
kernel void wholes_13(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    uint i [[thread_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]]) {
    threadgroup ulong4 all[512];
    threadgroup ulong4 *shared = all + lane * 32u;
    uint s = given[i & 7u] ^ i * 20633u, told[4] = {};
    {
        half v0_0[1];
        v0_0[0] = half(int(((s + 905u) * 3u + 0u) >> 5u & 1023u) - 512);
        threadgroup long *v0_1 = (threadgroup long *)shared;
        v0_1[0] = long(ulong(((s + 897u) * 3u + 0u)) << 32 | ulong(((s + 897u) * 3u + 0u) ^ 0x5a5a5a5au));
        v0_1[1] = long(ulong(((s + 898u) * 3u + 0u)) << 32 | ulong(((s + 898u) * 3u + 0u) ^ 0x5a5a5a5au));
        Of13_0 r0 = linked_13_1(v0_0[0], v0_1, (constant uint2 *)given, char(((s + 60u) * 3u + 0u) >> 5u), uchar3(uchar(((s + 454u) * 3u + 0u) >> 5u), uchar(((s + 454u) * 5u + 1u) >> 6u), uchar(((s + 454u) * 7u + 2u) >> 7u)));
        s = s * 31u + fold_Of13_0(r0);
        s = s * 31u + uint(int(v0_0[0]));
        s = s * 31u + uint(ulong(v0_1[0]) ^ ulong(v0_1[0]) >> 32);
        s = s * 31u + uint(ulong(v0_1[1]) ^ ulong(v0_1[1]) >> 32);
    }
    told[0] ^= s;
    {
        float4 v1_1[2];
        v1_1[0] = float4(float(int(((s + 167u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 167u) * 5u + 1u) >> 6u & 1048575u) - 524288), float(int(((s + 167u) * 7u + 2u) >> 7u & 1048575u) - 524288), float(int(((s + 167u) * 9u + 3u) >> 8u & 1048575u) - 524288));
        v1_1[1] = float4(float(int(((s + 168u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 168u) * 5u + 1u) >> 6u & 1048575u) - 524288), float(int(((s + 168u) * 7u + 2u) >> 7u & 1048575u) - 524288), float(int(((s + 168u) * 9u + 3u) >> 8u & 1048575u) - 524288));
        long3 r1 = linked_13_3(make_Of13_1((s + 670u)), v1_1);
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
    }
    told[1] ^= s;
    {
        float4 r2 = linked_13_0(char(((s + 521u) * 3u + 0u) >> 5u), make_Of13_0((s + 213u)), ushort4(ushort(((s + 409u) * 3u + 0u) >> 5u), ushort(((s + 409u) * 5u + 1u) >> 6u), ushort(((s + 409u) * 7u + 2u) >> 7u), ushort(((s + 409u) * 9u + 3u) >> 8u)), make_Of13_0((s + 477u)), uint3(uint(((s + 126u) * 3u + 0u)), uint(((s + 126u) * 5u + 1u)), uint(((s + 126u) * 7u + 2u))));
        s = s * 31u + uint(int(r2[0]));
        s = s * 31u + uint(int(r2[1]));
        s = s * 31u + uint(int(r2[2]));
        s = s * 31u + uint(int(r2[3]));
    }
    told[2] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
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

[[visible]] Of14_1 linked_14_2(texture2d<ushort> p0, constant uint *p1, ushort p2, float2 p3, thread Of14_1 *p4);
[[visible]] long linked_14_0(float p0, Of14_1 p1, uchar3 p2, thread char3 &p3);
kernel void wholes_14(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    texture2d<ushort> image [[texture(0)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 49791u, told[4] = {};
    {
        Of14_1 v0_4[2];
        v0_4[0] = make_Of14_1((s + 52u));
        v0_4[1] = make_Of14_1((s + 53u));
        Of14_1 r0 = linked_14_2(image, (constant uint *)given, ushort(((s + 955u) * 3u + 0u) >> 5u), float2(float(int(((s + 251u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 251u) * 5u + 1u) >> 6u & 1048575u) - 524288)), v0_4);
        s = s * 31u + fold_Of14_1(r0);
        s = s * 31u + fold_Of14_1(v0_4[0]);
        s = s * 31u + fold_Of14_1(v0_4[1]);
    }
    told[0] ^= s;
    {
        char3 v1_3[1];
        v1_3[0] = char3(char(((s + 634u) * 3u + 0u) >> 5u), char(((s + 634u) * 5u + 1u) >> 6u), char(((s + 634u) * 7u + 2u) >> 7u));
        long r1 = linked_14_0(float(int(((s + 799u) * 3u + 0u) >> 5u & 1048575u) - 524288), make_Of14_1((s + 328u)), uchar3(uchar(((s + 927u) * 3u + 0u) >> 5u), uchar(((s + 927u) * 5u + 1u) >> 6u), uchar(((s + 927u) * 7u + 2u) >> 7u)), v1_3[0]);
        s = s * 31u + uint(ulong(r1) ^ ulong(r1) >> 32);
        s = s * 31u + uint(v1_3[0][0]);
        s = s * 31u + uint(v1_3[0][1]);
        s = s * 31u + uint(v1_3[0][2]);
    }
    told[1] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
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

[[visible]] uint2 linked_15_3(thread ulong *p0, float3 p1, thread Of15_0 *p2, threadgroup Of15_0 *p3);
[[visible]] void linked_15_4(thread uint &p0, texture2d<ushort> p1, constant uint2 *p2, Of15_0 p3);
[[visible]] void linked_15_0(char p0, Of15_0 p1, Of15_0 p2, texture2d<ushort> p3);
[[visible]] short linked_15_2(Of15_0 p0, constant uint2 *p1, Of15_0 p2, thread Of15_0 &p3, uint p4);
kernel void wholes_15(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    texture2d<ushort> image [[texture(0)]],
    uint i [[thread_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]]) {
    threadgroup ulong4 all[512];
    threadgroup ulong4 *shared = all + lane * 32u;
    uint s = given[i & 7u] ^ i * 43685u, told[4] = {};
    {
        ulong v0_0[2];
        v0_0[0] = ulong(ulong(((s + 526u) * 3u + 0u)) << 32 | ulong(((s + 526u) * 3u + 0u) ^ 0x5a5a5a5au));
        v0_0[1] = ulong(ulong(((s + 527u) * 3u + 0u)) << 32 | ulong(((s + 527u) * 3u + 0u) ^ 0x5a5a5a5au));
        Of15_0 v0_2[2];
        v0_2[0] = make_Of15_0((s + 763u));
        v0_2[1] = make_Of15_0((s + 764u));
        threadgroup Of15_0 *v0_3 = (threadgroup Of15_0 *)shared;
        v0_3[0] = make_Of15_0((s + 723u));
        v0_3[1] = make_Of15_0((s + 724u));
        uint2 r0 = linked_15_3(v0_0, float3(float(int(((s + 177u) * 3u + 0u) >> 5u & 1048575u) - 524288), float(int(((s + 177u) * 5u + 1u) >> 6u & 1048575u) - 524288), float(int(((s + 177u) * 7u + 2u) >> 7u & 1048575u) - 524288)), v0_2, v0_3);
        s = s * 31u + uint(r0[0]);
        s = s * 31u + uint(r0[1]);
        s = s * 31u + uint(v0_0[0] ^ v0_0[0] >> 32);
        s = s * 31u + uint(v0_0[1] ^ v0_0[1] >> 32);
        s = s * 31u + fold_Of15_0(v0_2[0]);
        s = s * 31u + fold_Of15_0(v0_2[1]);
        s = s * 31u + fold_Of15_0(v0_3[0]);
        s = s * 31u + fold_Of15_0(v0_3[1]);
    }
    told[0] ^= s;
    {
        uint v1_0[1];
        v1_0[0] = uint(((s + 448u) * 3u + 0u));
        linked_15_4(v1_0[0], image, (constant uint2 *)given, make_Of15_0((s + 599u)));
        s = s * 31u + uint(v1_0[0]);
    }
    told[1] ^= s;
    {
        linked_15_0(char(((s + 604u) * 3u + 0u) >> 5u), make_Of15_0((s + 186u)), make_Of15_0((s + 328u)), image);
    }
    told[2] ^= s;
    {
        Of15_0 v3_3[1];
        v3_3[0] = make_Of15_0((s + 777u));
        short r3 = linked_15_2(make_Of15_0((s + 996u)), (constant uint2 *)given, make_Of15_0((s + 407u)), v3_3[0], uint(((s + 990u) * 3u + 0u)));
        s = s * 31u + uint(r3);
        s = s * 31u + fold_Of15_0(v3_3[0]);
    }
    told[3] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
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

[[visible]] void linked_16_4(thread char4 *p0);
[[visible]] float linked_16_2(uint3 p0);
kernel void wholes_16(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 35225u, told[4] = {};
    {
        char4 v0_0[2];
        v0_0[0] = char4(char(((s + 315u) * 3u + 0u) >> 5u), char(((s + 315u) * 5u + 1u) >> 6u), char(((s + 315u) * 7u + 2u) >> 7u), char(((s + 315u) * 9u + 3u) >> 8u));
        v0_0[1] = char4(char(((s + 316u) * 3u + 0u) >> 5u), char(((s + 316u) * 5u + 1u) >> 6u), char(((s + 316u) * 7u + 2u) >> 7u), char(((s + 316u) * 9u + 3u) >> 8u));
        linked_16_4(v0_0);
        s = s * 31u + uint(v0_0[0][0]);
        s = s * 31u + uint(v0_0[0][1]);
        s = s * 31u + uint(v0_0[0][2]);
        s = s * 31u + uint(v0_0[0][3]);
        s = s * 31u + uint(v0_0[1][0]);
        s = s * 31u + uint(v0_0[1][1]);
        s = s * 31u + uint(v0_0[1][2]);
        s = s * 31u + uint(v0_0[1][3]);
    }
    told[0] ^= s;
    {
        float r1 = linked_16_2(uint3(uint(((s + 92u) * 3u + 0u)), uint(((s + 92u) * 5u + 1u)), uint(((s + 92u) * 7u + 2u))));
        s = s * 31u + uint(int(r1));
    }
    told[1] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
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
kernel void wholes_17(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    texture2d<ushort> image [[texture(0)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 51435u, told[4] = {};
    {
        bool v0_0[2];
        v0_0[0] = ((((s + 901u) * 3u + 0u) >> 5u & 1u) != 0);
        v0_0[1] = ((((s + 902u) * 3u + 0u) >> 5u & 1u) != 0);
        Of17_1 r0 = linked_17_0(v0_0, float(int(((s + 418u) * 3u + 0u) >> 5u & 1048575u) - 524288), ushort2(ushort(((s + 745u) * 3u + 0u) >> 5u), ushort(((s + 745u) * 5u + 1u) >> 6u)), make_Of17_0((s + 854u)), (constant uint2 *)given);
        s = s * 31u + fold_Of17_1(r0);
        s = s * 31u + uint(v0_0[0]);
        s = s * 31u + uint(v0_0[1]);
    }
    told[0] ^= s;
    {
        half2 r1 = linked_17_1(make_Of17_0((s + 486u)), make_Of17_1((s + 851u)), image, make_Of17_0((s + 900u)));
        s = s * 31u + uint(int(r1[0]));
        s = s * 31u + uint(int(r1[1]));
    }
    told[1] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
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
kernel void wholes_18(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 28173u, told[4] = {};
    {
        float3 r0 = linked_18_0((constant uint *)given);
        s = s * 31u + uint(int(r0[0]));
        s = s * 31u + uint(int(r0[1]));
        s = s * 31u + uint(int(r0[2]));
    }
    told[0] ^= s;
    {
        float2 r1 = linked_18_1(make_Of18_0((s + 585u)), uint3(uint(((s + 171u) * 3u + 0u)), uint(((s + 171u) * 5u + 1u)), uint(((s + 171u) * 7u + 2u))));
        s = s * 31u + uint(int(r1[0]));
        s = s * 31u + uint(int(r1[1]));
    }
    told[1] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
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

[[visible]] Of19_1 linked_19_3(constant uint *p0, short p1);
[[visible]] void linked_19_4(thread int2 *p0);
[[visible]] Of19_1 linked_19_2(thread ulong *p0);
[[visible]] float linked_19_1(uchar4 p0, float p1, Of19_2 p2);
kernel void wholes_19(device uint4 *out [[buffer(0)]],
    constant uint *given [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    uint s = given[i & 7u] ^ i * 4411u, told[4] = {};
    {
        Of19_1 r0 = linked_19_3((constant uint *)given, short(((s + 54u) * 3u + 0u) >> 5u));
        s = s * 31u + fold_Of19_1(r0);
    }
    told[0] ^= s;
    {
        int2 v1_0[2];
        v1_0[0] = int2(int(((s + 338u) * 3u + 0u)), int(((s + 338u) * 5u + 1u)));
        v1_0[1] = int2(int(((s + 339u) * 3u + 0u)), int(((s + 339u) * 5u + 1u)));
        linked_19_4(v1_0);
        s = s * 31u + uint(v1_0[0][0]);
        s = s * 31u + uint(v1_0[0][1]);
        s = s * 31u + uint(v1_0[1][0]);
        s = s * 31u + uint(v1_0[1][1]);
    }
    told[1] ^= s;
    {
        ulong v2_0[2];
        v2_0[0] = ulong(ulong(((s + 985u) * 3u + 0u)) << 32 | ulong(((s + 985u) * 3u + 0u) ^ 0x5a5a5a5au));
        v2_0[1] = ulong(ulong(((s + 986u) * 3u + 0u)) << 32 | ulong(((s + 986u) * 3u + 0u) ^ 0x5a5a5a5au));
        Of19_1 r2 = linked_19_2(v2_0);
        s = s * 31u + fold_Of19_1(r2);
        s = s * 31u + uint(v2_0[0] ^ v2_0[0] >> 32);
        s = s * 31u + uint(v2_0[1] ^ v2_0[1] >> 32);
    }
    told[2] ^= s;
    {
        float r3 = linked_19_1(uchar4(uchar(((s + 360u) * 3u + 0u) >> 5u), uchar(((s + 360u) * 5u + 1u) >> 6u), uchar(((s + 360u) * 7u + 2u) >> 7u), uchar(((s + 360u) * 9u + 3u) >> 8u)), float(int(((s + 990u) * 3u + 0u) >> 5u & 1048575u) - 524288), make_Of19_2((s + 385u)));
        s = s * 31u + uint(int(r3));
    }
    told[3] ^= s;
    out[i] = uint4(told[0], told[1], told[2], told[3]);
}
