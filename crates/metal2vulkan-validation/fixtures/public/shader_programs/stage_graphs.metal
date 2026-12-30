// metal-std: metal4.0
//
// Owned fixture: draws that read their way through argument buffers, drawn by lot by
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

struct walks_0_s1 {
    ulong m0;
    texture1d_array<half> m1;
    depth2d<float> m2;
};

struct walks_0_s0 {
    uchar3 m0;
    const device walks_0_s1 * m1;
    constant walks_0_s1 * m2;
    uchar2 m3;
    const device walks_0_s1 * m4[3];
    constant walks_0_s0 * m5;
    uint m6;
};

static uint walks_0_f0(uint x) {
    return x;
}

static uint walks_0_f1(uint x) {
    return x;
}

fragment void walks_0(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant walks_0_s0 *b0 [[buffer(2)]],
    const device walks_0_s1 *b1 [[buffer(3)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
        uint h = mix(i * 21552u + in[3]);
        constant walks_0_s0 *v2 = (h >> 12 & 1) ? &b0[(h >> 11) % 5] : &b0[in[0] % 5];
        const device walks_0_s1 *v3 = (h >> 17 & 1) ? &(*v2).m4[2][0] : &b1[(h >> 15) % 3];
        uint word = uint((*v3).m0 ^ (*v3).m0 >> 32);
        out[i * 8u + 0u] = word ^ h;
    }
    {
        uint h = mix(i * 59767u + in[1]);
        const device walks_0_s1 *v4[2] = {&b0[in[7] % 5].m4[0][0], &b1[in[6] % 3]};
        uint word = walks_0_f0(uint(v4[h >> 12 & 1][0].m0 ^ v4[h >> 12 & 1][0].m0 >> 32));
        out[i * 8u + 1u] = word ^ h;
    }
    {
        uint h = mix(i * 6584u + in[6]);
        constant walks_0_s0 &v6 = b0[3];
        depth2d<float> v8 = (*v6.m4[(h >> 14) % 3]).m2;
        uint word = uint(v8.read(uint2(mix(h + 0u) % v8.get_width(), mix(h + 1u) % v8.get_height())) * 4096.0f);
        out[i * 8u + 2u] = word ^ h;
    }
    {
        uint h = mix(i * 4289u + in[7]);
        const device walks_0_s1 &v9 = b1[2];
        texture1d_array<half> v10 = v9.m1;
        uint word = uint(v10.read(mix(h + 0u) % v10.get_width(), (h >> 24) % v10.get_array_size()).w);
        out[i * 8u + 3u] = word ^ h;
    }
    {
        uint h = mix(i * 16731u + in[2]);
        constant walks_0_s0 *v11 = &b0[in[7] % 5];
        for (uint k = 0; k < 1 && v11->m5; k++) v11 = v11->m5;
        uint word = walks_0_f1(uint((*v11).m0[1]));
        out[i * 8u + 4u] = word ^ h;
    }
    {
        uint h = mix(i * 24017u + in[0]);
        constant walks_0_s1 *v14[2] = {&b0[in[4] % 5].m2[0], &b0[2].m2[1]};
        const device walks_0_s1 &v17 = (*b0[in[5] % 5].m4[(h >> 7) % 3]);
        depth2d<float> v15 = array<depth2d<float>, 2>{v14[h >> 8 & 1][0].m2, v17.m2}[h >> 8 & 1];
        uint word = uint(v15.read(uint2(mix(h + 0u) % v15.get_width(), mix(h + 1u) % v15.get_height())) * 4096.0f);
        out[i * 8u + 5u] = word ^ h;
    }
    {
        uint h = mix(i * 49218u + in[4]);
        const device walks_0_s1 *v19 = (h >> 23 & 1) ? &b1[in[1] % 3] : &b0[in[6] % 5].m1[0];
        depth2d<float> v20 = (h >> 15 & 1) ? b1[2].m2 : (*v19).m2;
        uint word = uint(v20.read(uint2(mix(h + 0u) % v20.get_width(), mix(h + 1u) % v20.get_height())) * 4096.0f);
        out[i * 8u + 6u] = word ^ h;
    }
    {
        uint h = mix(i * 13247u + in[7]);
        const device walks_0_s1 *v23 = (h >> 4 & 1) ? &b0[(h >> 10) % 5].m1[in[3] % 2] : &b0[in[5] % 5].m4[(h >> 1) % 3][1];
        uint word = uint((*v23).m0 ^ (*v23).m0 >> 32);
        out[i * 8u + 7u] = word ^ h;
    }
}

struct walks_1_s1 {
    int4 m0;
    bool m1;
    texture2d_array<float> m2;
    packed_char2 m3;
    const device uchar * m4[3];
};

struct walks_1_s0 {
    const device walks_1_s1 * m0[4];
    device uint * m1;
    short3 m2;
    float m3[3];
    const device walks_1_s1 * m4;
};

vertex void walks_1(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    const device walks_1_s0 *b0 [[buffer(2)]],
    uint i [[vertex_id]]) {
    {
        uint h = mix(i * 13299u + in[5]);
        walks_1_s1 v3 = b0[1].m4[0];
        texture2d_array<float> v4 = v3.m2;
        uint word = uint(v4.read(uint2(mix(h + 0u) % v4.get_width(), mix(h + 1u) % v4.get_height()), (h >> 24) % v4.get_array_size()).x);
        out[i * 8u + 0u] = word ^ h;
    }
    {
        uint h = mix(i * 3528u + in[6]);
        texture2d_array<float> v7 = b0[1].m0[in[7] % 4][in[3] % 2].m2;
        uint word = v7.get_width();
        out[i * 8u + 1u] = word ^ h;
    }
    {
        uint h = mix(i * 15810u + in[0]);
        const device walks_1_s0 &v9 = b0[(h >> 8) % 3];
        uint word = uint((*v9.m4[0].m4[(h >> 11) % 3]));
        b0[1].m1[i * 8u + 2u] = word ^ h;
    }
    {
        uint h = mix(i * 28447u + in[0]);
        const device walks_1_s0 *v11 = (h >> 5 & 1) ? &b0[(h >> 2) % 3] : &b0[in[3] % 3];
        const device walks_1_s1 *v12[2] = {&b0[in[5] % 3].m0[(h >> 2) % 4][0], &(*v11).m0[2][(h >> 1) % 2]};
        texture2d_array<float> v13 = v12[h >> 2 & 1][0].m2;
        uint word = v13.get_height();
        b0[(h >> 4) % 3].m1[i * 8u + 3u] = word ^ h;
    }
    {
        uint h = mix(i * 27977u + in[2]);
        const device walks_1_s1 *v15 = (h >> 18 & 1) ? &b0[2].m4[1] : &b0[2].m0[(h >> 4) % 4][0];
        texture2d_array<float> v16 = (*v15).m2;
        uint word = uint(v16.read(uint2(mix(h + 0u) % v16.get_width(), mix(h + 1u) % v16.get_height()), (h >> 24) % v16.get_array_size()).x);
        b0[0].m1[i * 8u + 4u] = word ^ h;
    }
    {
        uint h = mix(i * 23149u + in[0]);
        const device walks_1_s0 *v17[2] = {&b0[(h >> 21) % 3], &b0[in[0] % 3]};
        const device walks_1_s1 *v18 = (h >> 20 & 1) ? &v17[h >> 14 & 1][0].m4[1] : &b0[(h >> 7) % 3].m0[in[5] % 4][(h >> 7) % 2];
        const device walks_1_s1 *v21[2] = {&b0[(h >> 17) % 3].m4[(h >> 20) % 2], &b0[(h >> 14) % 3].m4[1]};
        texture2d_array<float> v19 = (h >> 22 & 1) ? v21[h >> 14 & 1][0].m2 : (*v18).m2;
        uint word = uint(v19.read(uint2(mix(h + 0u) % v19.get_width(), mix(h + 1u) % v19.get_height()), (h >> 24) % v19.get_array_size()).y);
        b0[in[4] % 3].m1[i * 8u + 5u] = word ^ h;
    }
    {
        uint h = mix(i * 43930u + in[5]);
        const device walks_1_s0 &v22 = b0[(h >> 6) % 3];
        uint word = uint(v22.m2[0]);
        out[i * 8u + 6u] = word ^ h;
    }
    {
        uint h = mix(i * 26609u + in[2]);
        const device walks_1_s0 &v23 = b0[(h >> 15) % 3];
        const device walks_1_s1 *v24 = (h >> 0 & 1) ? &v23.m4[1] : &b0[1].m0[(h >> 1) % 4][0];
        texture2d_array<float> v25 = (*v24).m2;
        uint word = uint(v25.read(uint2(mix(h + 0u) % v25.get_width(), mix(h + 1u) % v25.get_height()), (h >> 24) % v25.get_array_size()).x);
        b0[in[5] % 3].m1[i * 8u + 7u] = word ^ h;
    }
}

struct walks_2_s2 {
    texture2d_array<int> m0;
    short3 m1;
    ulong m2;
    bool m3;
};

struct walks_2_s1 {
    const device walks_2_s2 * m0;
    sampler m1;
    texture1d_array<float> m2;
    bool m3;
    bool m4;
};

struct walks_2_s0 {
    constant walks_2_s2 * m0;
    device uint * m1;
    const device walks_2_s2 * m2;
    ulong m3;
    sampler m4;
    uint m5[2];
};

static uint walks_2_f0(uint x) {
    return x;
}

static uint walks_2_f1(uint x) {
    return x;
}

static uint walks_2_f2(uint x) {
    return x;
}

fragment void walks_2(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant walks_2_s0 *b0 [[buffer(2)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
        uint h = mix(i * 10330u + in[3]);
        constant walks_2_s0 &v1 = b0[(h >> 6) % 5];
        constant walks_2_s2 &v5 = b0[4].m0[(h >> 1) % 2];
        texture2d_array<int> v3 = array<texture2d_array<int>, 2>{(*v1.m0).m0, v5.m0}[h >> 12 & 1];
        uint word = v3.get_width();
        out[i * 8u + 0u] = word ^ h;
    }
    {
        uint h = mix(i * 47637u + in[6]);
        walks_2_s0 v6 = b0[(h >> 7) % 5];
        constant walks_2_s2 *v7 = (h >> 9 & 1) ? &v6.m0[0] : &b0[(h >> 22) % 5].m0[0];
        uint word = walks_2_f0(uint((*v7).m3));
        b0[in[2] % 5].m1[i * 8u + 1u] = word ^ h;
    }
    {
        uint h = mix(i * 29288u + in[0]);
        constant walks_2_s2 *v9 = (h >> 21 & 1) ? &b0[3].m0[0] : &b0[in[7] % 5].m0[1];
        uint word = walks_2_f1(uint((*v9).m1[0]));
        out[i * 8u + 2u] = word ^ h;
    }
    {
        uint h = mix(i * 34843u + in[2]);
        constant walks_2_s0 &v10 = b0[in[7] % 5];
        uint word = walks_2_f2(uint(v10.m2[0].m3));
        b0[(h >> 0) % 5].m1[i * 8u + 3u] = word ^ h;
    }
    {
        uint h = mix(i * 10153u + in[0]);
        constant walks_2_s2 *v13 = (h >> 1 & 1) ? &b0[4].m0[(h >> 21) % 2] : &(*b0[in[3] % 5].m0);
        constant walks_2_s0 *v15 = (h >> 3 & 1) ? &b0[1] : &b0[(h >> 0) % 5];
        constant walks_2_s2 *v16 = (h >> 12 & 1) ? &(*v15).m0[0] : &(*b0[(h >> 18) % 5].m0);
        texture2d_array<int> v14 = (h >> 0 & 1) ? (*v16).m0 : (*v13).m0;
        uint word = v14.get_height();
        b0[2].m1[i * 8u + 4u] = word ^ h;
    }
    {
        uint h = mix(i * 65511u + in[0]);
        constant walks_2_s0 *v17 = (h >> 19 & 1) ? &b0[(h >> 16) % 5] : &b0[4];
        const device walks_2_s2 *v18 = (h >> 9 & 1) ? &(*v17).m2[0] : &(*b0[(h >> 8) % 5].m2);
        texture2d_array<int> v19 = (*v18).m0;
        uint word = v19.get_width();
        b0[(h >> 20) % 5].m1[i * 8u + 5u] = word ^ h;
    }
    {
        uint h = mix(i * 52514u + in[7]);
        const device walks_2_s2 *v21 = (h >> 14 & 1) ? &b0[(h >> 18) % 5].m2[0] : &b0[in[7] % 5].m2[0];
        texture2d_array<int> v22 = (*v21).m0;
        uint word = uint(v22.read(uint2(mix(h + 0u) % v22.get_width(), mix(h + 1u) % v22.get_height()), (h >> 24) % v22.get_array_size()).x);
        b0[(h >> 12) % 5].m1[i * 8u + 6u] = word ^ h;
    }
    {
        uint h = mix(i * 17613u + in[1]);
        constant walks_2_s0 *v23[2] = {&b0[(h >> 7) % 5], &b0[in[6] % 5]};
        texture2d_array<int> v25 = v23[h >> 0 & 1][0].m0[-1].m0;
        uint word = v25.get_width();
        b0[1].m1[i * 8u + 7u] = word ^ h;
    }
}

struct walks_3_s1 {
    const device uint * m0;
    bool m1[3];
    const device walks_3_s1 * m2;
    short4 m3;
    uint m4[3];
};

struct walks_3_s0 {
    const device walks_3_s1 * m0;
    sampler m1;
    constant walks_3_s0 * m2;
    half3 m3;
    const device ushort * m4[3];
    bool m5;
    const device walks_3_s1 * m6;
    const device walks_3_s1 * m7;
    bool m8;
};

static uint walks_3_f0(uint x) {
    return x;
}

vertex void walks_3(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant walks_3_s0 *b0 [[buffer(2)]],
    const device walks_3_s1 *b1 [[buffer(3)]],
    uint i [[vertex_id]]) {
    {
        uint h = mix(i * 28632u + in[7]);
        constant walks_3_s0 *v1[2] = {&b0[1], &b0[in[1] % 3]};
        uint word = walks_3_f0(uint(v1[h >> 1 & 1][0].m4[(h >> 5) % 3][0]));
        out[i * 8u + 0u] = word ^ h;
    }
    {
        uint h = mix(i * 40130u + in[5]);
        uint word = uint(b1[in[0] % 5].m4[(h >> 5) % 3]);
        out[i * 8u + 1u] = word ^ h;
    }
    {
        uint h = mix(i * 19607u + in[2]);
        constant walks_3_s0 *v5 = &b0[0];
        for (uint k = 0; k < 1 && v5->m2; k++) v5 = v5->m2;
        walks_3_s1 v6 = (*v5).m7[0];
        uint word = uint(v6.m0[(h >> 16) % 2]);
        out[i * 8u + 2u] = word ^ h;
    }
    {
        uint h = mix(i * 15890u + in[2]);
        const device walks_3_s1 *v8 = (h >> 20 & 1) ? &b1[(h >> 0) % 5] : &b0[1].m7[in[1] % 2];
        uint word = uint((*v8).m0[1]);
        out[i * 8u + 3u] = word ^ h;
    }
    {
        uint h = mix(i * 20700u + in[7]);
        uint word = uint((*b0[(h >> 7) % 3].m7).m0[0]);
        out[i * 8u + 4u] = word ^ h;
    }
    {
        uint h = mix(i * 57920u + in[0]);
        const device walks_3_s1 *v15 = (h >> 2 & 1) ? &b1[(h >> 22) % 5] : &b1[4];
        uint word = uint((*v15).m3.z);
        out[i * 8u + 5u] = word ^ h;
    }
    {
        uint h = mix(i * 22509u + in[7]);
        const device walks_3_s1 *v19 = (h >> 10 & 1) ? &b1[3] : &b0[(h >> 20) % 3].m6[1];
        uint word = uint((*v19).m4[1]);
        out[i * 8u + 6u] = word ^ h;
    }
    {
        uint h = mix(i * 4610u + in[7]);
        constant walks_3_s0 *v20[2] = {&b0[(h >> 23) % 3], &b0[(h >> 3) % 3]};
        uint word = uint(v20[h >> 4 & 1][0].m5);
        out[i * 8u + 7u] = word ^ h;
    }
}

struct walks_4_s2 {
    short3 m0;
    depth2d_array<float> m1;
    packed_uchar2 m2[4];
    bool m3;
    int2 m4;
};

struct walks_4_s1 {
    const device int * m0;
    walks_4_s2 m1;
    ulong m2[4];
    constant walks_4_s2 * m3[4];
    float4 m4;
    constant ushort * m5[4];
};

struct walks_4_s0 {
    const device walks_4_s2 * m0;
    const device uint * m1;
    short m2[3];
    constant walks_4_s2 * m3;
    constant walks_4_s2 * m4;
    short2 m5[4];
    constant ushort * m6[3];
    device uint * m7;
};

static uint walks_4_f0(uint x) {
    return x;
}

static uint walks_4_f1(uint x) {
    return x;
}

fragment void walks_4(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant walks_4_s0 *b0 [[buffer(2)]],
    const device walks_4_s0 *b1 [[buffer(3)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
        uint h = mix(i * 32462u + in[7]);
        constant walks_4_s0 &v1 = b0[(h >> 6) % 4];
        uint word = uint(v1.m1[0]);
        out[i * 8u + 0u] = word ^ h;
    }
    {
        uint h = mix(i * 54620u + in[4]);
        walks_4_s2 v5 = b1[3].m4[0];
        depth2d_array<float> v6 = array<depth2d_array<float>, 2>{v5.m1, (*b1[in[4] % 4].m3).m1}[h >> 17 & 1];
        uint word = uint(v6.read(uint2(mix(h + 0u) % v6.get_width(), mix(h + 1u) % v6.get_height()), (h >> 24) % v6.get_array_size()) * 4096.0f);
        b0[in[3] % 4].m7[i * 8u + 1u] = word ^ h;
    }
    {
        uint h = mix(i * 41075u + in[1]);
        uint word = walks_4_f0(uint((*b0[(h >> 19) % 4].m3).m4.y));
        b0[(h >> 13) % 4].m7[i * 8u + 2u] = word ^ h;
    }
    {
        uint h = mix(i * 25102u + in[3]);
        constant walks_4_s2 *v16[2] = {&b1[in[6] % 4].m3[1], &b0[(h >> 16) % 4].m3[(h >> 0) % 2]};
        depth2d_array<float> v14 = (h >> 9 & 1) ? v16[h >> 7 & 1][0].m1 : b1[(h >> 13) % 4].m0[(h >> 9) % 2].m1;
        uint word = uint(v14.read(uint2(mix(h + 0u) % v14.get_width(), mix(h + 1u) % v14.get_height()), (h >> 24) % v14.get_array_size()) * 4096.0f);
        b0[in[7] % 4].m7[i * 8u + 3u] = word ^ h;
    }
    {
        uint h = mix(i * 7614u + in[5]);
        constant walks_4_s0 *v17 = (h >> 21 & 1) ? &b0[(h >> 3) % 4] : &b0[(h >> 1) % 4];
        constant walks_4_s2 &v21 = b1[in[5] % 4].m3[0];
        depth2d_array<float> v19 = array<depth2d_array<float>, 2>{(*v17).m3[(h >> 20) % 2].m1, v21.m1}[h >> 15 & 1];
        uint word = uint(v19.read(uint2(mix(h + 0u) % v19.get_width(), mix(h + 1u) % v19.get_height()), (h >> 24) % v19.get_array_size()) * 4096.0f);
        b0[2].m7[i * 8u + 4u] = word ^ h;
    }
    {
        uint h = mix(i * 2583u + in[5]);
        const device walks_4_s0 &v22 = b1[(h >> 0) % 4];
        walks_4_s2 v23 = v22.m4[1];
        constant walks_4_s0 *v25[2] = {&b0[(h >> 19) % 4], &b0[3]};
        walks_4_s2 v26 = v25[h >> 7 & 1][0].m0[(h >> 23) % 2];
        depth2d_array<float> v24 = (h >> 6 & 1) ? v26.m1 : v23.m1;
        uint word = v24.get_height();
        b0[2].m7[i * 8u + 5u] = word ^ h;
    }
    {
        uint h = mix(i * 47278u + in[0]);
        const device walks_4_s2 *v28 = (h >> 23 & 1) ? &b1[(h >> 16) % 4].m0[in[6] % 2] : &b1[1].m0[(h >> 15) % 2];
        uint word = walks_4_f1(uint((*v28).m0.x));
        b0[1].m7[i * 8u + 6u] = word ^ h;
    }
    {
        uint h = mix(i * 20548u + in[5]);
        const device walks_4_s0 *v29 = (h >> 11 & 1) ? &b1[3] : &b1[(h >> 9) % 4];
        depth2d_array<float> v31 = (*v29).m3[1].m1;
        uint word = uint(v31.read(uint2(mix(h + 0u) % v31.get_width(), mix(h + 1u) % v31.get_height()), (h >> 24) % v31.get_array_size()) * 4096.0f);
        b0[(h >> 12) % 4].m7[i * 8u + 7u] = word ^ h;
    }
}

struct walks_5_s1 {
    uchar m0;
    ulong m1;
    uchar m2;
    bool m3;
};

struct walks_5_s0 {
    char m0[4];
    const device walks_5_s1 * m1;
    const device ushort * m2;
    walks_5_s1 m3[2];
    const device walks_5_s1 * m4;
    const device walks_5_s1 * m5;
};

static uint walks_5_f0(uint x) {
    return x;
}

static uint walks_5_f1(uint x) {
    return x;
}

vertex void walks_5(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    const device walks_5_s0 *b0 [[buffer(2)]],
    uint i [[vertex_id]]) {
    {
        uint h = mix(i * 37468u + in[3]);
        uint word = walks_5_f0(uint(b0[3].m3[in[4] % 2].m0));
        out[i * 8u + 0u] = word ^ h;
    }
    {
        uint h = mix(i * 63174u + in[3]);
        const device walks_5_s0 *v3[2] = {&b0[(h >> 8) % 5], &b0[in[7] % 5]};
        const device walks_5_s1 *v4 = (h >> 6 & 1) ? &v3[h >> 5 & 1][0].m5[-1] : &b0[(h >> 20) % 5].m4[(h >> 7) % 2];
        uint word = uint((*v4).m0);
        out[i * 8u + 1u] = word ^ h;
    }
    {
        uint h = mix(i * 53285u + in[4]);
        const device walks_5_s1 *v6 = (h >> 12 & 1) ? &(*b0[1].m4) : &b0[in[2] % 5].m4[0];
        uint word = uint((*v6).m0);
        out[i * 8u + 2u] = word ^ h;
    }
    {
        uint h = mix(i * 27766u + in[1]);
        const device walks_5_s1 *v9[2] = {&b0[in[7] % 5].m3[(h >> 22) % 2], &b0[(h >> 14) % 5].m4[0]};
        uint word = uint(v9[h >> 22 & 1][0].m0);
        out[i * 8u + 3u] = word ^ h;
    }
    {
        uint h = mix(i * 27748u + in[4]);
        uint word = uint(b0[4].m0[2]);
        out[i * 8u + 4u] = word ^ h;
    }
    {
        uint h = mix(i * 11882u + in[3]);
        const device walks_5_s0 *v18[2] = {&b0[in[5] % 5], &b0[4]};
        walks_5_s1 v19 = v18[h >> 16 & 1][0].m1[in[0] % 2];
        uint word = uint(v19.m0);
        out[i * 8u + 5u] = word ^ h;
    }
    {
        uint h = mix(i * 46487u + in[3]);
        const device walks_5_s0 &v21 = b0[(h >> 11) % 5];
        uint word = uint(v21.m5[in[2] % 2].m1 ^ v21.m5[in[2] % 2].m1 >> 32);
        out[i * 8u + 6u] = word ^ h;
    }
    {
        uint h = mix(i * 52802u + in[1]);
        const device walks_5_s0 *v25 = (h >> 6 & 1) ? &b0[(h >> 22) % 5] : &b0[in[7] % 5];
        const device walks_5_s1 *v26 = (h >> 12 & 1) ? &(*v25).m4[-1] : &b0[1].m1[1];
        uint word = walks_5_f1(uint((*v26).m3));
        out[i * 8u + 7u] = word ^ h;
    }
}

struct walks_6_s1 {
    depth2d_array<float> m0;
    ulong m1[4];
    packed_uint4 m2;
    uint2 m3;
    constant walks_6_s1 * m4;
};

struct walks_6_s0 {
    packed_int4 m0;
    packed_float4 m1[3];
    texture1d_array<half> m2;
    const device walks_6_s0 * m3;
    const device walks_6_s1 * m4;
    const device walks_6_s1 * m5;
    bool m6;
    texture3d<half> m7;
};

fragment void walks_6(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant walks_6_s0 *b0 [[buffer(2)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
        uint h = mix(i * 34223u + in[3]);
        constant walks_6_s0 *v1[2] = {&b0[(h >> 2) % 5], &b0[(h >> 6) % 5]};
        depth2d_array<float> v3 = v1[h >> 7 & 1][0].m5[1].m0;
        uint word = uint(v3.read(uint2(mix(h + 0u) % v3.get_width(), mix(h + 1u) % v3.get_height()), (h >> 24) % v3.get_array_size()) * 4096.0f);
        out[i * 8u + 0u] = word ^ h;
    }
    {
        uint h = mix(i * 34280u + in[6]);
        constant walks_6_s0 *v4 = (h >> 8 & 1) ? &b0[(h >> 4) % 5] : &b0[(h >> 6) % 5];
        texture3d<half> v5 = (*v4).m7;
        uint word = v5.get_width();
        out[i * 8u + 1u] = word ^ h;
    }
    {
        uint h = mix(i * 40528u + in[5]);
        constant walks_6_s0 *v6[2] = {&b0[(h >> 6) % 5], &b0[(h >> 8) % 5]};
        const device walks_6_s1 &v7 = v6[h >> 23 & 1][0].m4[(h >> 19) % 2];
        uint word = uint(v7.m3.x);
        out[i * 8u + 2u] = word ^ h;
    }
    {
        uint h = mix(i * 5713u + in[7]);
        constant walks_6_s0 *v8[2] = {&b0[(h >> 15) % 5], &b0[1]};
        const device walks_6_s1 *v9 = (h >> 1 & 1) ? &v8[h >> 6 & 1][0].m5[-1] : &(*b0[3].m4);
        depth2d_array<float> v10 = (*v9).m0;
        uint word = uint(v10.read(uint2(mix(h + 0u) % v10.get_width(), mix(h + 1u) % v10.get_height()), (h >> 24) % v10.get_array_size()) * 4096.0f);
        out[i * 8u + 3u] = word ^ h;
    }
    {
        uint h = mix(i * 43444u + in[4]);
        uint word = uint(b0[in[4] % 5].m6);
        out[i * 8u + 4u] = word ^ h;
    }
    {
        uint h = mix(i * 37496u + in[6]);
        walks_6_s0 v12 = b0[(h >> 6) % 5];
        texture1d_array<half> v13 = v12.m2;
        uint word = v13.get_width();
        out[i * 8u + 5u] = word ^ h;
    }
    {
        uint h = mix(i * 28266u + in[2]);
        depth2d_array<float> v16 = (*b0[2].m4).m0;
        uint word = uint(v16.read(uint2(mix(h + 0u) % v16.get_width(), mix(h + 1u) % v16.get_height()), (h >> 24) % v16.get_array_size()) * 4096.0f);
        out[i * 8u + 6u] = word ^ h;
    }
    {
        uint h = mix(i * 49682u + in[4]);
        constant walks_6_s0 &v17 = b0[(h >> 15) % 5];
        uint word = uint(v17.m5[(h >> 2) % 2].m3.y);
        out[i * 8u + 7u] = word ^ h;
    }
}

struct walks_7_s2 {
    short m0;
    const device uint * m1[4];
    packed_half4 m2[3];
};

struct walks_7_s1 {
    int m0;
    constant walks_7_s1 * m1;
    int m2[3];
    const device walks_7_s2 * m3;
    sampler m4;
    bool m5;
    texturecube_array<uint> m6;
};

struct walks_7_s0 {
    const device walks_7_s1 * m0;
    packed_uchar2 m1;
    constant uint * m2;
    const device walks_7_s2 * m3;
    packed_float4 m4[3];
    const device walks_7_s2 * m5;
    uchar m6;
};

static uint walks_7_f0(uint x) {
    return x;
}

vertex void walks_7(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    const device walks_7_s0 *b0 [[buffer(2)]],
    uint i [[vertex_id]]) {
    {
        uint h = mix(i * 13119u + in[0]);
        const device walks_7_s0 *v1 = (h >> 9 & 1) ? &b0[(h >> 0) % 3] : &b0[(h >> 6) % 3];
        texturecube_array<uint> v3 = array<texturecube_array<uint>, 2>{(*(*v1).m0).m6, b0[(h >> 3) % 3].m0[(h >> 13) % 2].m6}[h >> 19 & 1];
        uint word = uint(v3.read(uint2(mix(h + 0u) % v3.get_width(), mix(h + 1u) % v3.get_height()), (h >> 21) % 6u, (h >> 24) % v3.get_array_size()).x);
        out[i * 8u + 0u] = word ^ h;
    }
    {
        uint h = mix(i * 25295u + in[1]);
        const device walks_7_s0 &v7 = b0[1];
        const device walks_7_s1 &v8 = v7.m0[0];
        uint word = walks_7_f0(uint(v8.m2[in[3] % 3]));
        out[i * 8u + 1u] = word ^ h;
    }
    {
        uint h = mix(i * 43313u + in[0]);
        const device walks_7_s0 *v9 = (h >> 4 & 1) ? &b0[(h >> 13) % 3] : &b0[in[5] % 3];
        uint word = uint((*v9).m6);
        out[i * 8u + 2u] = word ^ h;
    }
    {
        uint h = mix(i * 9578u + in[5]);
        const device walks_7_s0 *v10 = (h >> 3 & 1) ? &b0[(h >> 3) % 3] : &b0[(h >> 3) % 3];
        const device walks_7_s2 *v11 = (h >> 5 & 1) ? &(*v10).m5[1] : &b0[0].m3[-1];
        uint word = uint((*v11).m1[(h >> 15) % 4][1]);
        out[i * 8u + 3u] = word ^ h;
    }
    {
        uint h = mix(i * 23334u + in[4]);
        const device walks_7_s0 *v13 = (h >> 21 & 1) ? &b0[0] : &b0[(h >> 11) % 3];
        const device walks_7_s1 *v14[2] = {&b0[(h >> 15) % 3].m0[-1], &(*v13).m0[(h >> 12) % 2]};
        texturecube_array<uint> v15 = array<texturecube_array<uint>, 2>{v14[h >> 10 & 1][0].m6, (*b0[in[0] % 3].m0).m6}[h >> 18 & 1];
        uint word = uint(v15.read(uint2(mix(h + 0u) % v15.get_width(), mix(h + 1u) % v15.get_height()), (h >> 21) % 6u, (h >> 24) % v15.get_array_size()).x);
        out[i * 8u + 4u] = word ^ h;
    }
    {
        uint h = mix(i * 42460u + in[5]);
        const device walks_7_s2 *v19 = (h >> 2 & 1) ? &b0[(h >> 21) % 3].m5[1] : &b0[(h >> 1) % 3].m3[-1];
        uint word = uint((*v19).m1[(h >> 23) % 4][-1]);
        out[i * 8u + 5u] = word ^ h;
    }
    {
        uint h = mix(i * 10929u + in[5]);
        walks_7_s0 v20 = b0[2];
        const device walks_7_s1 *v21[2] = {&b0[(h >> 8) % 3].m0[1], &v20.m0[1]};
        texturecube_array<uint> v22 = v21[h >> 17 & 1][0].m6;
        uint word = uint(v22.read(uint2(mix(h + 0u) % v22.get_width(), mix(h + 1u) % v22.get_height()), (h >> 21) % 6u, (h >> 24) % v22.get_array_size()).x);
        out[i * 8u + 6u] = word ^ h;
    }
    {
        uint h = mix(i * 6200u + in[6]);
        const device walks_7_s0 *v24 = (h >> 12 & 1) ? &b0[(h >> 1) % 3] : &b0[in[0] % 3];
        const device walks_7_s0 *v27[2] = {&b0[2], &b0[0]};
        const device walks_7_s1 *v28 = (h >> 23 & 1) ? &v27[h >> 16 & 1][0].m0[0] : &(*b0[in[7] % 3].m0);
        texturecube_array<uint> v26 = array<texturecube_array<uint>, 2>{(*v24).m0[(h >> 14) % 2].m6, (*v28).m6}[h >> 16 & 1];
        uint word = uint(v26.read(uint2(mix(h + 0u) % v26.get_width(), mix(h + 1u) % v26.get_height()), (h >> 21) % 6u, (h >> 24) % v26.get_array_size()).x);
        out[i * 8u + 7u] = word ^ h;
    }
}

struct walks_8_s1 {
    bool m0;
    texture2d_array<int> m1[4];
    constant int * m2;
    half m3;
    uchar m4;
    texture1d<float> m5[2];
};

struct walks_8_s0 {
    array<sampler, 4> m0;
    constant walks_8_s1 * m1;
    ushort4 m2;
    const device walks_8_s1 * m3;
    bool m4[4];
};

fragment void walks_8(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant walks_8_s0 *b0 [[buffer(2)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
        uint h = mix(i * 41064u + in[3]);
        constant walks_8_s0 *v1 = (h >> 19 & 1) ? &b0[(h >> 7) % 3] : &b0[in[5] % 3];
        uint word = uint((*v1).m3[(h >> 10) % 2].m2[-1]);
        out[i * 8u + 0u] = word ^ h;
    }
    {
        uint h = mix(i * 51418u + in[2]);
        constant walks_8_s0 *v3 = (h >> 14 & 1) ? &b0[in[4] % 3] : &b0[in[5] % 3];
        uint word = uint((*v3).m1[1].m2[0]);
        out[i * 8u + 1u] = word ^ h;
    }
    {
        uint h = mix(i * 13120u + in[5]);
        constant walks_8_s0 *v6 = (h >> 6 & 1) ? &b0[(h >> 6) % 3] : &b0[1];
        const device walks_8_s1 *v7 = (h >> 3 & 1) ? &(*v6).m3[-1] : &b0[in[3] % 3].m3[0];
        uint word = uint((*v7).m4);
        out[i * 8u + 2u] = word ^ h;
    }
    {
        uint h = mix(i * 29826u + in[5]);
        constant walks_8_s0 *v9 = (h >> 20 & 1) ? &b0[1] : &b0[(h >> 1) % 3];
        texture1d<float> v11 = array<texture1d<float>, 2>{(*v9).m1[0].m5[in[4] % 2], (*b0[(h >> 3) % 3].m1).m5[(h >> 0) % 2]}[h >> 5 & 1];
        uint word = uint(v11.read(mix(h + 0u) % v11.get_width()).x);
        out[i * 8u + 3u] = word ^ h;
    }
    {
        uint h = mix(i * 41606u + in[5]);
        walks_8_s1 v15 = b0[(h >> 4) % 3].m3[-1];
        uint word = uint(v15.m2[1]);
        out[i * 8u + 4u] = word ^ h;
    }
    {
        uint h = mix(i * 9650u + in[4]);
        constant walks_8_s0 *v16 = (h >> 9 & 1) ? &b0[(h >> 20) % 3] : &b0[(h >> 5) % 3];
        texture1d<float> v18 = (*v16).m1[-1].m5[(h >> 18) % 2];
        uint word = uint(v18.read(mix(h + 0u) % v18.get_width()).x);
        out[i * 8u + 5u] = word ^ h;
    }
    {
        uint h = mix(i * 2888u + in[1]);
        walks_8_s0 v19 = b0[(h >> 12) % 3];
        uint word = uint(v19.m3[0].m0);
        out[i * 8u + 6u] = word ^ h;
    }
    {
        uint h = mix(i * 5925u + in[3]);
        walks_8_s1 v22 = b0[(h >> 1) % 3].m1[(h >> 5) % 2];
        texture2d_array<int> v23 = v22.m1[2];
        uint word = v23.get_height();
        out[i * 8u + 7u] = word ^ h;
    }
}

struct walks_9_s1 {
    constant walks_9_s1 * m0;
    short m1;
    sampler m2[4];
    char m3;
};

struct walks_9_s0 {
    texture2d<float> m0;
    device uint * m1;
    char m2[4];
    uchar m3;
    const device walks_9_s1 * m4[3];
    const device int * m5[4];
    ulong m6;
    bool m7;
    const device walks_9_s1 * m8[4];
    constant walks_9_s1 * m9;
};

vertex void walks_9(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant walks_9_s0 *b0 [[buffer(2)]],
    uint i [[vertex_id]]) {
    {
        uint h = mix(i * 63152u + in[1]);
        constant walks_9_s0 *v1 = (h >> 10 & 1) ? &b0[in[4] % 5] : &b0[in[5] % 5];
        uint word = uint((*v1).m5[1][1]);
        out[i * 8u + 0u] = word ^ h;
    }
    {
        uint h = mix(i * 4964u + in[1]);
        texture2d<float> v3 = b0[(h >> 17) % 5].m0;
        uint word = v3.get_height();
        b0[(h >> 9) % 5].m1[i * 8u + 1u] = word ^ h;
    }
    {
        uint h = mix(i * 49928u + in[7]);
        constant walks_9_s0 &v4 = b0[in[2] % 5];
        walks_9_s0 v6 = b0[in[2] % 5];
        texture2d<float> v5 = array<texture2d<float>, 2>{v4.m0, v6.m0}[h >> 17 & 1];
        uint word = uint(v5.read(uint2(mix(h + 0u) % v5.get_width(), mix(h + 1u) % v5.get_height())).x);
        out[i * 8u + 2u] = word ^ h;
    }
    {
        uint h = mix(i * 1538u + in[0]);
        constant walks_9_s0 *v8 = (h >> 15 & 1) ? &b0[(h >> 1) % 5] : &b0[in[5] % 5];
        texture2d<float> v10 = b0[(h >> 21) % 5].m0;
        int2 size = int2(v10.get_width(), v10.get_height());
        int2 at = int2(mix(h) % (3 * size.x), mix(h + 1) % (3 * size.y)) - size;
        uint word = uint(v10.sample((*v8).m4[in[2] % 3][(h >> 22) % 2].m2[(h >> 18) % 4], (float2(at) + 0.5f) / float2(size), level(0)).x);
        b0[4].m1[i * 8u + 3u] = word ^ h;
    }
    {
        uint h = mix(i * 25566u + in[6]);
        constant walks_9_s0 &v11 = b0[in[2] % 5];
        texture2d<float> v12 = v11.m0;
        uint word = uint(v12.read(uint2(mix(h + 0u) % v12.get_width(), mix(h + 1u) % v12.get_height())).x);
        out[i * 8u + 4u] = word ^ h;
    }
    {
        uint h = mix(i * 58426u + in[6]);
        uint word = uint(b0[(h >> 21) % 5].m8[(h >> 6) % 4][-1].m1);
        out[i * 8u + 5u] = word ^ h;
    }
    {
        uint h = mix(i * 14357u + in[2]);
        constant walks_9_s0 *v15[2] = {&b0[4], &b0[(h >> 17) % 5]};
        uint word = uint(v15[h >> 9 & 1][0].m2[(h >> 15) % 4]);
        b0[(h >> 15) % 5].m1[i * 8u + 6u] = word ^ h;
    }
    {
        uint h = mix(i * 57948u + in[1]);
        constant walks_9_s0 *v16 = (h >> 12 & 1) ? &b0[(h >> 5) % 5] : &b0[in[4] % 5];
        texture2d<float> v17 = (*v16).m0;
        uint word = uint(v17.read(uint2(mix(h + 0u) % v17.get_width(), mix(h + 1u) % v17.get_height())).x);
        b0[(h >> 8) % 5].m1[i * 8u + 7u] = word ^ h;
    }
}

struct walks_10_s3 {
    packed_uchar3 m0;
    bool m1;
    bool m2;
    packed_uint3 m3[3];
};

struct walks_10_s2 {
    const device walks_10_s3 * m0;
    texture2d<ushort> m1;
    int m2[3];
    walks_10_s3 m3;
    packed_uint3 m4;
    texture2d<half> m5;
    short m6;
};

struct walks_10_s1 {
    constant uint * m0;
    ushort m1[4];
    constant walks_10_s2 * m2;
    packed_half2 m3;
    texture2d<float> m4;
    constant walks_10_s2 * m5;
    packed_int2 m6;
};

struct walks_10_s0 {
    const device walks_10_s2 * m0[2];
    ushort m1;
    const device walks_10_s1 * m2;
    int4 m3;
    sampler m4;
    packed_uchar2 m5;
    constant walks_10_s3 * m6[2];
    const device uint * m7;
};

static uint walks_10_f0(uint x) {
    return x;
}

fragment void walks_10(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    const device walks_10_s0 *b0 [[buffer(2)]],
    const device walks_10_s3 *b1 [[buffer(3)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
        uint h = mix(i * 21610u + in[0]);
        uint word = uint(b0[(h >> 15) % 3].m7[in[5] % 2]);
        out[i * 8u + 0u] = word ^ h;
    }
    {
        uint h = mix(i * 61086u + in[1]);
        uint word = uint(b1[in[5] % 3].m1);
        out[i * 8u + 1u] = word ^ h;
    }
    {
        uint h = mix(i * 48482u + in[3]);
        uint word = uint(b1[(h >> 17) % 3].m3[0][0]);
        out[i * 8u + 2u] = word ^ h;
    }
    {
        uint h = mix(i * 39098u + in[7]);
        const device walks_10_s0 *v4 = (h >> 5 & 1) ? &b0[0] : &b0[(h >> 15) % 3];
        const device walks_10_s3 *v6[2] = {&b1[in[7] % 3], &(*(*v4).m0[(h >> 14) % 2][-1].m0)};
        uint word = uint(v6[h >> 14 & 1][0].m0.z);
        out[i * 8u + 3u] = word ^ h;
    }
    {
        uint h = mix(i * 58586u + in[3]);
        uint word = walks_10_f0(uint(b1[0].m3[(h >> 19) % 3].x));
        out[i * 8u + 4u] = word ^ h;
    }
    {
        uint h = mix(i * 18580u + in[6]);
        const device walks_10_s0 *v13[2] = {&b0[2], &b0[in[3] % 3]};
        uint word = uint((*v13[h >> 0 & 1][0].m0[in[0] % 2]).m6);
        out[i * 8u + 5u] = word ^ h;
    }
    {
        uint h = mix(i * 53272u + in[0]);
        uint word = uint(b1[0].m2);
        out[i * 8u + 6u] = word ^ h;
    }
    {
        uint h = mix(i * 47855u + in[4]);
        const device walks_10_s3 *v16 = (h >> 20 & 1) ? &b1[2] : &b0[in[1] % 3].m2[1].m2[-1].m0[0];
        uint word = uint((*v16).m0[2]);
        out[i * 8u + 7u] = word ^ h;
    }
}

struct walks_11_s3 {
    int m0[4];
    const device int * m1[2];
    float m2;
    short4 m3;
};

struct walks_11_s2 {
    constant walks_11_s3 * m0[3];
    int m1;
    constant walks_11_s2 * m2;
    texture2d<float> m3;
    array<sampler, 3> m4;
    walks_11_s3 m5;
};

struct walks_11_s1 {
    bool m0;
    walks_11_s2 m1;
    texture2d<ushort> m2;
    texture3d<half> m3[4];
    float m4;
    const device walks_11_s3 * m5;
    const device walks_11_s1 * m6;
};

struct walks_11_s0 {
    packed_half3 m0;
    constant walks_11_s0 * m1;
    device uint * m2;
    const device walks_11_s3 * m3[3];
    array<texture1d_array<half>, 3> m4;
    short m5;
    const device walks_11_s2 * m6;
    const device ushort * m7;
    uchar m8;
    int m9;
};

static uint walks_11_f0(uint x) {
    return x;
}

vertex void walks_11(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant walks_11_s0 *b0 [[buffer(2)]],
    constant walks_11_s3 *b1 [[buffer(3)]],
    uint i [[vertex_id]]) {
    {
        uint h = mix(i * 7844u + in[0]);
        constant walks_11_s0 *v1[2] = {&b0[1], &b0[(h >> 13) % 4]};
        texture2d<float> v3 = v1[h >> 14 & 1][0].m6[0].m3;
        uint word = uint(v3.read(uint2(mix(h + 0u) % v3.get_width(), mix(h + 1u) % v3.get_height())).x);
        out[i * 8u + 0u] = word ^ h;
    }
    {
        uint h = mix(i * 775u + in[6]);
        constant walks_11_s3 *v5[2] = {&b1[(h >> 11) % 3], &b1[0]};
        uint word = uint(v5[h >> 3 & 1][0].m3[0]);
        b0[(h >> 10) % 4].m2[i * 8u + 1u] = word ^ h;
    }
    {
        uint h = mix(i * 53684u + in[5]);
        uint word = uint(b1[(h >> 20) % 3].m0[in[0] % 4]);
        b0[(h >> 21) % 4].m2[i * 8u + 2u] = word ^ h;
    }
    {
        uint h = mix(i * 21861u + in[3]);
        constant walks_11_s0 *v8 = &b0[3];
        for (uint k = 0; k < 1 && v8->m1; k++) v8 = v8->m1;
        uint word = uint((*v8).m9);
        b0[(h >> 20) % 4].m2[i * 8u + 3u] = word ^ h;
    }
    {
        uint h = mix(i * 36623u + in[2]);
        constant walks_11_s3 *v9 = (h >> 12 & 1) ? &b1[2] : &b1[(h >> 9) % 3];
        uint word = walks_11_f0(uint((*v9).m1[0][1]));
        b0[(h >> 17) % 4].m2[i * 8u + 4u] = word ^ h;
    }
    {
        uint h = mix(i * 10565u + in[7]);
        constant walks_11_s0 *v11 = (h >> 16 & 1) ? &b0[0] : &b0[1];
        texture2d<float> v13 = (*v11).m6[-1].m3;
        uint word = v13.get_width();
        out[i * 8u + 5u] = word ^ h;
    }
    {
        uint h = mix(i * 42447u + in[5]);
        texture2d<float> v16 = b0[in[0] % 4].m6[-1].m3;
        uint word = v16.get_width();
        out[i * 8u + 6u] = word ^ h;
    }
    {
        uint h = mix(i * 54657u + in[2]);
        const device walks_11_s2 *v19 = (h >> 15 & 1) ? &b0[(h >> 23) % 4].m6[1] : &b0[1].m6[1];
        constant walks_11_s0 *v20 = &b0[in[0] % 4];
        for (uint k = 0; k < 1 && v20->m1; k++) v20 = v20->m1;
        walks_11_s2 v21 = (*v20).m6[(h >> 17) % 2];
        texture2d<float> v22 = (*v19).m3;
        int2 size = int2(v22.get_width(), v22.get_height());
        int2 at = int2(mix(h) % (3 * size.x), mix(h + 1) % (3 * size.y)) - size;
        uint word = uint(v22.sample(v21.m4[in[6] % 3], (float2(at) + 0.5f) / float2(size), level(0)).x);
        b0[(h >> 3) % 4].m2[i * 8u + 7u] = word ^ h;
    }
}

struct walks_12_s1 {
    short m0[4];
    texture2d_array<half> m1;
    char m2[2];
    packed_uchar2 m3;
    int4 m4;
};

struct walks_12_s0 {
    constant int * m0[2];
    float m1;
    packed_short3 m2;
    constant walks_12_s1 * m3[2];
    constant walks_12_s1 * m4[3];
    packed_uint2 m5;
    int m6[2];
    constant walks_12_s0 * m7;
};

static uint walks_12_f0(uint x) {
    return x;
}

fragment void walks_12(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant walks_12_s0 *b0 [[buffer(2)]],
    float4 pixel [[position]]) {
    uint i = uint(pixel.y) * 8u + uint(pixel.x);
    {
        uint h = mix(i * 2239u + in[0]);
        constant walks_12_s0 *v1 = (h >> 8 & 1) ? &b0[(h >> 21) % 5] : &b0[3];
        texture2d_array<half> v3 = array<texture2d_array<half>, 2>{(*(*v1).m3[in[2] % 2]).m1, b0[4].m3[0][(h >> 22) % 2].m1}[h >> 2 & 1];
        uint word = uint(v3.read(uint2(mix(h + 0u) % v3.get_width(), mix(h + 1u) % v3.get_height()), (h >> 24) % v3.get_array_size()).y);
        out[i * 8u + 0u] = word ^ h;
    }
    {
        uint h = mix(i * 55303u + in[4]);
        constant walks_12_s1 &v7 = b0[1].m3[(h >> 10) % 2][1];
        texture2d_array<half> v8 = v7.m1;
        uint word = uint(v8.read(uint2(mix(h + 0u) % v8.get_width(), mix(h + 1u) % v8.get_height()), (h >> 24) % v8.get_array_size()).x);
        out[i * 8u + 1u] = word ^ h;
    }
    {
        uint h = mix(i * 32855u + in[3]);
        texture2d_array<half> v11 = b0[3].m4[1][0].m1;
        uint word = uint(v11.read(uint2(mix(h + 0u) % v11.get_width(), mix(h + 1u) % v11.get_height()), (h >> 24) % v11.get_array_size()).y);
        out[i * 8u + 2u] = word ^ h;
    }
    {
        uint h = mix(i * 55155u + in[0]);
        constant walks_12_s1 *v14 = (h >> 15 & 1) ? &b0[0].m3[(h >> 11) % 2][-1] : &b0[0].m3[in[4] % 2][0];
        constant walks_12_s0 *v16 = &b0[(h >> 14) % 5];
        for (uint k = 0; k < 2 && v16->m7; k++) v16 = v16->m7;
        constant walks_12_s1 *v17 = (h >> 15 & 1) ? &(*v16).m4[(h >> 15) % 3][(h >> 8) % 2] : &b0[(h >> 8) % 5].m3[1][-1];
        texture2d_array<half> v15 = (h >> 12 & 1) ? (*v17).m1 : (*v14).m1;
        uint word = uint(v15.read(uint2(mix(h + 0u) % v15.get_width(), mix(h + 1u) % v15.get_height()), (h >> 24) % v15.get_array_size()).x);
        out[i * 8u + 3u] = word ^ h;
    }
    {
        uint h = mix(i * 63433u + in[6]);
        constant walks_12_s0 *v18 = &b0[0];
        for (uint k = 0; k < 2 && v18->m7; k++) v18 = v18->m7;
        uint word = walks_12_f0(uint((*(*v18).m3[(h >> 16) % 2]).m4.z));
        out[i * 8u + 4u] = word ^ h;
    }
    {
        uint h = mix(i * 59559u + in[1]);
        constant walks_12_s1 *v22 = (h >> 17 & 1) ? &(*b0[(h >> 21) % 5].m4[(h >> 23) % 3]) : &b0[(h >> 4) % 5].m4[(h >> 0) % 3][in[7] % 2];
        texture2d_array<half> v23 = (*v22).m1;
        uint word = uint(v23.read(uint2(mix(h + 0u) % v23.get_width(), mix(h + 1u) % v23.get_height()), (h >> 24) % v23.get_array_size()).x);
        out[i * 8u + 5u] = word ^ h;
    }
    {
        uint h = mix(i * 50617u + in[3]);
        constant walks_12_s1 &v26 = b0[in[4] % 5].m4[2][0];
        texture2d_array<half> v27 = v26.m1;
        uint word = v27.get_height();
        out[i * 8u + 6u] = word ^ h;
    }
    {
        uint h = mix(i * 29370u + in[1]);
        uint word = uint(b0[(h >> 19) % 5].m0[1][-1]);
        out[i * 8u + 7u] = word ^ h;
    }
}

struct walks_13_s3 {
    depth2d<float> m0;
    const device walks_13_s3 * m1;
    packed_float3 m2[2];
};

struct walks_13_s2 {
    const device uint * m0;
    const device ushort * m1;
    bool m2;
    const device walks_13_s3 * m3;
    ushort m4;
    short m5;
    constant walks_13_s3 * m6;
};

struct walks_13_s1 {
    half m0[2];
    constant walks_13_s2 * m1[3];
    float m2;
    walks_13_s3 m3[2];
    packed_half3 m4;
    texture1d_array<float> m5;
    constant walks_13_s1 * m6;
    constant walks_13_s2 * m7;
};

struct walks_13_s0 {
    uint m0[4];
    const device int * m1;
    texture3d<half> m2;
    constant walks_13_s2 * m3;
    uchar3 m4[4];
    const device walks_13_s0 * m5;
    ushort m6;
    constant walks_13_s3 * m7;
};

static uint walks_13_f0(uint x) {
    return x;
}

vertex void walks_13(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant walks_13_s0 *b0 [[buffer(2)]],
    uint i [[vertex_id]]) {
    {
        uint h = mix(i * 36108u + in[4]);
        uint word = walks_13_f0(uint(b0[in[6] % 5].m7[-1].m2[1][1]));
        out[i * 8u + 0u] = word ^ h;
    }
    {
        uint h = mix(i * 16566u + in[0]);
        constant walks_13_s0 *v3 = (h >> 7 & 1) ? &b0[in[2] % 5] : &b0[in[3] % 5];
        depth2d<float> v5 = (*(*v3).m7).m0;
        uint word = uint(v5.read(uint2(mix(h + 0u) % v5.get_width(), mix(h + 1u) % v5.get_height())) * 4096.0f);
        out[i * 8u + 1u] = word ^ h;
    }
    {
        uint h = mix(i * 45850u + in[1]);
        depth2d<float> v10 = (*b0[1].m3[0].m3).m0;
        uint word = v10.get_height();
        out[i * 8u + 2u] = word ^ h;
    }
    {
        uint h = mix(i * 43515u + in[3]);
        uint word = uint(b0[(h >> 15) % 5].m6);
        out[i * 8u + 3u] = word ^ h;
    }
    {
        uint h = mix(i * 17144u + in[0]);
        constant walks_13_s0 *v12[2] = {&b0[in[6] % 5], &b0[1]};
        depth2d<float> v14 = v12[h >> 19 & 1][0].m7[0].m0;
        uint word = uint(v14.read(uint2(mix(h + 0u) % v14.get_width(), mix(h + 1u) % v14.get_height())) * 4096.0f);
        out[i * 8u + 4u] = word ^ h;
    }
    {
        uint h = mix(i * 35060u + in[3]);
        constant walks_13_s0 &v15 = b0[(h >> 22) % 5];
        depth2d<float> v17 = v15.m7[(h >> 18) % 2].m0;
        uint word = v17.get_width();
        out[i * 8u + 5u] = word ^ h;
    }
    {
        uint h = mix(i * 41203u + in[6]);
        texture3d<half> v20 = b0[(h >> 0) % 5].m2;
        uint word = uint(v20.read(uint3(mix(h + 0u) % v20.get_width(), mix(h + 1u) % v20.get_height(), mix(h + 2u) % v20.get_depth())).w);
        out[i * 8u + 6u] = word ^ h;
    }
    {
        uint h = mix(i * 16757u + in[0]);
        constant walks_13_s2 *v22[2] = {&b0[in[1] % 5].m3[in[1] % 2], &b0[(h >> 7) % 5].m3[1]};
        depth2d<float> v24 = v22[h >> 9 & 1][0].m3[(h >> 20) % 2].m0;
        uint word = uint(v24.read(uint2(mix(h + 0u) % v24.get_width(), mix(h + 1u) % v24.get_height())) * 4096.0f);
        out[i * 8u + 7u] = word ^ h;
    }
}
