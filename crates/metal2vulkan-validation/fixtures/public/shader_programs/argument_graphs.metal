// metal-std: metal4.0
//
// Owned fixture: kernels that read their way through argument buffers, drawn by lot by
// scripts/drawn-programs/argument_graphs.py. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

static uint mix(uint x) {
    x = (x ^ x >> 15) * 0x2c1b3cedu;
    x = (x ^ x >> 12) * 0x297a2d39u;
    return x ^ x >> 15;
}

struct walks_0_s1 {
    int2 m0;
    constant uchar * m1;
    ulong m2;
    bool m3;
    texture1d_array<float> m4;
};

struct walks_0_s0 {
    texturecube_array<uint> m0;
    packed_float4 m1[3];
    constant walks_0_s1 * m2;
    constant walks_0_s1 * m3;
    sampler m4;
    char2 m5[2];
    half2 m6;
    constant walks_0_s1 * m7;
};

static uint walks_0_f0(uint x) {
    return x;
}

kernel void walks_0(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    const device walks_0_s0 *b0 [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    {
        uint h = mix(i * 10287u + in[3]);
        texture1d_array<float> v3 = b0[in[3] % 3].m2[1].m4;
        uint word = uint(v3.read(mix(h + 0u) % v3.get_width(), (h >> 24) % v3.get_array_size()).x);
        out[i * 8u + 0u] = word ^ h;
    }
    {
        uint h = mix(i * 47545u + in[0]);
        uint word = uint(b0[2].m7[-1].m2 ^ b0[2].m7[-1].m2 >> 32);
        out[i * 8u + 1u] = word ^ h;
    }
    {
        uint h = mix(i * 19086u + in[3]);
        const device walks_0_s0 *v7 = (h >> 2 & 1) ? &b0[2] : &b0[2];
        uint word = uint((*v7).m6[1]);
        out[i * 8u + 2u] = word ^ h;
    }
    {
        uint h = mix(i * 60626u + in[1]);
        const device walks_0_s0 *v8 = (h >> 3 & 1) ? &b0[0] : &b0[(h >> 0) % 3];
        texturecube_array<uint> v9 = (h >> 5 & 1) ? b0[1].m0 : (*v8).m0;
        uint word = uint(v9.read(uint2(mix(h + 0u) % v9.get_width(), mix(h + 1u) % v9.get_height()), (h >> 21) % 6u, (h >> 24) % v9.get_array_size()).x);
        out[i * 8u + 3u] = word ^ h;
    }
    {
        uint h = mix(i * 52854u + in[4]);
        const device walks_0_s0 *v12 = (h >> 2 & 1) ? &b0[1] : &b0[in[5] % 3];
        texture1d_array<float> v14 = (*v12).m3[-1].m4;
        uint word = uint(v14.read(mix(h + 0u) % v14.get_width(), (h >> 24) % v14.get_array_size()).w);
        out[i * 8u + 4u] = word ^ h;
    }
    {
        uint h = mix(i * 43374u + in[5]);
        constant walks_0_s1 *v16 = (h >> 10 & 1) ? &b0[(h >> 9) % 3].m3[0] : &b0[(h >> 20) % 3].m3[0];
        const device walks_0_s0 *v18 = (h >> 12 & 1) ? &b0[(h >> 18) % 3] : &b0[0];
        texture1d_array<float> v17 = array<texture1d_array<float>, 2>{(*v16).m4, (*v18).m3[0].m4}[h >> 9 & 1];
        uint word = uint(v17.read(mix(h + 0u) % v17.get_width(), (h >> 24) % v17.get_array_size()).y);
        out[i * 8u + 5u] = word ^ h;
    }
    {
        uint h = mix(i * 6615u + in[5]);
        const device walks_0_s0 *v20[2] = {&b0[in[4] % 3], &b0[0]};
        uint word = walks_0_f0(uint(v20[h >> 6 & 1][0].m3[-1].m2 ^ v20[h >> 6 & 1][0].m3[-1].m2 >> 32));
        out[i * 8u + 6u] = word ^ h;
    }
    {
        uint h = mix(i * 40864u + in[3]);
        constant walks_0_s1 *v23 = (h >> 0 & 1) ? &b0[in[2] % 3].m3[1] : &b0[(h >> 17) % 3].m3[0];
        uint word = uint((*v23).m1[1]);
        out[i * 8u + 7u] = word ^ h;
    }
}

struct walks_1_s3 {
    ulong m0[2];
    depthcube<float> m1;
    short m2;
    sampler m3;
};

struct walks_1_s2 {
    constant walks_1_s3 * m0;
    uchar4 m1;
    const device walks_1_s3 * m2;
    uchar m3[2];
    const device int * m4;
    walks_1_s3 m5;
};

struct walks_1_s1 {
    packed_int2 m0;
    depth2d_array<float> m1;
    texture1d_array<half> m2;
    packed_char4 m3[4];
    const device walks_1_s2 * m4;
    bool m5;
};

struct walks_1_s0 {
    short3 m0[2];
    const device walks_1_s1 * m1;
    walks_1_s3 m2[4];
    const device walks_1_s1 * m3;
    constant int * m4;
    sampler m5;
    array<texture2d<float>, 4> m6;
    constant walks_1_s3 * m7;
};

static uint walks_1_f0(uint x) {
    return x;
}

kernel void walks_1(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant walks_1_s0 *b0 [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    {
        uint h = mix(i * 19733u + in[3]);
        constant walks_1_s0 *v3[2] = {&b0[in[6] % 5], &b0[2]};
        texture2d<float> v2 = (h >> 17 & 1) ? v3[h >> 23 & 1][0].m6[2] : b0[4].m6[3];
        uint word = uint(v2.read(uint2(mix(h + 0u) % v2.get_width(), mix(h + 1u) % v2.get_height())).x);
        out[i * 8u + 0u] = word ^ h;
    }
    {
        uint h = mix(i * 44723u + in[2]);
        constant walks_1_s0 *v4 = (h >> 9 & 1) ? &b0[(h >> 4) % 5] : &b0[in[5] % 5];
        constant walks_1_s3 &v5 = (*v4).m7[0];
        uint word = uint(v5.m0[(h >> 4) % 2] ^ v5.m0[(h >> 4) % 2] >> 32);
        out[i * 8u + 1u] = word ^ h;
    }
    {
        uint h = mix(i * 43705u + in[0]);
        constant walks_1_s0 &v7 = b0[2];
        const device walks_1_s1 *v8 = (h >> 8 & 1) ? &v7.m1[in[0] % 2] : &b0[(h >> 3) % 5].m1[-1];
        texture2d<float> v11 = b0[(h >> 20) % 5].m6[in[6] % 4];
        int2 size = int2(v11.get_width(), v11.get_height());
        int2 at = int2(mix(h) % (3 * size.x), mix(h + 1) % (3 * size.y)) - size;
        uint word = uint(v11.sample((*(*v8).m4).m0[0].m3, (float2(at) + 0.5f) / float2(size), level(0)).x);
        out[i * 8u + 2u] = word ^ h;
    }
    {
        uint h = mix(i * 60054u + in[5]);
        constant walks_1_s0 *v12 = (h >> 10 & 1) ? &b0[0] : &b0[in[4] % 5];
        depth2d_array<float> v14 = (*(*v12).m3).m1;
        uint word = v14.get_height();
        out[i * 8u + 3u] = word ^ h;
    }
    {
        uint h = mix(i * 58617u + in[5]);
        uint word = walks_1_f0(uint(b0[in[3] % 5].m7[1].m2));
        out[i * 8u + 4u] = word ^ h;
    }
    {
        uint h = mix(i * 21565u + in[3]);
        constant walks_1_s0 &v17 = b0[in[3] % 5];
        depthcube<float> v18 = v17.m2[(h >> 18) % 4].m1;
        uint word = uint(v18.read(uint2(mix(h + 0u) % v18.get_width(), mix(h + 1u) % v18.get_height()), (h >> 21) % 6u) * 4096.0f);
        out[i * 8u + 5u] = word ^ h;
    }
    {
        uint h = mix(i * 9823u + in[0]);
        constant walks_1_s0 *v19 = (h >> 9 & 1) ? &b0[0] : &b0[in[6] % 5];
        const device walks_1_s1 *v20[2] = {&b0[in[3] % 5].m3[0], &(*(*v19).m3)};
        constant walks_1_s0 *v22[2] = {&b0[4], &b0[4]};
        const device walks_1_s1 *v23 = (h >> 17 & 1) ? &(*v22[h >> 6 & 1][0].m3) : &b0[3].m1[-1];
        texture1d_array<half> v21 = array<texture1d_array<half>, 2>{v20[h >> 5 & 1][0].m2, (*v23).m2}[h >> 20 & 1];
        uint word = v21.get_width();
        out[i * 8u + 6u] = word ^ h;
    }
    {
        uint h = mix(i * 50945u + in[0]);
        uint word = uint(b0[in[6] % 5].m4[-1]);
        out[i * 8u + 7u] = word ^ h;
    }
}

struct walks_2_s3 {
    uint m0;
    packed_ushort3 m1[4];
    half m2;
    ushort m3;
};

struct walks_2_s2 {
    short m0;
    const device ushort * m1;
    bool m2;
    walks_2_s3 m3;
    packed_float3 m4[3];
    texturecube<half> m5[4];
    constant walks_2_s3 * m6[4];
    half2 m7[3];
    const device walks_2_s2 * m8;
};

struct walks_2_s1 {
    const device walks_2_s2 * m0;
    char2 m1[2];
    texture2d_array<float> m2;
    int4 m3[4];
    texture2d<float> m4;
    const device walks_2_s3 * m5;
};

struct walks_2_s0 {
    char4 m0[4];
    const device walks_2_s2 * m1;
    short2 m2;
    constant walks_2_s1 * m3[4];
    texture1d_array<half> m4;
};

static uint walks_2_f0(uint x) {
    return x;
}

static uint walks_2_f1(uint x) {
    return x;
}

kernel void walks_2(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    const device walks_2_s0 *b0 [[buffer(2)]],
    constant walks_2_s2 *b1 [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    {
        uint h = mix(i * 9110u + in[1]);
        const device walks_2_s0 *v1 = (h >> 2 & 1) ? &b0[2] : &b0[in[0] % 3];
        texturecube<half> v4 = (*v1).m3[(h >> 14) % 4][0].m0[-1].m5[(h >> 10) % 4];
        uint word = v4.get_height();
        out[i * 8u + 0u] = word ^ h;
    }
    {
        uint h = mix(i * 57453u + in[3]);
        constant walks_2_s2 *v5 = (h >> 19 & 1) ? &b1[(h >> 20) % 5] : &b1[1];
        texturecube<half> v6 = array<texturecube<half>, 2>{(*v5).m5[in[3] % 4], b1[0].m5[(h >> 9) % 4]}[h >> 16 & 1];
        uint word = uint(v6.read(uint2(mix(h + 0u) % v6.get_width(), mix(h + 1u) % v6.get_height()), (h >> 21) % 6u).x);
        out[i * 8u + 1u] = word ^ h;
    }
    {
        uint h = mix(i * 4618u + in[3]);
        constant walks_2_s2 &v8 = b1[(h >> 17) % 5];
        uint word = walks_2_f0(uint(v8.m6[(h >> 14) % 4][1].m1[in[4] % 4][1]));
        out[i * 8u + 2u] = word ^ h;
    }
    {
        uint h = mix(i * 17411u + in[4]);
        const device walks_2_s0 *v10 = (h >> 6 & 1) ? &b0[(h >> 20) % 3] : &b0[0];
        uint word = walks_2_f1(uint((*v10).m2[0]));
        out[i * 8u + 3u] = word ^ h;
    }
    {
        uint h = mix(i * 1886u + in[3]);
        walks_2_s2 v12 = b0[(h >> 0) % 3].m1[0];
        texturecube<half> v13 = v12.m5[0];
        uint word = uint(v13.read(uint2(mix(h + 0u) % v13.get_width(), mix(h + 1u) % v13.get_height()), (h >> 21) % 6u).w);
        out[i * 8u + 4u] = word ^ h;
    }
    {
        uint h = mix(i * 57264u + in[6]);
        constant walks_2_s2 *v19[2] = {&b1[4], &b1[(h >> 0) % 5]};
        texturecube<half> v20 = array<texturecube<half>, 2>{v19[h >> 5 & 1][0].m5[3], b1[(h >> 0) % 5].m5[(h >> 1) % 4]}[h >> 22 & 1];
        uint word = uint(v20.read(uint2(mix(h + 0u) % v20.get_width(), mix(h + 1u) % v20.get_height()), (h >> 21) % 6u).y);
        out[i * 8u + 5u] = word ^ h;
    }
    {
        uint h = mix(i * 61720u + in[3]);
        constant walks_2_s2 &v23 = b1[(h >> 11) % 5];
        texturecube<half> v24 = (h >> 2 & 1) ? b1[in[3] % 5].m5[2] : v23.m5[(h >> 14) % 4];
        uint word = uint(v24.read(uint2(mix(h + 0u) % v24.get_width(), mix(h + 1u) % v24.get_height()), (h >> 21) % 6u).w);
        out[i * 8u + 6u] = word ^ h;
    }
    {
        uint h = mix(i * 3987u + in[7]);
        const device walks_2_s0 *v26 = (h >> 19 & 1) ? &b0[in[1] % 3] : &b0[2];
        constant walks_2_s1 *v27 = (h >> 16 & 1) ? &(*v26).m3[1][1] : &b0[in[6] % 3].m3[(h >> 8) % 4][0];
        uint word = uint((*v27).m3[0][1]);
        out[i * 8u + 7u] = word ^ h;
    }
}

struct walks_3_s3 {
    bool m0[3];
    uchar3 m1;
    bool m2;
    const device walks_3_s3 * m3;
};

struct walks_3_s2 {
    array<depthcube<float>, 3> m0;
    walks_3_s3 m1[2];
    texture1d_array<half> m2;
    packed_ushort2 m3;
    const device walks_3_s2 * m4;
    constant walks_3_s3 * m5[3];
    float3 m6;
};

struct walks_3_s1 {
    constant walks_3_s2 * m0[4];
    ushort4 m1[4];
    constant int * m2[3];
    array<texture3d<half>, 3> m3;
    walks_3_s2 m4;
    constant walks_3_s2 * m5[2];
};

struct walks_3_s0 {
    constant walks_3_s2 * m0;
    constant walks_3_s3 * m1[2];
    const device walks_3_s2 * m2;
    sampler m3[4];
    ulong m4[4];
    float m5;
    half3 m6;
    walks_3_s1 m7[4];
};

static uint walks_3_f0(uint x) {
    return x;
}

kernel void walks_3(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    const device walks_3_s0 *b0 [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    {
        uint h = mix(i * 25358u + in[1]);
        const device walks_3_s0 *v1 = (h >> 9 & 1) ? &b0[in[6] % 3] : &b0[1];
        walks_3_s2 v2 = (*v1).m2[0];
        depthcube<float> v3 = (h >> 16 & 1) ? b0[(h >> 4) % 3].m7[in[1] % 4].m0[in[2] % 4][1].m0[in[1] % 3] : v2.m0[in[1] % 3];
        uint word = v3.get_width();
        out[i * 8u + 0u] = word ^ h;
    }
    {
        uint h = mix(i * 57896u + in[3]);
        const device walks_3_s0 *v7 = (h >> 13 & 1) ? &b0[(h >> 22) % 3] : &b0[(h >> 11) % 3];
        uint word = uint((*v7).m7[in[5] % 4].m0[(h >> 19) % 4][1].m1[in[7] % 2].m2);
        out[i * 8u + 1u] = word ^ h;
    }
    {
        uint h = mix(i * 34763u + in[7]);
        const device walks_3_s0 *v9 = (h >> 7 & 1) ? &b0[0] : &b0[(h >> 4) % 3];
        constant walks_3_s2 *v12 = (h >> 23 & 1) ? &b0[(h >> 9) % 3].m0[1] : &b0[(h >> 14) % 3].m0[(h >> 10) % 2];
        texture1d_array<half> v10 = (h >> 3 & 1) ? (*v12).m2 : (*v9).m7[(h >> 21) % 4].m4.m2;
        uint word = uint(v10.read(mix(h + 0u) % v10.get_width(), (h >> 24) % v10.get_array_size()).z);
        out[i * 8u + 2u] = word ^ h;
    }
    {
        uint h = mix(i * 9418u + in[7]);
        const device walks_3_s0 *v14 = (h >> 1 & 1) ? &b0[(h >> 6) % 3] : &b0[(h >> 8) % 3];
        constant walks_3_s2 &v15 = (*v14).m0[(h >> 10) % 2];
        const device walks_3_s0 *v17 = (h >> 9 & 1) ? &b0[in[7] % 3] : &b0[1];
        texture1d_array<half> v16 = array<texture1d_array<half>, 2>{v15.m2, (*v17).m0[(h >> 8) % 2].m2}[h >> 3 & 1];
        uint word = uint(v16.read(mix(h + 0u) % v16.get_width(), (h >> 24) % v16.get_array_size()).z);
        out[i * 8u + 3u] = word ^ h;
    }
    {
        uint h = mix(i * 35794u + in[4]);
        const device walks_3_s2 *v20[2] = {&b0[(h >> 4) % 3].m2[(h >> 9) % 2], &(*b0[in[1] % 3].m2)};
        depthcube<float> v21 = v20[h >> 20 & 1][0].m0[(h >> 1) % 3];
        uint word = uint(v21.read(uint2(mix(h + 0u) % v21.get_width(), mix(h + 1u) % v21.get_height()), (h >> 21) % 6u) * 4096.0f);
        out[i * 8u + 4u] = word ^ h;
    }
    {
        uint h = mix(i * 43985u + in[7]);
        texture1d_array<half> v24 = b0[in[6] % 3].m0[0].m2;
        uint word = v24.get_width();
        out[i * 8u + 5u] = word ^ h;
    }
    {
        uint h = mix(i * 4488u + in[4]);
        walks_3_s0 v25 = b0[in[7] % 3];
        depthcube<float> v27 = v25.m2[(h >> 20) % 2].m0[(h >> 2) % 3];
        uint word = uint(v27.read(uint2(mix(h + 0u) % v27.get_width(), mix(h + 1u) % v27.get_height()), (h >> 21) % 6u) * 4096.0f);
        out[i * 8u + 6u] = word ^ h;
    }
    {
        uint h = mix(i * 53402u + in[6]);
        const device walks_3_s2 *v29[2] = {&b0[2].m2[0], &(*b0[(h >> 17) % 3].m2)};
        uint word = walks_3_f0(uint(v29[h >> 19 & 1][0].m5[in[7] % 3][1].m2));
        out[i * 8u + 7u] = word ^ h;
    }
}

struct walks_4_s2 {
    texture2d_array<int> m0;
    int3 m1[4];
    bool m2[4];
    constant int * m3;
    packed_ushort3 m4;
};

struct walks_4_s1 {
    uint4 m0[3];
    const device walks_4_s2 * m1;
    ulong m2;
    sampler m3[4];
    int m4[4];
};

struct walks_4_s0 {
    constant walks_4_s2 * m0;
    const device walks_4_s1 * m1;
    short m2[2];
    const device int * m3[2];
    char m4;
    constant walks_4_s2 * m5[2];
    uint3 m6;
};

static uint walks_4_f0(uint x) {
    return x;
}

kernel void walks_4(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant walks_4_s0 *b0 [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    {
        uint h = mix(i * 55474u + in[1]);
        constant walks_4_s2 *v2 = (h >> 2 & 1) ? &b0[in[7] % 4].m5[0][0] : &b0[1].m0[in[6] % 2];
        uint word = uint((*v2).m3[1]);
        out[i * 8u + 0u] = word ^ h;
    }
    {
        uint h = mix(i * 27982u + in[7]);
        constant walks_4_s0 *v3 = (h >> 3 & 1) ? &b0[(h >> 8) % 4] : &b0[(h >> 20) % 4];
        uint word = uint((*v3).m4);
        out[i * 8u + 1u] = word ^ h;
    }
    {
        uint h = mix(i * 14421u + in[6]);
        constant walks_4_s0 *v4 = (h >> 9 & 1) ? &b0[0] : &b0[in[7] % 4];
        uint word = uint((*v4).m1[in[5] % 2].m0[2][0]);
        out[i * 8u + 2u] = word ^ h;
    }
    {
        uint h = mix(i * 38611u + in[7]);
        uint word = uint(b0[in[7] % 4].m3[(h >> 18) % 2][0]);
        out[i * 8u + 3u] = word ^ h;
    }
    {
        uint h = mix(i * 44199u + in[1]);
        constant walks_4_s0 *v7 = (h >> 3 & 1) ? &b0[(h >> 7) % 4] : &b0[(h >> 17) % 4];
        walks_4_s2 v9 = (*(*(*v7).m1).m1);
        uint word = walks_4_f0(uint(v9.m1[in[4] % 4][2]));
        out[i * 8u + 4u] = word ^ h;
    }
    {
        uint h = mix(i * 22812u + in[6]);
        constant walks_4_s0 *v10[2] = {&b0[in[2] % 4], &b0[3]};
        constant walks_4_s2 *v11 = (h >> 18 & 1) ? &v10[h >> 11 & 1][0].m0[1] : &b0[2].m0[-1];
        constant walks_4_s0 *v13[2] = {&b0[(h >> 9) % 4], &b0[in[1] % 4]};
        constant walks_4_s2 *v14 = (h >> 22 & 1) ? &v13[h >> 14 & 1][0].m0[-1] : &b0[(h >> 8) % 4].m0[1];
        texture2d_array<int> v12 = (h >> 22 & 1) ? (*v14).m0 : (*v11).m0;
        uint word = uint(v12.read(uint2(mix(h + 0u) % v12.get_width(), mix(h + 1u) % v12.get_height()), (h >> 24) % v12.get_array_size()).w);
        out[i * 8u + 5u] = word ^ h;
    }
    {
        uint h = mix(i * 57626u + in[6]);
        constant walks_4_s0 *v15 = (h >> 17 & 1) ? &b0[(h >> 16) % 4] : &b0[1];
        walks_4_s1 v16 = (*v15).m1[1];
        uint word = uint((*v16.m1[1].m3));
        out[i * 8u + 6u] = word ^ h;
    }
    {
        uint h = mix(i * 40334u + in[7]);
        walks_4_s0 v18 = b0[in[4] % 4];
        walks_4_s2 v19 = v18.m5[in[2] % 2][1];
        constant walks_4_s0 *v21 = (h >> 11 & 1) ? &b0[3] : &b0[(h >> 1) % 4];
        texture2d_array<int> v20 = (h >> 4 & 1) ? (*v21).m0[1].m0 : v19.m0;
        uint word = uint(v20.read(uint2(mix(h + 0u) % v20.get_width(), mix(h + 1u) % v20.get_height()), (h >> 24) % v20.get_array_size()).z);
        out[i * 8u + 7u] = word ^ h;
    }
}

struct walks_5_s3 {
    bool m0;
    texture2d_array<half> m1[2];
    int m2;
    half m3;
    int m4;
};

struct walks_5_s2 {
    walks_5_s3 m0;
    bool m1;
    constant walks_5_s3 * m2[4];
    ulong m3;
    constant walks_5_s3 * m4;
    depthcube<float> m5;
    bool m6[3];
};

struct walks_5_s1 {
    constant walks_5_s3 * m0;
    bool m1;
    texture1d<float> m2;
    int m3[2];
    constant walks_5_s1 * m4;
    uchar m5;
};

struct walks_5_s0 {
    const device walks_5_s0 * m0;
    const device walks_5_s2 * m1;
    packed_float4 m2;
    bool m3;
    constant walks_5_s2 * m4;
    texture2d<half> m5;
    array<sampler, 2> m6;
    device uint * m7;
    const device uint * m8[3];
};

static uint walks_5_f0(uint x) {
    return x;
}

static uint walks_5_f1(uint x) {
    return x;
}

kernel void walks_5(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    const device walks_5_s0 *b0 [[buffer(2)]],
    constant walks_5_s3 *b1 [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    {
        uint h = mix(i * 26875u + in[6]);
        const device walks_5_s0 *v3 = &b0[(h >> 8) % 4];
        for (uint k = 0; k < 1 && v3->m0; k++) v3 = v3->m0;
        texture2d<half> v5 = (*v3).m5;
        int2 size = int2(v5.get_width(), v5.get_height());
        int2 at = int2(mix(h) % (3 * size.x), mix(h + 1) % (3 * size.y)) - size;
        uint word = uint(v5.sample(b0[(h >> 16) % 4].m6[0], (float2(at) + 0.5f) / float2(size), level(0)).x);
        out[i * 8u + 0u] = word ^ h;
    }
    {
        uint h = mix(i * 41741u + in[2]);
        uint word = uint(b1[in[3] % 5].m0);
        b0[(h >> 1) % 4].m7[i * 8u + 1u] = word ^ h;
    }
    {
        uint h = mix(i * 11376u + in[6]);
        texture2d_array<half> v8 = b1[in[2] % 5].m1[(h >> 13) % 2];
        uint word = uint(v8.read(uint2(mix(h + 0u) % v8.get_width(), mix(h + 1u) % v8.get_height()), (h >> 24) % v8.get_array_size()).y);
        out[i * 8u + 2u] = word ^ h;
    }
    {
        uint h = mix(i * 59214u + in[5]);
        uint word = walks_5_f0(uint((*b0[in[4] % 4].m4).m1));
        b0[(h >> 14) % 4].m7[i * 8u + 3u] = word ^ h;
    }
    {
        uint h = mix(i * 7149u + in[3]);
        constant walks_5_s2 &v12 = b0[(h >> 12) % 4].m4[(h >> 22) % 2];
        constant walks_5_s3 *v13 = (h >> 3 & 1) ? &(*v12.m4) : &b0[1].m1[1].m4[(h >> 11) % 2];
        texture2d_array<half> v14 = (*v13).m1[in[6] % 2];
        uint word = v14.get_width();
        b0[in[1] % 4].m7[i * 8u + 4u] = word ^ h;
    }
    {
        uint h = mix(i * 4272u + in[3]);
        const device walks_5_s0 *v15 = &b0[(h >> 7) % 4];
        for (uint k = 0; k < 3 && v15->m0; k++) v15 = v15->m0;
        const device walks_5_s0 &v16 = b0[(h >> 6) % 4];
        texture2d<half> v17 = (*v15).m5;
        int2 size = int2(v17.get_width(), v17.get_height());
        int2 at = int2(mix(h) % (3 * size.x), mix(h + 1) % (3 * size.y)) - size;
        uint word = uint(v17.sample(v16.m6[0], (float2(at) + 0.5f) / float2(size), level(0)).x);
        b0[(h >> 16) % 4].m7[i * 8u + 5u] = word ^ h;
    }
    {
        uint h = mix(i * 59934u + in[3]);
        const device walks_5_s0 &v18 = b0[in[2] % 4];
        const device walks_5_s2 *v19 = (h >> 13 & 1) ? &v18.m1[(h >> 20) % 2] : &b0[1].m1[in[2] % 2];
        uint word = walks_5_f1(uint((*v19).m6[(h >> 19) % 3]));
        out[i * 8u + 6u] = word ^ h;
    }
    {
        uint h = mix(i * 42347u + in[3]);
        uint word = uint(b1[in[3] % 5].m4);
        b0[in[3] % 4].m7[i * 8u + 7u] = word ^ h;
    }
}

struct walks_6_s2 {
    char4 m0[2];
    constant walks_6_s2 * m1;
    sampler m2;
};

struct walks_6_s1 {
    constant walks_6_s2 * m0;
    char m1;
    constant walks_6_s2 * m2;
    uchar m3;
    constant uint * m4;
    sampler m5;
};

struct walks_6_s0 {
    const device int * m0;
    sampler m1;
    float3 m2;
    const device walks_6_s2 * m3;
    constant walks_6_s1 * m4[2];
    short m5;
};

static uint walks_6_f0(uint x) {
    return x;
}

kernel void walks_6(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant walks_6_s0 *b0 [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    {
        uint h = mix(i * 8202u + in[4]);
        constant walks_6_s0 *v4[2] = {&b0[2], &b0[(h >> 14) % 3]};
        uint word = walks_6_f0(uint(v4[h >> 2 & 1][0].m3[1].m0[(h >> 8) % 2].z));
        out[i * 8u + 0u] = word ^ h;
    }
    {
        uint h = mix(i * 15208u + in[6]);
        constant walks_6_s1 *v8 = (h >> 17 & 1) ? &b0[(h >> 16) % 3].m4[(h >> 0) % 2][-1] : &b0[(h >> 12) % 3].m4[(h >> 18) % 2][1];
        uint word = uint((*v8).m4[(h >> 0) % 2]);
        out[i * 8u + 1u] = word ^ h;
    }
    {
        uint h = mix(i * 34458u + in[0]);
        constant walks_6_s1 *v16[2] = {&b0[(h >> 8) % 3].m4[in[5] % 2][0], &b0[in[5] % 3].m4[(h >> 3) % 2][0]};
        uint word = uint((*v16[h >> 22 & 1][0].m2).m0[(h >> 7) % 2].y);
        out[i * 8u + 2u] = word ^ h;
    }
    {
        uint h = mix(i * 62833u + in[3]);
        uint word = uint(b0[(h >> 7) % 3].m0[0]);
        out[i * 8u + 3u] = word ^ h;
    }
    {
        uint h = mix(i * 64369u + in[3]);
        uint word = uint((*b0[(h >> 3) % 3].m0));
        out[i * 8u + 4u] = word ^ h;
    }
    {
        uint h = mix(i * 63861u + in[6]);
        walks_6_s0 v26 = b0[in[4] % 3];
        uint word = uint(v26.m3[0].m0[0].z);
        out[i * 8u + 5u] = word ^ h;
    }
    {
        uint h = mix(i * 7390u + in[3]);
        constant walks_6_s0 *v29 = (h >> 3 & 1) ? &b0[(h >> 15) % 3] : &b0[(h >> 11) % 3];
        walks_6_s2 v30 = (*v29).m3[1];
        uint word = uint(v30.m0[0][0]);
        out[i * 8u + 6u] = word ^ h;
    }
    {
        uint h = mix(i * 38975u + in[7]);
        walks_6_s0 v31 = b0[0];
        uint word = uint((*v31.m3).m0[in[7] % 2].w);
        out[i * 8u + 7u] = word ^ h;
    }
}

struct walks_7_s3 {
    short3 m0;
    array<sampler, 4> m1;
    ushort m2;
};

struct walks_7_s2 {
    const device uint * m0;
    ulong m1;
    bool m2;
    walks_7_s3 m3;
    uint2 m4;
    const device walks_7_s3 * m5[2];
};

struct walks_7_s1 {
    bool m0[4];
    texture1d<float> m1;
    const device walks_7_s3 * m2;
};

struct walks_7_s0 {
    const device walks_7_s3 * m0;
    char m1;
    constant walks_7_s1 * m2;
    constant walks_7_s0 * m3;
    sampler m4;
    device uint * m5;
    constant walks_7_s1 * m6[2];
};

static uint walks_7_f0(uint x) {
    return x;
}

kernel void walks_7(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    const device walks_7_s0 *b0 [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    {
        uint h = mix(i * 65481u + in[7]);
        constant walks_7_s1 *v3[2] = {&b0[1].m6[(h >> 5) % 2][-1], &b0[2].m2[1]};
        texture1d<float> v4 = v3[h >> 16 & 1][0].m1;
        uint word = uint(v4.read(mix(h + 0u) % v4.get_width()).x);
        out[i * 8u + 0u] = word ^ h;
    }
    {
        uint h = mix(i * 64240u + in[1]);
        const device walks_7_s0 *v5[2] = {&b0[0], &b0[in[7] % 3]};
        const device walks_7_s3 *v7 = (h >> 21 & 1) ? &(*(*v5[h >> 13 & 1][0].m2).m2) : &(*b0[(h >> 6) % 3].m0);
        uint word = uint((*v7).m2);
        out[i * 8u + 1u] = word ^ h;
    }
    {
        uint h = mix(i * 49544u + in[2]);
        const device walks_7_s3 *v9 = (h >> 14 & 1) ? &b0[(h >> 4) % 3].m0[-1] : &b0[(h >> 18) % 3].m6[0][0].m2[in[5] % 2];
        uint word = walks_7_f0(uint((*v9).m0.y));
        b0[in[2] % 3].m5[i * 8u + 2u] = word ^ h;
    }
    {
        uint h = mix(i * 48361u + in[1]);
        constant walks_7_s1 *v11 = (h >> 6 & 1) ? &b0[in[4] % 3].m2[1] : &b0[(h >> 13) % 3].m2[(h >> 0) % 2];
        constant walks_7_s1 *v14 = (h >> 5 & 1) ? &b0[0].m2[0] : &b0[in[3] % 3].m2[-1];
        texture1d<float> v12 = array<texture1d<float>, 2>{(*v11).m1, (*v14).m1}[h >> 21 & 1];
        uint word = v12.get_width();
        out[i * 8u + 3u] = word ^ h;
    }
    {
        uint h = mix(i * 29769u + in[5]);
        constant walks_7_s1 *v17 = (h >> 13 & 1) ? &b0[(h >> 5) % 3].m2[-1] : &(*b0[1].m6[1]);
        walks_7_s0 v19 = b0[(h >> 17) % 3];
        texture1d<float> v18 = array<texture1d<float>, 2>{(*v17).m1, (*v19.m2).m1}[h >> 8 & 1];
        uint word = uint(v18.read(mix(h + 0u) % v18.get_width()).x);
        out[i * 8u + 4u] = word ^ h;
    }
    {
        uint h = mix(i * 59064u + in[6]);
        const device walks_7_s0 *v21 = (h >> 1 & 1) ? &b0[(h >> 1) % 3] : &b0[(h >> 3) % 3];
        uint word = uint((*v21).m0[-1].m2);
        out[i * 8u + 5u] = word ^ h;
    }
    {
        uint h = mix(i * 34899u + in[7]);
        const device walks_7_s0 *v23 = (h >> 22 & 1) ? &b0[(h >> 14) % 3] : &b0[(h >> 23) % 3];
        uint word = uint((*v23).m0[in[0] % 2].m0[2]);
        out[i * 8u + 6u] = word ^ h;
    }
    {
        uint h = mix(i * 53200u + in[1]);
        texture1d<float> v27 = b0[2].m6[0][1].m1;
        uint word = uint(v27.read(mix(h + 0u) % v27.get_width()).x);
        b0[in[1] % 3].m5[i * 8u + 7u] = word ^ h;
    }
}

struct walks_8_s2 {
    texture2d<half> m0;
    packed_float4 m1;
    const device int * m2;
    char3 m3;
};

struct walks_8_s1 {
    ushort m0;
    half4 m1;
    const device walks_8_s2 * m2;
    bool m3[4];
    texturecube<float> m4;
    const device walks_8_s2 * m5;
};

struct walks_8_s0 {
    constant walks_8_s1 * m0;
    device uint * m1;
    const device walks_8_s2 * m2;
    bool m3;
    packed_half4 m4;
    sampler m5;
};

kernel void walks_8(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    const device walks_8_s0 *b0 [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    {
        uint h = mix(i * 62865u + in[3]);
        const device walks_8_s0 &v1 = b0[in[4] % 5];
        const device walks_8_s2 *v3 = (h >> 6 & 1) ? &v1.m0[0].m2[1] : &b0[4].m2[0];
        texture2d<half> v4 = (h >> 16 & 1) ? b0[(h >> 6) % 5].m2[(h >> 8) % 2].m0 : (*v3).m0;
        uint word = uint(v4.read(uint2(mix(h + 0u) % v4.get_width(), mix(h + 1u) % v4.get_height())).z);
        out[i * 8u + 0u] = word ^ h;
    }
    {
        uint h = mix(i * 2956u + in[2]);
        const device walks_8_s0 *v7 = (h >> 18 & 1) ? &b0[(h >> 6) % 5] : &b0[1];
        constant walks_8_s1 *v8 = (h >> 0 & 1) ? &(*(*v7).m0) : &b0[0].m0[(h >> 8) % 2];
        uint word = uint((*(*v8).m5).m1[2]);
        b0[1].m1[i * 8u + 1u] = word ^ h;
    }
    {
        uint h = mix(i * 61561u + in[3]);
        const device walks_8_s2 &v11 = b0[(h >> 10) % 5].m2[0];
        uint word = uint(v11.m1[0]);
        out[i * 8u + 2u] = word ^ h;
    }
    {
        uint h = mix(i * 36045u + in[2]);
        const device walks_8_s2 *v13 = (h >> 14 & 1) ? &b0[0].m2[0] : &b0[4].m0[in[0] % 2].m2[0];
        uint word = uint((*v13).m3.y);
        out[i * 8u + 3u] = word ^ h;
    }
    {
        uint h = mix(i * 4445u + in[2]);
        const device walks_8_s0 *v14 = (h >> 6 & 1) ? &b0[in[4] % 5] : &b0[in[7] % 5];
        const device walks_8_s2 *v15[2] = {&(*b0[4].m0).m2[0], &(*v14).m2[0]};
        walks_8_s0 v16 = b0[in[2] % 5];
        texture2d<half> v17 = v15[h >> 0 & 1][0].m0;
        int2 size = int2(v17.get_width(), v17.get_height());
        int2 at = int2(mix(h) % (3 * size.x), mix(h + 1) % (3 * size.y)) - size;
        uint word = uint(v17.sample(v16.m5, (float2(at) + 0.5f) / float2(size), level(0)).x);
        b0[in[3] % 5].m1[i * 8u + 4u] = word ^ h;
    }
    {
        uint h = mix(i * 62871u + in[1]);
        const device walks_8_s2 *v20 = (h >> 16 & 1) ? &(*b0[3].m0[in[3] % 2].m2) : &(*b0[1].m0).m2[1];
        const device walks_8_s2 &v24 = b0[3].m0[-1].m5[(h >> 11) % 2];
        texture2d<half> v21 = array<texture2d<half>, 2>{(*v20).m0, v24.m0}[h >> 8 & 1];
        uint word = uint(v21.read(uint2(mix(h + 0u) % v21.get_width(), mix(h + 1u) % v21.get_height())).y);
        out[i * 8u + 5u] = word ^ h;
    }
    {
        uint h = mix(i * 28199u + in[5]);
        const device walks_8_s2 *v27 = (h >> 19 & 1) ? &b0[(h >> 1) % 5].m0[1].m5[-1] : &b0[(h >> 13) % 5].m2[0];
        texture2d<half> v28 = (*v27).m0;
        uint word = uint(v28.read(uint2(mix(h + 0u) % v28.get_width(), mix(h + 1u) % v28.get_height())).w);
        b0[2].m1[i * 8u + 6u] = word ^ h;
    }
    {
        uint h = mix(i * 42998u + in[0]);
        constant walks_8_s1 *v30 = (h >> 3 & 1) ? &b0[(h >> 14) % 5].m0[0] : &b0[(h >> 18) % 5].m0[in[5] % 2];
        texture2d<half> v32 = (*(*v30).m2).m0;
        uint word = uint(v32.read(uint2(mix(h + 0u) % v32.get_width(), mix(h + 1u) % v32.get_height())).x);
        b0[1].m1[i * 8u + 7u] = word ^ h;
    }
}

struct walks_9_s1 {
    float4 m0;
    uchar3 m1[3];
    packed_int2 m2[2];
    sampler m3[2];
};

struct walks_9_s0 {
    depth2d<float> m0;
    constant ushort * m1[2];
    const device walks_9_s1 * m2;
    depth2d<float> m3;
    uchar4 m4;
    const device walks_9_s1 * m5[4];
};

static uint walks_9_f0(uint x) {
    return x;
}

kernel void walks_9(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    const device walks_9_s0 *b0 [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    {
        uint h = mix(i * 2130u + in[6]);
        const device walks_9_s0 &v1 = b0[2];
        depth2d<float> v2 = v1.m3;
        uint word = uint(v2.read(uint2(mix(h + 0u) % v2.get_width(), mix(h + 1u) % v2.get_height())) * 4096.0f);
        out[i * 8u + 0u] = word ^ h;
    }
    {
        uint h = mix(i * 4125u + in[7]);
        const device walks_9_s0 *v3 = (h >> 18 & 1) ? &b0[(h >> 3) % 3] : &b0[1];
        walks_9_s1 v4 = (*v3).m2[-1];
        uint word = uint(v4.m0[1]);
        out[i * 8u + 1u] = word ^ h;
    }
    {
        uint h = mix(i * 42569u + in[1]);
        const device walks_9_s0 *v5 = (h >> 2 & 1) ? &b0[(h >> 15) % 3] : &b0[in[1] % 3];
        const device walks_9_s1 *v6[2] = {&b0[(h >> 5) % 3].m5[(h >> 23) % 4][0], &(*v5).m2[0]};
        uint word = walks_9_f0(uint(v6[h >> 9 & 1][0].m0.z));
        out[i * 8u + 2u] = word ^ h;
    }
    {
        uint h = mix(i * 47710u + in[3]);
        const device walks_9_s0 &v7 = b0[(h >> 10) % 3];
        uint word = uint(v7.m1[(h >> 7) % 2][(h >> 2) % 2]);
        out[i * 8u + 3u] = word ^ h;
    }
    {
        uint h = mix(i * 26165u + in[6]);
        uint word = uint(b0[in[5] % 3].m1[in[3] % 2][0]);
        out[i * 8u + 4u] = word ^ h;
    }
    {
        uint h = mix(i * 48199u + in[0]);
        const device walks_9_s0 *v10[2] = {&b0[(h >> 8) % 3], &b0[(h >> 22) % 3]};
        depth2d<float> v11 = v10[h >> 7 & 1][0].m0;
        uint word = uint(v11.read(uint2(mix(h + 0u) % v11.get_width(), mix(h + 1u) % v11.get_height())) * 4096.0f);
        out[i * 8u + 5u] = word ^ h;
    }
    {
        uint h = mix(i * 34273u + in[6]);
        walks_9_s0 v12 = b0[1];
        depth2d<float> v13 = (h >> 1 & 1) ? b0[2].m3 : v12.m3;
        uint word = uint(v13.read(uint2(mix(h + 0u) % v13.get_width(), mix(h + 1u) % v13.get_height())) * 4096.0f);
        out[i * 8u + 6u] = word ^ h;
    }
    {
        uint h = mix(i * 2252u + in[6]);
        const device walks_9_s0 *v15 = (h >> 12 & 1) ? &b0[(h >> 18) % 3] : &b0[(h >> 9) % 3];
        depth2d<float> v16 = (h >> 1 & 1) ? b0[0].m3 : (*v15).m3;
        uint word = uint(v16.read(uint2(mix(h + 0u) % v16.get_width(), mix(h + 1u) % v16.get_height())) * 4096.0f);
        out[i * 8u + 7u] = word ^ h;
    }
}

struct walks_10_s2 {
    sampler m0;
    depth2d_array<float> m1;
    constant walks_10_s2 * m2;
    ushort m3;
};

struct walks_10_s1 {
    char m0;
    char m1;
    depthcube<float> m2;
    char m3[3];
    const device walks_10_s1 * m4;
    packed_short3 m5[3];
    constant walks_10_s2 * m6[4];
};

struct walks_10_s0 {
    device uint * m0;
    constant walks_10_s2 * m1[3];
    packed_uchar2 m2;
    const device walks_10_s1 * m3;
    texturecube_array<uint> m4;
    const device uint * m5[2];
    const device walks_10_s1 * m6;
};

kernel void walks_10(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    const device walks_10_s0 *b0 [[buffer(2)]],
    constant walks_10_s1 *b1 [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    {
        uint h = mix(i * 58331u + in[1]);
        const device walks_10_s0 &v1 = b0[0];
        constant walks_10_s2 *v3 = (h >> 21 & 1) ? &(*v1.m3[1].m6[(h >> 12) % 4]) : &b0[1].m6[0].m6[(h >> 2) % 4][0];
        depth2d_array<float> v4 = (*v3).m1;
        uint word = uint(v4.read(uint2(mix(h + 0u) % v4.get_width(), mix(h + 1u) % v4.get_height()), (h >> 24) % v4.get_array_size()) * 4096.0f);
        out[i * 8u + 0u] = word ^ h;
    }
    {
        uint h = mix(i * 29506u + in[2]);
        walks_10_s2 v6 = b1[(h >> 7) % 4].m6[1][0];
        uint word = uint(v6.m3);
        out[i * 8u + 1u] = word ^ h;
    }
    {
        uint h = mix(i * 59636u + in[5]);
        const device walks_10_s0 *v7[2] = {&b0[0], &b0[in[6] % 3]};
        constant walks_10_s2 *v8[2] = {&b0[(h >> 1) % 3].m1[(h >> 4) % 3][0], &(*v7[h >> 11 & 1][0].m1[(h >> 9) % 3])};
        uint word = uint(v8[h >> 5 & 1][0].m3);
        b0[(h >> 11) % 3].m0[i * 8u + 2u] = word ^ h;
    }
    {
        uint h = mix(i * 16546u + in[1]);
        const device walks_10_s0 *v9 = (h >> 22 & 1) ? &b0[2] : &b0[0];
        uint word = uint((*v9).m3[0].m1);
        b0[in[7] % 3].m0[i * 8u + 3u] = word ^ h;
    }
    {
        uint h = mix(i * 51313u + in[4]);
        walks_10_s0 v11 = b0[(h >> 21) % 3];
        const device walks_10_s1 &v12 = v11.m6[(h >> 13) % 2];
        constant walks_10_s2 *v13 = &v12.m6[(h >> 22) % 4][1];
        for (uint k = 0; k < 2 && v13->m2; k++) v13 = v13->m2;
        depth2d_array<float> v14 = (*v13).m1;
        uint word = uint(v14.read(uint2(mix(h + 0u) % v14.get_width(), mix(h + 1u) % v14.get_height()), (h >> 24) % v14.get_array_size()) * 4096.0f);
        out[i * 8u + 4u] = word ^ h;
    }
    {
        uint h = mix(i * 54269u + in[3]);
        const device walks_10_s0 *v15 = (h >> 21 & 1) ? &b0[2] : &b0[(h >> 16) % 3];
        const device walks_10_s1 *v16 = &(*v15).m6[(h >> 6) % 2];
        for (uint k = 0; k < 2 && v16->m4; k++) v16 = v16->m4;
        depth2d_array<float> v18 = (*v16).m6[(h >> 14) % 4][0].m1;
        uint word = uint(v18.read(uint2(mix(h + 0u) % v18.get_width(), mix(h + 1u) % v18.get_height()), (h >> 24) % v18.get_array_size()) * 4096.0f);
        out[i * 8u + 5u] = word ^ h;
    }
    {
        uint h = mix(i * 23262u + in[2]);
        walks_10_s0 v20 = b0[(h >> 21) % 3];
        const device walks_10_s1 *v21 = (h >> 12 & 1) ? &(*v20.m3) : &(*b0[0].m3);
        depthcube<float> v22 = (*v21).m2;
        uint word = uint(v22.read(uint2(mix(h + 0u) % v22.get_width(), mix(h + 1u) % v22.get_height()), (h >> 21) % 6u) * 4096.0f);
        b0[(h >> 14) % 3].m0[i * 8u + 6u] = word ^ h;
    }
    {
        uint h = mix(i * 46383u + in[6]);
        uint word = uint(b1[(h >> 20) % 4].m5[1][1]);
        out[i * 8u + 7u] = word ^ h;
    }
}

struct walks_11_s2 {
    uint m0;
    packed_uchar3 m1[2];
    sampler m2;
    bool m3;
    constant walks_11_s2 * m4;
};

struct walks_11_s1 {
    ulong m0[3];
    array<texture3d<float>, 4> m1;
    walks_11_s2 m2;
    const device walks_11_s2 * m3;
    packed_int2 m4;
    constant uint * m5;
    const device walks_11_s2 * m6[4];
    uint2 m7;
    constant walks_11_s1 * m8;
};

struct walks_11_s0 {
    const device walks_11_s2 * m0;
    const device int * m1[3];
    constant walks_11_s1 * m2[4];
    uint m3;
    packed_short3 m4;
    walks_11_s2 m5[3];
    const device walks_11_s0 * m6;
    packed_uint2 m7;
    constant uint * m8;
    const device walks_11_s1 * m9[2];
};

static uint walks_11_f0(uint x) {
    return x;
}

static uint walks_11_f1(uint x) {
    return x;
}

kernel void walks_11(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    const device walks_11_s0 *b0 [[buffer(2)]],
    const device walks_11_s2 *b1 [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    {
        uint h = mix(i * 33602u + in[3]);
        const device walks_11_s0 *v2[2] = {&b0[(h >> 2) % 4], &b0[1]};
        texture3d<float> v4 = v2[h >> 22 & 1][0].m9[0][in[1] % 2].m1[(h >> 4) % 4];
        uint word = uint(v4.read(uint3(mix(h + 0u) % v4.get_width(), mix(h + 1u) % v4.get_height(), mix(h + 2u) % v4.get_depth())).x);
        out[i * 8u + 0u] = word ^ h;
    }
    {
        uint h = mix(i * 46785u + in[6]);
        const device walks_11_s2 &v5 = b1[1];
        uint word = walks_11_f0(uint(v5.m1[(h >> 13) % 2][1]));
        out[i * 8u + 1u] = word ^ h;
    }
    {
        uint h = mix(i * 24779u + in[1]);
        const device walks_11_s0 *v6 = (h >> 8 & 1) ? &b0[(h >> 15) % 4] : &b0[1];
        walks_11_s1 v7 = (*v6).m9[(h >> 6) % 2][1];
        texture3d<float> v8 = v7.m1[in[6] % 4];
        uint word = uint(v8.read(uint3(mix(h + 0u) % v8.get_width(), mix(h + 1u) % v8.get_height(), mix(h + 2u) % v8.get_depth())).w);
        out[i * 8u + 2u] = word ^ h;
    }
    {
        uint h = mix(i * 11384u + in[7]);
        const device walks_11_s2 &v13 = b0[in[6] % 4].m2[3][1].m6[in[0] % 4][1];
        uint word = uint(v13.m0);
        out[i * 8u + 3u] = word ^ h;
    }
    {
        uint h = mix(i * 39601u + in[7]);
        const device walks_11_s2 &v14 = b1[(h >> 17) % 3];
        uint word = walks_11_f1(uint(v14.m3));
        out[i * 8u + 4u] = word ^ h;
    }
    {
        uint h = mix(i * 55784u + in[6]);
        constant walks_11_s1 *v19 = &(*b0[in[6] % 4].m2[1]);
        for (uint k = 0; k < 3 && v19->m8; k++) v19 = v19->m8;
        texture3d<float> v17 = (h >> 2 & 1) ? (*v19).m1[(h >> 8) % 4] : b0[(h >> 6) % 4].m9[in[2] % 2][0].m1[(h >> 16) % 4];
        uint word = uint(v17.read(uint3(mix(h + 0u) % v17.get_width(), mix(h + 1u) % v17.get_height(), mix(h + 2u) % v17.get_depth())).z);
        out[i * 8u + 5u] = word ^ h;
    }
    {
        uint h = mix(i * 49935u + in[0]);
        uint word = uint(b1[in[3] % 3].m0);
        out[i * 8u + 6u] = word ^ h;
    }
    {
        uint h = mix(i * 59844u + in[5]);
        uint word = uint(b1[in[7] % 3].m1[1].z);
        out[i * 8u + 7u] = word ^ h;
    }
}

struct walks_12_s3 {
    ulong m0[4];
    packed_int3 m1;
    texture2d_array<float> m2;
    const device ushort * m3;
    bool m4;
};

struct walks_12_s2 {
    const device walks_12_s2 * m0;
    const device walks_12_s3 * m1[2];
    texture3d<half> m2;
    char m3;
    constant walks_12_s3 * m4;
    float m5;
    int m6[2];
};

struct walks_12_s1 {
    bool m0;
    sampler m1[3];
    const device walks_12_s2 * m2;
    ushort m3[3];
    constant walks_12_s2 * m4;
    ushort m5;
};

struct walks_12_s0 {
    const device walks_12_s1 * m0;
    constant walks_12_s1 * m1;
    ushort m2;
    constant walks_12_s0 * m3;
    const device walks_12_s1 * m4[3];
    uchar2 m5;
    constant uchar * m6;
    packed_short2 m7;
};

static uint walks_12_f0(uint x) {
    return x;
}

kernel void walks_12(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    const device walks_12_s0 *b0 [[buffer(2)]],
    const device walks_12_s0 *b1 [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    {
        uint h = mix(i * 53799u + in[2]);
        const device walks_12_s0 &v2 = b0[1];
        const device walks_12_s1 *v3 = (h >> 5 & 1) ? &v2.m4[(h >> 6) % 3][(h >> 20) % 2] : &b0[(h >> 11) % 4].m0[in[5] % 2];
        const device walks_12_s3 *v5 = (h >> 21 & 1) ? &(*v3).m4[0].m1[(h >> 20) % 2][0] : &(*b1[(h >> 11) % 4].m4[in[4] % 3][(h >> 17) % 2].m2).m1[1][1];
        constant walks_12_s1 *v8 = (h >> 0 & 1) ? &b0[(h >> 18) % 4].m1[1] : &(*b1[1].m1);
        walks_12_s3 v10 = (*v8).m2[(h >> 23) % 2].m1[(h >> 16) % 2][0];
        texture2d_array<float> v6 = (h >> 10 & 1) ? v10.m2 : (*v5).m2;
        uint word = uint(v6.read(uint2(mix(h + 0u) % v6.get_width(), mix(h + 1u) % v6.get_height()), (h >> 24) % v6.get_array_size()).x);
        out[i * 8u + 0u] = word ^ h;
    }
    {
        uint h = mix(i * 53745u + in[7]);
        const device walks_12_s0 *v11 = (h >> 13 & 1) ? &b1[1] : &b0[in[0] % 4];
        const device walks_12_s1 &v12 = (*v11).m0[(h >> 20) % 2];
        const device walks_12_s0 *v16 = (h >> 17 & 1) ? &b0[3] : &b0[(h >> 18) % 4];
        const device walks_12_s1 *v17[2] = {&b0[(h >> 13) % 4].m4[(h >> 21) % 3][in[4] % 2], &(*v16).m4[(h >> 13) % 3][1]};
        constant walks_12_s3 *v19 = (h >> 23 & 1) ? &v17[h >> 10 & 1][0].m4[0].m4[0] : &(*b0[in[4] % 4].m1[-1].m2).m4[(h >> 21) % 2];
        texture2d_array<float> v15 = array<texture2d_array<float>, 2>{v12.m4[1].m1[1][1].m2, (*v19).m2}[h >> 8 & 1];
        uint word = uint(v15.read(uint2(mix(h + 0u) % v15.get_width(), mix(h + 1u) % v15.get_height()), (h >> 24) % v15.get_array_size()).x);
        out[i * 8u + 1u] = word ^ h;
    }
    {
        uint h = mix(i * 28986u + in[7]);
        constant walks_12_s2 *v22 = (h >> 3 & 1) ? &b1[3].m0[(h >> 8) % 2].m4[1] : &(*b0[(h >> 19) % 4].m0).m4[-1];
        texture2d_array<float> v24 = (*v22).m4[in[3] % 2].m2;
        uint word = v24.get_width();
        out[i * 8u + 2u] = word ^ h;
    }
    {
        uint h = mix(i * 35635u + in[2]);
        walks_12_s0 v30 = b1[(h >> 21) % 4];
        const device walks_12_s1 *v31[2] = {&b1[in[1] % 4].m4[1][1], &v30.m4[1][1]};
        const device walks_12_s2 &v32 = v31[h >> 12 & 1][0].m2[(h >> 2) % 2];
        const device walks_12_s3 *v33 = (h >> 0 & 1) ? &v32.m1[(h >> 3) % 2][1] : &(*b1[(h >> 15) % 4].m0[0].m4[0].m1[0]);
        texture2d_array<float> v29 = (h >> 9 & 1) ? (*v33).m2 : b1[(h >> 7) % 4].m0[1].m4[0].m1[(h >> 15) % 2][-1].m2;
        uint word = uint(v29.read(uint2(mix(h + 0u) % v29.get_width(), mix(h + 1u) % v29.get_height()), (h >> 24) % v29.get_array_size()).y);
        out[i * 8u + 3u] = word ^ h;
    }
    {
        uint h = mix(i * 8819u + in[2]);
        const device walks_12_s0 *v36 = (h >> 5 & 1) ? &b1[1] : &b0[(h >> 16) % 4];
        const device walks_12_s2 &v38 = (*v36).m4[(h >> 22) % 3][(h >> 7) % 2].m2[0];
        texture2d_array<float> v40 = (*v38.m1[(h >> 19) % 2]).m2;
        uint word = v40.get_height();
        out[i * 8u + 4u] = word ^ h;
    }
    {
        uint h = mix(i * 19441u + in[0]);
        const device walks_12_s1 *v44[2] = {&b0[in[6] % 4].m0[1], &b0[(h >> 19) % 4].m0[0]};
        constant walks_12_s3 *v46[2] = {&(*(*b0[in[5] % 4].m4[in[4] % 3]).m4[1].m4), &(*v44[h >> 16 & 1][0].m2).m4[1]};
        texture2d_array<float> v47 = v46[h >> 20 & 1][0].m2;
        uint word = v47.get_width();
        out[i * 8u + 5u] = word ^ h;
    }
    {
        uint h = mix(i * 32735u + in[3]);
        const device walks_12_s0 *v48[2] = {&b1[(h >> 7) % 4], &b1[in[2] % 4]};
        uint word = walks_12_f0(uint(v48[h >> 18 & 1][0].m6[1]));
        out[i * 8u + 6u] = word ^ h;
    }
    {
        uint h = mix(i * 39941u + in[1]);
        const device walks_12_s0 &v51 = b1[(h >> 11) % 4];
        constant walks_12_s1 *v52 = (h >> 17 & 1) ? &v51.m1[0] : &b1[3].m1[in[2] % 2];
        const device walks_12_s2 *v53 = (h >> 8 & 1) ? &(*(*v52).m2) : &(*b0[(h >> 14) % 4].m1).m2[(h >> 7) % 2];
        uint word = uint((*v53).m4[0].m4);
        out[i * 8u + 7u] = word ^ h;
    }
}

struct walks_13_s3 {
    const device int * m0[2];
    packed_uint2 m1;
    texture1d<float> m2;
    constant ushort * m3[3];
};

struct walks_13_s2 {
    bool m0;
    constant walks_13_s3 * m1;
    sampler m2;
    packed_char4 m3;
    ushort m4;
    walks_13_s3 m5;
};

struct walks_13_s1 {
    packed_ushort4 m0;
    constant walks_13_s2 * m1;
    sampler m2;
};

struct walks_13_s0 {
    device uint * m0;
    constant walks_13_s3 * m1;
    const device walks_13_s1 * m2;
    short2 m3;
    constant ushort * m4;
    constant walks_13_s2 * m5;
    packed_uchar2 m6[3];
    constant uint * m7;
};

static uint walks_13_f0(uint x) {
    return x;
}

kernel void walks_13(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    const device walks_13_s0 *b0 [[buffer(2)]],
    const device walks_13_s2 *b1 [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    {
        uint h = mix(i * 43619u + in[4]);
        const device walks_13_s0 *v1 = (h >> 15 & 1) ? &b0[1] : &b0[in[7] % 3];
        constant walks_13_s3 *v2[2] = {&b0[(h >> 23) % 3].m1[(h >> 17) % 2], &(*v1).m1[0]};
        const device walks_13_s2 *v4 = (h >> 20 & 1) ? &b1[2] : &b1[1];
        constant walks_13_s3 *v5 = (h >> 13 & 1) ? &(*v4).m1[1] : &b0[2].m2[-1].m1[1].m5;
        texture1d<float> v3 = (h >> 19 & 1) ? (*v5).m2 : v2[h >> 16 & 1][0].m2;
        uint word = v3.get_width();
        out[i * 8u + 0u] = word ^ h;
    }
    {
        uint h = mix(i * 6476u + in[3]);
        const device walks_13_s2 *v6 = (h >> 17 & 1) ? &b1[0] : &b1[(h >> 21) % 4];
        texture1d<float> v7 = (*v6).m5.m2;
        uint word = v7.get_width();
        out[i * 8u + 1u] = word ^ h;
    }
    {
        uint h = mix(i * 63059u + in[0]);
        const device walks_13_s2 *v9[2] = {&b1[0], &b1[0]};
        const device walks_13_s2 *v11 = (h >> 16 & 1) ? &b1[in[4] % 4] : &b1[(h >> 19) % 4];
        constant walks_13_s3 *v12 = (h >> 3 & 1) ? &(*(*v11).m1) : &b0[(h >> 5) % 3].m1[in[5] % 2];
        texture1d<float> v10 = (h >> 4 & 1) ? (*v12).m2 : v9[h >> 1 & 1][0].m5.m2;
        uint word = uint(v10.read(mix(h + 0u) % v10.get_width()).x);
        b0[(h >> 3) % 3].m0[i * 8u + 2u] = word ^ h;
    }
    {
        uint h = mix(i * 28458u + in[5]);
        uint word = walks_13_f0(uint(b1[(h >> 3) % 4].m0));
        out[i * 8u + 3u] = word ^ h;
    }
    {
        uint h = mix(i * 27546u + in[2]);
        const device walks_13_s2 *v15 = (h >> 14 & 1) ? &b1[1] : &b1[2];
        texture1d<float> v16 = (h >> 13 & 1) ? b1[1].m5.m2 : (*v15).m5.m2;
        uint word = uint(v16.read(mix(h + 0u) % v16.get_width()).x);
        b0[(h >> 16) % 3].m0[i * 8u + 4u] = word ^ h;
    }
    {
        uint h = mix(i * 37662u + in[7]);
        const device walks_13_s2 &v18 = b1[(h >> 16) % 4];
        uint word = uint(v18.m5.m0[(h >> 4) % 2][0]);
        b0[(h >> 4) % 3].m0[i * 8u + 5u] = word ^ h;
    }
    {
        uint h = mix(i * 59321u + in[2]);
        constant walks_13_s3 *v21 = (h >> 0 & 1) ? &(*b1[3].m1) : &b0[0].m5[-1].m1[(h >> 12) % 2];
        uint word = uint((*(*v21).m3[(h >> 19) % 3]));
        out[i * 8u + 6u] = word ^ h;
    }
    {
        uint h = mix(i * 13460u + in[6]);
        const device walks_13_s0 *v23 = (h >> 15 & 1) ? &b0[in[3] % 3] : &b0[2];
        uint word = uint((*v23).m4[0]);
        out[i * 8u + 7u] = word ^ h;
    }
}

struct walks_14_s3 {
    ulong m0[3];
    sampler m1[3];
    packed_float3 m2;
};

struct walks_14_s2 {
    packed_char3 m0[3];
    constant walks_14_s3 * m1;
    uint2 m2;
    depth2d_array<float> m3;
    packed_short4 m4;
};

struct walks_14_s1 {
    constant walks_14_s3 * m0;
    uint m1[3];
    ushort4 m2[4];
    constant walks_14_s3 * m3;
    constant uint * m4;
    sampler m5;
};

struct walks_14_s0 {
    walks_14_s1 m0[3];
    const device walks_14_s2 * m1[4];
    sampler m2;
    texture2d_array<float> m3;
    const device walks_14_s0 * m4;
    float m5[4];
    constant walks_14_s3 * m6;
    half3 m7;
    constant walks_14_s1 * m8;
    short2 m9[4];
};

static uint walks_14_f0(uint x) {
    return x;
}

kernel void walks_14(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant walks_14_s0 *b0 [[buffer(2)]],
    constant walks_14_s3 *b1 [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    {
        uint h = mix(i * 27992u + in[4]);
        const device walks_14_s2 *v2[2] = {&b0[(h >> 7) % 4].m1[1][(h >> 5) % 2], &b0[in[4] % 4].m1[(h >> 11) % 4][0]};
        uint word = walks_14_f0(uint(v2[h >> 21 & 1][0].m2.x));
        out[i * 8u + 0u] = word ^ h;
    }
    {
        uint h = mix(i * 4157u + in[3]);
        uint word = uint(b1[(h >> 15) % 5].m0[(h >> 11) % 3] ^ b1[(h >> 15) % 5].m0[(h >> 11) % 3] >> 32);
        out[i * 8u + 1u] = word ^ h;
    }
    {
        uint h = mix(i * 37070u + in[2]);
        const device walks_14_s2 *v6 = (h >> 22 & 1) ? &b0[(h >> 2) % 4].m1[(h >> 15) % 4][in[3] % 2] : &(*b0[1].m1[(h >> 21) % 4]);
        depth2d_array<float> v7 = (h >> 8 & 1) ? (*b0[0].m1[(h >> 16) % 4]).m3 : (*v6).m3;
        uint word = uint(v7.read(uint2(mix(h + 0u) % v7.get_width(), mix(h + 1u) % v7.get_height()), (h >> 24) % v7.get_array_size()) * 4096.0f);
        out[i * 8u + 2u] = word ^ h;
    }
    {
        uint h = mix(i * 27799u + in[3]);
        uint word = uint(b1[in[1] % 5].m2.x);
        out[i * 8u + 3u] = word ^ h;
    }
    {
        uint h = mix(i * 5031u + in[3]);
        constant walks_14_s3 *v12 = (h >> 15 & 1) ? &b1[in[1] % 5] : &b0[2].m0[in[4] % 3].m3[1];
        uint word = uint((*v12).m0[(h >> 3) % 3] ^ (*v12).m0[(h >> 3) % 3] >> 32);
        out[i * 8u + 4u] = word ^ h;
    }
    {
        uint h = mix(i * 18264u + in[7]);
        walks_14_s0 v13 = b0[in[1] % 4];
        constant walks_14_s3 *v15 = (h >> 12 & 1) ? &v13.m8[-1].m3[1] : &b1[(h >> 7) % 5];
        uint word = uint((*v15).m0[(h >> 5) % 3] ^ (*v15).m0[(h >> 5) % 3] >> 32);
        out[i * 8u + 5u] = word ^ h;
    }
    {
        uint h = mix(i * 60358u + in[7]);
        constant walks_14_s0 *v17[2] = {&b0[(h >> 2) % 4], &b0[(h >> 8) % 4]};
        const device walks_14_s2 &v18 = v17[h >> 16 & 1][0].m1[0][(h >> 19) % 2];
        constant walks_14_s3 *v20 = (h >> 2 & 1) ? &b1[in[7] % 5] : &b1[(h >> 20) % 5];
        depth2d_array<float> v19 = v18.m3;
        uint word = uint(v19.read(uint2(mix(h + 0u) % v19.get_width(), mix(h + 1u) % v19.get_height()), (h >> 24) % v19.get_array_size()) * 4096.0f);
        out[i * 8u + 6u] = word ^ h;
    }
    {
        uint h = mix(i * 2804u + in[5]);
        uint word = uint(b1[3].m0[(h >> 20) % 3] ^ b1[3].m0[(h >> 20) % 3] >> 32);
        out[i * 8u + 7u] = word ^ h;
    }
}

struct walks_15_s3 {
    ushort m0;
    texture1d_array<float> m1;
    sampler m2;
};

struct walks_15_s2 {
    const device ushort * m0;
    const device walks_15_s3 * m1;
    uint m2;
    uchar m3;
};

struct walks_15_s1 {
    uchar m0[4];
    const device walks_15_s1 * m1;
    constant int * m2;
    constant walks_15_s3 * m3;
    texture2d<float> m4[2];
    half3 m5;
};

struct walks_15_s0 {
    constant walks_15_s2 * m0;
    texturecube_array<uint> m1;
    int4 m2;
    constant uint * m3;
    ulong m4[2];
    constant walks_15_s1 * m5;
    depth2d_array<float> m6;
    constant walks_15_s1 * m7;
    constant walks_15_s0 * m8;
};

static uint walks_15_f0(uint x) {
    return x;
}

kernel void walks_15(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    constant walks_15_s0 *b0 [[buffer(2)]],
    const device walks_15_s0 *b1 [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    {
        uint h = mix(i * 24532u + in[7]);
        constant walks_15_s0 &v1 = b0[1];
        depth2d_array<float> v2 = v1.m6;
        uint word = uint(v2.read(uint2(mix(h + 0u) % v2.get_width(), mix(h + 1u) % v2.get_height()), (h >> 24) % v2.get_array_size()) * 4096.0f);
        out[i * 8u + 0u] = word ^ h;
    }
    {
        uint h = mix(i * 64079u + in[0]);
        const device walks_15_s0 *v3[2] = {&b1[0], &b1[2]};
        constant walks_15_s3 *v5 = (h >> 3 & 1) ? &v3[h >> 7 & 1][0].m5[(h >> 17) % 2].m3[0] : &(*b1[1].m5).m3[1];
        texture1d_array<float> v6 = (*v5).m1;
        uint word = uint(v6.read(mix(h + 0u) % v6.get_width(), (h >> 24) % v6.get_array_size()).x);
        out[i * 8u + 1u] = word ^ h;
    }
    {
        uint h = mix(i * 61358u + in[5]);
        const device walks_15_s0 *v9 = (h >> 6 & 1) ? &b1[in[5] % 3] : &b1[(h >> 20) % 3];
        texture2d<float> v12 = (*b0[in[5] % 3].m5).m4[(h >> 1) % 2];
        int2 size = int2(v12.get_width(), v12.get_height());
        int2 at = int2(mix(h) % (3 * size.x), mix(h + 1) % (3 * size.y)) - size;
        uint word = uint(v12.sample((*v9).m5[0].m3[-1].m2, (float2(at) + 0.5f) / float2(size), level(0)).x);
        out[i * 8u + 2u] = word ^ h;
    }
    {
        uint h = mix(i * 49858u + in[1]);
        constant walks_15_s0 &v13 = b0[in[5] % 3];
        walks_15_s1 v14 = v13.m7[1];
        constant walks_15_s3 *v17[2] = {&b0[(h >> 15) % 3].m5[(h >> 19) % 2].m3[0], &(*b1[in[7] % 3].m5).m3[0]};
        texture2d<float> v18 = v14.m4[0];
        int2 size = int2(v18.get_width(), v18.get_height());
        int2 at = int2(mix(h) % (3 * size.x), mix(h + 1) % (3 * size.y)) - size;
        uint word = uint(v18.sample(v17[h >> 17 & 1][0].m2, (float2(at) + 0.5f) / float2(size), level(0)).x);
        out[i * 8u + 3u] = word ^ h;
    }
    {
        uint h = mix(i * 38766u + in[3]);
        texture2d<float> v21 = b0[(h >> 2) % 3].m7[0].m4[0];
        uint word = uint(v21.read(uint2(mix(h + 0u) % v21.get_width(), mix(h + 1u) % v21.get_height())).x);
        out[i * 8u + 4u] = word ^ h;
    }
    {
        uint h = mix(i * 42823u + in[5]);
        const device walks_15_s0 *v22 = (h >> 13 & 1) ? &b1[(h >> 14) % 3] : &b1[(h >> 5) % 3];
        const device walks_15_s3 *v24[2] = {&b1[(h >> 15) % 3].m0[-1].m1[-1], &(*v22).m0[0].m1[1]};
        uint word = uint(v24[h >> 2 & 1][0].m0);
        out[i * 8u + 5u] = word ^ h;
    }
    {
        uint h = mix(i * 27938u + in[2]);
        const device walks_15_s0 &v25 = b1[in[1] % 3];
        walks_15_s1 v26 = v25.m7[-1];
        const device walks_15_s0 *v27[2] = {&b1[1], &b1[(h >> 21) % 3]};
        texture2d<float> v30 = v26.m4[1];
        int2 size = int2(v30.get_width(), v30.get_height());
        int2 at = int2(mix(h) % (3 * size.x), mix(h + 1) % (3 * size.y)) - size;
        uint word = uint(v30.sample(v27[h >> 13 & 1][0].m5[(h >> 4) % 2].m3[0].m2, (float2(at) + 0.5f) / float2(size), level(0)).x);
        out[i * 8u + 6u] = word ^ h;
    }
    {
        uint h = mix(i * 64787u + in[7]);
        constant walks_15_s2 *v32 = (h >> 1 & 1) ? &b1[(h >> 20) % 3].m0[in[0] % 2] : &b1[(h >> 2) % 3].m0[-1];
        uint word = walks_15_f0(uint((*v32).m1[0].m0));
        out[i * 8u + 7u] = word ^ h;
    }
}

struct walks_16_s3 {
    char4 m0;
    packed_float4 m1;
};

struct walks_16_s2 {
    half m0;
    sampler m1;
    const device walks_16_s3 * m2;
    walks_16_s3 m3;
    array<texturecube<half>, 3> m4;
};

struct walks_16_s1 {
    packed_uint4 m0[3];
    walks_16_s2 m1;
    half2 m2;
    const device walks_16_s2 * m3;
    array<texture2d_array<int>, 4> m4;
    float4 m5;
};

struct walks_16_s0 {
    device uint * m0;
    constant int * m1[3];
    uchar4 m2;
    const device walks_16_s0 * m3;
    constant walks_16_s2 * m4;
    packed_ushort3 m5;
    array<texture3d<half>, 3> m6;
    const device walks_16_s2 * m7;
    half m8[3];
    const device walks_16_s3 * m9;
};

static uint walks_16_f0(uint x) {
    return x;
}

kernel void walks_16(device uint *out [[buffer(0)]],
    constant uint *in [[buffer(1)]],
    const device walks_16_s0 *b0 [[buffer(2)]],
    const device walks_16_s3 *b1 [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    {
        uint h = mix(i * 33705u + in[1]);
        const device walks_16_s0 *v1 = &b0[2];
        for (uint k = 0; k < 3 && v1->m3; k++) v1 = v1->m3;
        uint word = uint((*v1).m9[-1].m1.z);
        out[i * 8u + 0u] = word ^ h;
    }
    {
        uint h = mix(i * 1124u + in[6]);
        uint word = uint(b1[0].m1[2]);
        out[i * 8u + 1u] = word ^ h;
    }
    {
        uint h = mix(i * 62064u + in[7]);
        walks_16_s0 v9 = b0[(h >> 5) % 5];
        uint word = walks_16_f0(uint((*v9.m1[in[2] % 3])));
        out[i * 8u + 2u] = word ^ h;
    }
    {
        uint h = mix(i * 1622u + in[1]);
        const device walks_16_s0 *v12 = (h >> 3 & 1) ? &b0[3] : &b0[(h >> 12) % 5];
        const device walks_16_s2 *v13[2] = {&(*b0[(h >> 0) % 5].m7), &(*v12).m7[0]};
        texturecube<half> v14 = v13[h >> 17 & 1][0].m4[(h >> 13) % 3];
        uint word = uint(v14.read(uint2(mix(h + 0u) % v14.get_width(), mix(h + 1u) % v14.get_height()), (h >> 21) % 6u).z);
        out[i * 8u + 3u] = word ^ h;
    }
    {
        uint h = mix(i * 42044u + in[0]);
        uint word = uint(b1[(h >> 11) % 5].m0.x);
        out[i * 8u + 4u] = word ^ h;
    }
    {
        uint h = mix(i * 52449u + in[3]);
        const device walks_16_s0 *v18 = (h >> 4 & 1) ? &b0[(h >> 12) % 5] : &b0[(h >> 6) % 5];
        uint word = uint((*v18).m1[in[5] % 3][0]);
        out[i * 8u + 5u] = word ^ h;
    }
    {
        uint h = mix(i * 14971u + in[1]);
        const device walks_16_s0 *v20[2] = {&b0[(h >> 17) % 5], &b0[3]};
        const device walks_16_s2 *v21 = (h >> 11 & 1) ? &v20[h >> 11 & 1][0].m7[(h >> 20) % 2] : &(*b0[in[4] % 5].m7);
        const device walks_16_s0 *v23 = (h >> 17 & 1) ? &b0[4] : &b0[(h >> 21) % 5];
        texturecube<half> v22 = array<texturecube<half>, 2>{(*v21).m4[2], (*v23).m7[(h >> 0) % 2].m4[(h >> 3) % 3]}[h >> 13 & 1];
        uint word = uint(v22.read(uint2(mix(h + 0u) % v22.get_width(), mix(h + 1u) % v22.get_height()), (h >> 21) % 6u).y);
        out[i * 8u + 6u] = word ^ h;
    }
    {
        uint h = mix(i * 39296u + in[0]);
        const device walks_16_s0 &v26 = b0[(h >> 5) % 5];
        texturecube<half> v28 = v26.m4[(h >> 6) % 2].m4[(h >> 11) % 3];
        uint word = uint(v28.read(uint2(mix(h + 0u) % v28.get_width(), mix(h + 1u) % v28.get_height()), (h >> 21) % 6u).z);
        b0[2].m0[i * 8u + 7u] = word ^ h;
    }
}
