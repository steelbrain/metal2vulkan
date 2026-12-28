// metal-std: metal4.0
//
// Owned fixture: vertex and fragment functions joined by stage inputs drawn by lot, by
// scripts/drawn-programs/stage_links.py. A member has the same whole number at each vertex. Written for this
// repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct Sent0 {
    float4 m1;
    float size [[point_size]];
    half4 m0;
    float4 pos [[position]];
};

struct Taken0 {
    float4 m1;
    half4 m0 [[center_no_perspective]];
};

vertex Sent0 sends_0(constant uint *in [[buffer(0)]], uint i [[vertex_id]]) {
    Sent0 o;
    o.pos = float4(float(i & 1) * 4.0f - 1.0f, float(i >> 1) * 4.0f - 1.0f, 0.5f, 1.0f);
    o.m0 = half4(half(in[0]), half(in[1]), half(in[2]), half(in[3]));
    o.m1.w = float(in[7]);
    o.m1.y = float(in[5]);
    o.m1.x = float(in[4]);
    o.m1.z = float(in[6]);
    o.size = 1.0f;
    return o;
}

struct Told0 {
    int4 c3 [[color(6)]];
    uint4 c0 [[color(0)]];
    half4 c2 [[color(3)]];
    ushort4 c1 [[color(1)]];
};
fragment Told0 tells_0(Taken0 in [[stage_in]],
    constant int *by [[buffer(3)]]) {
    int4 s = int4(by[0]);
    for (int l = 0; l < (int(rint(in.m0.x)) & 3); l++) s.y += int(rint(in.m0[(by[0] + 3) & 3])) + l;
    s.z += 3 * int(rint(in.m0[(by[0] + 3) & 3]));
    s.w += 3 * int(rint(in.m1.x));
    s.w += 1 * int(rint(in.m0[by[0] + 2]));
    for (int l = 0; l < (int(rint(in.m0[(by[0] + 3) & 3])) & 3); l++) s.w += int(rint(in.m1[by[0] + 1])) + l;
    Told0 o;
    o.c0 = uint4(s.xyzw);
    o.c1 = ushort4(s.zwxy);
    o.c2 = half4(s.wxyz);
    o.c3 = int4(s.xyzw);
    return o;
}

struct Sent1 {
    float4 m1 [[user(u_m1)]];
    short m0 [[user(u_m0)]];
    float4 pos [[position]];
};

struct Taken1 {
    float4 pos [[position]];
    float4 m1 [[user(u_m1)]] [[flat]];
};

vertex Sent1 sends_1(constant uint *in [[buffer(0)]], uint i [[vertex_id]]) {
    Sent1 o;
    o.pos = float4(float(i & 1) * 4.0f - 1.0f, float(i >> 1) * 4.0f - 1.0f, 0.5f, 1.0f);
    o.m0 = short(uint(in[0]));
    o.m1.z = float(in[3]);
    o.m1.y = float(in[2]);
    o.m1.w = float(in[4]);
    o.m1.x = float(in[1]);
    return o;
}

struct Told1 {
    float4 c0 [[color(3)]];
};
fragment Told1 tells_1(Taken1 in [[stage_in]],
    constant int *by [[buffer(3)]]) {
    int4 s = int4(by[0]);
    if (int(rint(in.m1[(by[0] + 3) & 3])) > 8) s.y += 3 * int(in.pos.y);
    if (int(rint(in.m1.y)) > 5) s.x += 2 * int(rint(in.m1[(by[0] + 3) & 3]));
    if (int(in.pos.y) > 2) s.w += 1 * int(in.pos.y);
    for (int l = 0; l < (int(rint(in.m1.x)) & 3); l++) s.z += int(rint(in.m1.y)) + l;
    s.y += 2 * int(rint(in.m1[(by[0] + 2) & 3]));
    for (int l = 0; l < (int(rint(in.m1.x)) & 3); l++) s.x += int(rint(in.m1.y)) + l;
    if (int(rint(in.m1[(by[0] + 3) & 3])) > 0) s.y += 3 * int(in.pos.x);
    s.z += 1 * int(rint(in.m1[(by[0] + 3) & 3]));
    s.y += 2 * int(in.pos.y);
    s.z += 3 * int(in.pos.y);
    s.w += 2 * int(rint(in.m1[(by[0] + 2) & 3]));
    if (((int(in.pos.x) ^ int(in.pos.y)) & 3) == 2) discard_fragment();
    Told1 o;
    o.c0 = float4(s.yzwx);
    return o;
}

struct Sent2 {
    half2 m10 [[user(u_m10)]];
    float4 m8 [[user(u_m8)]];
    float4 pos [[position]];
    ushort2 m4 [[user(u_m4)]];
    float2 m2 [[user(u_m2)]];
    uint m1 [[user(u_m1)]];
    float2 m6 [[user(u_m6)]];
    half3 m3 [[user(u_m3)]];
    float m7 [[user(u_m7)]];
    half m9 [[user(u_m9)]];
    short m5 [[user(u_m5)]];
    half3 m0 [[user(u_m0)]];
};

struct Taken2 {
    short m5 [[user(u_m5)]] [[flat]];
    float2 m2 [[user(u_m2)]] [[flat]];
    float m7 [[user(u_m7)]] [[centroid_perspective]];
    half3 m3 [[user(u_m3)]] [[centroid_perspective]];
    half2 m10 [[user(u_m10)]] [[flat]];
    ushort2 m4 [[user(u_m4)]] [[flat]];
    interpolant<float4, interpolation::perspective> m8 [[user(u_m8)]];
    float4 pos [[position]];
};

vertex Sent2 sends_2(constant uint *in [[buffer(0)]], uint i [[vertex_id]]) {
    Sent2 o;
    o.pos = float4(float(i & 1) * 4.0f - 1.0f, float(i >> 1) * 4.0f - 1.0f, 0.5f, 1.0f);
    o.m0 = half3(half(in[0]), half(in[1]), half(in[2]));
    o.m1 = uint(uint(in[3]));
    for (uint c = 0; c < 2; c++) o.m2[c] = float(in[4 + c]);
    o.m3 = half3(half(in[6]), half(in[7]), half(in[8]));
    o.m4 = ushort2(uint2(in[9], in[10]));
    o.m5 = short(uint(in[11]));
    o.m6.y = float(in[13]);
    o.m6.x = float(in[12]);
    o.m7 = float(uint(in[14]));
    o.m8 = float4(float(in[15]), float(in[16]), float(in[17]), float(in[18]));
    o.m9 = half(uint(in[19]));
    o.m10 = half2(half(in[20]), half(in[21]));
    return o;
}

struct Told2 {
    half4 c0 [[color(2)]];
};
fragment Told2 tells_2(Taken2 in [[stage_in]],
    constant int *by [[buffer(3)]],
    bool front [[front_facing]],
    uint covered [[sample_mask]]) {
    int4 s = int4(by[0]);
    s.y += 1 * int(rint(in.m8.interpolate_at_centroid()[by[0] + 0]));
    s.y += 1 * int(rint(in.m2[by[0] + 1]));
    for (int l = 0; l < (int(in.m4.x) & 3); l++) s.x += int(front) + l;
    s = s.yzwx;
    s.z += 3 * int(rint(in.m10.x));
    for (int l = 0; l < (int(rint(in.m10[by[0] + 1])) & 3); l++) s.x += int(front) + l;
    if (int(rint(in.m7)) > 6) s.w += 1 * int(in.m4.x);
    s.x += 3 * int(covered);
    s.y += 1 * int(rint(in.m3.z));
    if (int(rint(in.m8.interpolate_at_center().w)) > 3) s.w += 1 * int(rint(in.m7));
    s.y += 3 * int(in.pos.x);
    s.y += 2 * int(rint(in.m10[by[0] + 1]));
    Told2 o;
    o.c0 = half4(s.wxyz);
    return o;
}

struct Sent3 {
    uint2 m1;
    ushort m10;
    half4 m9;
    float m0;
    ushort2 m4;
    int4 m8;
    int m3;
    float m6;
    short2 m2;
    float4 pos [[position]];
    int2 m7;
    float4 m5;
};

struct Taken3 {
    float4 pos [[position]];
    int2 m7 [[flat]];
    float4 m5;
    interpolant<float, interpolation::perspective> m6;
    short2 m2 [[flat]];
    ushort2 m4 [[flat]];
    int m3 [[flat]];
    int4 m8 [[flat]];
};

vertex Sent3 sends_3(constant uint *in [[buffer(0)]], uint i [[vertex_id]]) {
    Sent3 o;
    o.pos = float4(float(i & 1) * 4.0f - 1.0f, float(i >> 1) * 4.0f - 1.0f, 0.5f, 1.0f);
    o.m0 = float(uint(in[0]));
    o.m1 = uint2(uint2(in[1], in[2]));
    o.m2 = short2(uint2(in[3], in[4]));
    o.m3 = int(uint(in[5]));
    for (uint c = 0; c < 2; c++) o.m4[c] = ushort(in[6 + c]);
    o.m5.z = float(in[10]);
    o.m5.y = float(in[9]);
    o.m5.w = float(in[11]);
    o.m5.x = float(in[8]);
    o.m6 = float(uint(in[12]));
    o.m7 = int2(int(in[13]), int(in[14]));
    o.m8 = int4(int(in[15]), int(in[16]), int(in[17]), int(in[18]));
    o.m9 = half4(half(in[19]), half(in[20]), half(in[21]), half(in[22]));
    o.m10 = ushort(uint(in[23]));
    return o;
}

struct Told3 {
    short4 c0 [[color(4)]];
    ushort4 c1 [[color(5)]];
    ushort4 c2 [[color(6)]];
};
fragment Told3 tells_3(Taken3 in [[stage_in]],
    constant int *by [[buffer(3)]],
    uint primitive [[primitive_id]]) {
    int4 s = int4(by[0]);
    s.z += 1 * int(in.m8[by[0] + 1]);
    s.y += 2 * int(rint(in.m5[by[0] + 3]));
    s.x += 3 * int(rint(in.m5[by[0] + 3]));
    s.x += 3 * int(in.m3);
    s.y += 3 * int(rint(in.m5.x));
    s.y += 3 * int(rint(in.m5[by[0] + 3]));
    if (int(rint(in.m5[by[0] + 3])) > 8) s.x += 1 * int(in.m7[by[0] + 0]);
    Told3 o;
    o.c0 = short4(s.xyzw);
    o.c1 = ushort4(s.yzwx);
    o.c2 = ushort4(s.zwxy);
    return o;
}

struct Sent4 {
    float clip [[clip_distance]];
    int m6;
    half2 m2;
    float2 m4;
    ushort2 m3;
    half2 m5;
    float4 pos [[position]];
    uint m1;
    float4 m0;
};

struct Taken4 {
    interpolant<float2, interpolation::perspective> m4;
    half2 m2 [[sample_no_perspective]];
    float4 m0;
    uint m1 [[flat]];
    float4 pos [[position]];
    ushort2 m3 [[flat]];
};

vertex Sent4 sends_4(constant uint *in [[buffer(0)]], uint i [[vertex_id]]) {
    Sent4 o;
    o.pos = float4(float(i & 1) * 4.0f - 1.0f, float(i >> 1) * 4.0f - 1.0f, 0.5f, 1.0f);
    o.m0 = float4(uint4(in[0], in[1], in[2], in[3]));
    o.m1 = uint(uint(in[4]));
    o.m2.x = half(in[5]);
    o.m2.y = half(in[6]);
    o.m3 = ushort2(uint2(in[7], in[8]));
    o.m4 = float2(float(in[9]), float(in[10]));
    o.m5.x = half(in[11]);
    o.m5.y = half(in[12]);
    o.m6 = int(uint(in[13]));
    o.clip = 1.0f;
    return o;
}

struct Told4 {
    short4 c0 [[color(0)]];
};
fragment Told4 tells_4(Taken4 in [[stage_in]],
    constant int *by [[buffer(3)]],
    uint primitive [[primitive_id]]) {
    int4 s = int4(by[0]);
    s.y += 1 * int(rint(in.m2.y));
    for (int l = 0; l < (int(in.pos.x) & 3); l++) s.z += int(rint(in.m0[by[0] + 2])) + l;
    s.w += 2 * int(rint(in.m0[by[0] + 3]));
    s.y += 1 * int(in.m1);
    Told4 o;
    o.c0 = short4(s.zwxy);
    return o;
}

struct Sent5 {
    half4 m9;
    float4 m5;
    float3 m10;
    float clip [[clip_distance]];
    half3 m6;
    int3 m1;
    int3 m2;
    half m4;
    short2 m7;
    float4 m3;
    float4 pos [[position]];
    float3 m0;
    float3 m8;
};

struct Taken5 {
    half3 m6 [[flat]];
    int3 m2 [[flat]];
    short2 m7 [[flat]];
    float3 m8 [[flat]];
    half m4 [[flat]];
    interpolant<float4, interpolation::perspective> m5;
    half4 m9;
    float4 m3 [[center_perspective]];
    interpolant<float3, interpolation::perspective> m0;
};

vertex Sent5 sends_5(constant uint *in [[buffer(0)]], uint i [[vertex_id]]) {
    Sent5 o;
    o.pos = float4(float(i & 1) * 4.0f - 1.0f, float(i >> 1) * 4.0f - 1.0f, 0.5f, 1.0f);
    o.m0 = float3(float(in[0]), float(in[1]), float(in[2]));
    o.m1 = int3(uint3(in[3], in[4], in[5]));
    o.m2.y = int(in[7]);
    o.m2.z = int(in[8]);
    o.m2.x = int(in[6]);
    o.m3.z = float(in[11]);
    o.m3.w = float(in[12]);
    o.m3.x = float(in[9]);
    o.m3.y = float(in[10]);
    o.m4 = half(uint(in[13]));
    o.m5.y = float(in[15]);
    o.m5.x = float(in[14]);
    o.m5.z = float(in[16]);
    o.m5.w = float(in[17]);
    o.m6 = half3(uint3(in[18], in[19], in[20]));
    o.m7.x = short(in[21]);
    o.m7.y = short(in[22]);
    o.m8 = float3(uint3(in[23], in[24], in[25]));
    for (uint c = 0; c < 4; c++) o.m9[c] = half(in[26 + c]);
    for (uint c = 0; c < 3; c++) o.m10[c] = float(in[30 + c]);
    o.clip = 1.0f;
    return o;
}

struct Told5 {
    uint mask [[sample_mask]];
    short4 c0 [[color(3)]];
    ushort4 c3 [[color(7)]];
    uint4 c1 [[color(4)]];
    short4 c2 [[color(6)]];
};
fragment Told5 tells_5(Taken5 in [[stage_in]],
    constant int *by [[buffer(3)]]) {
    int4 s = int4(by[0]);
    for (int l = 0; l < (int(rint(in.m8.y)) & 3); l++) s.x += int(rint(in.m9[(by[0] + 1) & 3])) + l;
    s.z += 2 * int(rint(in.m0.interpolate_at_center()[by[0] + 0]));
    s.w += 2 * int(rint(in.m9[(by[0] + 2) & 3]));
    s.w += 2 * int(rint(in.m9[(by[0] + 2) & 3]));
    s.y += 2 * int(in.m2.y);
    s.z += 2 * int(in.m2.y);
    s.w += 3 * int(rint(in.m6[by[0] + 1]));
    if (int(rint(in.m9[(by[0] + 1) & 3])) > 7) s.w += 1 * int(rint(in.m4));
    s.w += 1 * int(rint(in.m5.interpolate_at_sample(0)[by[0] + 1]));
    s.y += 3 * int(rint(in.m3[by[0] + 0]));
    s.w += 1 * int(rint(in.m3[by[0] + 2]));
    s.x += 1 * int(rint(in.m9.x));
    s.y += 3 * int(rint(in.m0.interpolate_at_centroid().y));
    Told5 o;
    o.c0 = short4(s.xyzw);
    o.c1 = uint4(s.wxyz);
    o.c2 = short4(s.xyzw);
    o.c3 = ushort4(s.zwxy);
    o.mask = uint(s.x) & 1;
    return o;
}

struct Sent6 {
    uint2 m2 [[flat]];
    half4 m3;
    float4 pos [[position]];
    short m5 [[flat]];
    half3 m9 [[sample_perspective]];
    int2 m8 [[flat]];
    half2 m7 [[center_no_perspective]];
    half4 m1 [[flat]];
    ushort m0 [[flat]];
    half m4 [[flat]];
    float4 m10 [[centroid_perspective]];
    short m6 [[flat]];
};

vertex Sent6 sends_6(constant uint *in [[buffer(0)]], uint i [[vertex_id]]) {
    Sent6 o;
    o.pos = float4(float(i & 1) * 4.0f - 1.0f, float(i >> 1) * 4.0f - 1.0f, 0.5f, 1.0f);
    o.m0 = ushort(uint(in[0]));
    o.m1.y = half(in[2]);
    o.m1.z = half(in[3]);
    o.m1.x = half(in[1]);
    o.m1.w = half(in[4]);
    o.m2 = uint2(uint(in[5]), uint(in[6]));
    for (uint c = 0; c < 4; c++) o.m3[c] = half(in[7 + c]);
    o.m4 = half(uint(in[11]));
    o.m5 = short(uint(in[12]));
    o.m6 = short(uint(in[13]));
    for (uint c = 0; c < 2; c++) o.m7[c] = half(in[14 + c]);
    for (uint c = 0; c < 2; c++) o.m8[c] = int(in[16 + c]);
    o.m9.y = half(in[19]);
    o.m9.z = half(in[20]);
    o.m9.x = half(in[18]);
    for (uint c = 0; c < 4; c++) o.m10[c] = float(in[21 + c]);
    return o;
}

struct Told6 {
    ushort4 c1 [[color(3)]];
    short4 c3 [[color(6)]];
    int4 c2 [[color(4)]];
    half4 c0 [[color(2)]];
};
fragment Told6 tells_6(Sent6 in [[stage_in]],
    constant int *by [[buffer(3)]]) {
    int4 s = int4(by[0]);
    if (int(rint(in.m1.z)) > 8) s.z += 1 * int(rint(in.m10[by[0] + 1]));
    s.x += 3 * int(rint(in.m4));
    for (int l = 0; l < (int(rint(in.m1[(by[0] + 3) & 3])) & 3); l++) s.y += int(rint(in.m10[by[0] + 0])) + l;
    for (int l = 0; l < (int(rint(in.m10[by[0] + 0])) & 3); l++) s.y += int(rint(in.m1[(by[0] + 3) & 3])) + l;
    s.z += 2 * int(rint(in.m10[by[0] + 3]));
    s.w += 2 * int(in.pos.x);
    if (int(rint(in.m1[(by[0] + 3) & 3])) > 0) s.z += 2 * int(rint(in.m9.y));
    if (int(in.m0) > 1) s.y += 2 * int(in.m8.y);
    if (int(in.m0) > 4) s.w += 3 * int(rint(in.m7.x));
    Told6 o;
    o.c0 = half4(s.wxyz);
    o.c1 = ushort4(s.xyzw);
    o.c2 = int4(s.xyzw);
    o.c3 = short4(s.wxyz);
    return o;
}

struct Sent7 {
    float4 pos [[position]];
    half3 m0;
    float2 m1 [[flat]];
};

vertex Sent7 sends_7(constant uint *in [[buffer(0)]], uint i [[vertex_id]]) {
    Sent7 o;
    o.pos = float4(float(i & 1) * 4.0f - 1.0f, float(i >> 1) * 4.0f - 1.0f, 0.5f, 1.0f);
    o.m0 = half3(half(in[0]), half(in[1]), half(in[2]));
    o.m1 = float2(uint2(in[3], in[4]));
    return o;
}

struct Told7 {
    float4 c0 [[color(2)]];
};
fragment Told7 tells_7(Sent7 in [[stage_in]],
    constant int *by [[buffer(3)]]) {
    int4 s = int4(by[0]);
    s.x += 3 * int(rint(in.m1[by[0] + 0]));
    if (int(rint(in.m1[by[0] + 0])) > 1) s.y += 2 * int(rint(in.m0.y));
    s.z += 3 * int(rint(in.m0.y));
    s.w += 2 * int(in.pos.x);
    s.y += 2 * int(in.pos.y);
    for (int l = 0; l < (int(rint(in.m0.x)) & 3); l++) s.w += int(rint(in.m1.y)) + l;
    s.w += 2 * int(rint(in.m0.y));
    s.x += 1 * int(rint(in.m0.x));
    s.z += 1 * int(rint(in.m1[by[0] + 0]));
    s.x += 2 * int(rint(in.m1.y));
    if (int(in.pos.y) > 0) s.y += 3 * int(rint(in.m1[by[0] + 0]));
    for (int l = 0; l < (int(in.pos.y) & 3); l++) s.y += int(rint(in.m1.y)) + l;
    s.z += 3 * int(in.pos.x);
    Told7 o;
    o.c0 = float4(s.yzwx);
    return o;
}

struct Sent8 {
    float size [[point_size]];
    float m6 [[user(u_m6)]];
    float4 m8 [[user(u_m8)]];
    half4 m3 [[user(u_m3)]];
    uint4 m5 [[user(u_m5)]];
    float4 m2 [[user(u_m2)]];
    ushort4 m4 [[user(u_m4)]];
    half4 m7 [[user(u_m7)]];
    float4 pos [[position]];
    float2 m1 [[user(u_m1)]];
    float m0 [[user(u_m0)]];
};

struct Taken8 {
    uint4 m5 [[user(u_m5)]] [[flat]];
    interpolant<half4, interpolation::perspective> m3 [[user(u_m3)]];
    float4 pos [[position]];
    interpolant<float4, interpolation::no_perspective> m8 [[user(u_m8)]];
    interpolant<float2, interpolation::perspective> m1 [[user(u_m1)]];
    ushort4 m4 [[user(u_m4)]] [[flat]];
    float m6 [[user(u_m6)]] [[center_no_perspective]];
};

vertex Sent8 sends_8(constant uint *in [[buffer(0)]], uint i [[vertex_id]]) {
    Sent8 o;
    o.pos = float4(float(i & 1) * 4.0f - 1.0f, float(i >> 1) * 4.0f - 1.0f, 0.5f, 1.0f);
    o.m0 = float(uint(in[0]));
    o.m1 = float2(uint2(in[1], in[2]));
    o.m2.x = float(in[3]);
    o.m2.z = float(in[5]);
    o.m2.y = float(in[4]);
    o.m2.w = float(in[6]);
    o.m3 = half4(half(in[7]), half(in[8]), half(in[9]), half(in[10]));
    for (uint c = 0; c < 4; c++) o.m4[c] = ushort(in[11 + c]);
    o.m5 = uint4(uint4(in[15], in[16], in[17], in[18]));
    o.m6 = float(uint(in[19]));
    o.m7 = half4(uint4(in[20], in[21], in[22], in[23]));
    o.m8 = float4(uint4(in[24], in[25], in[26], in[27]));
    o.size = 1.0f;
    return o;
}

struct Told8 {
    float4 c0 [[color(1)]];
    uint mask [[sample_mask]];
};
fragment Told8 tells_8(Taken8 in [[stage_in]],
    constant int *by [[buffer(3)]]) {
    int4 s = int4(by[0]);
    s.w += 3 * int(rint(in.m8.interpolate_at_offset(float2(0.25f, 0.5f)).y));
    for (int l = 0; l < (int(in.m5[(by[0] + 1) & 3]) & 3); l++) s.x += int(in.m4[by[0] + 1]) + l;
    for (int l = 0; l < (int(rint(in.m1.interpolate_at_sample(0).y)) & 3); l++) s.y += int(rint(in.m6)) + l;
    s.x += 3 * int(in.m4.w);
    if (int(in.m5.z) > 4) s.x += 2 * int(rint(in.m8.interpolate_at_center().w));
    s = s.yzwx;
    s.w += 1 * int(rint(in.m1.interpolate_at_sample(0).y));
    s.y += 3 * int(rint(in.m8.interpolate_at_center().w));
    s.z += 2 * int(in.m4.z);
    s.x += 1 * int(rint(in.m8.interpolate_at_offset(float2(0.25f, 0.5f)).y));
    for (int l = 0; l < (int(rint(in.m3.interpolate_at_sample(0)[(by[0] + 1) & 3])) & 3); l++) s.z += int(rint(in.m1.interpolate_at_center().x)) + l;
    s.z += 3 * int(rint(in.m8.interpolate_at_centroid()[(by[0] + 2) & 3]));
    Told8 o;
    o.c0 = float4(s.wxyz);
    o.mask = uint(s.x) & 1;
    return o;
}

struct Sent9 {
    float4 pos [[position]];
    short3 m0;
};

struct Taken9 {
    short3 m0 [[flat]];
    float4 pos [[position]];
};

vertex Sent9 sends_9(constant uint *in [[buffer(0)]], uint i [[vertex_id]]) {
    Sent9 o;
    o.pos = float4(float(i & 1) * 4.0f - 1.0f, float(i >> 1) * 4.0f - 1.0f, 0.5f, 1.0f);
    o.m0 = short3(uint3(in[0], in[1], in[2]));
    return o;
}

struct Told9 {
    uint mask [[sample_mask]];
    float4 c1 [[color(6)]];
    ushort4 c2 [[color(7)]];
    float4 c0 [[color(4)]];
};
fragment Told9 tells_9(Taken9 in [[stage_in]],
    constant int *by [[buffer(3)]],
    bool front [[front_facing]]) {
    int4 s = int4(by[0]);
    for (int l = 0; l < (int(in.pos.y) & 3); l++) s.z += int(front) + l;
    for (int l = 0; l < (int(in.pos.y) & 3); l++) s.z += int(in.m0[by[0] + 0]) + l;
    for (int l = 0; l < (int(in.m0.y) & 3); l++) s.x += int(in.pos.y) + l;
    Told9 o;
    o.c0 = float4(s.zwxy);
    o.c1 = float4(s.wxyz);
    o.c2 = ushort4(s.yzwx);
    o.mask = uint(s.x) & 1;
    return o;
}

struct Sent10 {
    float4 pos [[position]];
    float m3;
    short3 m1;
    half m2;
    float m0;
};

struct Taken10 {
    interpolant<float, interpolation::perspective> m0;
    short3 m1 [[flat]];
    float m3 [[sample_perspective]];
    float4 pos [[position]];
};

vertex Sent10 sends_10(constant uint *in [[buffer(0)]], uint i [[vertex_id]]) {
    Sent10 o;
    o.pos = float4(float(i & 1) * 4.0f - 1.0f, float(i >> 1) * 4.0f - 1.0f, 0.5f, 1.0f);
    o.m0 = float(uint(in[0]));
    o.m1 = short3(short(in[1]), short(in[2]), short(in[3]));
    o.m2 = half(uint(in[4]));
    o.m3 = float(uint(in[5]));
    return o;
}

struct Told10 {
    uint4 c2 [[color(6)]];
    uint4 c0 [[color(4)]];
    short4 c1 [[color(5)]];
    half4 c3 [[color(7)]];
};
fragment Told10 tells_10(Taken10 in [[stage_in]],
    constant int *by [[buffer(3)]],
    half4 was [[color(7)]]) {
    int4 s = int4(by[0]);
    s.w += 2 * int(was.w);
    if (int(in.pos.x) > 0) s.x += 2 * int(in.m1[by[0] + 0]);
    s.x += 2 * int(rint(in.m3));
    s.y += 3 * int(was.z);
    if (int(was.w) > 4) s.x += 1 * int(in.m1[by[0] + 0]);
    s.z += 1 * int(in.pos.y);
    s.z += 2 * int(was.w);
    for (int l = 0; l < (int(was.y) & 3); l++) s.w += int(in.pos.y) + l;
    Told10 o;
    o.c0 = uint4(s.xyzw);
    o.c1 = short4(s.yzwx);
    o.c2 = uint4(s.yzwx);
    o.c3 = half4(s.yzwx);
    return o;
}

struct Sent11 {
    float3 m4;
    half3 m3;
    half4 m2;
    float4 pos [[position]];
    short4 m1;
    float clip [[clip_distance]] [2];
    short m0;
};

struct Taken11 {
    interpolant<half4, interpolation::perspective> m2;
    float4 pos [[position]];
    interpolant<float3, interpolation::perspective> m4;
    short4 m1 [[flat]];
};

vertex Sent11 sends_11(constant uint *in [[buffer(0)]], uint i [[vertex_id]]) {
    Sent11 o;
    o.pos = float4(float(i & 1) * 4.0f - 1.0f, float(i >> 1) * 4.0f - 1.0f, 0.5f, 1.0f);
    o.m0 = short(uint(in[0]));
    o.m1 = short4(short(in[1]), short(in[2]), short(in[3]), short(in[4]));
    o.m2 = half4(half(in[5]), half(in[6]), half(in[7]), half(in[8]));
    o.m3.z = half(in[11]);
    o.m3.y = half(in[10]);
    o.m3.x = half(in[9]);
    for (uint c = 0; c < 3; c++) o.m4[c] = float(in[12 + c]);
    for (uint c = 0; c < 2; c++) o.clip[c] = 1.0f + float(c);
    return o;
}

struct Told11 {
    float4 c0 [[color(3)]];
};
fragment Told11 tells_11(Taken11 in [[stage_in]],
    constant int *by [[buffer(3)]],
    bool front [[front_facing]]) {
    int4 s = int4(by[0]);
    s.y += 3 * int(rint(in.m2.interpolate_at_center()[(by[0] + 2) & 3]));
    s.y += 2 * int(rint(in.m2.interpolate_at_centroid().x));
    s.w += 3 * int(rint(in.m2.interpolate_at_offset(float2(0.25f, 0.5f)).w));
    for (int l = 0; l < (int(in.m1.w) & 3); l++) s.w += int(rint(in.m2.interpolate_at_center()[(by[0] + 2) & 3])) + l;
    s.x += 1 * int(rint(in.m4.interpolate_at_center().y));
    s.z += 3 * int(in.pos.y);
    s.z += 2 * int(rint(in.m2.interpolate_at_centroid().y));
    s.w += 2 * int(rint(in.m2.interpolate_at_centroid().y));
    s.z += 1 * int(rint(in.m2.interpolate_at_centroid().y));
    s.y += 1 * int(in.m1[(by[0] + 2) & 3]);
    s.y += 1 * int(rint(in.m4.interpolate_at_offset(float2(0.25f, 0.5f)).z));
    Told11 o;
    o.c0 = float4(s.zwxy);
    return o;
}

struct Sent12 {
    short3 m3;
    float3 m0;
    float4 pos [[position]];
    short3 m2;
    int3 m4;
    float4 m1;
    float size [[point_size]];
};

struct Taken12 {
    float4 m1;
    short3 m3 [[flat]];
};

vertex Sent12 sends_12(constant uint *in [[buffer(0)]], uint i [[vertex_id]]) {
    Sent12 o;
    o.pos = float4(float(i & 1) * 4.0f - 1.0f, float(i >> 1) * 4.0f - 1.0f, 0.5f, 1.0f);
    for (uint c = 0; c < 3; c++) o.m0[c] = float(in[0 + c]);
    for (uint c = 0; c < 4; c++) o.m1[c] = float(in[3 + c]);
    o.m2 = short3(short(in[7]), short(in[8]), short(in[9]));
    o.m3.z = short(in[12]);
    o.m3.y = short(in[11]);
    o.m3.x = short(in[10]);
    o.m4.y = int(in[14]);
    o.m4.x = int(in[13]);
    o.m4.z = int(in[15]);
    o.size = 1.0f;
    return o;
}

struct Told12 {
    ushort4 c2 [[color(4)]];
    short4 c1 [[color(3)]];
    half4 c0 [[color(2)]];
};
fragment Told12 tells_12(Taken12 in [[stage_in]],
    constant int *by [[buffer(3)]],
    bool front [[front_facing]]) {
    int4 s = int4(by[0]);
    s.z += 3 * int(in.m3.y);
    s.x += 2 * int(in.m3.y);
    s.y += 2 * int(in.m3.y);
    s.z += 2 * int(in.m3.x);
    s.y += 3 * int(rint(in.m1[(by[0] + 0) & 3]));
    s.w += 3 * int(rint(in.m1.y));
    s.z += 3 * int(in.m3.y);
    s.y += 2 * int(rint(in.m1.z));
    s.w += 2 * int(in.m3.y);
    if (int(rint(in.m1.w)) > 1) s.x += 3 * int(front);
    s.w += 3 * int(rint(in.m1.y));
    Told12 o;
    o.c0 = half4(s.yzwx);
    o.c1 = short4(s.wxyz);
    o.c2 = ushort4(s.wxyz);
    return o;
}

struct Sent13 {
    half m0 [[user(u_m0)]];
    uint4 m4 [[user(u_m4)]];
    float4 pos [[position]];
    float clip [[clip_distance]];
    float3 m5 [[user(u_m5)]];
    half4 m3 [[user(u_m3)]];
    half m2 [[user(u_m2)]];
    float4 m6 [[user(u_m6)]];
    half m1 [[user(u_m1)]];
    half2 m7 [[user(u_m7)]];
};

struct Taken13 {
    float4 pos [[position]];
    uint4 m4 [[user(u_m4)]] [[flat]];
    interpolant<half, interpolation::perspective> m1 [[user(u_m1)]];
    half4 m3 [[user(u_m3)]] [[flat]];
    float3 m5 [[user(u_m5)]] [[flat]];
    half m2 [[user(u_m2)]];
    interpolant<half2, interpolation::perspective> m7 [[user(u_m7)]];
    float4 m6 [[user(u_m6)]];
};

vertex Sent13 sends_13(constant uint *in [[buffer(0)]], uint i [[vertex_id]]) {
    Sent13 o;
    o.pos = float4(float(i & 1) * 4.0f - 1.0f, float(i >> 1) * 4.0f - 1.0f, 0.5f, 1.0f);
    o.m0 = half(uint(in[0]));
    o.m1 = half(uint(in[1]));
    o.m2 = half(uint(in[2]));
    o.m3 = half4(uint4(in[3], in[4], in[5], in[6]));
    for (uint c = 0; c < 4; c++) o.m4[c] = uint(in[7 + c]);
    o.m5 = float3(uint3(in[11], in[12], in[13]));
    o.m6 = float4(float(in[14]), float(in[15]), float(in[16]), float(in[17]));
    o.m7 = half2(uint2(in[18], in[19]));
    o.clip = 1.0f;
    return o;
}

struct Told13 {
    uint4 c3 [[color(7)]];
    float4 c0 [[color(1)]];
    half4 c2 [[color(6)]];
    uint4 c1 [[color(2)]];
};
fragment Told13 tells_13(Taken13 in [[stage_in]],
    constant int *by [[buffer(3)]]) {
    int4 s = int4(by[0]);
    s.y += 3 * int(in.m4.x);
    for (int l = 0; l < (int(in.m4.y) & 3); l++) s.x += int(in.pos.x) + l;
    s.w += 1 * int(rint(in.m2));
    if (int(in.pos.x) > 4) s.w += 1 * int(rint(in.m5.y));
    s.w += 3 * int(in.m4.y);
    for (int l = 0; l < (int(rint(in.m1.interpolate_at_center())) & 3); l++) s.w += int(rint(in.m3[by[0] + 3])) + l;
    s.y += 1 * int(rint(in.m5.y));
    if (int(rint(in.m5.x)) > 4) s.w += 1 * int(in.pos.x);
    s.x += 2 * int(rint(in.m3.y));
    if (int(rint(in.m3.z)) > 2) s.x += 3 * int(rint(in.m6.x));
    s.w += 2 * int(rint(in.m5.x));
    Told13 o;
    o.c0 = float4(s.zwxy);
    o.c1 = uint4(s.yzwx);
    o.c2 = half4(s.yzwx);
    o.c3 = uint4(s.yzwx);
    return o;
}

struct Sent14 {
    float clip [[clip_distance]] [2];
    uint2 m2;
    short2 m1;
    float4 m0;
    float4 pos [[position]];
};

struct Taken14 {
    short2 m1 [[flat]];
    float4 pos [[position]];
};

vertex Sent14 sends_14(constant uint *in [[buffer(0)]], uint i [[vertex_id]]) {
    Sent14 o;
    o.pos = float4(float(i & 1) * 4.0f - 1.0f, float(i >> 1) * 4.0f - 1.0f, 0.5f, 1.0f);
    o.m0 = float4(uint4(in[0], in[1], in[2], in[3]));
    o.m1 = short2(short(in[4]), short(in[5]));
    for (uint c = 0; c < 2; c++) o.m2[c] = uint(in[6 + c]);
    for (uint c = 0; c < 2; c++) o.clip[c] = 1.0f + float(c);
    return o;
}

struct Told14 {
    uint mask [[sample_mask]];
    half4 c1 [[color(2)]];
    short4 c0 [[color(0)]];
};
fragment Told14 tells_14(Taken14 in [[stage_in]],
    constant int *by [[buffer(3)]]) {
    int4 s = int4(by[0]);
    if (int(in.m1.y) > 6) s.w += 2 * int(in.pos.x);
    for (int l = 0; l < (int(in.pos.y) & 3); l++) s.z += int(in.pos.y) + l;
    s.y += 1 * int(in.m1.y);
    s.w += 3 * int(in.m1.y);
    s.y += 3 * int(in.m1.x);
    for (int l = 0; l < (int(in.pos.x) & 3); l++) s.w += int(in.pos.y) + l;
    if (int(in.pos.y) > 8) s.z += 3 * int(in.pos.x);
    s.z += 3 * int(in.pos.y);
    s = s.yzwx;
    s.y += 1 * int(in.m1.x);
    Told14 o;
    o.c0 = short4(s.xyzw);
    o.c1 = half4(s.wxyz);
    o.mask = uint(s.x) & 1;
    return o;
}

struct Sent15 {
    float2 m1 [[user(u_m1)]];
    float size [[point_size]];
    float4 pos [[position]];
    half4 m0 [[user(u_m0)]];
    float2 m2 [[user(u_m2)]];
};

struct Taken15 {
    float2 m2 [[user(u_m2)]] [[flat]];
    interpolant<float2, interpolation::perspective> m1 [[user(u_m1)]];
    float4 pos [[position]];
};

vertex Sent15 sends_15(constant uint *in [[buffer(0)]], uint i [[vertex_id]]) {
    Sent15 o;
    o.pos = float4(float(i & 1) * 4.0f - 1.0f, float(i >> 1) * 4.0f - 1.0f, 0.5f, 1.0f);
    o.m0 = half4(half(in[0]), half(in[1]), half(in[2]), half(in[3]));
    o.m1.y = float(in[5]);
    o.m1.x = float(in[4]);
    o.m2 = float2(float(in[6]), float(in[7]));
    o.size = 1.0f;
    return o;
}

struct Told15 {
    ushort4 c1 [[color(7)]];
    uint mask [[sample_mask]];
    ushort4 c0 [[color(6)]];
};
fragment Told15 tells_15(Taken15 in [[stage_in]],
    constant int *by [[buffer(3)]]) {
    int4 s = int4(by[0]);
    if (int(rint(in.m2.x)) > 8) s.z += 2 * int(rint(in.m1.interpolate_at_offset(float2(0.25f, 0.5f)).x));
    s = s.yzwx;
    if (int(rint(in.m1.interpolate_at_offset(float2(0.25f, 0.5f)).x)) > 5) s.w += 2 * int(rint(in.m2.y));
    s = s.yzwx;
    for (int l = 0; l < (int(rint(in.m1.interpolate_at_sample(0).y)) & 3); l++) s.z += int(in.pos.x) + l;
    s.x += 3 * int(rint(in.m2.y));
    s.x += 3 * int(in.pos.x);
    if (int(in.pos.y) > 7) s.z += 3 * int(rint(in.m1.interpolate_at_offset(float2(0.25f, 0.5f)).x));
    s.w += 3 * int(rint(in.m1.interpolate_at_offset(float2(0.25f, 0.5f)).x));
    s.y += 1 * int(in.pos.y);
    if (((int(in.pos.x) ^ int(in.pos.y)) & 3) == 0) discard_fragment();
    Told15 o;
    o.c0 = ushort4(s.zwxy);
    o.c1 = ushort4(s.yzwx);
    o.mask = uint(s.x) & 1;
    return o;
}

struct Sent16 {
    float4 m4 [[user(u_m4)]];
    float4 m1 [[user(u_m1)]];
    half3 m5 [[user(u_m5)]];
    half m8 [[user(u_m8)]];
    float4 pos [[position]];
    float3 m3 [[user(u_m3)]];
    ushort m6 [[user(u_m6)]];
    ushort m7 [[user(u_m7)]];
    float4 m2 [[user(u_m2)]];
    half3 m0 [[user(u_m0)]];
};

struct Taken16 {
    ushort m7 [[user(u_m7)]] [[flat]];
    half3 m0 [[user(u_m0)]] [[center_no_perspective]];
    float4 m1 [[user(u_m1)]] [[centroid_no_perspective]];
    interpolant<half, interpolation::perspective> m8 [[user(u_m8)]];
    float4 m4 [[user(u_m4)]] [[flat]];
    float4 m2 [[user(u_m2)]] [[centroid_perspective]];
    half3 m5 [[user(u_m5)]];
};

vertex Sent16 sends_16(constant uint *in [[buffer(0)]], uint i [[vertex_id]]) {
    Sent16 o;
    o.pos = float4(float(i & 1) * 4.0f - 1.0f, float(i >> 1) * 4.0f - 1.0f, 0.5f, 1.0f);
    o.m0 = half3(half(in[0]), half(in[1]), half(in[2]));
    o.m1 = float4(uint4(in[3], in[4], in[5], in[6]));
    o.m2.z = float(in[9]);
    o.m2.w = float(in[10]);
    o.m2.x = float(in[7]);
    o.m2.y = float(in[8]);
    o.m3 = float3(uint3(in[11], in[12], in[13]));
    o.m4 = float4(float(in[14]), float(in[15]), float(in[16]), float(in[17]));
    o.m5 = half3(uint3(in[18], in[19], in[20]));
    o.m6 = ushort(uint(in[21]));
    o.m7 = ushort(uint(in[22]));
    o.m8 = half(uint(in[23]));
    return o;
}

struct Told16 {
    ushort4 c1 [[color(2)]];
    ushort4 c2 [[color(3)]];
    half4 c0 [[color(1)]];
    half4 c3 [[color(4)]];
};
fragment Told16 tells_16(Taken16 in [[stage_in]],
    constant int *by [[buffer(3)]],
    half4 was [[color(1)]]) {
    int4 s = int4(by[0]);
    s.y += 1 * int(rint(in.m4[(by[0] + 1) & 3]));
    for (int l = 0; l < (int(rint(in.m4[(by[0] + 1) & 3])) & 3); l++) s.x += int(rint(in.m1.w)) + l;
    s = s.yzwx;
    s.z += 1 * int(was.x);
    for (int l = 0; l < (int(rint(in.m1[(by[0] + 0) & 3])) & 3); l++) s.w += int(rint(in.m2.x)) + l;
    s.y += 2 * int(rint(in.m4[(by[0] + 3) & 3]));
    s.x += 1 * int(rint(in.m1[(by[0] + 0) & 3]));
    s.z += 2 * int(rint(in.m5.y));
    Told16 o;
    o.c0 = half4(s.zwxy);
    o.c1 = ushort4(s.xyzw);
    o.c2 = ushort4(s.xyzw);
    o.c3 = half4(s.xyzw);
    return o;
}

struct Sent17 {
    float clip [[clip_distance]];
    float2 m0 [[user(u_m0)]];
    half m4 [[user(u_m4)]];
    float4 pos [[position]];
    int4 m1 [[user(u_m1)]];
    uint m2 [[user(u_m2)]];
    float2 m3 [[user(u_m3)]];
};

struct Taken17 {
    float4 pos [[position]];
    int4 m1 [[user(u_m1)]] [[flat]];
    uint m2 [[user(u_m2)]] [[flat]];
    float2 m3 [[user(u_m3)]];
};

vertex Sent17 sends_17(constant uint *in [[buffer(0)]], uint i [[vertex_id]]) {
    Sent17 o;
    o.pos = float4(float(i & 1) * 4.0f - 1.0f, float(i >> 1) * 4.0f - 1.0f, 0.5f, 1.0f);
    o.m0 = float2(uint2(in[0], in[1]));
    o.m1 = int4(uint4(in[2], in[3], in[4], in[5]));
    o.m2 = uint(uint(in[6]));
    o.m3 = float2(uint2(in[7], in[8]));
    o.m4 = half(uint(in[9]));
    o.clip = 1.0f;
    return o;
}

struct Told17 {
    half4 c0 [[color(2)]];
};
fragment Told17 tells_17(Taken17 in [[stage_in]],
    constant int *by [[buffer(3)]],
    uint sample [[sample_id]],
    half4 was [[color(2)]]) {
    int4 s = int4(by[0]);
    if (int(in.m1.z) > 6) s.x += 1 * int(in.m1[(by[0] + 0) & 3]);
    s.y += 3 * int(in.pos.x);
    s.w += 1 * int(was.x);
    s.w += 2 * int(rint(in.m3.x));
    s.y += 2 * int(rint(in.m3.x));
    s.w += 3 * int(rint(in.m3.y));
    if (int(was.w) > 5) s.x += 1 * int(sample);
    if (((int(in.pos.x) ^ int(in.pos.y)) & 3) == 3) discard_fragment();
    Told17 o;
    o.c0 = half4(s.wxyz);
    return o;
}

struct Sent18 {
    uint4 m0;
    float4 pos [[position]];
    short3 m1;
    float clip [[clip_distance]];
};

struct Taken18 {
    float4 pos [[position]];
    uint4 m0 [[flat]];
    short3 m1 [[flat]];
};

vertex Sent18 sends_18(constant uint *in [[buffer(0)]], uint i [[vertex_id]]) {
    Sent18 o;
    o.pos = float4(float(i & 1) * 4.0f - 1.0f, float(i >> 1) * 4.0f - 1.0f, 0.5f, 1.0f);
    o.m0 = uint4(uint(in[0]), uint(in[1]), uint(in[2]), uint(in[3]));
    for (uint c = 0; c < 3; c++) o.m1[c] = short(in[4 + c]);
    o.clip = 1.0f;
    return o;
}

struct Told18 {
    short4 c0 [[color(7)]];
};
fragment Told18 tells_18(Taken18 in [[stage_in]],
    constant int *by [[buffer(3)]]) {
    int4 s = int4(by[0]);
    if (int(in.m0.z) > 5) s.w += 3 * int(in.m1.x);
    for (int l = 0; l < (int(in.pos.x) & 3); l++) s.z += int(in.m0[(by[0] + 0) & 3]) + l;
    s.x += 1 * int(in.m0[(by[0] + 3) & 3]);
    s.y += 1 * int(in.m0[(by[0] + 3) & 3]);
    s.y += 2 * int(in.m1.z);
    for (int l = 0; l < (int(in.pos.y) & 3); l++) s.y += int(in.pos.y) + l;
    for (int l = 0; l < (int(in.m1.x) & 3); l++) s.w += int(in.m0[(by[0] + 3) & 3]) + l;
    Told18 o;
    o.c0 = short4(s.wxyz);
    return o;
}

struct Sent19 {
    half4 m5 [[user(u_m5)]];
    float size [[point_size]];
    float m0 [[user(u_m0)]];
    half2 m1 [[user(u_m1)]];
    float4 pos [[position]];
    ushort m7 [[user(u_m7)]];
    half4 m3 [[user(u_m3)]];
    float m4 [[user(u_m4)]];
    float3 m2 [[user(u_m2)]];
    float2 m6 [[user(u_m6)]];
};

struct Taken19 {
    half2 m1 [[user(u_m1)]];
    interpolant<float, interpolation::perspective> m4 [[user(u_m4)]];
    ushort m7 [[user(u_m7)]] [[flat]];
    float3 m2 [[user(u_m2)]];
    interpolant<float, interpolation::perspective> m0 [[user(u_m0)]];
    half4 m3 [[user(u_m3)]] [[sample_perspective]];
};

vertex Sent19 sends_19(constant uint *in [[buffer(0)]], uint i [[vertex_id]]) {
    Sent19 o;
    o.pos = float4(float(i & 1) * 4.0f - 1.0f, float(i >> 1) * 4.0f - 1.0f, 0.5f, 1.0f);
    o.m0 = float(uint(in[0]));
    o.m1 = half2(uint2(in[1], in[2]));
    o.m2 = float3(uint3(in[3], in[4], in[5]));
    for (uint c = 0; c < 4; c++) o.m3[c] = half(in[6 + c]);
    o.m4 = float(uint(in[10]));
    o.m5 = half4(uint4(in[11], in[12], in[13], in[14]));
    for (uint c = 0; c < 2; c++) o.m6[c] = float(in[15 + c]);
    o.m7 = ushort(uint(in[17]));
    o.size = 1.0f;
    return o;
}

struct Told19 {
    short4 c0 [[color(0)]];
    float4 c1 [[color(4)]];
    half4 c2 [[color(5)]];
};
fragment Told19 tells_19(Taken19 in [[stage_in]],
    constant int *by [[buffer(3)]]) {
    int4 s = int4(by[0]);
    s.z += 3 * int(rint(in.m2.y));
    s.w += 2 * int(rint(in.m1.x));
    if (int(in.m7) > 0) s.z += 1 * int(in.m7);
    s.w += 3 * int(rint(in.m4.interpolate_at_sample(0)));
    if (int(rint(in.m4.interpolate_at_sample(0))) > 5) s.x += 3 * int(rint(in.m2.z));
    if (int(rint(in.m0.interpolate_at_centroid())) > 0) s.z += 3 * int(rint(in.m3.w));
    if (int(rint(in.m4.interpolate_at_sample(0))) > 1) s.w += 3 * int(rint(in.m3.w));
    s = s.yzwx;
    s.w += 2 * int(rint(in.m0.interpolate_at_centroid()));
    s.y += 2 * int(in.m7);
    s.y += 3 * int(rint(in.m3.w));
    Told19 o;
    o.c0 = short4(s.zwxy);
    o.c1 = float4(s.xyzw);
    o.c2 = half4(s.wxyz);
    return o;
}

struct Sent20 {
    ushort3 m1 [[flat]];
    float m5 [[centroid_perspective]];
    float4 pos [[position]];
    half2 m0;
    float4 m4 [[center_no_perspective]];
    float m3;
    half2 m2;
};

vertex Sent20 sends_20(constant uint *in [[buffer(0)]], uint i [[vertex_id]]) {
    Sent20 o;
    o.pos = float4(float(i & 1) * 4.0f - 1.0f, float(i >> 1) * 4.0f - 1.0f, 0.5f, 1.0f);
    o.m0 = half2(uint2(in[0], in[1]));
    o.m1 = ushort3(uint3(in[2], in[3], in[4]));
    for (uint c = 0; c < 2; c++) o.m2[c] = half(in[5 + c]);
    o.m3 = float(uint(in[7]));
    o.m4 = float4(float(in[8]), float(in[9]), float(in[10]), float(in[11]));
    o.m5 = float(uint(in[12]));
    return o;
}

struct Told20 {
    float4 c0 [[color(3)]];
    ushort4 c1 [[color(7)]];
};
fragment Told20 tells_20(Sent20 in [[stage_in]],
    constant int *by [[buffer(3)]],
    ushort4 was [[color(7)]]) {
    int4 s = int4(by[0]);
    s.x += 2 * int(in.m1[by[0] + 2]);
    s.y += 3 * int(rint(in.m2.y));
    if (int(rint(in.m3)) > 6) s.w += 2 * int(rint(in.m0.x));
    s.w += 1 * int(rint(in.m4[(by[0] + 2) & 3]));
    s = s.yzwx;
    s.w += 2 * int(rint(in.m3));
    if (int(was.x) > 1) s.y += 2 * int(rint(in.m0.x));
    s.x += 1 * int(was.y);
    s.x += 3 * int(rint(in.m5));
    s.y += 1 * int(was.y);
    if (int(rint(in.m4.w)) > 0) s.z += 3 * int(rint(in.m4[(by[0] + 2) & 3]));
    s.w += 3 * int(rint(in.m3));
    s.y += 3 * int(rint(in.m4[(by[0] + 2) & 3]));
    Told20 o;
    o.c0 = float4(s.wxyz);
    o.c1 = ushort4(s.zwxy);
    return o;
}

struct Sent21 {
    float4 m0 [[centroid_no_perspective]];
    half3 m1;
    float2 m3 [[sample_perspective]];
    short3 m2 [[flat]];
    float clip [[clip_distance]];
    float4 pos [[position]];
};

vertex Sent21 sends_21(constant uint *in [[buffer(0)]], uint i [[vertex_id]]) {
    Sent21 o;
    o.pos = float4(float(i & 1) * 4.0f - 1.0f, float(i >> 1) * 4.0f - 1.0f, 0.5f, 1.0f);
    o.m0 = float4(uint4(in[0], in[1], in[2], in[3]));
    o.m1 = half3(half(in[4]), half(in[5]), half(in[6]));
    o.m2 = short3(uint3(in[7], in[8], in[9]));
    o.m3 = float2(float(in[10]), float(in[11]));
    o.clip = 1.0f;
    return o;
}

struct Told21 {
    int4 c2 [[color(4)]];
    half4 c0 [[color(2)]];
    int4 c1 [[color(3)]];
    int4 c3 [[color(5)]];
};
fragment Told21 tells_21(Sent21 in [[stage_in]],
    constant int *by [[buffer(3)]]) {
    int4 s = int4(by[0]);
    for (int l = 0; l < (int(rint(in.m3.y)) & 3); l++) s.z += int(rint(in.m3.x)) + l;
    s.z += 3 * int(rint(in.m1.y));
    s.x += 1 * int(rint(in.m3.y));
    for (int l = 0; l < (int(in.m2.x) & 3); l++) s.x += int(rint(in.m3.x)) + l;
    s.y += 2 * int(rint(in.m3.y));
    s.x += 2 * int(rint(in.m0.z));
    s.x += 2 * int(in.m2.y);
    s.z += 2 * int(rint(in.m0.x));
    s.y += 3 * int(in.m2.x);
    s.w += 3 * int(rint(in.m0[by[0] + 1]));
    for (int l = 0; l < (int(in.m2.y) & 3); l++) s.w += int(rint(in.m0.w)) + l;
    s.w += 1 * int(rint(in.m1.z));
    if (((int(in.pos.x) ^ int(in.pos.y)) & 3) == 0) discard_fragment();
    Told21 o;
    o.c0 = half4(s.xyzw);
    o.c1 = int4(s.yzwx);
    o.c2 = int4(s.zwxy);
    o.c3 = int4(s.wxyz);
    return o;
}

struct Sent22 {
    float3 m1 [[user(u_m1)]];
    uint2 m0 [[user(u_m0)]];
    float clip [[clip_distance]] [5];
    float4 pos [[position]];
    float m2 [[user(u_m2)]];
};

struct Taken22 {
    float m2 [[user(u_m2)]] [[flat]];
    float4 pos [[position]];
    uint2 m0 [[user(u_m0)]] [[flat]];
    float3 m1 [[user(u_m1)]] [[flat]];
};

vertex Sent22 sends_22(constant uint *in [[buffer(0)]], uint i [[vertex_id]]) {
    Sent22 o;
    o.pos = float4(float(i & 1) * 4.0f - 1.0f, float(i >> 1) * 4.0f - 1.0f, 0.5f, 1.0f);
    o.m0.x = uint(in[0]);
    o.m0.y = uint(in[1]);
    for (uint c = 0; c < 3; c++) o.m1[c] = float(in[2 + c]);
    o.m2 = float(uint(in[5]));
    for (uint c = 0; c < 5; c++) o.clip[c] = 1.0f + float(c);
    return o;
}

struct Told22 {
    int4 c0 [[color(4)]];
};
fragment Told22 tells_22(Taken22 in [[stage_in]],
    constant int *by [[buffer(3)]]) {
    int4 s = int4(by[0]);
    if (int(rint(in.m1.y)) > 3) s.z += 1 * int(in.m0.y);
    s.y += 2 * int(rint(in.m1.x));
    if (int(rint(in.m1.z)) > 2) s.w += 1 * int(rint(in.m1.y));
    Told22 o;
    o.c0 = int4(s.zwxy);
    return o;
}

struct Sent23 {
    short m5;
    half2 m0;
    float4 pos [[position]];
    float clip [[clip_distance]] [5];
    half m2;
    ushort4 m3;
    half2 m1;
    ushort2 m4;
};

struct Taken23 {
    interpolant<half2, interpolation::perspective> m0;
    float4 pos [[position]];
    half m2;
    ushort4 m3 [[flat]];
};

vertex Sent23 sends_23(constant uint *in [[buffer(0)]], uint i [[vertex_id]]) {
    Sent23 o;
    o.pos = float4(float(i & 1) * 4.0f - 1.0f, float(i >> 1) * 4.0f - 1.0f, 0.5f, 1.0f);
    o.m0 = half2(uint2(in[0], in[1]));
    o.m1 = half2(uint2(in[2], in[3]));
    o.m2 = half(uint(in[4]));
    o.m3 = ushort4(uint4(in[5], in[6], in[7], in[8]));
    o.m4.x = ushort(in[9]);
    o.m4.y = ushort(in[10]);
    o.m5 = short(uint(in[11]));
    for (uint c = 0; c < 5; c++) o.clip[c] = 1.0f + float(c);
    return o;
}

struct Told23 {
    half4 c0 [[color(1)]];
};
fragment Told23 tells_23(Taken23 in [[stage_in]],
    constant int *by [[buffer(3)]],
    bool front [[front_facing]]) {
    int4 s = int4(by[0]);
    s.x += 2 * int(rint(in.m2));
    if (int(rint(in.m2)) > 2) s.y += 1 * int(rint(in.m0.interpolate_at_center().y));
    for (int l = 0; l < (int(in.m3[by[0] + 1]) & 3); l++) s.x += int(in.pos.y) + l;
    if (int(in.m3[by[0] + 2]) > 7) s.z += 1 * int(rint(in.m0.interpolate_at_center().y));
    s.y += 1 * int(in.m3.w);
    s.w += 2 * int(rint(in.m0.interpolate_at_center().y));
    s.z += 3 * int(in.pos.y);
    for (int l = 0; l < (int(rint(in.m0.interpolate_at_centroid().x)) & 3); l++) s.x += int(rint(in.m2)) + l;
    s.w += 3 * int(in.pos.x);
    s.y += 3 * int(rint(in.m2));
    if (((int(in.pos.x) ^ int(in.pos.y)) & 3) == 1) discard_fragment();
    Told23 o;
    o.c0 = half4(s.yzwx);
    return o;
}
