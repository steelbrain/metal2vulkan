// metal-std: metal4.0
//
// Owned fixture: post-tessellation vertex functions over control points and patch attributes drawn by lot, by
// scripts/drawn-programs/patch_points.py. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct Told {
    int4 a [[color(0)]];
    float4 b [[color(1)]];
};

struct Point0 {
    uint a0 [[attribute(0)]];
};

struct Patch0 {
    patch_control_point<Point0> points;
};

struct Sent0 {
    float4 pos [[position]];
    int4 a [[flat]];
    float4 b;
    half2 c [[center_no_perspective]];
};

[[patch(triangle, 3)]] vertex Sent0 sends_0(Patch0 in [[stage_in]],
    float3 uv [[position_in_patch]],
    uint patch [[patch_id]],
    ushort instance [[instance_id]],
    constant int *by [[buffer(5)]]) {
    int4 s = int4(by[0]);
    s.x += 3 * int(in.points.size());
    { Point0 held = in.points[by[0] + 1]; s.y += int(held.a0); }
    s.x += 3 * int(in.points.size());
    s.w += 3 * int(instance);
    s.y += 2 * int(in.points[0].a0);
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.y += int(in.points[k].a0);
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.z += int(in.points[k].a0);
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.y += int(in.points[k].a0);
    if (int(instance) > 8) s.w += 2 * int(in.points[0].a0);
    Sent0 o;
    o.pos = float4(uv.x * float2(-1, -1) + uv.y * float2(3, -1) + uv.z * float2(-1, 3), 0.5f, 1.0f);
    o.a = s;
    o.b = float4(s.wzyx);
    o.c = half2(s.xy);
    return o;
}

fragment Told tells_0(Sent0 in [[stage_in]]) {
    return {in.a, float4(rint(in.b.xyz), rint(float(in.c.x)))};
}

struct Point1 {
    int3 a0 [[attribute(0)]];
};

struct Patch1 {
    patch_control_point<Point1> points;
};

struct Sent1 {
    float4 pos [[position]];
    int4 a [[flat]];
    float4 b;
    half2 c [[center_no_perspective]];
};

[[patch(quad, 4)]] vertex Sent1 sends_1(Patch1 in [[stage_in]],
    float2 uv [[position_in_patch]],
    uint patch [[patch_id]],
    uint instance [[instance_id]],
    constant int *by [[buffer(5)]]) {
    int4 s = int4(by[0]);
    s.y += 3 * int(instance);
    s.w += 1 * int(in.points[0].a0[by[0] + 2]);
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.x += int(in.points[k].a0.x);
    s.w += 1 * int(in.points[by[0] + 1].a0[by[0] + 0]);
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.y += int(in.points[k].a0.z);
    Sent1 o;
    o.pos = float4(float2(uv) * 2.0f - 1.0f, 0.5f, 1.0f);
    o.a = s;
    o.b = float4(s.wzyx);
    o.c = half2(s.xy);
    return o;
}

fragment Told tells_1(Sent1 in [[stage_in]]) {
    return {in.a, float4(rint(in.b.xyz), rint(float(in.c.x)))};
}

struct Point2 {
    uint4 a0 [[attribute(0)]];
    half a1 [[attribute(1)]];
    short2 a2 [[attribute(2)]];
    float a3 [[attribute(3)]];
    short a4 [[attribute(4)]];
};

struct Patch2 {
    patch_control_point<Point2> points;
};

struct Sent2 {
    float4 pos [[position]];
    int4 a [[flat]];
    float4 b;
    half2 c [[center_no_perspective]];
};

[[patch(quad, 1)]] vertex Sent2 sends_2(Patch2 in [[stage_in]],
    float2 uv [[position_in_patch]],
    uint patch [[patch_id]],
    uint instance [[instance_id]],
    constant int *by [[buffer(5)]]) {
    int4 s = int4(by[0]);
    if (int(in.points[(by[1] * 1) % 1].a0.z) > 0) s.x += 3 * int(in.points.size());
    s.w += 1 * int(in.points[patch + 0].a0.w);
    { Point2 held = in.points[by[0] + 0]; s.w += int(held.a2.y); }
    s.y += 3 * int(in.points[(by[1] * 1) % 1].a0.w);
    Sent2 o;
    o.pos = float4(float2(uv) * 2.0f - 1.0f, 0.5f, 1.0f);
    o.a = s;
    o.b = float4(s.wzyx);
    o.c = half2(s.xy);
    return o;
}

fragment Told tells_2(Sent2 in [[stage_in]]) {
    return {in.a, float4(rint(in.b.xyz), rint(float(in.c.x)))};
}

struct Point3 {
    int a0 [[attribute(0)]];
    uint2 a1 [[attribute(1)]];
    uint2 a2 [[attribute(2)]];
};

struct Patch3 {
    float4 a8 [[attribute(8)]];
    float4 a9 [[attribute(9)]];
    patch_control_point<Point3> points;
    ushort2 a10 [[attribute(10)]];
};

struct Sent3 {
    float4 pos [[position]];
    int4 a [[flat]];
    float4 b;
    half2 c [[center_no_perspective]];
};

[[patch(quad, 9)]] vertex Sent3 sends_3(Patch3 in [[stage_in]],
    float2 uv [[position_in_patch]],
    ushort patch [[patch_id]],
    ushort instance [[instance_id]],
    constant int *by [[buffer(5)]]) {
    int4 s = int4(by[0]);
    s.z += 3 * int(rint(in.a8.w));
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.x += int(in.points[k].a0);
    s.z += 2 * int(in.points[patch + 8].a2.y);
    Sent3 o;
    o.pos = float4(float2(uv) * 2.0f - 1.0f, 0.5f, 1.0f);
    o.a = s;
    o.b = float4(s.wzyx);
    o.c = half2(s.xy);
    return o;
}

fragment Told tells_3(Sent3 in [[stage_in]]) {
    return {in.a, float4(rint(in.b.xyz), rint(float(in.c.x)))};
}

struct Point4 {
    float3 a0 [[attribute(0)]];
    half4 a1 [[attribute(1)]];
    uint2 a2 [[attribute(2)]];
    uint3 a3 [[attribute(3)]];
};

struct Patch4 {
    int4 a8 [[attribute(8)]];
    patch_control_point<Point4> points;
};

struct Sent4 {
    float4 pos [[position]];
    int4 a [[flat]];
    float4 b;
    half2 c [[center_no_perspective]];
};

[[patch(triangle, 16)]] vertex Sent4 sends_4(Patch4 in [[stage_in]],
    float3 uv [[position_in_patch]],
    ushort patch [[patch_id]],
    ushort instance [[instance_id]],
    constant int *by [[buffer(5)]]) {
    int4 s = int4(by[0]);
    s.x += 1 * int(rint(in.points[patch + 6].a0.x));
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.w += int(in.points[k].a2.y);
    s.x += 2 * int(in.points[by[0] + 3].a3.y);
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.y += int(rint(in.points[k].a0.x));
    if (int(in.points[patch + 6].a3[by[0] + 2]) > 7) s.y += 3 * int(rint(in.points[by[0] + 1].a1.x));
    { Point4 held = in.points[by[0] + 9]; s.w += int(rint(held.a0.z)); }
    s.z += 2 * int(rint(in.points[6].a0.z));
    s.x += 1 * int(rint(in.points[patch + 10].a0.y));
    Sent4 o;
    o.pos = float4(uv.x * float2(-1, -1) + uv.y * float2(3, -1) + uv.z * float2(-1, 3), 0.5f, 1.0f);
    o.a = s;
    o.b = float4(s.wzyx);
    o.c = half2(s.xy);
    return o;
}

fragment Told tells_4(Sent4 in [[stage_in]]) {
    return {in.a, float4(rint(in.b.xyz), rint(float(in.c.x)))};
}

struct Point5 {
    short a0 [[attribute(0)]];
    uint a1 [[attribute(1)]];
    uint4 a2 [[attribute(2)]];
};

struct Patch5 {
    int3 a9 [[attribute(9)]];
    patch_control_point<Point5> points;
    half2 a8 [[attribute(8)]];
};

struct Sent5 {
    float4 pos [[position]];
    int4 a [[flat]];
    float4 b;
    half2 c [[center_no_perspective]];
};

[[patch(quad, 9)]] vertex Sent5 sends_5(Patch5 in [[stage_in]],
    float2 uv [[position_in_patch]],
    ushort patch [[patch_id]],
    ushort instance [[instance_id]],
    constant int *by [[buffer(5)]]) {
    int4 s = int4(by[0]);
    s.z += 2 * int(in.a9.y);
    s.w += 2 * int(instance);
    s.x += 2 * int(in.points[patch + 8].a2.y);
    if (int(in.points[7].a2.y) > 8) s.z += 1 * int(in.points[patch + 1].a1);
    s.z += 2 * int(in.points[4].a2.z);
    s.x += 1 * int(in.points[patch + 8].a2.y);
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.y += int(in.points[k].a0);
    { Point5 held = in.points[by[0] + 8]; s.w += int(held.a0); }
    { Point5 held = in.points[by[0] + 8]; s.z += int(held.a0); }
    s.z += 1 * int(in.points[patch + 8].a0);
    s.x += 3 * int(instance);
    s.w += 1 * int(in.points[patch + 8].a2.y);
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.w += int(in.points[k].a2.w);
    Sent5 o;
    o.pos = float4(float2(uv) * 2.0f - 1.0f, 0.5f, 1.0f);
    o.a = s;
    o.b = float4(s.wzyx);
    o.c = half2(s.xy);
    return o;
}

fragment Told tells_5(Sent5 in [[stage_in]]) {
    return {in.a, float4(rint(in.b.xyz), rint(float(in.c.x)))};
}

struct Point6 {
    uint4 a0 [[attribute(0)]];
    short3 a1 [[attribute(1)]];
    half3 a2 [[attribute(2)]];
    uint2 a3 [[attribute(3)]];
    ushort2 a4 [[attribute(4)]];
};

struct Patch6 {
    uint3 a10 [[attribute(10)]];
    short a9 [[attribute(9)]];
    float a8 [[attribute(8)]];
    patch_control_point<Point6> points;
};

struct Sent6 {
    float4 pos [[position]];
    int4 a [[flat]];
    float4 b;
    half2 c [[center_no_perspective]];
};

[[patch(triangle, 4)]] vertex Sent6 sends_6(Patch6 in [[stage_in]],
    float3 uv [[position_in_patch]],
    uint patch [[patch_id]],
    uint instance [[instance_id]],
    constant int *by [[buffer(5)]]) {
    int4 s = int4(by[0]);
    { Point6 held = in.points[by[0] + 3]; s.x += int(rint(held.a2.z)); }
    s.x += 3 * int(rint(in.points[patch + 1].a2.z));
    if (int(in.points[by[0] + 0].a4.y) > 1) s.y += 3 * int(rint(in.points[0].a2[by[0] + 1]));
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.w += int(in.points[k].a0.w);
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.y += int(in.points[k].a0.z);
    s.w += 3 * int(rint(in.points[0].a2[by[0] + 1]));
    s.x += 3 * int(in.points[by[0] + 0].a4.y);
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.w += int(in.points[k].a0.w);
    s.z += 1 * int(in.points[patch + 3].a3.y);
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.w += int(in.points[k].a1.x);
    if (int(in.points[by[0] + 3].a1.y) > 8) s.w += 1 * int(in.a10[by[0] + 1]);
    Sent6 o;
    o.pos = float4(uv.x * float2(-1, -1) + uv.y * float2(3, -1) + uv.z * float2(-1, 3), 0.5f, 1.0f);
    o.a = s;
    o.b = float4(s.wzyx);
    o.c = half2(s.xy);
    return o;
}

fragment Told tells_6(Sent6 in [[stage_in]]) {
    return {in.a, float4(rint(in.b.xyz), rint(float(in.c.x)))};
}

struct Point7 {
    float2 a0 [[attribute(0)]];
    ushort2 a1 [[attribute(1)]];
    float a2 [[attribute(2)]];
    float2 a3 [[attribute(3)]];
    int3 a4 [[attribute(4)]];
};

struct Patch7 {
    patch_control_point<Point7> points;
    float2 a8 [[attribute(8)]];
};

struct Sent7 {
    float4 pos [[position]];
    int4 a [[flat]];
    float4 b;
    half2 c [[center_no_perspective]];
};

[[patch(quad, 3)]] vertex Sent7 sends_7(Patch7 in [[stage_in]],
    float2 uv [[position_in_patch]],
    uint patch [[patch_id]],
    ushort instance [[instance_id]],
    constant int *by [[buffer(5)]]) {
    int4 s = int4(by[0]);
    s.z += 3 * int(in.points[by[0] + 2].a4[by[0] + 2]);
    s.y += 2 * int(in.points[patch + 2].a4.y);
    s.w += 2 * int(rint(in.points[patch + 1].a3.x));
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.x += int(rint(in.points[k].a3.y));
    s.z += 1 * int(rint(in.a8.x));
    Sent7 o;
    o.pos = float4(float2(uv) * 2.0f - 1.0f, 0.5f, 1.0f);
    o.a = s;
    o.b = float4(s.wzyx);
    o.c = half2(s.xy);
    return o;
}

fragment Told tells_7(Sent7 in [[stage_in]]) {
    return {in.a, float4(rint(in.b.xyz), rint(float(in.c.x)))};
}

struct Point8 {
    ushort2 a0 [[attribute(0)]];
    half3 a1 [[attribute(1)]];
    int a2 [[attribute(2)]];
    int a3 [[attribute(3)]];
    float4 a4 [[attribute(4)]];
};

struct Patch8 {
    int3 a9 [[attribute(9)]];
    uint2 a8 [[attribute(8)]];
    patch_control_point<Point8> points;
};

struct Sent8 {
    float4 pos [[position]];
    int4 a [[flat]];
    float4 b;
    half2 c [[center_no_perspective]];
};

[[patch(triangle, 4)]] vertex Sent8 sends_8(Patch8 in [[stage_in]],
    float3 uv [[position_in_patch]],
    uint patch [[patch_id]],
    uint instance [[instance_id]],
    constant int *by [[buffer(5)]]) {
    int4 s = int4(by[0]);
    s.y += 3 * int(rint(in.points[(by[1] * 6) % 4].a4.w));
    s.z += 1 * int(rint(in.points[(by[1] * 4) % 4].a4[by[0] + 2]));
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.w += int(in.points[k].a3);
    if (int(in.points[by[0] + 3].a3) > 8) s.y += 2 * int(rint(in.points[(by[1] * 4) % 4].a4[by[0] + 2]));
    if (int(rint(in.points[(by[1] * 4) % 4].a1.y)) > 5) s.z += 1 * int(rint(in.points[(by[1] * 4) % 4].a1.y));
    if (int(in.points[by[0] + 1].a3) > 6) s.w += 1 * int(rint(in.points[(by[1] * 4) % 4].a1.x));
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.x += int(in.points[k].a0.x);
    s.x += 2 * int(rint(in.points[1].a1.z));
    if (int(instance) > 6) s.z += 1 * int(rint(in.points[by[0] + 0].a4.y));
    Sent8 o;
    o.pos = float4(uv.x * float2(-1, -1) + uv.y * float2(3, -1) + uv.z * float2(-1, 3), 0.5f, 1.0f);
    o.a = s;
    o.b = float4(s.wzyx);
    o.c = half2(s.xy);
    return o;
}

fragment Told tells_8(Sent8 in [[stage_in]]) {
    return {in.a, float4(rint(in.b.xyz), rint(float(in.c.x)))};
}

struct Point9 {
    ushort3 a0 [[attribute(0)]];
    float2 a1 [[attribute(1)]];
};

struct Patch9 {
    uint a8 [[attribute(8)]];
    patch_control_point<Point9> points;
};

struct Sent9 {
    float4 pos [[position]];
    int4 a [[flat]];
    float4 b;
    half2 c [[center_no_perspective]];
};

[[patch(quad, 9)]] vertex Sent9 sends_9(Patch9 in [[stage_in]],
    float2 uv [[position_in_patch]],
    uint patch [[patch_id]],
    ushort instance [[instance_id]],
    constant int *by [[buffer(5)]]) {
    int4 s = int4(by[0]);
    s.z += 1 * int(in.points[1].a0.x);
    s.y += 1 * int(in.a8);
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.w += int(in.points[k].a0.x);
    { Point9 held = in.points[by[0] + 4]; s.x += int(held.a0.z); }
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.w += int(rint(in.points[k].a1.y));
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.w += int(rint(in.points[k].a1.x));
    Sent9 o;
    o.pos = float4(float2(uv) * 2.0f - 1.0f, 0.5f, 1.0f);
    o.a = s;
    o.b = float4(s.wzyx);
    o.c = half2(s.xy);
    return o;
}

fragment Told tells_9(Sent9 in [[stage_in]]) {
    return {in.a, float4(rint(in.b.xyz), rint(float(in.c.x)))};
}

struct Point10 {
    uint2 a0 [[attribute(0)]];
    float4 a1 [[attribute(1)]];
    uint4 a2 [[attribute(2)]];
    int4 a3 [[attribute(3)]];
};

struct Patch10 {
    patch_control_point<Point10> points;
    int a8 [[attribute(8)]];
    half3 a9 [[attribute(9)]];
    int2 a10 [[attribute(10)]];
};

struct Sent10 {
    float4 pos [[position]];
    int4 a [[flat]];
    float4 b;
    half2 c [[center_no_perspective]];
};

[[patch(triangle, 16)]] vertex Sent10 sends_10(Patch10 in [[stage_in]],
    float3 uv [[position_in_patch]],
    uint patch [[patch_id]],
    uint instance [[instance_id]],
    constant int *by [[buffer(5)]]) {
    int4 s = int4(by[0]);
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.y += int(rint(in.points[k].a1.y));
    s.w += 1 * int(in.points[by[0] + 5].a0[by[0] + 1]);
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.w += int(in.points[k].a2.w);
    s.y += 1 * int(in.points[by[0] + 1].a2[by[0] + 1]);
    s.x += 3 * int(in.points[by[0] + 5].a0[by[0] + 1]);
    Sent10 o;
    o.pos = float4(uv.x * float2(-1, -1) + uv.y * float2(3, -1) + uv.z * float2(-1, 3), 0.5f, 1.0f);
    o.a = s;
    o.b = float4(s.wzyx);
    o.c = half2(s.xy);
    return o;
}

fragment Told tells_10(Sent10 in [[stage_in]]) {
    return {in.a, float4(rint(in.b.xyz), rint(float(in.c.x)))};
}

struct Point11 {
    ushort2 a0 [[attribute(0)]];
    ushort2 a1 [[attribute(1)]];
    uint3 a2 [[attribute(2)]];
    half3 a3 [[attribute(3)]];
};

struct Patch11 {
    patch_control_point<Point11> points;
};

struct Sent11 {
    float4 pos [[position]];
    int4 a [[flat]];
    float4 b;
    half2 c [[center_no_perspective]];
};

[[patch(quad, 32)]] vertex Sent11 sends_11(Patch11 in [[stage_in]],
    float2 uv [[position_in_patch]],
    ushort patch [[patch_id]],
    ushort instance [[instance_id]],
    constant int *by [[buffer(5)]]) {
    int4 s = int4(by[0]);
    s.x += 1 * int(in.points[(by[1] * 58) % 32].a2[by[0] + 0]);
    s.w += 1 * int(rint(in.points[24].a3.z));
    s.x += 1 * int(in.points[by[0] + 9].a2.y);
    s.w += 1 * int(in.points[patch + 2].a2[by[0] + 2]);
    if (int(in.points[patch + 2].a2[by[0] + 2]) > 8) s.x += 1 * int(rint(in.points[24].a3.z));
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.y += int(in.points[k].a2.z);
    s.z += 2 * int(rint(in.points[by[0] + 18].a3.y));
    s.w += 1 * int(instance);
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.x += int(rint(in.points[k].a3.x));
    Sent11 o;
    o.pos = float4(float2(uv) * 2.0f - 1.0f, 0.5f, 1.0f);
    o.a = s;
    o.b = float4(s.wzyx);
    o.c = half2(s.xy);
    return o;
}

fragment Told tells_11(Sent11 in [[stage_in]]) {
    return {in.a, float4(rint(in.b.xyz), rint(float(in.c.x)))};
}

struct Point12 {
    uint a0 [[attribute(0)]];
};

struct Patch12 {
    patch_control_point<Point12> points;
    uint a8 [[attribute(8)]];
    half3 a9 [[attribute(9)]];
};

struct Sent12 {
    float4 pos [[position]];
    int4 a [[flat]];
    float4 b;
    half2 c [[center_no_perspective]];
};

[[patch(triangle, 1)]] vertex Sent12 sends_12(Patch12 in [[stage_in]],
    float3 uv [[position_in_patch]],
    uint patch [[patch_id]],
    uint instance [[instance_id]],
    constant int *by [[buffer(5)]]) {
    int4 s = int4(by[0]);
    s.z += 2 * int(instance);
    s.y += 1 * int(rint(in.a9[by[0] + 0]));
    s.w += 2 * int(in.points[0].a0);
    if (int(rint(in.a9.y)) > 8) s.w += 1 * int(rint(in.a9.z));
    s.x += 1 * int(in.points.size());
    s.z += 1 * int(in.a8);
    Sent12 o;
    o.pos = float4(uv.x * float2(-1, -1) + uv.y * float2(3, -1) + uv.z * float2(-1, 3), 0.5f, 1.0f);
    o.a = s;
    o.b = float4(s.wzyx);
    o.c = half2(s.xy);
    return o;
}

fragment Told tells_12(Sent12 in [[stage_in]]) {
    return {in.a, float4(rint(in.b.xyz), rint(float(in.c.x)))};
}

struct Point13 {
    short3 a0 [[attribute(0)]];
    float2 a1 [[attribute(1)]];
    int a2 [[attribute(2)]];
    half2 a3 [[attribute(3)]];
};

struct Patch13 {
    short a9 [[attribute(9)]];
    int a8 [[attribute(8)]];
    patch_control_point<Point13> points;
};

struct Sent13 {
    float4 pos [[position]];
    int4 a [[flat]];
    float4 b;
    half2 c [[center_no_perspective]];
};

[[patch(quad, 4)]] vertex Sent13 sends_13(Patch13 in [[stage_in]],
    float2 uv [[position_in_patch]],
    uint patch [[patch_id]],
    ushort instance [[instance_id]],
    constant int *by [[buffer(5)]]) {
    int4 s = int4(by[0]);
    s.x += 1 * int(in.a9);
    s.y += 2 * int(in.points[(by[1] * 7) % 4].a0[by[0] + 0]);
    if (int(in.points[0].a0.z) > 3) s.z += 1 * int(in.points.size());
    s.x += 3 * int(rint(in.points[patch + 1].a3.x));
    s.z += 3 * int(rint(in.points[by[0] + 0].a3.y));
    s.w += 2 * int(instance);
    s.x += 3 * int(rint(in.points[by[0] + 0].a3.y));
    s.y += 3 * int(in.points[0].a0.z);
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.y += int(in.points[k].a0.y);
    { Point13 held = in.points[by[0] + 0]; s.w += int(rint(held.a1.y)); }
    s.z += 1 * int(in.points.size());
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.w += int(rint(in.points[k].a3.y));
    Sent13 o;
    o.pos = float4(float2(uv) * 2.0f - 1.0f, 0.5f, 1.0f);
    o.a = s;
    o.b = float4(s.wzyx);
    o.c = half2(s.xy);
    return o;
}

fragment Told tells_13(Sent13 in [[stage_in]]) {
    return {in.a, float4(rint(in.b.xyz), rint(float(in.c.x)))};
}

struct Point14 {
    ushort a0 [[attribute(0)]];
    half4 a1 [[attribute(1)]];
    int4 a2 [[attribute(2)]];
};

struct Patch14 {
    patch_control_point<Point14> points;
    half4 a8 [[attribute(8)]];
    short3 a9 [[attribute(9)]];
};

struct Sent14 {
    float4 pos [[position]];
    int4 a [[flat]];
    float4 b;
    half2 c [[center_no_perspective]];
};

[[patch(quad, 16)]] vertex Sent14 sends_14(Patch14 in [[stage_in]],
    float2 uv [[position_in_patch]],
    uint patch [[patch_id]],
    uint instance [[instance_id]],
    constant int *by [[buffer(5)]]) {
    int4 s = int4(by[0]);
    s.y += 1 * int(rint(in.points[patch + 1].a1[by[0] + 2]));
    s.x += 1 * int(in.points[(by[1] * 28) % 16].a2.y);
    if (int(in.a9.y) > 2) s.w += 3 * int(in.points.size());
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.w += int(in.points[k].a2.z);
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.x += int(in.points[k].a0);
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.x += int(in.points[k].a0);
    s.z += 2 * int(in.points[(by[1] * 28) % 16].a2.y);
    s.y += 3 * int(in.points[patch + 8].a2.w);
    { Point14 held = in.points[by[0] + 4]; s.w += int(held.a2.z); }
    s.z += 1 * int(in.points[(by[1] * 17) % 16].a0);
    Sent14 o;
    o.pos = float4(float2(uv) * 2.0f - 1.0f, 0.5f, 1.0f);
    o.a = s;
    o.b = float4(s.wzyx);
    o.c = half2(s.xy);
    return o;
}

fragment Told tells_14(Sent14 in [[stage_in]]) {
    return {in.a, float4(rint(in.b.xyz), rint(float(in.c.x)))};
}

struct Point15 {
    uint2 a0 [[attribute(0)]];
    ushort4 a1 [[attribute(1)]];
    short3 a2 [[attribute(2)]];
    int3 a3 [[attribute(3)]];
};

struct Patch15 {
    patch_control_point<Point15> points;
    float2 a10 [[attribute(10)]];
    ushort2 a8 [[attribute(8)]];
    short3 a9 [[attribute(9)]];
};

struct Sent15 {
    float4 pos [[position]];
    int4 a [[flat]];
    float4 b;
    half2 c [[center_no_perspective]];
};

[[patch(quad, 1)]] vertex Sent15 sends_15(Patch15 in [[stage_in]],
    float2 uv [[position_in_patch]],
    ushort patch [[patch_id]],
    ushort instance [[instance_id]],
    constant int *by [[buffer(5)]]) {
    int4 s = int4(by[0]);
    s.x += 2 * int(in.points[(by[1] * 1) % 1].a2.z);
    s.x += 1 * int(in.points[patch + 0].a2.x);
    if (int(in.points[patch + 0].a1.z) > 6) s.w += 2 * int(in.points[0].a2[by[0] + 2]);
    { Point15 held = in.points[by[0] + 0]; s.z += int(held.a0.y); }
    s.y += 3 * int(in.points[0].a3.z);
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.w += int(in.points[k].a3.x);
    s.z += 1 * int(in.points[patch + 0].a2.y);
    s.z += 1 * int(in.a8[by[0] + 1]);
    if (int(in.points[patch + 0].a1.z) > 6) s.y += 1 * int(in.points[patch + 0].a2.y);
    if (int(in.points[patch + 0].a0.y) > 6) s.z += 1 * int(in.points[(by[1] * 1) % 1].a3.x);
    if (int(in.points.size()) > 0) s.y += 2 * int(rint(in.a10[by[0] + 1]));
    s.y += 1 * int(in.points[patch + 0].a3.y);
    s.z += 2 * int(in.points[patch + 0].a2.y);
    Sent15 o;
    o.pos = float4(float2(uv) * 2.0f - 1.0f, 0.5f, 1.0f);
    o.a = s;
    o.b = float4(s.wzyx);
    o.c = half2(s.xy);
    return o;
}

fragment Told tells_15(Sent15 in [[stage_in]]) {
    return {in.a, float4(rint(in.b.xyz), rint(float(in.c.x)))};
}

struct Point16 {
    uint3 a0 [[attribute(0)]];
    ushort a1 [[attribute(1)]];
    half2 a2 [[attribute(2)]];
};

struct Patch16 {
    patch_control_point<Point16> points;
    half4 a8 [[attribute(8)]];
    int2 a9 [[attribute(9)]];
};

struct Sent16 {
    float4 pos [[position]];
    int4 a [[flat]];
    float4 b;
    half2 c [[center_no_perspective]];
};

[[patch(triangle, 3)]] vertex Sent16 sends_16(Patch16 in [[stage_in]],
    float3 uv [[position_in_patch]],
    ushort patch [[patch_id]],
    uint instance [[instance_id]],
    constant int *by [[buffer(5)]]) {
    int4 s = int4(by[0]);
    s.x += 1 * int(in.points[patch + 0].a0.z);
    s.x += 3 * int(in.points[patch + 2].a0[by[0] + 1]);
    s.y += 3 * int(instance);
    s.x += 2 * int(in.points[1].a0.z);
    Sent16 o;
    o.pos = float4(uv.x * float2(-1, -1) + uv.y * float2(3, -1) + uv.z * float2(-1, 3), 0.5f, 1.0f);
    o.a = s;
    o.b = float4(s.wzyx);
    o.c = half2(s.xy);
    return o;
}

fragment Told tells_16(Sent16 in [[stage_in]]) {
    return {in.a, float4(rint(in.b.xyz), rint(float(in.c.x)))};
}

struct Point17 {
    ushort2 a0 [[attribute(0)]];
    ushort3 a1 [[attribute(1)]];
    half a2 [[attribute(2)]];
    short4 a3 [[attribute(3)]];
    float a4 [[attribute(4)]];
};

struct Patch17 {
    patch_control_point<Point17> points;
};

struct Sent17 {
    float4 pos [[position]];
    int4 a [[flat]];
    float4 b;
    half2 c [[center_no_perspective]];
};

[[patch(triangle, 4)]] vertex Sent17 sends_17(Patch17 in [[stage_in]],
    float3 uv [[position_in_patch]],
    uint patch [[patch_id]],
    uint instance [[instance_id]],
    constant int *by [[buffer(5)]]) {
    int4 s = int4(by[0]);
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.y += int(in.points[k].a1.y);
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.x += int(rint(in.points[k].a4));
    s.z += 3 * int(in.points[by[0] + 2].a3.w);
    s.w += 2 * int(patch);
    s.w += 1 * int(in.points[2].a0[by[0] + 0]);
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.y += int(in.points[k].a1.x);
    s.y += 1 * int(in.points[patch + 2].a3[by[0] + 0]);
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.x += int(rint(in.points[k].a4));
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.y += int(in.points[k].a0.y);
    Sent17 o;
    o.pos = float4(uv.x * float2(-1, -1) + uv.y * float2(3, -1) + uv.z * float2(-1, 3), 0.5f, 1.0f);
    o.a = s;
    o.b = float4(s.wzyx);
    o.c = half2(s.xy);
    return o;
}

fragment Told tells_17(Sent17 in [[stage_in]]) {
    return {in.a, float4(rint(in.b.xyz), rint(float(in.c.x)))};
}

struct Point18 {
    int4 a0 [[attribute(0)]];
    half3 a1 [[attribute(1)]];
};

struct Patch18 {
    ushort2 a9 [[attribute(9)]];
    float3 a10 [[attribute(10)]];
    patch_control_point<Point18> points;
    half2 a8 [[attribute(8)]];
};

struct Sent18 {
    float4 pos [[position]];
    int4 a [[flat]];
    float4 b;
    half2 c [[center_no_perspective]];
};

[[patch(quad, 16)]] vertex Sent18 sends_18(Patch18 in [[stage_in]],
    float2 uv [[position_in_patch]],
    ushort patch [[patch_id]],
    uint instance [[instance_id]],
    constant int *by [[buffer(5)]]) {
    int4 s = int4(by[0]);
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.w += int(rint(in.points[k].a1.z));
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.w += int(rint(in.points[k].a1.x));
    s.z += 2 * int(rint(in.points[(by[1] * 22) % 16].a1.y));
    if (int(rint(in.a10.y)) > 0) s.x += 1 * int(rint(in.a10.z));
    s.w += 2 * int(rint(in.a10.z));
    s.y += 3 * int(in.points.size());
    s.x += 3 * int(rint(in.points[(by[1] * 22) % 16].a1.y));
    Sent18 o;
    o.pos = float4(float2(uv) * 2.0f - 1.0f, 0.5f, 1.0f);
    o.a = s;
    o.b = float4(s.wzyx);
    o.c = half2(s.xy);
    return o;
}

fragment Told tells_18(Sent18 in [[stage_in]]) {
    return {in.a, float4(rint(in.b.xyz), rint(float(in.c.x)))};
}

struct Point19 {
    half4 a0 [[attribute(0)]];
    uint4 a1 [[attribute(1)]];
    int3 a2 [[attribute(2)]];
};

struct Patch19 {
    patch_control_point<Point19> points;
};

struct Sent19 {
    float4 pos [[position]];
    int4 a [[flat]];
    float4 b;
    half2 c [[center_no_perspective]];
};

[[patch(triangle, 9)]] vertex Sent19 sends_19(Patch19 in [[stage_in]],
    float3 uv [[position_in_patch]],
    uint patch [[patch_id]],
    uint instance [[instance_id]],
    constant int *by [[buffer(5)]]) {
    int4 s = int4(by[0]);
    s.w += 2 * int(in.points[2].a2[by[0] + 1]);
    s.y += 2 * int(in.points.size());
    s.y += 3 * int(in.points[by[0] + 5].a1.x);
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.x += int(in.points[k].a1.x);
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.x += int(rint(in.points[k].a0.z));
    if (int(rint(in.points[by[0] + 5].a0[by[0] + 3])) > 2) s.w += 2 * int(in.points.size());
    s.z += 1 * int(in.points[5].a1[by[0] + 2]);
    s.x += 1 * int(patch);
    { Point19 held = in.points[by[0] + 0]; s.y += int(held.a2.y); }
    s.z += 3 * int(in.points[by[0] + 2].a2[by[0] + 0]);
    if (int(rint(in.points[(by[1] * 17) % 9].a0.z)) > 1) s.y += 1 * int(in.points.size());
    s.w += 2 * int(rint(in.points[patch + 2].a0.x));
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.y += int(rint(in.points[k].a0.w));
    Sent19 o;
    o.pos = float4(uv.x * float2(-1, -1) + uv.y * float2(3, -1) + uv.z * float2(-1, 3), 0.5f, 1.0f);
    o.a = s;
    o.b = float4(s.wzyx);
    o.c = half2(s.xy);
    return o;
}

fragment Told tells_19(Sent19 in [[stage_in]]) {
    return {in.a, float4(rint(in.b.xyz), rint(float(in.c.x)))};
}

struct Point20 {
    ushort3 a0 [[attribute(0)]];
    half4 a1 [[attribute(1)]];
};

struct Patch20 {
    ushort2 a8 [[attribute(8)]];
    patch_control_point<Point20> points;
};

struct Sent20 {
    float4 pos [[position]];
    int4 a [[flat]];
    float4 b;
    half2 c [[center_no_perspective]];
};

[[patch(quad, 3)]] vertex Sent20 sends_20(Patch20 in [[stage_in]],
    float2 uv [[position_in_patch]],
    ushort patch [[patch_id]],
    uint instance [[instance_id]],
    constant int *by [[buffer(5)]]) {
    int4 s = int4(by[0]);
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.w += int(in.points[k].a0.y);
    s.y += 1 * int(in.points.size());
    s.z += 1 * int(rint(in.points[patch + 2].a1.w));
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.z += int(in.points[k].a0.y);
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.x += int(rint(in.points[k].a1.x));
    s.w += 3 * int(rint(in.points[(by[1] * 3) % 3].a1.z));
    s.z += 1 * int(in.points.size());
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.z += int(in.points[k].a0.x);
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.y += int(in.points[k].a0.y);
    s.y += 2 * int(rint(in.points[2].a1[by[0] + 3]));
    s.z += 2 * int(rint(in.points[patch + 2].a1.w));
    s.z += 2 * int(in.points[(by[1] * 3) % 3].a0.z);
    Sent20 o;
    o.pos = float4(float2(uv) * 2.0f - 1.0f, 0.5f, 1.0f);
    o.a = s;
    o.b = float4(s.wzyx);
    o.c = half2(s.xy);
    return o;
}

fragment Told tells_20(Sent20 in [[stage_in]]) {
    return {in.a, float4(rint(in.b.xyz), rint(float(in.c.x)))};
}

struct Point21 {
    half3 a0 [[attribute(0)]];
};

struct Patch21 {
    patch_control_point<Point21> points;
};

struct Sent21 {
    float4 pos [[position]];
    int4 a [[flat]];
    float4 b;
    half2 c [[center_no_perspective]];
};

[[patch(quad, 1)]] vertex Sent21 sends_21(Patch21 in [[stage_in]],
    float2 uv [[position_in_patch]],
    uint patch [[patch_id]],
    uint instance [[instance_id]],
    constant int *by [[buffer(5)]]) {
    int4 s = int4(by[0]);
    if (int(patch) > 5) s.x += 2 * int(rint(in.points[0].a0[by[0] + 0]));
    s.w += 2 * int(rint(in.points[0].a0.z));
    s.y += 3 * int(rint(in.points[0].a0[by[0] + 0]));
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.z += int(rint(in.points[k].a0.x));
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.w += int(rint(in.points[k].a0.x));
    Sent21 o;
    o.pos = float4(float2(uv) * 2.0f - 1.0f, 0.5f, 1.0f);
    o.a = s;
    o.b = float4(s.wzyx);
    o.c = half2(s.xy);
    return o;
}

fragment Told tells_21(Sent21 in [[stage_in]]) {
    return {in.a, float4(rint(in.b.xyz), rint(float(in.c.x)))};
}

struct Point22 {
    short4 a0 [[attribute(0)]];
    short4 a1 [[attribute(1)]];
    int4 a2 [[attribute(2)]];
    int2 a3 [[attribute(3)]];
};

struct Patch22 {
    float4 a8 [[attribute(8)]];
    int4 a10 [[attribute(10)]];
    float a9 [[attribute(9)]];
    patch_control_point<Point22> points;
};

struct Sent22 {
    float4 pos [[position]];
    int4 a [[flat]];
    float4 b;
    half2 c [[center_no_perspective]];
};

[[patch(quad, 9)]] vertex Sent22 sends_22(Patch22 in [[stage_in]],
    float2 uv [[position_in_patch]],
    uint patch [[patch_id]],
    ushort instance [[instance_id]],
    constant int *by [[buffer(5)]]) {
    int4 s = int4(by[0]);
    s.y += 3 * int(in.points[patch + 8].a3.x);
    s.z += 3 * int(in.points[by[0] + 5].a1.w);
    s.w += 1 * int(patch);
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.w += int(in.points[k].a2.w);
    s.z += 3 * int(in.points[patch + 8].a2.z);
    Sent22 o;
    o.pos = float4(float2(uv) * 2.0f - 1.0f, 0.5f, 1.0f);
    o.a = s;
    o.b = float4(s.wzyx);
    o.c = half2(s.xy);
    return o;
}

fragment Told tells_22(Sent22 in [[stage_in]]) {
    return {in.a, float4(rint(in.b.xyz), rint(float(in.c.x)))};
}

struct Point23 {
    int2 a0 [[attribute(0)]];
    half2 a1 [[attribute(1)]];
    float a2 [[attribute(2)]];
};

struct Patch23 {
    patch_control_point<Point23> points;
    int3 a8 [[attribute(8)]];
    float4 a10 [[attribute(10)]];
    float4 a9 [[attribute(9)]];
};

struct Sent23 {
    float4 pos [[position]];
    int4 a [[flat]];
    float4 b;
    half2 c [[center_no_perspective]];
};

[[patch(triangle, 32)]] vertex Sent23 sends_23(Patch23 in [[stage_in]],
    float3 uv [[position_in_patch]],
    ushort patch [[patch_id]],
    ushort instance [[instance_id]],
    constant int *by [[buffer(5)]]) {
    int4 s = int4(by[0]);
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.y += int(rint(in.points[k].a1.x));
    s.y += 3 * int(in.points[by[0] + 26].a0.y);
    s.w += 2 * int(rint(in.a9.z));
    if (int(rint(in.a9.y)) > 8) s.z += 2 * int(rint(in.points[(by[1] * 54) % 32].a2));
    s.x += 1 * int(rint(in.points[(by[1] * 53) % 32].a1.y));
    s.y += 1 * int(in.a8.x);
    s.w += 1 * int(rint(in.points[by[0] + 27].a1.x));
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.z += int(rint(in.points[k].a2));
    s.y += 2 * int(instance);
    for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) s.w += int(in.points[k].a0.y);
    s.w += 2 * int(in.points[by[0] + 26].a0.y);
    Sent23 o;
    o.pos = float4(uv.x * float2(-1, -1) + uv.y * float2(3, -1) + uv.z * float2(-1, 3), 0.5f, 1.0f);
    o.a = s;
    o.b = float4(s.wzyx);
    o.c = half2(s.xy);
    return o;
}

fragment Told tells_23(Sent23 in [[stage_in]]) {
    return {in.a, float4(rint(in.b.xyz), rint(float(in.c.x)))};
}
