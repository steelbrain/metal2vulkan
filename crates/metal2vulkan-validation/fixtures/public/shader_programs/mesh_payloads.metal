// metal-std: metal4.0
//
// Owned fixture: object, mesh and fragment functions over payloads and outputs drawn by lot, by
// scripts/drawn-programs/mesh_payloads.py. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct Payload0 {
    uint m1[9];
    uint who;
    packed_half3 m0[17];
};

[[object]] void launches_0(object_data Payload0 &q [[payload]], uint t [[thread_index_in_threadgroup]], uint3 g [[threadgroup_position_in_grid]], mesh_grid_properties mg, constant uint *by [[buffer(0)]]) {
    if (t == 0) for (uint i = 0; i < 17; i++) q.m0[i] = packed_half3(half(8 + 1 * g.x + 2 * i), half(4 + 2 * g.x + 0 * i), half(6 + 0 * g.x + 0 * i));
    if (t == 0) q.who = g.x + by[0];
    if (t == 0) { { uint i = 0; q.m1[by[0]] = uint(7 + 2 * g.x + 0 * i); } { uint i = 1; q.m1[by[1]] = uint(7 + 2 * g.x + 0 * i); } { uint i = 2; q.m1[by[2]] = uint(7 + 2 * g.x + 0 * i); } { uint i = 3; q.m1[by[3]] = uint(7 + 2 * g.x + 0 * i); } { uint i = 4; q.m1[by[4]] = uint(7 + 2 * g.x + 0 * i); } { uint i = 5; q.m1[by[5]] = uint(7 + 2 * g.x + 0 * i); } { uint i = 6; q.m1[by[6]] = uint(7 + 2 * g.x + 0 * i); } { uint i = 7; q.m1[by[7]] = uint(7 + 2 * g.x + 0 * i); } { uint i = 8; q.m1[by[8]] = uint(7 + 2 * g.x + 0 * i); } }
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 0) q.m0[9].y = half(q.m0[9].y + half(3));
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 0) { uint held = q.m1[by[4]]; held = uint(5); q.m1[by[4]] = held; }
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 0) q.m0[11][by[1]] = half(uint(q.m1[(by[1] * 11) % 9]));
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 0) { uint held = q.m1[(by[1] * 13) % 9]; held = uint(5); q.m1[(by[1] * 13) % 9] = held; }
    if (t == 0) mg.set_threadgroups_per_grid(uint3(1, 1, 1));
}

struct Vertex0 {
    float4 pos [[position]];
    short2 v0 [[flat]];
    int4 v1 [[flat]];
    ushort v2 [[flat]];
    ushort4 v3 [[flat]];
    short4 v4 [[flat]];
    float3 v5 [[center_no_perspective]];
};

[[mesh]] void makes_0(uint t [[thread_index_in_threadgroup]], const object_data Payload0 &q [[payload]], mesh<Vertex0, void, 4, 2, topology::triangle> m, uint3 g [[threadgroup_position_in_grid]], constant uint *by [[buffer(0)]]) {
    uint4 s = 0;
    s.w += 2 * uint(rint(q.m0[by[10]].z));
    for (uint i = 0; i < 9; i++) s.x += uint(q.m1[i]);
    s.z += 2 * uint(rint(q.m0[16].y));
    s.w += 2 * uint(q.m1[by[5]]);
    s.w += 1 * uint(q.m1[(by[1] * 9) % 9]);
    for (uint i = 0; i < 17; i++) s.y += uint(rint(q.m0[i].z));
    { uint held = q.m1[by[1]]; s.y += uint(held); }
    { packed_half3 held = q.m0[(by[1] * 23) % 17]; s.x += uint(rint(held.z)); }
    s += g.x + by[0];
    for (uint i = t; i < 4; i += 1) { uint v = i & 3, z = i / 4; Vertex0 o; o.pos = float4(-1.0f + 2.0f * float(((q.who * 1 + g.x) * 1 + z) + (v & 1)) / 1.0f, (v & 2) ? 1.0f : -1.0f, 0.5f, 1.0f); o.v1 = int4((s.z + z * 4 + 0) & 63, (s.z + z * 4 + 4) & 63, (s.x + z * 2 + 3) & 63, (s.z + z * 2 + 5) & 63); o.v5 = float3((s.y + z * 1 + 5) & 63, (s.x + z * 4 + 1) & 63, (s.w + z * 2 + 2) & 63); o.v4 = short4((s.y + z * 2 + 4) & 63, (s.z + z * 3 + 5) & 63, (s.z + z * 3 + 1) & 63, (s.z + z * 2 + 7) & 63); o.v3 = ushort4((s.x + z * 4 + 8) & 63, (s.z + z * 4 + 8) & 63, (s.y + z * 1 + 0) & 63, (s.x + z * 2 + 2) & 63); o.v0 = short2((s.y + z * 4 + 3) & 63, (s.w + z * 1 + 6) & 63); o.v2 = ushort((s.w + z * 2 + 4) & 63); m.set_vertex(i, o); }
    if (t == 0) m.set_primitive_count(2);
    if (t == 0) { m.set_indices(0, uchar4(0, 1, 2, 2)); m.set_indices(4, uchar2(1, 3)); }
}

struct Taken0 {
    float4 pos [[position]];
    float3 v5 [[center_no_perspective]];
    ushort v2 [[flat]];
    short2 v0 [[flat]];
    ushort4 v3 [[flat]];
    int4 v1 [[flat]];
};

fragment uint4 tells_0(Taken0 in [[stage_in]]) {
    return uint4(7 * uint(rint(in.v5.z)) + 1 * uint(in.v3.y) + 5 * uint(in.v3.z) + 6 * uint(in.v1.z), 3 * uint(rint(in.v5.y)) + 6 * uint(in.v3.x), 8 * uint(in.v0.x) + 2 * uint(in.v0.y) + 8 * uint(in.v3.w), 3 * uint(rint(in.v5.x)) + 5 * uint(in.v2) + 6 * uint(in.v1.x) + 2 * uint(in.v1.y) + 2 * uint(in.v1.w));
}

struct Inner1_2 {
    short i0[3];
};

struct Payload1 {
    Inner1_2 m2[2];
    ulong4 m0[17];
    short m1[3];
    uint who;
};

[[object]] void launches_1(object_data Payload1 &q [[payload]], uint t [[thread_index_in_threadgroup]], uint3 g [[threadgroup_position_in_grid]], constant uint *by [[buffer(0)]], mesh_grid_properties mg) {
    if (t == 0) for (uint i = 0; i < 3; i++) q.m2[0].i0[i] = short(4 + 1 * g.x + 0 * i);
    if (t == 1) q.who = g.x + by[0];
    for (uint i = t; i < 17; i += 2) q.m0[i] = ulong4(ulong(4 + 1 * g.x + 1 * i), ulong(1 + 1 * g.x + 0 * i), ulong(6 + 2 * g.x + 1 * i), ulong(4 + 1 * g.x + 0 * i));
    if (t == 0) for (uint i = 0; i < 3; i++) q.m1[i] = short(10 + 2 * g.x + 0 * i);
    if (t == 1) for (uint i = 0; i < 3; i++) q.m2[1].i0[i] = short(2 + 0 * g.x + 2 * i);
    if (t == 0) mg.set_threadgroups_per_grid(uint3(1, 1, 1));
}

struct Vertex1 {
    float4 pos [[position]];
    short2 v0 [[flat]];
    half v1 [[centroid_perspective]];
};

static void sets_1(mesh<Vertex1, void, 8, 4, topology::triangle> m, uint4 s, uint t, uint3 g, const object_data Payload1 &q) {
    if (t == 0) { m.set_indices(0, uchar4(0, 1, 2, 2)); m.set_indices(4, uchar4(1, 3, 4, 5)); m.set_indices(8, uchar4(6, 6, 5, 7)); }
    for (uint i = t; i < 8; i += 1) { uint v = i & 3, z = i / 4; Vertex1 o; o.pos = float4(-1.0f + 2.0f * float(((q.who * 1 + g.x) * 2 + z) + (v & 1)) / 4.0f, (v & 2) ? 1.0f : -1.0f, 0.5f, 1.0f); o.v0 = short2((s.w + z * 1 + 0) & 63, (s.z + z * 2 + 2) & 63); o.v1 = half((s.y + z * 3 + 4) & 63); m.set_vertex(i, o); }
    if (t == 0) m.set_primitive_count(4);
}

[[mesh]] void makes_1(mesh<Vertex1, void, 8, 4, topology::triangle> m, const object_data Payload1 &q [[payload]], constant uint *by [[buffer(0)]], uint3 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    uint4 s = 0;
    { short held = q.m1[by[1]]; s.z += uint(held); }
    { Payload1 held = q; s.x += uint(held.m2[1].i0[by[2]]); }
    s += g.x + by[0];
    sets_1(m, s, t, g, q);
}

struct Taken1 {
    float4 pos [[position]];
    short2 v0 [[flat]];
    half v1 [[centroid_perspective]];
};

fragment uint4 tells_1(Taken1 in [[stage_in]]) {
    return uint4(9, 7 * uint(in.v0.y), 5 * uint(rint(in.v1)), 8 * uint(in.v0.x));
}

struct Inner2_1 {
    short2 i0[2];
    int3 i1;
};

struct Payload2 {
    half4 m0[5];
    uint4 m3;
    long4 m2;
    float4 m5[3];
    Inner2_1 m1;
    uint who;
    char2 m4;
};

[[object]] void launches_2(constant uint *by [[buffer(0)]], uint3 g [[threadgroup_position_in_grid]], mesh_grid_properties mg, object_data Payload2 &q [[payload]], ushort t [[thread_index_in_threadgroup]]) {
    for (uint i = t; i < 2; i += 4) q.m1.i0[i] = short2(short(2 + 2 * g.x + 1 * i), short(5 + 0 * g.x + 1 * i));
    if (t == 2) { uint i = 0; q.m1.i1 = int3(int(1 + 0 * g.x + 2 * i), int(8 + 2 * g.x + 0 * i), int(1 + 2 * g.x + 2 * i)); }
    for (uint i = t; i < 3; i += 4) q.m5[i] = float4(float(7 + 2 * g.x + 2 * i), float(6 + 2 * g.x + 1 * i), float(1 + 0 * g.x + 1 * i), float(8 + 1 * g.x + 1 * i));
    if (t == 0) { uint i = 0; q.m3 = uint4(uint(9 + 1 * g.x + 1 * i), uint(7 + 0 * g.x + 0 * i), uint(10 + 1 * g.x + 0 * i), uint(5 + 0 * g.x + 0 * i)); }
    if (t == 1) { uint i = 0; q.m2 = long4(long(4 + 0 * g.x + 1 * i), long(3 + 2 * g.x + 0 * i), long(5 + 1 * g.x + 2 * i), long(5 + 2 * g.x + 1 * i)); }
    if (t == 2) { uint i = 0; q.m4 = char2(char(9 + 1 * g.x + 2 * i), char(11 + 0 * g.x + 0 * i)); }
    if (t == 3) for (uint i = 0; i < 5; i++) q.m0[i] = half4(half(8 + 0 * g.x + 1 * i), half(7 + 1 * g.x + 0 * i), half(6 + 1 * g.x + 0 * i), half(10 + 1 * g.x + 0 * i));
    if (t == 2) q.who = g.x + by[0];
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 1) { Payload2 held = q; held.m2.w = long(5); q = held; }
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 3) q.m3.y = uint(uint(q.m1.i1[by[2]]));
    if (t == 3) mg.set_threadgroups_per_grid(uint3(2, 1, 1));
}

struct Vertex2 {
    float4 pos [[position]];
    ushort2 v0 [[flat]];
    uint v1 [[flat]];
    uint2 v2 [[flat]];
    float4 v3 [[center_no_perspective]];
    int3 v4 [[flat]];
};

struct Primitive2 {
    int3 p0;
    short p1;
    float4 p2;
    int p3;
};

[[mesh]] void makes_2(constant uint *by [[buffer(0)]], ushort t [[thread_index_in_threadgroup]], mesh<Vertex2, Primitive2, 16, 8, topology::triangle> m, uint3 g [[threadgroup_position_in_grid]], const object_data Payload2 &q [[payload]]) {
    uint4 s = 0;
    s.z += 3 * uint(q.m3.y);
    if (uint(q.m1.i0[by[1]][by[1]]) > 6) s.z += 2 * uint(q.m4.x);
    for (uint i = 0; i < 3; i++) s.y += uint(rint(q.m5[i][by[0]]));
    { Payload2 held = q; s.z += uint(held.m1.i0[0].y); }
    if (uint(q.m1.i1.y) > 1) s.z += 2 * uint(q.m1.i0[by[1]].x);
    s.z += 1 * uint(q.m2.z);
    { half4 held = q.m0[by[0]]; s.x += uint(rint(held.y)); }
    for (uint i = 0; i < 5; i++) s.x += uint(rint(q.m0[i].y));
    s += g.x + by[0];
    for (uint i = t; i < 24; i += 1) { const uint order[6] = {0, 1, 2, 2, 1, 3}; m.set_index(i, uchar(i / 6 * 4 + order[i % 6])); }
    for (uint i = t; i < 8; i += 1) { uint z = i / 2; Primitive2 o; o.p1 = short((s.z + z * 2 + 3) & 63); o.p2 = float4((s.x + z * 2 + 5) & 63, (s.w + z * 1 + 5) & 63, (s.w + z * 2 + 8) & 63, (s.w + z * 1 + 4) & 63); o.p3 = int((s.x + z * 3 + 2) & 63); o.p0 = int3((s.x + z * 4 + 2) & 63, (s.z + z * 2 + 7) & 63, (s.w + z * 3 + 4) & 63); m.set_primitive(i, o); }
    for (uint i = t; i < 16; i += 1) { uint v = i & 3, z = i / 4; Vertex2 o; o.pos = float4(-1.0f + 2.0f * float(((q.who * 2 + g.x) * 4 + z) + (v & 1)) / 8.0f, (v & 2) ? 1.0f : -1.0f, 0.5f, 1.0f); o.v4 = int3((s.y + z * 1 + 7) & 63, (s.z + z * 1 + 0) & 63, (s.x + z * 2 + 0) & 63); o.v3 = float4((s.z + z * 2 + 6) & 63, (s.y + z * 2 + 0) & 63, (s.x + z * 4 + 2) & 63, (s.x + z * 4 + 4) & 63); o.v1 = uint((s.x + z * 2 + 1) & 63); o.v0 = ushort2((s.w + z * 2 + 7) & 63, (s.z + z * 3 + 7) & 63); o.v2 = uint2((s.x + z * 1 + 0) & 63, (s.w + z * 3 + 6) & 63); m.set_vertex(i, o); }
    if (t == 0) m.set_primitive_count(8);
}

struct Taken2 {
    Vertex2 v;
    Primitive2 p;
};

fragment uint4 tells_2(Taken2 in [[stage_in]]) {
    return uint4(8 * uint(in.v.v0.x) + 5 * uint(rint(in.v.v3.x)) + 7 * uint(rint(in.v.v3.y)) + 5 * uint(rint(in.v.v3.z)) + 5 * uint(in.v.v4.y) + 7 * uint(in.v.v4.z) + 3 * uint(in.p.p1) + 7 * uint(in.p.p3), 7 * uint(in.v.v0.y) + 4 * uint(in.p.p0.x) + 6 * uint(rint(in.p.p2.z)), 2 * uint(in.v.v2.x) + 6 * uint(in.v.v2.y) + 3 * uint(rint(in.v.v3.w)) + 7 * uint(in.v.v4.x) + 6 * uint(in.p.p0.y) + 3 * uint(rint(in.p.p2.y)), 1 * uint(in.v.v1) + 8 * uint(in.p.p0.z) + 1 * uint(rint(in.p.p2.x)) + 6 * uint(rint(in.p.p2.w)));
}

struct Inner3_0 {
    short4 i0[2];
};

struct Payload3 {
    Inner3_0 m0;
    uint who;
    int2 m2[5];
    short2 m1;
};

[[object]] void launches_3(constant uint *by [[buffer(0)]], uint3 g [[threadgroup_position_in_grid]], mesh_grid_properties mg, ushort t [[thread_index_in_threadgroup]], object_data Payload3 &q [[payload]]) {
    if (t == 4) q.who = g.x + by[0];
    if (t == 4) { { uint i = 0; q.m2[by[0]] = int2(int(11 + 1 * g.x + 1 * i), int(5 + 1 * g.x + 2 * i)); } { uint i = 1; q.m2[by[1]] = int2(int(11 + 1 * g.x + 1 * i), int(5 + 1 * g.x + 2 * i)); } { uint i = 2; q.m2[by[2]] = int2(int(11 + 1 * g.x + 1 * i), int(5 + 1 * g.x + 2 * i)); } { uint i = 3; q.m2[by[3]] = int2(int(11 + 1 * g.x + 1 * i), int(5 + 1 * g.x + 2 * i)); } { uint i = 4; q.m2[by[4]] = int2(int(11 + 1 * g.x + 1 * i), int(5 + 1 * g.x + 2 * i)); } }
    for (uint i = t; i < 2; i += 7) q.m0.i0[i] = short4(short(8 + 1 * g.x + 1 * i), short(8 + 1 * g.x + 2 * i), short(7 + 0 * g.x + 2 * i), short(1 + 0 * g.x + 0 * i));
    if (t == 6) { uint i = 0; q.m1 = short2(short(10 + 1 * g.x + 0 * i), short(10 + 2 * g.x + 1 * i)); }
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 5) q.m0.i0[by[0]].x = short(q.m0.i0[by[0]].x + short(3));
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 5) q.m1.x = short(q.m1.x + short(3));
    if (t == 4) mg.set_threadgroups_per_grid(uint3(2, 1, 1));
}

struct Vertex3 {
    float4 pos [[position]];
    half4 v0;
};

struct Primitive3 {
    short p0 [[flat]];
    ushort p1 [[flat]];
    int3 p2;
};

[[mesh]] void makes_3(uint3 g [[threadgroup_position_in_grid]], const object_data Payload3 &q [[payload]], constant uint *by [[buffer(0)]], ushort t [[thread_index_in_threadgroup]], mesh<Vertex3, Primitive3, 7, 2, topology::triangle> m) {
    uint4 s = 0;
    s.w += 1 * uint(q.m1.x);
    { int2 held = q.m2[(by[1] * 9) % 5]; s.z += uint(held.y); }
    s.w += 2 * uint(q.m1.x);
    for (uint i = 0; i < 2; i++) s.w += uint(q.m0.i0[i][by[0]]);
    s.z += 2 * uint(q.m1[by[1]]);
    s.x += 2 * uint(q.m1.x);
    s.z += 2 * uint(q.m2[(by[1] * 8) % 5].y);
    for (uint i = 0; i < 2; i++) s.w += uint(q.m0.i0[i].y);
    s += g.x + by[0];
    for (uint i = t; i < 2; i += 1) { uint z = i / 2; Primitive3 o; o.p0 = short((s.w + z * 3 + 0) & 63); o.p1 = ushort((s.x + z * 4 + 1) & 63); o.p2 = int3((s.z + z * 3 + 2) & 63, (s.w + z * 1 + 3) & 63, (s.x + z * 4 + 1) & 63); m.set_primitive(i, o); }
    for (uint i = t; i < 4; i += 1) { uint v = i & 3, z = i / 4; Vertex3 o; o.pos = float4(-1.0f + 2.0f * float(((q.who * 2 + g.x) * 1 + z) + (v & 1)) / 4.0f, (v & 2) ? 1.0f : -1.0f, 0.5f, 1.0f); o.v0 = half4((s.x + z * 3 + 2) & 63, (s.w + z * 1 + 6) & 63, (s.y + z * 1 + 1) & 63, (s.w + z * 1 + 8) & 63); m.set_vertex(i, o); }
    for (uint i = t; i < 6; i += 1) { const uint order[6] = {0, 1, 2, 2, 1, 3}; m.set_index(i, uchar(i / 6 * 4 + order[i % 6])); }
    if (t == 0) m.set_primitive_count(2);
}

struct Taken3 {
    Vertex3 v;
    Primitive3 p;
};

fragment uint4 tells_3(Taken3 in [[stage_in]]) {
    return uint4(6 * uint(in.p.p0) + 4 * uint(in.p.p2.y), 6 * uint(rint(in.v.v0.z)), 7 * uint(rint(in.v.v0.x)) + 8 * uint(rint(in.v.v0.y)) + 1 * uint(in.p.p1) + 5 * uint(in.p.p2.z), 2 * uint(rint(in.v.v0.w)) + 5 * uint(in.p.p2.x));
}

struct Payload4 {
    uint who;
    uint3 m3[17];
    float4 m5;
    short2 m2[3];
    ulong m1;
    int m0[9];
    int4 m4[17];
};

[[object]] void launches_4(uint t [[thread_index_in_threadgroup]], uint3 g [[threadgroup_position_in_grid]], object_data Payload4 &q [[payload]], constant uint *by [[buffer(0)]], mesh_grid_properties mg) {
    if (t == 0) { { uint i = 0; q.m4[by[0]] = int4(int(5 + 2 * g.x + 2 * i), int(9 + 1 * g.x + 0 * i), int(2 + 1 * g.x + 1 * i), int(3 + 0 * g.x + 1 * i)); } { uint i = 1; q.m4[by[1]] = int4(int(5 + 2 * g.x + 2 * i), int(9 + 1 * g.x + 0 * i), int(2 + 1 * g.x + 1 * i), int(3 + 0 * g.x + 1 * i)); } { uint i = 2; q.m4[by[2]] = int4(int(5 + 2 * g.x + 2 * i), int(9 + 1 * g.x + 0 * i), int(2 + 1 * g.x + 1 * i), int(3 + 0 * g.x + 1 * i)); } { uint i = 3; q.m4[by[3]] = int4(int(5 + 2 * g.x + 2 * i), int(9 + 1 * g.x + 0 * i), int(2 + 1 * g.x + 1 * i), int(3 + 0 * g.x + 1 * i)); } { uint i = 4; q.m4[by[4]] = int4(int(5 + 2 * g.x + 2 * i), int(9 + 1 * g.x + 0 * i), int(2 + 1 * g.x + 1 * i), int(3 + 0 * g.x + 1 * i)); } { uint i = 5; q.m4[by[5]] = int4(int(5 + 2 * g.x + 2 * i), int(9 + 1 * g.x + 0 * i), int(2 + 1 * g.x + 1 * i), int(3 + 0 * g.x + 1 * i)); } { uint i = 6; q.m4[by[6]] = int4(int(5 + 2 * g.x + 2 * i), int(9 + 1 * g.x + 0 * i), int(2 + 1 * g.x + 1 * i), int(3 + 0 * g.x + 1 * i)); } { uint i = 7; q.m4[by[7]] = int4(int(5 + 2 * g.x + 2 * i), int(9 + 1 * g.x + 0 * i), int(2 + 1 * g.x + 1 * i), int(3 + 0 * g.x + 1 * i)); } { uint i = 8; q.m4[by[8]] = int4(int(5 + 2 * g.x + 2 * i), int(9 + 1 * g.x + 0 * i), int(2 + 1 * g.x + 1 * i), int(3 + 0 * g.x + 1 * i)); } { uint i = 9; q.m4[by[9]] = int4(int(5 + 2 * g.x + 2 * i), int(9 + 1 * g.x + 0 * i), int(2 + 1 * g.x + 1 * i), int(3 + 0 * g.x + 1 * i)); } { uint i = 10; q.m4[by[10]] = int4(int(5 + 2 * g.x + 2 * i), int(9 + 1 * g.x + 0 * i), int(2 + 1 * g.x + 1 * i), int(3 + 0 * g.x + 1 * i)); } { uint i = 11; q.m4[by[11]] = int4(int(5 + 2 * g.x + 2 * i), int(9 + 1 * g.x + 0 * i), int(2 + 1 * g.x + 1 * i), int(3 + 0 * g.x + 1 * i)); } { uint i = 12; q.m4[by[12]] = int4(int(5 + 2 * g.x + 2 * i), int(9 + 1 * g.x + 0 * i), int(2 + 1 * g.x + 1 * i), int(3 + 0 * g.x + 1 * i)); } { uint i = 13; q.m4[by[13]] = int4(int(5 + 2 * g.x + 2 * i), int(9 + 1 * g.x + 0 * i), int(2 + 1 * g.x + 1 * i), int(3 + 0 * g.x + 1 * i)); } { uint i = 14; q.m4[by[14]] = int4(int(5 + 2 * g.x + 2 * i), int(9 + 1 * g.x + 0 * i), int(2 + 1 * g.x + 1 * i), int(3 + 0 * g.x + 1 * i)); } { uint i = 15; q.m4[by[15]] = int4(int(5 + 2 * g.x + 2 * i), int(9 + 1 * g.x + 0 * i), int(2 + 1 * g.x + 1 * i), int(3 + 0 * g.x + 1 * i)); } { uint i = 16; q.m4[by[16]] = int4(int(5 + 2 * g.x + 2 * i), int(9 + 1 * g.x + 0 * i), int(2 + 1 * g.x + 1 * i), int(3 + 0 * g.x + 1 * i)); } }
    if (t == 0) { uint i = 0; q.m5 = float4(float(11 + 2 * g.x + 0 * i), float(6 + 0 * g.x + 0 * i), float(2 + 1 * g.x + 1 * i), float(4 + 1 * g.x + 2 * i)); }
    for (uint i = t; i < 9; i += 1) q.m0[i] = int(2 + 0 * g.x + 0 * i);
    if (t == 0) q.who = g.x + by[0];
    if (t == 0) for (uint i = 0; i < 3; i++) q.m2[i] = short2(short(10 + 0 * g.x + 2 * i), short(2 + 0 * g.x + 2 * i));
    if (t == 0) for (uint i = 0; i < 17; i++) q.m3[i] = uint3(uint(7 + 1 * g.x + 0 * i), uint(1 + 1 * g.x + 2 * i), uint(4 + 0 * g.x + 2 * i));
    if (t == 0) { uint i = 0; q.m1 = ulong(4 + 0 * g.x + 2 * i); }
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 0) q.m2[(by[1] * 4) % 3].x = short(uint(rint(q.m5[by[1]])));
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 0) q.m4[(by[1] * 30) % 17].w = int(uint(q.m3[(by[1] * 24) % 17].y));
    if (t == 0) mg.set_threadgroups_per_grid(uint3(1, 1, 1));
}

struct Vertex4 {
    float4 pos [[position]];
    short v0 [[flat]];
    int4 v1 [[flat]];
};

struct Primitive4 {
    ushort2 p0 [[flat]];
};

[[mesh]] void makes_4(const object_data Payload4 &q [[payload]], constant uint *by [[buffer(0)]], uint t [[thread_index_in_threadgroup]], uint3 g [[threadgroup_position_in_grid]], mesh<Vertex4, Primitive4, 11, 5, topology::triangle> m) {
    uint4 s = 0;
    for (uint i = 0; i < 17; i++) s.z += uint(q.m3[i].y);
    { uint3 held = q.m3[by[4]]; s.y += uint(held[by[0]]); }
    s += g.x + by[0];
    for (uint i = t; i < 4; i += 2) { uint z = i / 2; Primitive4 o; o.p0 = ushort2((s.y + z * 3 + 8) & 63, (s.z + z * 3 + 7) & 63); m.set_primitive(i, o); }
    if (t == 0) m.set_primitive_count(4);
    for (uint i = t; i < 8; i += 2) { uint v = i & 3, z = i / 4; Vertex4 o; o.pos = float4(-1.0f + 2.0f * float(((q.who * 1 + g.x) * 2 + z) + (v & 1)) / 2.0f, (v & 2) ? 1.0f : -1.0f, 0.5f, 1.0f); o.v1 = int4((s.w + z * 4 + 4) & 63, (s.z + z * 4 + 6) & 63, (s.w + z * 1 + 1) & 63, (s.w + z * 1 + 0) & 63); o.v0 = short((s.x + z * 4 + 0) & 63); m.set_vertex(i, o); }
    for (uint i = t; i < 12; i += 2) { const uint order[6] = {0, 1, 2, 2, 1, 3}; m.set_index(i, uchar(i / 6 * 4 + order[i % 6])); }
}

struct Taken4 {
    Vertex4 v;
    Primitive4 p;
};

fragment uint4 tells_4(Taken4 in [[stage_in]]) {
    return uint4(7 * uint(in.v.v0) + 6 * uint(in.p.p0.x) + 3 * uint(in.p.p0.y), 3 * uint(in.v.v1.w), 5 * uint(in.v.v1.y) + 8 * uint(in.v.v1.z), 7 * uint(in.v.v1.x));
}

struct Payload5 {
    uchar2 m0;
    uint who;
    float3 m1[9];
    ushort m3[17];
    ushort3 m4[2];
    int3 m2;
};

[[object]] void launches_5(mesh_grid_properties mg, object_data Payload5 &q [[payload]], ushort t [[thread_index_in_threadgroup]], uint3 g [[threadgroup_position_in_grid]], constant uint *by [[buffer(0)]]) {
    if (t == 0) { { uint i = 0; q.m1[by[0]] = float3(float(1 + 2 * g.x + 0 * i), float(3 + 1 * g.x + 1 * i), float(11 + 2 * g.x + 1 * i)); } { uint i = 1; q.m1[by[1]] = float3(float(1 + 2 * g.x + 0 * i), float(3 + 1 * g.x + 1 * i), float(11 + 2 * g.x + 1 * i)); } { uint i = 2; q.m1[by[2]] = float3(float(1 + 2 * g.x + 0 * i), float(3 + 1 * g.x + 1 * i), float(11 + 2 * g.x + 1 * i)); } { uint i = 3; q.m1[by[3]] = float3(float(1 + 2 * g.x + 0 * i), float(3 + 1 * g.x + 1 * i), float(11 + 2 * g.x + 1 * i)); } { uint i = 4; q.m1[by[4]] = float3(float(1 + 2 * g.x + 0 * i), float(3 + 1 * g.x + 1 * i), float(11 + 2 * g.x + 1 * i)); } { uint i = 5; q.m1[by[5]] = float3(float(1 + 2 * g.x + 0 * i), float(3 + 1 * g.x + 1 * i), float(11 + 2 * g.x + 1 * i)); } { uint i = 6; q.m1[by[6]] = float3(float(1 + 2 * g.x + 0 * i), float(3 + 1 * g.x + 1 * i), float(11 + 2 * g.x + 1 * i)); } { uint i = 7; q.m1[by[7]] = float3(float(1 + 2 * g.x + 0 * i), float(3 + 1 * g.x + 1 * i), float(11 + 2 * g.x + 1 * i)); } { uint i = 8; q.m1[by[8]] = float3(float(1 + 2 * g.x + 0 * i), float(3 + 1 * g.x + 1 * i), float(11 + 2 * g.x + 1 * i)); } }
    if (t == 0) q.who = g.x + by[0];
    if (t == 0) { uint i = 0; q.m2 = int3(int(9 + 0 * g.x + 1 * i), int(1 + 1 * g.x + 1 * i), int(11 + 2 * g.x + 2 * i)); }
    if (t == 0) { uint i = 0; q.m0 = uchar2(uchar(10 + 1 * g.x + 1 * i), uchar(3 + 0 * g.x + 0 * i)); }
    if (t == 0) { { uint i = 0; q.m4[by[0]] = ushort3(ushort(7 + 0 * g.x + 2 * i), ushort(3 + 1 * g.x + 2 * i), ushort(4 + 0 * g.x + 2 * i)); } { uint i = 1; q.m4[by[1]] = ushort3(ushort(7 + 0 * g.x + 2 * i), ushort(3 + 1 * g.x + 2 * i), ushort(4 + 0 * g.x + 2 * i)); } }
    if (t == 0) { { uint i = 0; q.m3[by[0]] = ushort(9 + 2 * g.x + 1 * i); } { uint i = 1; q.m3[by[1]] = ushort(9 + 2 * g.x + 1 * i); } { uint i = 2; q.m3[by[2]] = ushort(9 + 2 * g.x + 1 * i); } { uint i = 3; q.m3[by[3]] = ushort(9 + 2 * g.x + 1 * i); } { uint i = 4; q.m3[by[4]] = ushort(9 + 2 * g.x + 1 * i); } { uint i = 5; q.m3[by[5]] = ushort(9 + 2 * g.x + 1 * i); } { uint i = 6; q.m3[by[6]] = ushort(9 + 2 * g.x + 1 * i); } { uint i = 7; q.m3[by[7]] = ushort(9 + 2 * g.x + 1 * i); } { uint i = 8; q.m3[by[8]] = ushort(9 + 2 * g.x + 1 * i); } { uint i = 9; q.m3[by[9]] = ushort(9 + 2 * g.x + 1 * i); } { uint i = 10; q.m3[by[10]] = ushort(9 + 2 * g.x + 1 * i); } { uint i = 11; q.m3[by[11]] = ushort(9 + 2 * g.x + 1 * i); } { uint i = 12; q.m3[by[12]] = ushort(9 + 2 * g.x + 1 * i); } { uint i = 13; q.m3[by[13]] = ushort(9 + 2 * g.x + 1 * i); } { uint i = 14; q.m3[by[14]] = ushort(9 + 2 * g.x + 1 * i); } { uint i = 15; q.m3[by[15]] = ushort(9 + 2 * g.x + 1 * i); } { uint i = 16; q.m3[by[16]] = ushort(9 + 2 * g.x + 1 * i); } }
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 0) { ushort3 held = q.m4[(by[1] * 2) % 2]; held[by[2]] = ushort(5); q.m4[(by[1] * 2) % 2] = held; }
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 1) q.m0[by[1]] = uchar(q.m0[by[1]] + uchar(3));
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 0) { Payload5 held = q; held.m1[by[0]].x = float(5); q = held; }
    if (t == 1) mg.set_threadgroups_per_grid(uint3(1, 1, 1));
}

struct Vertex5 {
    float4 pos [[position]];
    uint3 v0 [[flat]];
    uint2 v1 [[flat]];
    half2 v2 [[flat]];
    half4 v3 [[flat]];
    int2 v4 [[flat]];
};

struct Primitive5 {
    int4 p0 [[flat]];
    half p1;
    half p2;
    short4 p3 [[flat]];
};

[[mesh]] void makes_5(ushort t [[thread_index_in_threadgroup]], constant uint *by [[buffer(0)]], mesh<Vertex5, Primitive5, 16, 8, topology::triangle> m, const object_data Payload5 &q [[payload]], uint3 g [[threadgroup_position_in_grid]]) {
    uint4 s = 0;
    if (uint(q.m0[by[0]]) > 6) s.y += 1 * uint(q.m0[by[0]]);
    if (uint(q.m3[9]) > 5) s.y += 3 * uint(q.m4[0][by[2]]);
    for (uint i = 0; i < 9; i++) s.y += uint(rint(q.m1[i][by[2]]));
    { ushort3 held = q.m4[(by[1] * 2) % 2]; s.x += uint(held.z); }
    s.x += 2 * uint(rint(q.m1[1][by[2]]));
    s.x += 3 * uint(q.m3[(by[1] * 25) % 17]);
    s.w += 3 * uint(q.m4[1].x);
    for (uint i = 0; i < 2; i++) s.w += uint(q.m4[i][by[0]]);
    s += g.x + by[0];
    for (uint i = t; i < 16; i += 2) { uint v = i & 3, z = i / 4; Vertex5 o; o.pos = float4(-1.0f + 2.0f * float(((q.who * 1 + g.x) * 4 + z) + (v & 1)) / 8.0f, (v & 2) ? 1.0f : -1.0f, 0.5f, 1.0f); o.v2 = half2((s.z + z * 2 + 3) & 63, (s.z + z * 1 + 5) & 63); o.v1 = uint2((s.w + z * 2 + 2) & 63, (s.y + z * 4 + 8) & 63); o.v4 = int2((s.w + z * 3 + 6) & 63, (s.z + z * 3 + 7) & 63); o.v3 = half4((s.x + z * 4 + 0) & 63, (s.y + z * 2 + 4) & 63, (s.w + z * 1 + 8) & 63, (s.x + z * 4 + 1) & 63); o.v0 = uint3((s.y + z * 4 + 8) & 63, (s.z + z * 2 + 1) & 63, (s.x + z * 1 + 6) & 63); m.set_vertex(i, o); }
    if (t == 1) { m.set_index(0, uchar(0)); m.set_index(1, uchar(1)); m.set_index(2, uchar(2)); m.set_index(3, uchar(2)); m.set_index(4, uchar(1)); m.set_index(5, uchar(3)); m.set_index(6, uchar(4)); m.set_index(7, uchar(5)); m.set_index(8, uchar(6)); m.set_index(9, uchar(6)); m.set_index(10, uchar(5)); m.set_index(11, uchar(7)); m.set_index(12, uchar(8)); m.set_index(13, uchar(9)); m.set_index(14, uchar(10)); m.set_index(15, uchar(10)); m.set_index(16, uchar(9)); m.set_index(17, uchar(11)); m.set_index(18, uchar(12)); m.set_index(19, uchar(13)); m.set_index(20, uchar(14)); m.set_index(21, uchar(14)); m.set_index(22, uchar(13)); m.set_index(23, uchar(15)); }
    if (t == 1) m.set_primitive_count(8);
    for (uint i = t; i < 8; i += 2) { uint z = i / 2; Primitive5 o; o.p3 = short4((s.w + z * 1 + 8) & 63, (s.w + z * 3 + 8) & 63, (s.x + z * 2 + 5) & 63, (s.z + z * 2 + 2) & 63); o.p0 = int4((s.y + z * 3 + 1) & 63, (s.z + z * 4 + 6) & 63, (s.x + z * 1 + 0) & 63, (s.x + z * 1 + 5) & 63); o.p2 = half((s.x + z * 3 + 1) & 63); o.p1 = half((s.z + z * 3 + 8) & 63); m.set_primitive(i, o); }
}

struct Taken5 {
    float4 pos [[position]];
    int4 p0 [[flat]];
    half p2;
    half p1;
    half2 v2 [[flat]];
    uint2 v1 [[flat]];
    uint3 v0 [[flat]];
    half4 v3 [[flat]];
    int2 v4 [[flat]];
};

fragment uint4 tells_5(Taken5 in [[stage_in]]) {
    return uint4(5 * uint(in.p0.y) + 6 * uint(rint(in.p2)) + 1 * uint(in.v1.x) + 3 * uint(rint(in.v3.x)) + 5 * uint(rint(in.v3.y)) + 6 * uint(rint(in.v3.w)), 4 * uint(in.p0.x) + 1 * uint(rint(in.v2.x)) + 1 * uint(in.v0.x) + 4 * uint(in.v0.z), 4 * uint(in.p0.w) + 5 * uint(rint(in.p1)) + 7 * uint(in.v1.y) + 4 * uint(in.v4.y), 1 * uint(in.p0.z) + 6 * uint(rint(in.v2.y)) + 3 * uint(in.v0.y) + 4 * uint(rint(in.v3.z)) + 6 * uint(in.v4.x));
}

struct Vertex6 {
    float4 pos [[position]];
    float v0 [[center_perspective]];
    float v1 [[flat]];
    short v2 [[flat]];
    float4 v3;
    float4 v4 [[center_perspective]];
};

[[mesh]] void makes_6(ushort t [[thread_index_in_threadgroup]], constant uint *by [[buffer(0)]], uint3 g [[threadgroup_position_in_grid]], mesh<Vertex6, void, 4, 2, topology::triangle> m) {
    uint4 s = 0;
    s += g.x + by[0];
    if (t == 1) m.set_primitive_count(2);
    for (uint i = t; i < 4; i += 2) { uint v = i & 3, z = i / 4; Vertex6 o; o.pos = float4(-1.0f + 2.0f * float(((0 * 2 + g.x) * 1 + z) + (v & 1)) / 2.0f, (v & 2) ? 1.0f : -1.0f, 0.5f, 1.0f); o.v4 = float4((s.w + z * 2 + 4) & 63, (s.z + z * 4 + 8) & 63, (s.z + z * 3 + 4) & 63, (s.x + z * 1 + 7) & 63); o.v1 = float((s.y + z * 3 + 6) & 63); o.v0 = float((s.x + z * 2 + 2) & 63); o.v2 = short((s.w + z * 3 + 0) & 63); o.v3 = float4((s.w + z * 1 + 1) & 63, (s.w + z * 3 + 5) & 63, (s.x + z * 4 + 3) & 63, (s.w + z * 4 + 7) & 63); m.set_vertex(i, o); }
    for (uint i = t; i < 6; i += 2) { const uint order[6] = {0, 1, 2, 2, 1, 3}; m.set_index(i, uchar(i / 6 * 4 + order[i % 6])); }
}

struct Taken6 {
    Vertex6 v;
};

fragment uint4 tells_6(Taken6 in [[stage_in]]) {
    return uint4(5 * uint(rint(in.v.v0)) + 5 * uint(rint(in.v.v1)) + 3 * uint(rint(in.v.v4.x)) + 3 * uint(rint(in.v.v4.w)), 2 * uint(rint(in.v.v3.z)), 6 * uint(rint(in.v.v3.x)) + 1 * uint(rint(in.v.v3.y)) + 2 * uint(rint(in.v.v3.w)) + 7 * uint(rint(in.v.v4.y)) + 4 * uint(rint(in.v.v4.z)), 1 * uint(in.v.v2));
}

struct Payload7 {
    packed_short4 m4[3];
    long4 m0[3];
    uint who;
    char m2[2];
    char4 m1;
    long3 m6;
    packed_int3 m5[9];
    uint3 m3;
};

[[object]] void launches_7(object_data Payload7 &q [[payload]], uint3 g [[threadgroup_position_in_grid]], mesh_grid_properties mg, constant uint *by [[buffer(0)]], ushort t [[thread_index_in_threadgroup]]) {
    if (t == 3) { uint i = 0; q.m3 = uint3(uint(1 + 0 * g.x + 0 * i), uint(9 + 1 * g.x + 1 * i), uint(1 + 2 * g.x + 0 * i)); }
    if (t == 4) for (uint i = 0; i < 3; i++) q.m4[i] = packed_short4(short(4 + 1 * g.x + 1 * i), short(10 + 2 * g.x + 2 * i), short(5 + 0 * g.x + 0 * i), short(4 + 1 * g.x + 0 * i));
    for (uint i = t; i < 9; i += 7) q.m5[i] = packed_int3(int(8 + 0 * g.x + 1 * i), int(6 + 1 * g.x + 0 * i), int(1 + 2 * g.x + 0 * i));
    if (t == 0) { { uint i = 0; q.m2[by[0]] = char(7 + 2 * g.x + 2 * i); } { uint i = 1; q.m2[by[1]] = char(7 + 2 * g.x + 2 * i); } }
    for (uint i = t; i < 3; i += 7) q.m0[i] = long4(long(2 + 2 * g.x + 1 * i), long(2 + 2 * g.x + 0 * i), long(10 + 2 * g.x + 2 * i), long(5 + 1 * g.x + 1 * i));
    if (t == 1) { uint i = 0; q.m6 = long3(long(2 + 0 * g.x + 0 * i), long(4 + 0 * g.x + 1 * i), long(2 + 0 * g.x + 1 * i)); }
    if (t == 0) { uint i = 0; q.m1 = char4(char(1 + 0 * g.x + 2 * i), char(9 + 2 * g.x + 2 * i), char(3 + 0 * g.x + 1 * i), char(1 + 0 * g.x + 0 * i)); }
    if (t == 0) q.who = g.x + by[0];
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 0) q.m6.x = long(uint(q.m5[1].x));
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 5) { long4 held = q.m0[(by[1] * 4) % 3]; held.y = long(5); q.m0[(by[1] * 4) % 3] = held; }
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 5) q.m1[by[2]] = char(q.m1[by[2]] + char(3));
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 6) q.m0[by[0]].w = long(uint(q.m2[0]));
    if (t == 2) mg.set_threadgroups_per_grid(uint3(2, 1, 1));
}

struct Vertex7 {
    float4 pos [[position]];
    int2 v0 [[flat]];
    uint4 v1 [[flat]];
};

struct Primitive7 {
    int4 p0;
    short p1;
};

[[mesh]] void makes_7(uint t [[thread_index_in_threadgroup]], const object_data Payload7 &q [[payload]], uint3 g [[threadgroup_position_in_grid]], constant uint *by [[buffer(0)]], mesh<Vertex7, Primitive7, 8, 5, topology::triangle> m) {
    uint4 s = 0;
    s.x += 3 * uint(q.m2[by[0]]);
    s.x += 2 * uint(q.m2[0]);
    s.w += 3 * uint(q.m0[by[2]].y);
    s.z += 3 * uint(q.m3.x);
    s += g.x + by[0];
    if (t == 1) { m.set_index(0, uchar(0)); m.set_index(1, uchar(1)); m.set_index(2, uchar(2)); m.set_index(3, uchar(2)); m.set_index(4, uchar(1)); m.set_index(5, uchar(3)); m.set_index(6, uchar(4)); m.set_index(7, uchar(5)); m.set_index(8, uchar(6)); m.set_index(9, uchar(6)); m.set_index(10, uchar(5)); m.set_index(11, uchar(7)); }
    if (t == 0) m.set_primitive_count(4);
    for (uint i = t; i < 8; i += 2) { uint v = i & 3, z = i / 4; Vertex7 o; o.pos = float4(-1.0f + 2.0f * float(((q.who * 2 + g.x) * 2 + z) + (v & 1)) / 8.0f, (v & 2) ? 1.0f : -1.0f, 0.5f, 1.0f); o.v0 = int2((s.w + z * 2 + 5) & 63, (s.x + z * 2 + 4) & 63); o.v1 = uint4((s.x + z * 2 + 1) & 63, (s.y + z * 2 + 5) & 63, (s.z + z * 2 + 2) & 63, (s.y + z * 1 + 4) & 63); m.set_vertex(i, o); }
    for (uint i = t; i < 4; i += 2) { uint z = i / 2; Primitive7 o; o.p1 = short((s.y + z * 4 + 5) & 63); o.p0 = int4((s.y + z * 3 + 3) & 63, (s.w + z * 1 + 4) & 63, (s.y + z * 2 + 2) & 63, (s.y + z * 2 + 0) & 63); m.set_primitive(i, o); }
}

struct Taken7 {
    float4 pos [[position]];
    uint4 v1 [[flat]];
    short p1 [[flat]];
    int2 v0 [[flat]];
};

fragment uint4 tells_7(Taken7 in [[stage_in]]) {
    return uint4(1 * uint(in.v1.y), 9, 8 * uint(in.v1.x) + 8 * uint(in.v1.z) + 3 * uint(in.v1.w) + 5 * uint(in.v0.x) + 2 * uint(in.v0.y), 2 * uint(in.p1));
}

struct Inner8_1 {
    uint2 i0[2];
    short3 i1;
};

struct Payload8 {
    packed_short3 m2[2];
    ulong3 m3[3];
    uint who;
    Inner8_1 m1;
    packed_half4 m0[5];
};

[[object]] void launches_8(uint t [[thread_index_in_threadgroup]], mesh_grid_properties mg, constant uint *by [[buffer(0)]], uint3 g [[threadgroup_position_in_grid]], object_data Payload8 &q [[payload]]) {
    for (uint i = t; i < 2; i += 1) q.m1.i0[i] = uint2(uint(2 + 2 * g.x + 0 * i), uint(1 + 2 * g.x + 2 * i));
    if (t == 0) { uint i = 0; q.m1.i1 = short3(short(8 + 2 * g.x + 1 * i), short(9 + 0 * g.x + 2 * i), short(8 + 1 * g.x + 0 * i)); }
    if (t == 0) for (uint i = 0; i < 5; i++) q.m0[i] = packed_half4(half(2 + 1 * g.x + 1 * i), half(9 + 2 * g.x + 2 * i), half(4 + 1 * g.x + 1 * i), half(3 + 1 * g.x + 2 * i));
    if (t == 0) q.who = g.x + by[0];
    if (t == 0) for (uint i = 0; i < 2; i++) q.m2[i] = packed_short3(short(3 + 2 * g.x + 2 * i), short(6 + 0 * g.x + 2 * i), short(6 + 1 * g.x + 1 * i));
    for (uint i = t; i < 3; i += 1) q.m3[i] = ulong3(ulong(2 + 1 * g.x + 1 * i), ulong(4 + 0 * g.x + 0 * i), ulong(8 + 0 * g.x + 1 * i));
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 0) q.m1.i0[by[1]].x = uint(uint(rint(q.m0[2].z)));
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 0) q.m3[1].z = ulong(q.m3[1].z + ulong(2));
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 0) q.m3[2].y = ulong(uint(q.m1.i1.z));
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 0) q.m2[(by[1] * 2) % 2].z = short(q.m2[(by[1] * 2) % 2].z + short(1));
    if (t == 0) mg.set_threadgroups_per_grid(uint3(1, 1, 1));
}

struct Vertex8 {
    float4 pos [[position]];
    half3 v0 [[flat]];
    short v1 [[flat]];
    short3 v2 [[flat]];
};

static void sets_8(mesh<Vertex8, void, 16, 8, topology::triangle> m, uint4 s, uint t, uint3 g, const object_data Payload8 &q) {
    if (t == 3) { m.set_index(0, uchar(0)); m.set_index(1, uchar(1)); m.set_index(2, uchar(2)); m.set_index(3, uchar(2)); m.set_index(4, uchar(1)); m.set_index(5, uchar(3)); m.set_index(6, uchar(4)); m.set_index(7, uchar(5)); m.set_index(8, uchar(6)); m.set_index(9, uchar(6)); m.set_index(10, uchar(5)); m.set_index(11, uchar(7)); m.set_index(12, uchar(8)); m.set_index(13, uchar(9)); m.set_index(14, uchar(10)); m.set_index(15, uchar(10)); m.set_index(16, uchar(9)); m.set_index(17, uchar(11)); m.set_index(18, uchar(12)); m.set_index(19, uchar(13)); m.set_index(20, uchar(14)); m.set_index(21, uchar(14)); m.set_index(22, uchar(13)); m.set_index(23, uchar(15)); }
    for (uint i = t; i < 16; i += 4) { uint v = i & 3, z = i / 4; Vertex8 o; o.pos = float4(-1.0f + 2.0f * float(((q.who * 1 + g.x) * 4 + z) + (v & 1)) / 4.0f, (v & 2) ? 1.0f : -1.0f, 0.5f, 1.0f); o.v0 = half3((s.w + z * 4 + 4) & 63, (s.z + z * 4 + 5) & 63, (s.z + z * 2 + 1) & 63); o.v1 = short((s.w + z * 2 + 7) & 63); o.v2 = short3((s.y + z * 4 + 1) & 63, (s.x + z * 3 + 5) & 63, (s.w + z * 3 + 5) & 63); m.set_vertex(i, o); }
    if (t == 3) m.set_primitive_count(8);
}

[[mesh]] void makes_8(uint3 g [[threadgroup_position_in_grid]], constant uint *by [[buffer(0)]], mesh<Vertex8, void, 16, 8, topology::triangle> m, uint t [[thread_index_in_threadgroup]], const object_data Payload8 &q [[payload]]) {
    uint4 s = 0;
    { packed_half4 held = q.m0[(by[1] * 5) % 5]; s.z += uint(rint(held.x)); }
    for (uint i = 0; i < 3; i++) s.w += uint(q.m3[i][by[2]]);
    s.y += 2 * uint(q.m1.i0[0].x);
    s.w += 1 * uint(q.m1.i1[by[2]]);
    s += g.x + by[0];
    sets_8(m, s, t, g, q);
}

struct Taken8 {
    float4 pos [[position]];
    half3 v0 [[flat]];
    short v1 [[flat]];
};

fragment uint4 tells_8(Taken8 in [[stage_in]]) {
    return uint4(9, 9, 6 * uint(rint(in.v0.x)) + 4 * uint(rint(in.v0.z)) + 7 * uint(in.v1), 4 * uint(rint(in.v0.y)));
}

struct Inner9_2 {
    half3 i0;
    long i1;
};

struct Payload9 {
    float2x2 m4[17];
    Inner9_2 m2;
    packed_int3 m5[5];
    half3x2 m1[3];
    uint who;
    int m0[5];
    ushort4 m3[3];
};

[[object]] void launches_9(ushort t [[thread_index_in_threadgroup]], uint3 g [[threadgroup_position_in_grid]], mesh_grid_properties mg, constant uint *by [[buffer(0)]], object_data Payload9 &q [[payload]]) {
    if (t == 1) for (uint i = 0; i < 3; i++) q.m3[i] = ushort4(ushort(2 + 1 * g.x + 2 * i), ushort(10 + 2 * g.x + 2 * i), ushort(11 + 1 * g.x + 2 * i), ushort(5 + 0 * g.x + 1 * i));
    for (uint i = t; i < 5; i += 2) q.m0[i] = int(4 + 2 * g.x + 1 * i);
    if (t == 1) for (uint i = 0; i < 17; i++) q.m4[i] = float2x2(float2(float(7 + 1 * g.x + 1 * i), float(6 + 2 * g.x + 0 * i)), float2(float(4 + 0 * g.x + 0 * i), float(4 + 0 * g.x + 0 * i)));
    if (t == 1) { uint i = 0; q.m2.i1 = long(2 + 0 * g.x + 0 * i); }
    if (t == 1) q.who = g.x + by[0];
    if (t == 1) for (uint i = 0; i < 3; i++) q.m1[i] = half3x2(half2(half(1 + 2 * g.x + 0 * i), half(3 + 2 * g.x + 1 * i)), half2(half(10 + 0 * g.x + 0 * i), half(6 + 2 * g.x + 0 * i)), half2(half(5 + 2 * g.x + 1 * i), half(2 + 1 * g.x + 1 * i)));
    if (t == 1) for (uint i = 0; i < 5; i++) q.m5[i] = packed_int3(int(8 + 2 * g.x + 1 * i), int(10 + 0 * g.x + 0 * i), int(3 + 2 * g.x + 0 * i));
    if (t == 0) { uint i = 0; q.m2.i0 = half3(half(4 + 2 * g.x + 0 * i), half(4 + 2 * g.x + 0 * i), half(5 + 0 * g.x + 1 * i)); }
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 1) q.m3[2].z = ushort(q.m3[2].z + ushort(1));
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 1) { Payload9 held = q; held.m5[2].x = int(5); q = held; }
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 1) q.m5[3][by[2]] = int(q.m5[3][by[2]] + int(1));
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 1) q.m3[(by[1] * 4) % 3].w = ushort(q.m3[(by[1] * 4) % 3].w + ushort(1));
    if (t == 0) mg.set_threadgroups_per_grid(uint3(1, 1, 1));
}

struct Vertex9 {
    float4 pos [[position]];
    float4 v0 [[center_no_perspective]];
};

struct Primitive9 {
    float2 p0 [[flat]];
    float4 p1 [[flat]];
};

[[mesh]] void makes_9(const object_data Payload9 &q [[payload]], ushort t [[thread_index_in_threadgroup]], uint3 g [[threadgroup_position_in_grid]], constant uint *by [[buffer(0)]], mesh<Vertex9, Primitive9, 7, 3, topology::triangle> m) {
    uint4 s = 0;
    { Payload9 held = q; s.x += uint(held.m2.i1); }
    s.z += 3 * uint(rint(q.m4[by[14]][1][by[1]]));
    s += g.x + by[0];
    if (t == 2) { m.set_index(0, uchar(0)); m.set_index(1, uchar(1)); m.set_index(2, uchar(2)); m.set_index(3, uchar(2)); m.set_index(4, uchar(1)); m.set_index(5, uchar(3)); }
    for (uint i = t; i < 2; i += 4) { uint z = i / 2; Primitive9 o; o.p0 = float2((s.y + z * 1 + 8) & 63, (s.y + z * 4 + 0) & 63); o.p1 = float4((s.w + z * 4 + 5) & 63, (s.z + z * 2 + 0) & 63, (s.y + z * 3 + 1) & 63, (s.w + z * 3 + 0) & 63); m.set_primitive(i, o); }
    for (uint i = t; i < 4; i += 4) { uint v = i & 3, z = i / 4; Vertex9 o; o.pos = float4(-1.0f + 2.0f * float(((q.who * 1 + g.x) * 1 + z) + (v & 1)) / 2.0f, (v & 2) ? 1.0f : -1.0f, 0.5f, 1.0f); o.v0 = float4((s.w + z * 4 + 7) & 63, (s.y + z * 3 + 0) & 63, (s.x + z * 2 + 7) & 63, (s.x + z * 3 + 4) & 63); m.set_vertex(i, o); }
    if (t == 0) m.set_primitive_count(2);
}

struct Taken9 {
    float4 pos [[position]];
    float2 p0 [[flat]];
    float4 p1 [[flat]];
    float4 v0 [[center_no_perspective]];
};

fragment uint4 tells_9(Taken9 in [[stage_in]]) {
    return uint4(5 * uint(rint(in.p0.x)) + 5 * uint(rint(in.v0.y)) + 1 * uint(rint(in.v0.z)), 3 * uint(rint(in.p0.y)) + 4 * uint(rint(in.p1.x)) + 2 * uint(rint(in.p1.y)), 7 * uint(rint(in.p1.z)) + 3 * uint(rint(in.p1.w)) + 4 * uint(rint(in.v0.x)), 5 * uint(rint(in.v0.w)));
}

struct Inner10_4 {
    ulong i0[2];
    short i1[3];
    float3 i2;
};

struct Inner10_5 {
    half2 i0[3];
    uint4 i1;
    uint3 i2;
};

struct Payload10 {
    uint m3[9];
    ushort4 m1;
    ulong4 m6[9];
    Inner10_5 m5[2];
    float4x3 m0[9];
    uint m2[17];
    Inner10_4 m4[3];
    uint who;
};

[[object]] void launches_10(constant uint *by [[buffer(0)]], uint t [[thread_index_in_threadgroup]], object_data Payload10 &q [[payload]], uint3 g [[threadgroup_position_in_grid]], mesh_grid_properties mg) {
    if (t == 0) { { uint i = 0; q.m4[2].i0[by[0]] = ulong(3 + 0 * g.x + 2 * i); } { uint i = 1; q.m4[2].i0[by[1]] = ulong(3 + 0 * g.x + 2 * i); } }
    if (t == 3) for (uint i = 0; i < 9; i++) q.m6[i] = ulong4(ulong(6 + 2 * g.x + 0 * i), ulong(9 + 2 * g.x + 1 * i), ulong(4 + 1 * g.x + 0 * i), ulong(9 + 1 * g.x + 1 * i));
    for (uint i = t; i < 3; i += 4) q.m4[0].i1[i] = short(6 + 1 * g.x + 0 * i);
    if (t == 0) { uint i = 0; q.m1 = ushort4(ushort(8 + 2 * g.x + 2 * i), ushort(3 + 2 * g.x + 1 * i), ushort(8 + 0 * g.x + 2 * i), ushort(1 + 1 * g.x + 0 * i)); }
    if (t == 0) for (uint i = 0; i < 3; i++) q.m4[2].i1[i] = short(6 + 1 * g.x + 2 * i);
    for (uint i = t; i < 3; i += 4) q.m5[0].i0[i] = half2(half(6 + 0 * g.x + 0 * i), half(2 + 0 * g.x + 0 * i));
    for (uint i = t; i < 2; i += 4) q.m4[0].i0[i] = ulong(2 + 0 * g.x + 0 * i);
    if (t == 0) { { uint i = 0; q.m0[by[0]] = float4x3(float3(float(5 + 1 * g.x + 2 * i), float(7 + 2 * g.x + 0 * i), float(4 + 2 * g.x + 1 * i)), float3(float(8 + 2 * g.x + 1 * i), float(5 + 2 * g.x + 0 * i), float(6 + 0 * g.x + 2 * i)), float3(float(9 + 1 * g.x + 2 * i), float(11 + 0 * g.x + 2 * i), float(11 + 2 * g.x + 0 * i)), float3(float(6 + 1 * g.x + 1 * i), float(2 + 1 * g.x + 0 * i), float(2 + 1 * g.x + 2 * i))); } { uint i = 1; q.m0[by[1]] = float4x3(float3(float(5 + 1 * g.x + 2 * i), float(7 + 2 * g.x + 0 * i), float(4 + 2 * g.x + 1 * i)), float3(float(8 + 2 * g.x + 1 * i), float(5 + 2 * g.x + 0 * i), float(6 + 0 * g.x + 2 * i)), float3(float(9 + 1 * g.x + 2 * i), float(11 + 0 * g.x + 2 * i), float(11 + 2 * g.x + 0 * i)), float3(float(6 + 1 * g.x + 1 * i), float(2 + 1 * g.x + 0 * i), float(2 + 1 * g.x + 2 * i))); } { uint i = 2; q.m0[by[2]] = float4x3(float3(float(5 + 1 * g.x + 2 * i), float(7 + 2 * g.x + 0 * i), float(4 + 2 * g.x + 1 * i)), float3(float(8 + 2 * g.x + 1 * i), float(5 + 2 * g.x + 0 * i), float(6 + 0 * g.x + 2 * i)), float3(float(9 + 1 * g.x + 2 * i), float(11 + 0 * g.x + 2 * i), float(11 + 2 * g.x + 0 * i)), float3(float(6 + 1 * g.x + 1 * i), float(2 + 1 * g.x + 0 * i), float(2 + 1 * g.x + 2 * i))); } { uint i = 3; q.m0[by[3]] = float4x3(float3(float(5 + 1 * g.x + 2 * i), float(7 + 2 * g.x + 0 * i), float(4 + 2 * g.x + 1 * i)), float3(float(8 + 2 * g.x + 1 * i), float(5 + 2 * g.x + 0 * i), float(6 + 0 * g.x + 2 * i)), float3(float(9 + 1 * g.x + 2 * i), float(11 + 0 * g.x + 2 * i), float(11 + 2 * g.x + 0 * i)), float3(float(6 + 1 * g.x + 1 * i), float(2 + 1 * g.x + 0 * i), float(2 + 1 * g.x + 2 * i))); } { uint i = 4; q.m0[by[4]] = float4x3(float3(float(5 + 1 * g.x + 2 * i), float(7 + 2 * g.x + 0 * i), float(4 + 2 * g.x + 1 * i)), float3(float(8 + 2 * g.x + 1 * i), float(5 + 2 * g.x + 0 * i), float(6 + 0 * g.x + 2 * i)), float3(float(9 + 1 * g.x + 2 * i), float(11 + 0 * g.x + 2 * i), float(11 + 2 * g.x + 0 * i)), float3(float(6 + 1 * g.x + 1 * i), float(2 + 1 * g.x + 0 * i), float(2 + 1 * g.x + 2 * i))); } { uint i = 5; q.m0[by[5]] = float4x3(float3(float(5 + 1 * g.x + 2 * i), float(7 + 2 * g.x + 0 * i), float(4 + 2 * g.x + 1 * i)), float3(float(8 + 2 * g.x + 1 * i), float(5 + 2 * g.x + 0 * i), float(6 + 0 * g.x + 2 * i)), float3(float(9 + 1 * g.x + 2 * i), float(11 + 0 * g.x + 2 * i), float(11 + 2 * g.x + 0 * i)), float3(float(6 + 1 * g.x + 1 * i), float(2 + 1 * g.x + 0 * i), float(2 + 1 * g.x + 2 * i))); } { uint i = 6; q.m0[by[6]] = float4x3(float3(float(5 + 1 * g.x + 2 * i), float(7 + 2 * g.x + 0 * i), float(4 + 2 * g.x + 1 * i)), float3(float(8 + 2 * g.x + 1 * i), float(5 + 2 * g.x + 0 * i), float(6 + 0 * g.x + 2 * i)), float3(float(9 + 1 * g.x + 2 * i), float(11 + 0 * g.x + 2 * i), float(11 + 2 * g.x + 0 * i)), float3(float(6 + 1 * g.x + 1 * i), float(2 + 1 * g.x + 0 * i), float(2 + 1 * g.x + 2 * i))); } { uint i = 7; q.m0[by[7]] = float4x3(float3(float(5 + 1 * g.x + 2 * i), float(7 + 2 * g.x + 0 * i), float(4 + 2 * g.x + 1 * i)), float3(float(8 + 2 * g.x + 1 * i), float(5 + 2 * g.x + 0 * i), float(6 + 0 * g.x + 2 * i)), float3(float(9 + 1 * g.x + 2 * i), float(11 + 0 * g.x + 2 * i), float(11 + 2 * g.x + 0 * i)), float3(float(6 + 1 * g.x + 1 * i), float(2 + 1 * g.x + 0 * i), float(2 + 1 * g.x + 2 * i))); } { uint i = 8; q.m0[by[8]] = float4x3(float3(float(5 + 1 * g.x + 2 * i), float(7 + 2 * g.x + 0 * i), float(4 + 2 * g.x + 1 * i)), float3(float(8 + 2 * g.x + 1 * i), float(5 + 2 * g.x + 0 * i), float(6 + 0 * g.x + 2 * i)), float3(float(9 + 1 * g.x + 2 * i), float(11 + 0 * g.x + 2 * i), float(11 + 2 * g.x + 0 * i)), float3(float(6 + 1 * g.x + 1 * i), float(2 + 1 * g.x + 0 * i), float(2 + 1 * g.x + 2 * i))); } }
    if (t == 0) for (uint i = 0; i < 9; i++) q.m3[i] = uint(5 + 2 * g.x + 0 * i);
    if (t == 1) { uint i = 0; q.m5[1].i2 = uint3(uint(9 + 0 * g.x + 1 * i), uint(3 + 2 * g.x + 0 * i), uint(4 + 0 * g.x + 0 * i)); }
    if (t == 1) { uint i = 0; q.m4[0].i2 = float3(float(10 + 1 * g.x + 1 * i), float(3 + 2 * g.x + 1 * i), float(9 + 0 * g.x + 1 * i)); }
    if (t == 1) { uint i = 0; q.m4[1].i2 = float3(float(11 + 1 * g.x + 1 * i), float(11 + 0 * g.x + 0 * i), float(4 + 0 * g.x + 0 * i)); }
    if (t == 2) for (uint i = 0; i < 2; i++) q.m4[1].i0[i] = ulong(11 + 2 * g.x + 0 * i);
    if (t == 3) { uint i = 0; q.m4[2].i2 = float3(float(8 + 0 * g.x + 1 * i), float(2 + 2 * g.x + 1 * i), float(4 + 2 * g.x + 2 * i)); }
    if (t == 3) { uint i = 0; q.m5[0].i2 = uint3(uint(5 + 1 * g.x + 1 * i), uint(5 + 1 * g.x + 0 * i), uint(1 + 0 * g.x + 2 * i)); }
    if (t == 0) { { uint i = 0; q.m2[by[0]] = uint(4 + 2 * g.x + 0 * i); } { uint i = 1; q.m2[by[1]] = uint(4 + 2 * g.x + 0 * i); } { uint i = 2; q.m2[by[2]] = uint(4 + 2 * g.x + 0 * i); } { uint i = 3; q.m2[by[3]] = uint(4 + 2 * g.x + 0 * i); } { uint i = 4; q.m2[by[4]] = uint(4 + 2 * g.x + 0 * i); } { uint i = 5; q.m2[by[5]] = uint(4 + 2 * g.x + 0 * i); } { uint i = 6; q.m2[by[6]] = uint(4 + 2 * g.x + 0 * i); } { uint i = 7; q.m2[by[7]] = uint(4 + 2 * g.x + 0 * i); } { uint i = 8; q.m2[by[8]] = uint(4 + 2 * g.x + 0 * i); } { uint i = 9; q.m2[by[9]] = uint(4 + 2 * g.x + 0 * i); } { uint i = 10; q.m2[by[10]] = uint(4 + 2 * g.x + 0 * i); } { uint i = 11; q.m2[by[11]] = uint(4 + 2 * g.x + 0 * i); } { uint i = 12; q.m2[by[12]] = uint(4 + 2 * g.x + 0 * i); } { uint i = 13; q.m2[by[13]] = uint(4 + 2 * g.x + 0 * i); } { uint i = 14; q.m2[by[14]] = uint(4 + 2 * g.x + 0 * i); } { uint i = 15; q.m2[by[15]] = uint(4 + 2 * g.x + 0 * i); } { uint i = 16; q.m2[by[16]] = uint(4 + 2 * g.x + 0 * i); } }
    if (t == 0) for (uint i = 0; i < 3; i++) q.m4[1].i1[i] = short(9 + 1 * g.x + 2 * i);
    if (t == 2) { uint i = 0; q.m5[0].i1 = uint4(uint(9 + 1 * g.x + 0 * i), uint(10 + 0 * g.x + 1 * i), uint(7 + 2 * g.x + 0 * i), uint(4 + 0 * g.x + 0 * i)); }
    if (t == 0) { uint i = 0; q.m5[1].i1 = uint4(uint(11 + 0 * g.x + 0 * i), uint(1 + 0 * g.x + 2 * i), uint(3 + 2 * g.x + 2 * i), uint(11 + 2 * g.x + 0 * i)); }
    if (t == 3) q.who = g.x + by[0];
    if (t == 1) for (uint i = 0; i < 3; i++) q.m5[1].i0[i] = half2(half(1 + 0 * g.x + 0 * i), half(6 + 1 * g.x + 2 * i));
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 0) { Payload10 held = q; held.m5[1].i2.y = uint(5); q = held; }
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 3) q.m5[1].i1.z = uint(uint(q.m5[1].i2.x));
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 2) { float3 held = q.m4[1].i2; held.z = float(5); q.m4[1].i2 = held; }
    if (t == 1) mg.set_threadgroups_per_grid(uint3(2, 1, 1));
}

struct Vertex10 {
    float4 pos [[position]];
    uint2 v0 [[flat]];
    float v1 [[centroid_perspective]];
    uint3 v2 [[flat]];
    half4 v3 [[center_perspective]];
    ushort v4 [[flat]];
};

static void sets_10(mesh<Vertex10, void, 11, 5, topology::triangle> m, uint4 s, uint t, uint3 g, const object_data Payload10 &q) {
    if (t == 3) { m.set_indices(0, uchar4(0, 1, 2, 2)); m.set_indices(4, uchar4(1, 3, 4, 5)); m.set_indices(8, uchar4(6, 6, 5, 7)); }
    for (uint i = t; i < 8; i += 4) { uint v = i & 3, z = i / 4; Vertex10 o; o.pos = float4(-1.0f + 2.0f * float(((q.who * 2 + g.x) * 2 + z) + (v & 1)) / 4.0f, (v & 2) ? 1.0f : -1.0f, 0.5f, 1.0f); o.v1 = float((s.z + z * 3 + 2) & 63); o.v0 = uint2((s.y + z * 4 + 5) & 63, (s.x + z * 3 + 0) & 63); o.v2 = uint3((s.y + z * 4 + 4) & 63, (s.w + z * 2 + 7) & 63, (s.w + z * 1 + 8) & 63); o.v4 = ushort((s.w + z * 3 + 6) & 63); o.v3 = half4((s.z + z * 1 + 4) & 63, (s.z + z * 1 + 1) & 63, (s.z + z * 2 + 3) & 63, (s.z + z * 1 + 2) & 63); m.set_vertex(i, o); }
    if (t == 0) m.set_primitive_count(4);
}

[[mesh]] void makes_10(constant uint *by [[buffer(0)]], const object_data Payload10 &q [[payload]], ushort t [[thread_index_in_threadgroup]], uint3 g [[threadgroup_position_in_grid]], mesh<Vertex10, void, 11, 5, topology::triangle> m) {
    uint4 s = 0;
    if (uint(q.m4[2].i1[2]) > 4) s.y += 2 * uint(q.m5[0].i2[by[2]]);
    { Payload10 held = q; s.z += uint(held.m5[1].i2.x); }
    s.z += 1 * uint(q.m5[1].i2.y);
    s += g.x + by[0];
    sets_10(m, s, t, g, q);
}

struct Taken10 {
    float4 pos [[position]];
    uint3 v2 [[flat]];
    uint2 v0 [[flat]];
    ushort v4 [[flat]];
    float v1 [[centroid_perspective]];
};

fragment uint4 tells_10(Taken10 in [[stage_in]]) {
    return uint4(8 * uint(in.v2.x) + 8 * uint(rint(in.v1)), 7 * uint(in.v2.y) + 3 * uint(in.v2.z) + 2 * uint(in.v0.x) + 6 * uint(in.v4), 9, 1 * uint(in.v0.y));
}

struct Inner11_2 {
    char3 i0[3];
    short3 i1;
    half3 i2[3];
};

struct Inner11_3 {
    long4 i0;
};

struct Payload11 {
    uint who;
    packed_long3 m0[2];
    short4 m1[17];
    Inner11_3 m3[2];
    Inner11_2 m2;
    char3 m4[5];
};

[[object]] void launches_11(mesh_grid_properties mg, uint3 g [[threadgroup_position_in_grid]], constant uint *by [[buffer(0)]], uint t [[thread_index_in_threadgroup]], object_data Payload11 &q [[payload]]) {
    if (t == 4) { uint i = 0; q.m3[0].i0 = long4(long(6 + 1 * g.x + 1 * i), long(7 + 2 * g.x + 1 * i), long(3 + 0 * g.x + 0 * i), long(6 + 1 * g.x + 1 * i)); }
    if (t == 0) { uint i = 0; q.m2.i1 = short3(short(1 + 0 * g.x + 1 * i), short(1 + 2 * g.x + 1 * i), short(11 + 0 * g.x + 1 * i)); }
    if (t == 4) { uint i = 0; q.m3[1].i0 = long4(long(6 + 2 * g.x + 0 * i), long(3 + 2 * g.x + 2 * i), long(2 + 2 * g.x + 0 * i), long(8 + 2 * g.x + 0 * i)); }
    for (uint i = t; i < 3; i += 7) q.m2.i2[i] = half3(half(6 + 1 * g.x + 1 * i), half(11 + 1 * g.x + 1 * i), half(2 + 0 * g.x + 2 * i));
    for (uint i = t; i < 5; i += 7) q.m4[i] = char3(char(11 + 2 * g.x + 0 * i), char(4 + 1 * g.x + 0 * i), char(3 + 2 * g.x + 1 * i));
    for (uint i = t; i < 3; i += 7) q.m2.i0[i] = char3(char(2 + 1 * g.x + 0 * i), char(3 + 0 * g.x + 0 * i), char(8 + 2 * g.x + 2 * i));
    if (t == 2) q.who = g.x + by[0];
    if (t == 1) for (uint i = 0; i < 17; i++) q.m1[i] = short4(short(2 + 1 * g.x + 2 * i), short(7 + 0 * g.x + 1 * i), short(10 + 1 * g.x + 1 * i), short(1 + 0 * g.x + 1 * i));
    if (t == 5) for (uint i = 0; i < 2; i++) q.m0[i] = packed_long3(long(5 + 0 * g.x + 1 * i), long(9 + 2 * g.x + 2 * i), long(9 + 0 * g.x + 1 * i));
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 4) q.m3[1].i0.z = long(uint(q.m4[(by[1] * 5) % 5].y));
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 6) q.m4[0].x = char(uint(q.m1[by[5]][by[0]]));
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 3) { half3 held = q.m2.i2[by[2]]; held[by[2]] = half(5); q.m2.i2[by[2]] = held; }
    if (t == 3) mg.set_threadgroups_per_grid(uint3(2, 1, 1));
}

struct Vertex11 {
    float4 pos [[position]];
    ushort3 v0 [[flat]];
    int2 v1 [[flat]];
    float4 v2 [[centroid_perspective]];
    short v3 [[flat]];
    int3 v4 [[flat]];
};

struct Primitive11 {
    ushort p0 [[flat]];
    ushort p1;
    float p2 [[flat]];
    short4 p3;
};

static void sets_11(mesh<Vertex11, Primitive11, 16, 8, topology::triangle> m, uint4 s, uint t, uint3 g, const object_data Payload11 &q) {
    for (uint i = t; i < 8; i += 4) { uint z = i / 2; Primitive11 o; o.p2 = float((s.w + z * 4 + 1) & 63); o.p3 = short4((s.z + z * 1 + 8) & 63, (s.z + z * 3 + 3) & 63, (s.y + z * 2 + 3) & 63, (s.w + z * 3 + 4) & 63); o.p1 = ushort((s.y + z * 4 + 5) & 63); o.p0 = ushort((s.y + z * 4 + 5) & 63); m.set_primitive(i, o); }
    if (t == 0) { m.set_indices(0, uchar4(0, 1, 2, 2)); m.set_indices(4, uchar4(1, 3, 4, 5)); m.set_indices(8, uchar4(6, 6, 5, 7)); m.set_indices(12, uchar4(8, 9, 10, 10)); m.set_indices(16, uchar4(9, 11, 12, 13)); m.set_indices(20, uchar4(14, 14, 13, 15)); }
    for (uint i = t; i < 16; i += 4) { uint v = i & 3, z = i / 4; Vertex11 o; o.pos = float4(-1.0f + 2.0f * float(((q.who * 2 + g.x) * 4 + z) + (v & 1)) / 16.0f, (v & 2) ? 1.0f : -1.0f, 0.5f, 1.0f); o.v3 = short((s.x + z * 3 + 7) & 63); o.v0 = ushort3((s.w + z * 2 + 2) & 63, (s.w + z * 2 + 5) & 63, (s.w + z * 2 + 5) & 63); o.v2 = float4((s.x + z * 1 + 0) & 63, (s.z + z * 3 + 4) & 63, (s.w + z * 4 + 1) & 63, (s.y + z * 3 + 2) & 63); o.v1 = int2((s.x + z * 1 + 0) & 63, (s.z + z * 1 + 7) & 63); o.v4 = int3((s.x + z * 4 + 2) & 63, (s.z + z * 1 + 5) & 63, (s.z + z * 2 + 5) & 63); m.set_vertex(i, o); }
    if (t == 3) m.set_primitive_count(8);
}

[[mesh]] void makes_11(uint t [[thread_index_in_threadgroup]], uint3 g [[threadgroup_position_in_grid]], mesh<Vertex11, Primitive11, 16, 8, topology::triangle> m, const object_data Payload11 &q [[payload]], constant uint *by [[buffer(0)]]) {
    uint4 s = 0;
    for (uint i = 0; i < 2; i++) s.z += uint(q.m0[i][by[1]]);
    s.y += 2 * uint(q.m3[1].i0[by[1]]);
    for (uint i = 0; i < 2; i++) s.x += uint(q.m0[i].y);
    for (uint i = 0; i < 3; i++) s.w += uint(rint(q.m2.i2[i].x));
    s += g.x + by[0];
    sets_11(m, s, t, g, q);
}

struct Taken11 {
    float4 pos [[position]];
    int3 v4 [[flat]];
    float p2 [[flat]];
    ushort p1 [[flat]];
    short v3 [[flat]];
    short4 p3 [[flat]];
    int2 v1 [[flat]];
    float4 v2 [[centroid_perspective]];
};

fragment uint4 tells_11(Taken11 in [[stage_in]]) {
    return uint4(7 * uint(rint(in.p2)) + 7 * uint(in.p3.x) + 7 * uint(in.v1.y) + 2 * uint(rint(in.v2.z)) + 3 * uint(rint(in.v2.w)), 4 * uint(in.v4.y) + 2 * uint(in.v3) + 8 * uint(rint(in.v2.x)), 1 * uint(in.v4.x) + 4 * uint(in.v4.z) + 6 * uint(in.p1) + 6 * uint(in.p3.y) + 7 * uint(in.p3.w) + 6 * uint(in.v1.x) + 5 * uint(rint(in.v2.y)), 6 * uint(in.p3.z));
}

struct Payload12 {
    uint who;
    float m1[2];
    half4x2 m3[3];
    int2 m4[3];
    long3 m0[9];
    uchar3 m2[9];
};

[[object]] void launches_12(constant uint *by [[buffer(0)]], uint3 g [[threadgroup_position_in_grid]], mesh_grid_properties mg, object_data Payload12 &q [[payload]], uint t [[thread_index_in_threadgroup]]) {
    if (t == 0) { { uint i = 0; q.m2[by[0]] = uchar3(uchar(11 + 1 * g.x + 2 * i), uchar(3 + 1 * g.x + 0 * i), uchar(2 + 2 * g.x + 0 * i)); } { uint i = 1; q.m2[by[1]] = uchar3(uchar(11 + 1 * g.x + 2 * i), uchar(3 + 1 * g.x + 0 * i), uchar(2 + 2 * g.x + 0 * i)); } { uint i = 2; q.m2[by[2]] = uchar3(uchar(11 + 1 * g.x + 2 * i), uchar(3 + 1 * g.x + 0 * i), uchar(2 + 2 * g.x + 0 * i)); } { uint i = 3; q.m2[by[3]] = uchar3(uchar(11 + 1 * g.x + 2 * i), uchar(3 + 1 * g.x + 0 * i), uchar(2 + 2 * g.x + 0 * i)); } { uint i = 4; q.m2[by[4]] = uchar3(uchar(11 + 1 * g.x + 2 * i), uchar(3 + 1 * g.x + 0 * i), uchar(2 + 2 * g.x + 0 * i)); } { uint i = 5; q.m2[by[5]] = uchar3(uchar(11 + 1 * g.x + 2 * i), uchar(3 + 1 * g.x + 0 * i), uchar(2 + 2 * g.x + 0 * i)); } { uint i = 6; q.m2[by[6]] = uchar3(uchar(11 + 1 * g.x + 2 * i), uchar(3 + 1 * g.x + 0 * i), uchar(2 + 2 * g.x + 0 * i)); } { uint i = 7; q.m2[by[7]] = uchar3(uchar(11 + 1 * g.x + 2 * i), uchar(3 + 1 * g.x + 0 * i), uchar(2 + 2 * g.x + 0 * i)); } { uint i = 8; q.m2[by[8]] = uchar3(uchar(11 + 1 * g.x + 2 * i), uchar(3 + 1 * g.x + 0 * i), uchar(2 + 2 * g.x + 0 * i)); } }
    if (t == 0) { { uint i = 0; q.m4[by[0]] = int2(int(1 + 0 * g.x + 2 * i), int(5 + 2 * g.x + 2 * i)); } { uint i = 1; q.m4[by[1]] = int2(int(1 + 0 * g.x + 2 * i), int(5 + 2 * g.x + 2 * i)); } { uint i = 2; q.m4[by[2]] = int2(int(1 + 0 * g.x + 2 * i), int(5 + 2 * g.x + 2 * i)); } }
    for (uint i = t; i < 3; i += 1) q.m3[i] = half4x2(half2(half(1 + 2 * g.x + 2 * i), half(5 + 0 * g.x + 1 * i)), half2(half(2 + 2 * g.x + 2 * i), half(6 + 0 * g.x + 0 * i)), half2(half(6 + 0 * g.x + 2 * i), half(6 + 2 * g.x + 1 * i)), half2(half(4 + 2 * g.x + 0 * i), half(1 + 1 * g.x + 0 * i)));
    if (t == 0) for (uint i = 0; i < 9; i++) q.m0[i] = long3(long(4 + 1 * g.x + 0 * i), long(5 + 2 * g.x + 2 * i), long(5 + 1 * g.x + 1 * i));
    if (t == 0) for (uint i = 0; i < 2; i++) q.m1[i] = float(5 + 1 * g.x + 0 * i);
    if (t == 0) q.who = g.x + by[0];
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 0) q.m3[by[0]][0].x = half(q.m3[by[0]][0].x + half(3));
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 0) { half4x2 held = q.m3[(by[1] * 3) % 3]; held[1][by[0]] = half(5); q.m3[(by[1] * 3) % 3] = held; }
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 0) q.m0[by[0]][by[1]] = long(q.m0[by[0]][by[1]] + long(3));
    if (t == 0) mg.set_threadgroups_per_grid(uint3(1, 1, 1));
}

struct Vertex12 {
    float4 pos [[position]];
    int4 v0 [[flat]];
    float3 v1 [[centroid_perspective]];
    short4 v2 [[flat]];
    ushort3 v3 [[flat]];
    int v4 [[flat]];
    half v5 [[centroid_perspective]];
};

static void sets_12(mesh<Vertex12, void, 4, 3, topology::triangle> m, uint4 s, uint t, uint3 g, const object_data Payload12 &q) {
    if (t == 1) { m.set_index(0, uchar(0)); m.set_index(1, uchar(1)); m.set_index(2, uchar(2)); m.set_index(3, uchar(2)); m.set_index(4, uchar(1)); m.set_index(5, uchar(3)); }
    if (t == 1) m.set_primitive_count(2);
    for (uint i = t; i < 4; i += 5) { uint v = i & 3, z = i / 4; Vertex12 o; o.pos = float4(-1.0f + 2.0f * float(((q.who * 1 + g.x) * 1 + z) + (v & 1)) / 1.0f, (v & 2) ? 1.0f : -1.0f, 0.5f, 1.0f); o.v5 = half((s.y + z * 2 + 6) & 63); o.v2 = short4((s.w + z * 2 + 0) & 63, (s.y + z * 2 + 2) & 63, (s.x + z * 3 + 8) & 63, (s.x + z * 1 + 5) & 63); o.v0 = int4((s.w + z * 4 + 1) & 63, (s.w + z * 1 + 6) & 63, (s.y + z * 1 + 3) & 63, (s.w + z * 4 + 2) & 63); o.v4 = int((s.z + z * 2 + 1) & 63); o.v3 = ushort3((s.z + z * 2 + 0) & 63, (s.z + z * 2 + 2) & 63, (s.x + z * 2 + 6) & 63); o.v1 = float3((s.y + z * 2 + 1) & 63, (s.z + z * 3 + 8) & 63, (s.w + z * 2 + 6) & 63); m.set_vertex(i, o); }
}

[[mesh]] void makes_12(mesh<Vertex12, void, 4, 3, topology::triangle> m, constant uint *by [[buffer(0)]], uint3 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]], const object_data Payload12 &q [[payload]]) {
    uint4 s = 0;
    { Payload12 held = q; s.x += uint(held.m0[(by[1] * 9) % 9][by[2]]); }
    s.y += 1 * uint(q.m4[(by[1] * 5) % 3].y);
    for (uint i = 0; i < 2; i++) s.w += uint(rint(q.m1[i]));
    s.y += 2 * uint(q.m2[(by[1] * 11) % 9].x);
    if (uint(rint(q.m3[by[1]][3].x)) > 5) s.z += 1 * uint(rint(q.m3[0][0][by[0]]));
    { uchar3 held = q.m2[(by[1] * 11) % 9]; s.z += uint(held.y); }
    s.x += 2 * uint(q.m2[by[4]][by[0]]);
    { Payload12 held = q; s.w += uint(rint(held.m3[by[2]][1].y)); }
    s += g.x + by[0];
    sets_12(m, s, t, g, q);
}

struct Taken12 {
    float4 pos [[position]];
    ushort3 v3 [[flat]];
    float3 v1 [[centroid_perspective]];
    half v5 [[centroid_perspective]];
    int v4 [[flat]];
    short4 v2 [[flat]];
};

fragment uint4 tells_12(Taken12 in [[stage_in]]) {
    return uint4(1 * uint(rint(in.v1.z)), 2 * uint(in.v3.x) + 8 * uint(in.v4) + 8 * uint(in.v2.y) + 8 * uint(in.v2.z), 4 * uint(in.v3.z) + 3 * uint(rint(in.v1.y)) + 8 * uint(rint(in.v5)) + 6 * uint(in.v2.x) + 4 * uint(in.v2.w), 7 * uint(in.v3.y) + 7 * uint(rint(in.v1.x)));
}

struct Vertex13 {
    float4 pos [[position]];
    short v0 [[flat]];
};

[[mesh]] void makes_13(mesh<Vertex13, void, 8, 5, topology::triangle> m, uint t [[thread_index_in_threadgroup]], constant uint *by [[buffer(0)]], uint3 g [[threadgroup_position_in_grid]]) {
    uint4 s = 0;
    s += g.x + by[0];
    if (t == 2) m.set_primitive_count(4);
    for (uint i = t; i < 8; i += 5) { uint v = i & 3, z = i / 4; Vertex13 o; o.pos = float4(-1.0f + 2.0f * float(((0 * 1 + g.x) * 2 + z) + (v & 1)) / 2.0f, (v & 2) ? 1.0f : -1.0f, 0.5f, 1.0f); o.v0 = short((s.y + z * 4 + 8) & 63); m.set_vertex(i, o); }
    for (uint i = t; i < 12; i += 5) { const uint order[6] = {0, 1, 2, 2, 1, 3}; m.set_index(i, uchar(i / 6 * 4 + order[i % 6])); }
}

struct Taken13 {
    float4 pos [[position]];
    short v0 [[flat]];
};

fragment uint4 tells_13(Taken13 in [[stage_in]]) {
    return uint4(9, 9, 9, 6 * uint(in.v0));
}

struct Payload14 {
    uint4 m3;
    char m2[9];
    uint who;
    float4 m1[17];
    half m0[9];
};

[[object]] void launches_14(constant uint *by [[buffer(0)]], mesh_grid_properties mg, uint3 g [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]], object_data Payload14 &q [[payload]]) {
    if (t == 3) for (uint i = 0; i < 17; i++) q.m1[i] = float4(float(3 + 1 * g.x + 2 * i), float(7 + 2 * g.x + 0 * i), float(9 + 0 * g.x + 0 * i), float(7 + 1 * g.x + 1 * i));
    if (t == 0) { uint i = 0; q.m3 = uint4(uint(9 + 2 * g.x + 1 * i), uint(11 + 2 * g.x + 1 * i), uint(8 + 2 * g.x + 2 * i), uint(9 + 0 * g.x + 0 * i)); }
    for (uint i = t; i < 9; i += 4) q.m0[i] = half(8 + 2 * g.x + 0 * i);
    if (t == 1) for (uint i = 0; i < 9; i++) q.m2[i] = char(4 + 1 * g.x + 0 * i);
    if (t == 0) q.who = g.x + by[0];
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 0) q.m1[by[4]][by[0]] = float(uint(q.m2[by[3]]));
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 3) q.m2[by[5]] = char(q.m2[by[5]] + char(2));
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 2) { float4 held = q.m1[10]; held.z = float(5); q.m1[10] = held; }
    if (t == 3) mg.set_threadgroups_per_grid(uint3(2, 1, 1));
}

struct Vertex14 {
    float4 pos [[position]];
    half v0 [[center_perspective]];
    uint2 v1 [[flat]];
};

[[mesh]] void makes_14(mesh<Vertex14, void, 16, 8, topology::triangle> m, const object_data Payload14 &q [[payload]], ushort t [[thread_index_in_threadgroup]], uint3 g [[threadgroup_position_in_grid]], constant uint *by [[buffer(0)]]) {
    uint4 s = 0;
    s.w += 1 * uint(q.m3.y);
    for (uint i = 0; i < 9; i++) s.y += uint(q.m2[i]);
    s += g.x + by[0];
    if (t == 3) m.set_primitive_count(8);
    for (uint i = t; i < 16; i += 5) { uint v = i & 3, z = i / 4; Vertex14 o; o.pos = float4(-1.0f + 2.0f * float(((q.who * 2 + g.x) * 4 + z) + (v & 1)) / 8.0f, (v & 2) ? 1.0f : -1.0f, 0.5f, 1.0f); o.v1 = uint2((s.z + z * 3 + 5) & 63, (s.x + z * 2 + 0) & 63); o.v0 = half((s.x + z * 2 + 0) & 63); m.set_vertex(i, o); }
    if (t == 3) { m.set_index(0, uchar(0)); m.set_index(1, uchar(1)); m.set_index(2, uchar(2)); m.set_index(3, uchar(2)); m.set_index(4, uchar(1)); m.set_index(5, uchar(3)); m.set_index(6, uchar(4)); m.set_index(7, uchar(5)); m.set_index(8, uchar(6)); m.set_index(9, uchar(6)); m.set_index(10, uchar(5)); m.set_index(11, uchar(7)); m.set_index(12, uchar(8)); m.set_index(13, uchar(9)); m.set_index(14, uchar(10)); m.set_index(15, uchar(10)); m.set_index(16, uchar(9)); m.set_index(17, uchar(11)); m.set_index(18, uchar(12)); m.set_index(19, uchar(13)); m.set_index(20, uchar(14)); m.set_index(21, uchar(14)); m.set_index(22, uchar(13)); m.set_index(23, uchar(15)); }
}

struct Taken14 {
    Vertex14 v;
};

fragment uint4 tells_14(Taken14 in [[stage_in]]) {
    return uint4(8 * uint(in.v.v1.y), 9, 1 * uint(rint(in.v.v0)) + 4 * uint(in.v.v1.x), 9);
}

struct Payload15 {
    half4 m0;
    uint who;
};

[[object]] void launches_15(object_data Payload15 &q [[payload]], constant uint *by [[buffer(0)]], uint3 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]], mesh_grid_properties mg) {
    if (t == 2) q.who = g.x + by[0];
    if (t == 2) { uint i = 0; q.m0 = half4(half(3 + 2 * g.x + 1 * i), half(10 + 1 * g.x + 0 * i), half(10 + 2 * g.x + 1 * i), half(3 + 2 * g.x + 0 * i)); }
    if (t == 6) mg.set_threadgroups_per_grid(uint3(2, 1, 1));
}

struct Vertex15 {
    float4 pos [[position]];
    ushort v0 [[flat]];
    int v1 [[flat]];
    float2 v2 [[flat]];
    ushort3 v3 [[flat]];
    uint3 v4 [[flat]];
    float2 v5 [[center_no_perspective]];
};

struct Primitive15 {
    half3 p0 [[flat]];
};

[[mesh]] void makes_15(mesh<Vertex15, Primitive15, 4, 2, topology::triangle> m, constant uint *by [[buffer(0)]], uint t [[thread_index_in_threadgroup]], const object_data Payload15 &q [[payload]], uint3 g [[threadgroup_position_in_grid]]) {
    uint4 s = 0;
    s.x += 2 * uint(rint(q.m0.z));
    if (uint(rint(q.m0.x)) > 4) s.z += 3 * uint(rint(q.m0.y));
    if (uint(rint(q.m0[by[3]])) > 2) s.y += 3 * uint(rint(q.m0.y));
    s.z += 3 * uint(rint(q.m0.x));
    s.w += 2 * uint(rint(q.m0.y));
    s.x += 2 * uint(rint(q.m0.w));
    if (uint(rint(q.m0.x)) > 4) s.y += 3 * uint(rint(q.m0.y));
    s += g.x + by[0];
    if (t == 0) { m.set_index(0, uchar(0)); m.set_index(1, uchar(1)); m.set_index(2, uchar(2)); m.set_index(3, uchar(2)); m.set_index(4, uchar(1)); m.set_index(5, uchar(3)); }
    for (uint i = t; i < 2; i += 5) { uint z = i / 2; Primitive15 o; o.p0 = half3((s.x + z * 1 + 4) & 63, (s.w + z * 2 + 4) & 63, (s.w + z * 2 + 6) & 63); m.set_primitive(i, o); }
    for (uint i = t; i < 4; i += 5) { uint v = i & 3, z = i / 4; Vertex15 o; o.pos = float4(-1.0f + 2.0f * float(((q.who * 2 + g.x) * 1 + z) + (v & 1)) / 4.0f, (v & 2) ? 1.0f : -1.0f, 0.5f, 1.0f); o.v0 = ushort((s.y + z * 1 + 4) & 63); o.v3 = ushort3((s.w + z * 3 + 6) & 63, (s.w + z * 3 + 1) & 63, (s.x + z * 1 + 6) & 63); o.v2 = float2((s.x + z * 4 + 0) & 63, (s.z + z * 3 + 4) & 63); o.v1 = int((s.w + z * 3 + 0) & 63); o.v5 = float2((s.y + z * 3 + 4) & 63, (s.w + z * 4 + 8) & 63); o.v4 = uint3((s.x + z * 2 + 1) & 63, (s.x + z * 2 + 7) & 63, (s.x + z * 2 + 5) & 63); m.set_vertex(i, o); }
    if (t == 3) m.set_primitive_count(2);
}

struct Taken15 {
    float4 pos [[position]];
    half3 p0 [[flat]];
    float2 v5 [[center_no_perspective]];
    ushort3 v3 [[flat]];
    int v1 [[flat]];
    uint3 v4 [[flat]];
    float2 v2 [[flat]];
};

fragment uint4 tells_15(Taken15 in [[stage_in]]) {
    return uint4(3 * uint(rint(in.p0.z)) + 4 * uint(rint(in.v5.x)), 1 * uint(in.v3.y), 3 * uint(rint(in.p0.y)) + 8 * uint(in.v3.x) + 7 * uint(in.v1) + 4 * uint(in.v4.x) + 4 * uint(in.v4.y) + 7 * uint(rint(in.v2.x)) + 5 * uint(rint(in.v2.y)), 7 * uint(rint(in.p0.x)) + 5 * uint(rint(in.v5.y)) + 7 * uint(in.v3.z) + 8 * uint(in.v4.z));
}

struct Inner16_4 {
    ulong3 i0;
    short4 i1;
};

struct Payload16 {
    uint4 m1[5];
    uint who;
    Inner16_4 m4;
    int2 m2[2];
    float3 m3;
    short3 m6;
    int m5[3];
    half2 m0[3];
};

[[object]] void launches_16(object_data Payload16 &q [[payload]], ushort t [[thread_index_in_threadgroup]], mesh_grid_properties mg, uint3 g [[threadgroup_position_in_grid]], constant uint *by [[buffer(0)]]) {
    if (t == 0) q.who = g.x + by[0];
    if (t == 0) { uint i = 0; q.m4.i1 = short4(short(2 + 1 * g.x + 0 * i), short(6 + 2 * g.x + 0 * i), short(7 + 1 * g.x + 2 * i), short(6 + 0 * g.x + 0 * i)); }
    if (t == 0) { uint i = 0; q.m3 = float3(float(8 + 0 * g.x + 1 * i), float(1 + 1 * g.x + 0 * i), float(9 + 2 * g.x + 2 * i)); }
    for (uint i = t; i < 3; i += 1) q.m5[i] = int(5 + 1 * g.x + 2 * i);
    if (t == 0) { uint i = 0; q.m4.i0 = ulong3(ulong(9 + 1 * g.x + 0 * i), ulong(10 + 2 * g.x + 1 * i), ulong(2 + 0 * g.x + 2 * i)); }
    if (t == 0) { { uint i = 0; q.m0[by[0]] = half2(half(1 + 1 * g.x + 2 * i), half(6 + 1 * g.x + 0 * i)); } { uint i = 1; q.m0[by[1]] = half2(half(1 + 1 * g.x + 2 * i), half(6 + 1 * g.x + 0 * i)); } { uint i = 2; q.m0[by[2]] = half2(half(1 + 1 * g.x + 2 * i), half(6 + 1 * g.x + 0 * i)); } }
    if (t == 0) for (uint i = 0; i < 2; i++) q.m2[i] = int2(int(9 + 0 * g.x + 2 * i), int(1 + 0 * g.x + 0 * i));
    if (t == 0) { uint i = 0; q.m6 = short3(short(7 + 1 * g.x + 2 * i), short(9 + 1 * g.x + 0 * i), short(1 + 1 * g.x + 0 * i)); }
    if (t == 0) { { uint i = 0; q.m1[by[0]] = uint4(uint(8 + 0 * g.x + 1 * i), uint(5 + 2 * g.x + 2 * i), uint(4 + 1 * g.x + 2 * i), uint(5 + 0 * g.x + 1 * i)); } { uint i = 1; q.m1[by[1]] = uint4(uint(8 + 0 * g.x + 1 * i), uint(5 + 2 * g.x + 2 * i), uint(4 + 1 * g.x + 2 * i), uint(5 + 0 * g.x + 1 * i)); } { uint i = 2; q.m1[by[2]] = uint4(uint(8 + 0 * g.x + 1 * i), uint(5 + 2 * g.x + 2 * i), uint(4 + 1 * g.x + 2 * i), uint(5 + 0 * g.x + 1 * i)); } { uint i = 3; q.m1[by[3]] = uint4(uint(8 + 0 * g.x + 1 * i), uint(5 + 2 * g.x + 2 * i), uint(4 + 1 * g.x + 2 * i), uint(5 + 0 * g.x + 1 * i)); } { uint i = 4; q.m1[by[4]] = uint4(uint(8 + 0 * g.x + 1 * i), uint(5 + 2 * g.x + 2 * i), uint(4 + 1 * g.x + 2 * i), uint(5 + 0 * g.x + 1 * i)); } }
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 0) q.m2[0].y = int(q.m2[0].y + int(3));
    if (t == 0) mg.set_threadgroups_per_grid(uint3(1, 1, 1));
}

struct Vertex16 {
    float4 pos [[position]];
    ushort4 v0 [[flat]];
    half v1;
    int v2 [[flat]];
    half v3 [[centroid_perspective]];
};

struct Primitive16 {
    half p0 [[flat]];
    short4 p1 [[flat]];
    short3 p2 [[flat]];
    ushort4 p3 [[flat]];
};

[[mesh]] void makes_16(uint3 g [[threadgroup_position_in_grid]], const object_data Payload16 &q [[payload]], uint t [[thread_index_in_threadgroup]], constant uint *by [[buffer(0)]], mesh<Vertex16, Primitive16, 8, 4, topology::triangle> m) {
    uint4 s = 0;
    s.y += 2 * uint(q.m4.i0[by[2]]);
    { Payload16 held = q; s.w += uint(rint(held.m0[2].y)); }
    { uint4 held = q.m1[(by[1] * 5) % 5]; s.w += uint(held.x); }
    s.y += 2 * uint(q.m4.i0.z);
    s += g.x + by[0];
    for (uint i = t; i < 4; i += 1) { uint z = i / 2; Primitive16 o; o.p1 = short4((s.y + z * 3 + 1) & 63, (s.y + z * 3 + 7) & 63, (s.w + z * 2 + 1) & 63, (s.y + z * 3 + 0) & 63); o.p0 = half((s.x + z * 3 + 0) & 63); o.p3 = ushort4((s.y + z * 3 + 1) & 63, (s.x + z * 3 + 3) & 63, (s.w + z * 3 + 8) & 63, (s.y + z * 3 + 2) & 63); o.p2 = short3((s.y + z * 2 + 2) & 63, (s.y + z * 4 + 1) & 63, (s.x + z * 2 + 5) & 63); m.set_primitive(i, o); }
    if (t == 0) { m.set_index(0, uchar(0)); m.set_index(1, uchar(1)); m.set_index(2, uchar(2)); m.set_index(3, uchar(2)); m.set_index(4, uchar(1)); m.set_index(5, uchar(3)); m.set_index(6, uchar(4)); m.set_index(7, uchar(5)); m.set_index(8, uchar(6)); m.set_index(9, uchar(6)); m.set_index(10, uchar(5)); m.set_index(11, uchar(7)); }
    if (t == 0) m.set_primitive_count(4);
    for (uint i = t; i < 8; i += 1) { uint v = i & 3, z = i / 4; Vertex16 o; o.pos = float4(-1.0f + 2.0f * float(((q.who * 1 + g.x) * 2 + z) + (v & 1)) / 2.0f, (v & 2) ? 1.0f : -1.0f, 0.5f, 1.0f); o.v1 = half((s.y + z * 1 + 2) & 63); o.v2 = int((s.w + z * 1 + 5) & 63); o.v0 = ushort4((s.z + z * 1 + 6) & 63, (s.w + z * 3 + 8) & 63, (s.x + z * 1 + 0) & 63, (s.y + z * 4 + 3) & 63); o.v3 = half((s.z + z * 3 + 2) & 63); m.set_vertex(i, o); }
}

struct Taken16 {
    float4 pos [[position]];
    int v2 [[flat]];
    ushort4 v0 [[flat]];
    half v3 [[centroid_perspective]];
    ushort4 p3 [[flat]];
    half v1;
    short3 p2 [[flat]];
};

fragment uint4 tells_16(Taken16 in [[stage_in]]) {
    return uint4(4 * uint(in.v0.w) + 4 * uint(in.p3.w) + 7 * uint(in.p2.x) + 1 * uint(in.p2.z), 1 * uint(in.v0.x) + 2 * uint(in.v0.y) + 6 * uint(in.p2.y), 8 * uint(in.v2) + 2 * uint(in.v0.z) + 3 * uint(rint(in.v1)), 6 * uint(rint(in.v3)) + 8 * uint(in.p3.x) + 8 * uint(in.p3.y) + 6 * uint(in.p3.z));
}

struct Inner17_1 {
    ushort i0;
    ulong2 i1;
    float2 i2;
};

struct Inner17_4 {
    char3 i0;
    float4 i1[2];
    short2 i2[2];
};

struct Payload17 {
    ushort m5;
    uint m0[9];
    short m6[17];
    Inner17_4 m4;
    Inner17_1 m1[2];
    char3 m2;
    uint who;
    packed_ulong2 m3;
};

[[object]] void launches_17(object_data Payload17 &q [[payload]], mesh_grid_properties mg, constant uint *by [[buffer(0)]], uint3 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    if (t == 0) for (uint i = 0; i < 9; i++) q.m0[i] = uint(10 + 2 * g.x + 2 * i);
    if (t == 0) { { uint i = 0; q.m4.i1[by[0]] = float4(float(10 + 1 * g.x + 2 * i), float(5 + 1 * g.x + 2 * i), float(2 + 2 * g.x + 0 * i), float(1 + 2 * g.x + 0 * i)); } { uint i = 1; q.m4.i1[by[1]] = float4(float(10 + 1 * g.x + 2 * i), float(5 + 1 * g.x + 2 * i), float(2 + 2 * g.x + 0 * i), float(1 + 2 * g.x + 0 * i)); } }
    if (t == 0) { uint i = 0; q.m1[1].i0 = ushort(1 + 0 * g.x + 1 * i); }
    if (t == 1) { uint i = 0; q.m5 = ushort(3 + 1 * g.x + 0 * i); }
    if (t == 1) { uint i = 0; q.m1[0].i2 = float2(float(2 + 1 * g.x + 0 * i), float(5 + 2 * g.x + 0 * i)); }
    if (t == 0) { uint i = 0; q.m1[0].i0 = ushort(7 + 1 * g.x + 0 * i); }
    if (t == 0) { uint i = 0; q.m3 = packed_ulong2(ulong(4 + 1 * g.x + 2 * i), ulong(2 + 0 * g.x + 1 * i)); }
    if (t == 0) { uint i = 0; q.m1[0].i1 = ulong2(ulong(10 + 0 * g.x + 1 * i), ulong(7 + 2 * g.x + 1 * i)); }
    if (t == 1) q.who = g.x + by[0];
    if (t == 1) { uint i = 0; q.m4.i0 = char3(char(2 + 2 * g.x + 1 * i), char(9 + 0 * g.x + 1 * i), char(6 + 2 * g.x + 0 * i)); }
    if (t == 0) for (uint i = 0; i < 2; i++) q.m4.i2[i] = short2(short(10 + 2 * g.x + 2 * i), short(6 + 1 * g.x + 2 * i));
    if (t == 0) { uint i = 0; q.m1[1].i1 = ulong2(ulong(7 + 0 * g.x + 1 * i), ulong(9 + 2 * g.x + 1 * i)); }
    if (t == 1) for (uint i = 0; i < 17; i++) q.m6[i] = short(11 + 1 * g.x + 2 * i);
    if (t == 0) { uint i = 0; q.m2 = char3(char(7 + 0 * g.x + 1 * i), char(10 + 0 * g.x + 1 * i), char(5 + 1 * g.x + 2 * i)); }
    if (t == 1) { uint i = 0; q.m1[1].i2 = float2(float(7 + 0 * g.x + 2 * i), float(5 + 1 * g.x + 1 * i)); }
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 1) q.m1[1].i0 = ushort(uint(q.m1[1].i1[by[1]]));
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 0) { Payload17 held = q; held.m4.i2[0].y = short(5); q = held; }
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 0) { float4 held = q.m4.i1[by[1]]; held[by[3]] = float(5); q.m4.i1[by[1]] = held; }
    if (t == 1) mg.set_threadgroups_per_grid(uint3(1, 1, 1));
}

struct Vertex17 {
    float4 pos [[position]];
    float3 v0 [[flat]];
    short v1 [[flat]];
    half3 v2;
};

struct Primitive17 {
    short p0 [[flat]];
    half p1;
    uint2 p2;
    int3 p3;
};

[[mesh]] void makes_17(constant uint *by [[buffer(0)]], const object_data Payload17 &q [[payload]], uint3 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]], mesh<Vertex17, Primitive17, 16, 9, topology::triangle> m) {
    uint4 s = 0;
    s.w += 2 * uint(q.m6[by[11]]);
    { float2 held = q.m1[0].i2; s.z += uint(rint(held.x)); }
    s.z += 2 * uint(q.m2.y);
    s.y += 2 * uint(rint(q.m1[1].i2[by[1]]));
    s.y += 1 * uint(rint(q.m1[0].i2.y));
    { Payload17 held = q; s.y += uint(held.m4.i0[by[1]]); }
    s.w += 2 * uint(q.m1[0].i0);
    s += g.x + by[0];
    if (t == 0) { m.set_indices(0, uchar4(0, 1, 2, 2)); m.set_indices(4, uchar4(1, 3, 4, 5)); m.set_indices(8, uchar4(6, 6, 5, 7)); m.set_indices(12, uchar4(8, 9, 10, 10)); m.set_indices(16, uchar4(9, 11, 12, 13)); m.set_indices(20, uchar4(14, 14, 13, 15)); }
    for (uint i = t; i < 16; i += 1) { uint v = i & 3, z = i / 4; Vertex17 o; o.pos = float4(-1.0f + 2.0f * float(((q.who * 1 + g.x) * 4 + z) + (v & 1)) / 8.0f, (v & 2) ? 1.0f : -1.0f, 0.5f, 1.0f); o.v2 = half3((s.x + z * 4 + 4) & 63, (s.x + z * 2 + 6) & 63, (s.x + z * 2 + 6) & 63); o.v1 = short((s.w + z * 3 + 7) & 63); o.v0 = float3((s.w + z * 4 + 5) & 63, (s.y + z * 2 + 1) & 63, (s.z + z * 4 + 7) & 63); m.set_vertex(i, o); }
    if (t == 0) m.set_primitive_count(8);
    for (uint i = t; i < 8; i += 1) { uint z = i / 2; Primitive17 o; o.p2 = uint2((s.z + z * 1 + 8) & 63, (s.z + z * 4 + 6) & 63); o.p0 = short((s.y + z * 1 + 8) & 63); o.p1 = half((s.x + z * 1 + 1) & 63); o.p3 = int3((s.x + z * 4 + 7) & 63, (s.z + z * 4 + 7) & 63, (s.w + z * 2 + 7) & 63); m.set_primitive(i, o); }
}

struct Taken17 {
    Vertex17 v;
    Primitive17 p;
};

fragment uint4 tells_17(Taken17 in [[stage_in]]) {
    return uint4(3 * uint(rint(in.v.v0.y)) + 7 * uint(in.v.v1) + 3 * uint(rint(in.v.v2.z)) + 4 * uint(in.p.p3.z), 8 * uint(in.p.p0) + 5 * uint(in.p.p2.x) + 3 * uint(in.p.p2.y) + 3 * uint(in.p.p3.x) + 4 * uint(in.p.p3.y), 6 * uint(rint(in.v.v0.x)), 8 * uint(rint(in.v.v0.z)) + 2 * uint(rint(in.v.v2.x)) + 1 * uint(rint(in.v.v2.y)) + 6 * uint(rint(in.p.p1)));
}

struct Payload18 {
    float4 m2;
    uint who;
    uchar2 m0[9];
    char m1[3];
    uint3 m3[17];
};

[[object]] void launches_18(mesh_grid_properties mg, constant uint *by [[buffer(0)]], object_data Payload18 &q [[payload]], uint t [[thread_index_in_threadgroup]], uint3 g [[threadgroup_position_in_grid]]) {
    if (t == 1) q.who = g.x + by[0];
    for (uint i = t; i < 3; i += 4) q.m1[i] = char(11 + 2 * g.x + 1 * i);
    if (t == 1) { { uint i = 0; q.m3[by[0]] = uint3(uint(4 + 0 * g.x + 1 * i), uint(2 + 0 * g.x + 2 * i), uint(5 + 1 * g.x + 2 * i)); } { uint i = 1; q.m3[by[1]] = uint3(uint(4 + 0 * g.x + 1 * i), uint(2 + 0 * g.x + 2 * i), uint(5 + 1 * g.x + 2 * i)); } { uint i = 2; q.m3[by[2]] = uint3(uint(4 + 0 * g.x + 1 * i), uint(2 + 0 * g.x + 2 * i), uint(5 + 1 * g.x + 2 * i)); } { uint i = 3; q.m3[by[3]] = uint3(uint(4 + 0 * g.x + 1 * i), uint(2 + 0 * g.x + 2 * i), uint(5 + 1 * g.x + 2 * i)); } { uint i = 4; q.m3[by[4]] = uint3(uint(4 + 0 * g.x + 1 * i), uint(2 + 0 * g.x + 2 * i), uint(5 + 1 * g.x + 2 * i)); } { uint i = 5; q.m3[by[5]] = uint3(uint(4 + 0 * g.x + 1 * i), uint(2 + 0 * g.x + 2 * i), uint(5 + 1 * g.x + 2 * i)); } { uint i = 6; q.m3[by[6]] = uint3(uint(4 + 0 * g.x + 1 * i), uint(2 + 0 * g.x + 2 * i), uint(5 + 1 * g.x + 2 * i)); } { uint i = 7; q.m3[by[7]] = uint3(uint(4 + 0 * g.x + 1 * i), uint(2 + 0 * g.x + 2 * i), uint(5 + 1 * g.x + 2 * i)); } { uint i = 8; q.m3[by[8]] = uint3(uint(4 + 0 * g.x + 1 * i), uint(2 + 0 * g.x + 2 * i), uint(5 + 1 * g.x + 2 * i)); } { uint i = 9; q.m3[by[9]] = uint3(uint(4 + 0 * g.x + 1 * i), uint(2 + 0 * g.x + 2 * i), uint(5 + 1 * g.x + 2 * i)); } { uint i = 10; q.m3[by[10]] = uint3(uint(4 + 0 * g.x + 1 * i), uint(2 + 0 * g.x + 2 * i), uint(5 + 1 * g.x + 2 * i)); } { uint i = 11; q.m3[by[11]] = uint3(uint(4 + 0 * g.x + 1 * i), uint(2 + 0 * g.x + 2 * i), uint(5 + 1 * g.x + 2 * i)); } { uint i = 12; q.m3[by[12]] = uint3(uint(4 + 0 * g.x + 1 * i), uint(2 + 0 * g.x + 2 * i), uint(5 + 1 * g.x + 2 * i)); } { uint i = 13; q.m3[by[13]] = uint3(uint(4 + 0 * g.x + 1 * i), uint(2 + 0 * g.x + 2 * i), uint(5 + 1 * g.x + 2 * i)); } { uint i = 14; q.m3[by[14]] = uint3(uint(4 + 0 * g.x + 1 * i), uint(2 + 0 * g.x + 2 * i), uint(5 + 1 * g.x + 2 * i)); } { uint i = 15; q.m3[by[15]] = uint3(uint(4 + 0 * g.x + 1 * i), uint(2 + 0 * g.x + 2 * i), uint(5 + 1 * g.x + 2 * i)); } { uint i = 16; q.m3[by[16]] = uint3(uint(4 + 0 * g.x + 1 * i), uint(2 + 0 * g.x + 2 * i), uint(5 + 1 * g.x + 2 * i)); } }
    if (t == 0) { uint i = 0; q.m2 = float4(float(9 + 0 * g.x + 0 * i), float(8 + 1 * g.x + 0 * i), float(2 + 0 * g.x + 1 * i), float(2 + 2 * g.x + 0 * i)); }
    for (uint i = t; i < 9; i += 4) q.m0[i] = uchar2(uchar(2 + 2 * g.x + 1 * i), uchar(7 + 1 * g.x + 1 * i));
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 3) q.m1[by[1]] = char(uint(q.m1[0]));
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 2) { Payload18 held = q; held.m3[(by[1] * 26) % 17].z = uint(5); q = held; }
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 2) q.m1[(by[1] * 5) % 3] = char(uint(q.m1[2]));
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 1) q.m2.x = float(q.m2.x + float(3));
    if (t == 0) mg.set_threadgroups_per_grid(uint3(2, 1, 1));
}

struct Vertex18 {
    float4 pos [[position]];
    float4 v0 [[center_no_perspective]];
    half v1;
    uint v2 [[flat]];
    int v3 [[flat]];
    short2 v4 [[flat]];
};

[[mesh]] void makes_18(uint3 g [[threadgroup_position_in_grid]], const object_data Payload18 &q [[payload]], mesh<Vertex18, void, 4, 2, topology::triangle> m, constant uint *by [[buffer(0)]], uint t [[thread_index_in_threadgroup]]) {
    uint4 s = 0;
    s.y += 1 * uint(q.m3[by[16]][by[0]]);
    s.z += 1 * uint(q.m0[8].y);
    s += g.x + by[0];
    for (uint i = t; i < 4; i += 1) { uint v = i & 3, z = i / 4; Vertex18 o; o.pos = float4(-1.0f + 2.0f * float(((q.who * 2 + g.x) * 1 + z) + (v & 1)) / 2.0f, (v & 2) ? 1.0f : -1.0f, 0.5f, 1.0f); o.v4 = short2((s.y + z * 1 + 3) & 63, (s.x + z * 3 + 8) & 63); o.v1 = half((s.y + z * 3 + 3) & 63); o.v3 = int((s.z + z * 1 + 3) & 63); o.v0 = float4((s.y + z * 1 + 4) & 63, (s.w + z * 4 + 5) & 63, (s.x + z * 2 + 2) & 63, (s.z + z * 1 + 5) & 63); o.v2 = uint((s.w + z * 4 + 7) & 63); m.set_vertex(i, o); }
    for (uint i = t; i < 6; i += 1) { const uint order[6] = {0, 1, 2, 2, 1, 3}; m.set_index(i, uchar(i / 6 * 4 + order[i % 6])); }
    if (t == 0) m.set_primitive_count(2);
}

struct Taken18 {
    float4 pos [[position]];
    float4 v0 [[center_no_perspective]];
    short2 v4 [[flat]];
    uint v2 [[flat]];
    int v3 [[flat]];
};

fragment uint4 tells_18(Taken18 in [[stage_in]]) {
    return uint4(6 * uint(rint(in.v0.y)), 1 * uint(in.v2), 3 * uint(in.v4.x) + 6 * uint(in.v4.y), 2 * uint(rint(in.v0.x)) + 8 * uint(rint(in.v0.z)) + 4 * uint(rint(in.v0.w)) + 5 * uint(in.v3));
}

struct Payload19 {
    int m0[17];
    uint who;
    long m2[3];
    packed_ulong3 m1;
};

[[object]] void launches_19(object_data Payload19 &q [[payload]], uint t [[thread_index_in_threadgroup]], constant uint *by [[buffer(0)]], uint3 g [[threadgroup_position_in_grid]], mesh_grid_properties mg) {
    if (t == 0) { uint i = 0; q.m1 = packed_ulong3(ulong(4 + 0 * g.x + 1 * i), ulong(4 + 1 * g.x + 0 * i), ulong(9 + 2 * g.x + 0 * i)); }
    if (t == 2) for (uint i = 0; i < 17; i++) q.m0[i] = int(5 + 0 * g.x + 1 * i);
    if (t == 6) for (uint i = 0; i < 3; i++) q.m2[i] = long(7 + 0 * g.x + 1 * i);
    if (t == 4) q.who = g.x + by[0];
    if (t == 6) mg.set_threadgroups_per_grid(uint3(2, 1, 1));
}

struct Vertex19 {
    float4 pos [[position]];
    ushort2 v0 [[flat]];
    float4 v1 [[center_perspective]];
    ushort2 v2 [[flat]];
    uint4 v3 [[flat]];
    half4 v4;
    uint v5 [[flat]];
};

struct Primitive19 {
    half2 p0 [[flat]];
};

[[mesh]] void makes_19(constant uint *by [[buffer(0)]], ushort t [[thread_index_in_threadgroup]], mesh<Vertex19, Primitive19, 8, 5, topology::triangle> m, const object_data Payload19 &q [[payload]], uint3 g [[threadgroup_position_in_grid]]) {
    uint4 s = 0;
    { Payload19 held = q; s.z += uint(held.m0[(by[1] * 29) % 17]); }
    { Payload19 held = q; s.y += uint(held.m0[(by[1] * 18) % 17]); }
    s.w += 1 * uint(q.m1.x);
    if (uint(q.m1.x) > 7) s.x += 2 * uint(q.m1[by[1]]);
    { Payload19 held = q; s.z += uint(held.m0[13]); }
    for (uint i = 0; i < 17; i++) s.w += uint(q.m0[i]);
    s.z += 3 * uint(q.m2[(by[1] * 4) % 3]);
    s += g.x + by[0];
    for (uint i = t; i < 12; i += 1) { const uint order[6] = {0, 1, 2, 2, 1, 3}; m.set_index(i, uchar(i / 6 * 4 + order[i % 6])); }
    for (uint i = t; i < 8; i += 1) { uint v = i & 3, z = i / 4; Vertex19 o; o.pos = float4(-1.0f + 2.0f * float(((q.who * 2 + g.x) * 2 + z) + (v & 1)) / 8.0f, (v & 2) ? 1.0f : -1.0f, 0.5f, 1.0f); o.v3 = uint4((s.x + z * 3 + 8) & 63, (s.x + z * 1 + 1) & 63, (s.z + z * 2 + 7) & 63, (s.x + z * 2 + 0) & 63); o.v1 = float4((s.z + z * 3 + 3) & 63, (s.w + z * 2 + 3) & 63, (s.z + z * 1 + 6) & 63, (s.w + z * 3 + 4) & 63); o.v2 = ushort2((s.w + z * 1 + 6) & 63, (s.y + z * 2 + 7) & 63); o.v5 = uint((s.z + z * 1 + 4) & 63); o.v0 = ushort2((s.z + z * 4 + 1) & 63, (s.x + z * 1 + 8) & 63); o.v4 = half4((s.w + z * 2 + 1) & 63, (s.w + z * 1 + 0) & 63, (s.y + z * 4 + 2) & 63, (s.w + z * 4 + 7) & 63); m.set_vertex(i, o); }
    for (uint i = t; i < 4; i += 1) { uint z = i / 2; Primitive19 o; o.p0 = half2((s.y + z * 2 + 0) & 63, (s.w + z * 1 + 2) & 63); m.set_primitive(i, o); }
    if (t == 0) m.set_primitive_count(4);
}

struct Taken19 {
    float4 pos [[position]];
    half2 p0 [[flat]];
    half4 v4;
    uint v5 [[flat]];
    ushort2 v2 [[flat]];
    uint4 v3 [[flat]];
    ushort2 v0 [[flat]];
};

fragment uint4 tells_19(Taken19 in [[stage_in]]) {
    return uint4(7 * uint(rint(in.p0.x)) + 2 * uint(rint(in.p0.y)) + 8 * uint(in.v3.x), 2 * uint(rint(in.v4.x)) + 8 * uint(rint(in.v4.w)) + 2 * uint(in.v2.x) + 5 * uint(in.v2.y) + 6 * uint(in.v3.z), 1 * uint(rint(in.v4.z)) + 8 * uint(in.v0.x) + 7 * uint(in.v0.y), 8 * uint(rint(in.v4.y)) + 6 * uint(in.v5) + 3 * uint(in.v3.y) + 8 * uint(in.v3.w));
}

struct Vertex20 {
    float4 pos [[position]];
    ushort4 v0 [[flat]];
    float v1;
    half4 v2 [[center_no_perspective]];
    uint4 v3 [[flat]];
    float v4;
    half2 v5 [[center_no_perspective]];
};

struct Primitive20 {
    float2 p0 [[flat]];
    short2 p1 [[flat]];
};

static void sets_20(mesh<Vertex20, Primitive20, 16, 8, topology::triangle> m, uint4 s, uint t, uint3 g) {
    if (t == 1) { m.set_index(0, uchar(0)); m.set_index(1, uchar(1)); m.set_index(2, uchar(2)); m.set_index(3, uchar(2)); m.set_index(4, uchar(1)); m.set_index(5, uchar(3)); m.set_index(6, uchar(4)); m.set_index(7, uchar(5)); m.set_index(8, uchar(6)); m.set_index(9, uchar(6)); m.set_index(10, uchar(5)); m.set_index(11, uchar(7)); m.set_index(12, uchar(8)); m.set_index(13, uchar(9)); m.set_index(14, uchar(10)); m.set_index(15, uchar(10)); m.set_index(16, uchar(9)); m.set_index(17, uchar(11)); m.set_index(18, uchar(12)); m.set_index(19, uchar(13)); m.set_index(20, uchar(14)); m.set_index(21, uchar(14)); m.set_index(22, uchar(13)); m.set_index(23, uchar(15)); }
    for (uint i = t; i < 8; i += 2) { uint z = i / 2; Primitive20 o; o.p0 = float2((s.w + z * 2 + 7) & 63, (s.z + z * 1 + 3) & 63); o.p1 = short2((s.y + z * 2 + 6) & 63, (s.x + z * 1 + 6) & 63); m.set_primitive(i, o); }
    for (uint i = t; i < 16; i += 2) { uint v = i & 3, z = i / 4; Vertex20 o; o.pos = float4(-1.0f + 2.0f * float(((0 * 1 + g.x) * 4 + z) + (v & 1)) / 4.0f, (v & 2) ? 1.0f : -1.0f, 0.5f, 1.0f); o.v1 = float((s.y + z * 2 + 6) & 63); o.v0 = ushort4((s.x + z * 4 + 2) & 63, (s.y + z * 4 + 0) & 63, (s.y + z * 1 + 4) & 63, (s.z + z * 2 + 6) & 63); o.v4 = float((s.z + z * 3 + 7) & 63); o.v2 = half4((s.y + z * 4 + 6) & 63, (s.x + z * 2 + 0) & 63, (s.y + z * 1 + 0) & 63, (s.z + z * 2 + 8) & 63); o.v3 = uint4((s.w + z * 3 + 2) & 63, (s.y + z * 2 + 8) & 63, (s.y + z * 4 + 1) & 63, (s.w + z * 2 + 4) & 63); o.v5 = half2((s.y + z * 1 + 3) & 63, (s.y + z * 3 + 3) & 63); m.set_vertex(i, o); }
    if (t == 1) m.set_primitive_count(8);
}

[[mesh]] void makes_20(mesh<Vertex20, Primitive20, 16, 8, topology::triangle> m, uint3 g [[threadgroup_position_in_grid]], constant uint *by [[buffer(0)]], uint t [[thread_index_in_threadgroup]]) {
    uint4 s = 0;
    s += g.x + by[0];
    sets_20(m, s, t, g);
}

struct Taken20 {
    float4 pos [[position]];
    half2 v5 [[center_no_perspective]];
    half4 v2 [[center_no_perspective]];
    ushort4 v0 [[flat]];
    float v1;
    float v4;
    uint4 v3 [[flat]];
    float2 p0 [[flat]];
};

fragment uint4 tells_20(Taken20 in [[stage_in]]) {
    return uint4(5 * uint(in.v0.y), 2 * uint(rint(in.v5.x)) + 8 * uint(rint(in.v2.x)) + 3 * uint(in.v0.z) + 6 * uint(in.v0.w) + 2 * uint(rint(in.p0.x)) + 4 * uint(rint(in.p0.y)), 7 * uint(rint(in.v5.y)) + 1 * uint(rint(in.v2.y)) + 8 * uint(rint(in.v1)) + 6 * uint(in.v3.x) + 4 * uint(in.v3.y) + 1 * uint(in.v3.w), 6 * uint(rint(in.v2.z)) + 8 * uint(rint(in.v2.w)) + 4 * uint(in.v0.x) + 5 * uint(rint(in.v4)) + 7 * uint(in.v3.z));
}

struct Inner21_2 {
    char4 i0;
};

struct Payload21 {
    long3 m0[3];
    char2 m1[5];
    uint who;
    Inner21_2 m2[2];
};

[[object]] void launches_21(uint3 g [[threadgroup_position_in_grid]], object_data Payload21 &q [[payload]], mesh_grid_properties mg, constant uint *by [[buffer(0)]], ushort t [[thread_index_in_threadgroup]]) {
    if (t == 1) { uint i = 0; q.m2[0].i0 = char4(char(7 + 0 * g.x + 2 * i), char(4 + 2 * g.x + 0 * i), char(6 + 0 * g.x + 1 * i), char(5 + 2 * g.x + 0 * i)); }
    for (uint i = t; i < 3; i += 2) q.m0[i] = long3(long(3 + 1 * g.x + 0 * i), long(7 + 2 * g.x + 2 * i), long(4 + 1 * g.x + 1 * i));
    if (t == 0) { uint i = 0; q.m2[1].i0 = char4(char(1 + 0 * g.x + 0 * i), char(1 + 1 * g.x + 1 * i), char(2 + 0 * g.x + 2 * i), char(1 + 1 * g.x + 1 * i)); }
    if (t == 1) q.who = g.x + by[0];
    if (t == 1) for (uint i = 0; i < 5; i++) q.m1[i] = char2(char(3 + 0 * g.x + 1 * i), char(1 + 2 * g.x + 1 * i));
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 1) q.m1[(by[1] * 6) % 5].x = char(uint(q.m2[1].i0[by[2]]));
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 0) q.m0[1].x = long(uint(q.m2[0].i0.z));
    if (t == 1) mg.set_threadgroups_per_grid(uint3(1, 1, 1));
}

struct Vertex21 {
    float4 pos [[position]];
    short v0 [[flat]];
    ushort v1 [[flat]];
    int2 v2 [[flat]];
    uint2 v3 [[flat]];
    uint v4 [[flat]];
    uint v5 [[flat]];
};

struct Primitive21 {
    short3 p0 [[flat]];
    short3 p1 [[flat]];
    ushort p2 [[flat]];
};

[[mesh]] void makes_21(const object_data Payload21 &q [[payload]], ushort t [[thread_index_in_threadgroup]], constant uint *by [[buffer(0)]], uint3 g [[threadgroup_position_in_grid]], mesh<Vertex21, Primitive21, 4, 2, topology::triangle> m) {
    uint4 s = 0;
    { Payload21 held = q; s.z += uint(held.m0[1].z); }
    { Payload21 held = q; s.x += uint(held.m2[1].i0[by[3]]); }
    s.y += 1 * uint(q.m2[0].i0.y);
    for (uint i = 0; i < 5; i++) s.w += uint(q.m1[i].y);
    s.x += 2 * uint(q.m2[1].i0.y);
    s.w += 2 * uint(q.m1[by[2]].y);
    s.w += 2 * uint(q.m1[(by[1] * 6) % 5].y);
    if (uint(q.m1[(by[1] * 5) % 5].x) > 2) s.z += 1 * uint(q.m1[(by[1] * 8) % 5][by[1]]);
    for (uint i = 0; i < 5; i++) s.x += uint(q.m1[i].x);
    s += g.x + by[0];
    for (uint i = t; i < 2; i += 2) { uint z = i / 2; Primitive21 o; o.p1 = short3((s.x + z * 2 + 0) & 63, (s.w + z * 1 + 5) & 63, (s.z + z * 2 + 6) & 63); o.p0 = short3((s.x + z * 1 + 6) & 63, (s.z + z * 4 + 3) & 63, (s.y + z * 1 + 6) & 63); o.p2 = ushort((s.x + z * 3 + 7) & 63); m.set_primitive(i, o); }
    for (uint i = t; i < 4; i += 2) { uint v = i & 3, z = i / 4; Vertex21 o; o.pos = float4(-1.0f + 2.0f * float(((q.who * 1 + g.x) * 1 + z) + (v & 1)) / 2.0f, (v & 2) ? 1.0f : -1.0f, 0.5f, 1.0f); o.v5 = uint((s.w + z * 3 + 3) & 63); o.v2 = int2((s.z + z * 1 + 4) & 63, (s.w + z * 4 + 2) & 63); o.v0 = short((s.w + z * 3 + 4) & 63); o.v1 = ushort((s.y + z * 1 + 4) & 63); o.v3 = uint2((s.x + z * 2 + 0) & 63, (s.z + z * 3 + 1) & 63); o.v4 = uint((s.y + z * 2 + 2) & 63); m.set_vertex(i, o); }
    if (t == 1) m.set_primitive_count(2);
    for (uint i = t; i < 6; i += 2) { const uint order[6] = {0, 1, 2, 2, 1, 3}; m.set_index(i, uchar(i / 6 * 4 + order[i % 6])); }
}

struct Taken21 {
    Vertex21 v;
    Primitive21 p;
};

fragment uint4 tells_21(Taken21 in [[stage_in]]) {
    return uint4(7 * uint(in.v.v2.x) + 3 * uint(in.p.p1.x) + 5 * uint(in.p.p1.y) + 2 * uint(in.p.p2), 6 * uint(in.v.v3.x) + 3 * uint(in.v.v3.y), 1 * uint(in.v.v1) + 1 * uint(in.v.v5) + 6 * uint(in.p.p0.x) + 2 * uint(in.p.p0.y) + 6 * uint(in.p.p1.z), 7 * uint(in.v.v0) + 3 * uint(in.v.v2.y) + 7 * uint(in.v.v4) + 3 * uint(in.p.p0.z));
}

struct Inner22_0 {
    half2x3 i0;
};

struct Payload22 {
    Inner22_0 m0[2];
    ulong m1;
    uint who;
};

[[object]] void launches_22(uint3 g [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]], mesh_grid_properties mg, constant uint *by [[buffer(0)]], object_data Payload22 &q [[payload]]) {
    if (t == 0) { uint i = 0; q.m1 = ulong(10 + 2 * g.x + 0 * i); }
    if (t == 0) { uint i = 0; q.m0[0].i0 = half2x3(half3(half(7 + 2 * g.x + 1 * i), half(9 + 0 * g.x + 0 * i), half(2 + 2 * g.x + 2 * i)), half3(half(9 + 2 * g.x + 2 * i), half(7 + 2 * g.x + 1 * i), half(8 + 2 * g.x + 1 * i))); }
    if (t == 3) { uint i = 0; q.m0[1].i0 = half2x3(half3(half(10 + 1 * g.x + 0 * i), half(5 + 0 * g.x + 0 * i), half(4 + 0 * g.x + 0 * i)), half3(half(3 + 2 * g.x + 1 * i), half(7 + 2 * g.x + 0 * i), half(10 + 0 * g.x + 2 * i))); }
    if (t == 3) q.who = g.x + by[0];
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 3) q.m0[0].i0[0].y = half(uint(q.m1));
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 0) { half2x3 held = q.m0[1].i0; held[0].x = half(5); q.m0[1].i0 = held; }
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 1) q.m1 = ulong(uint(rint(q.m0[1].i0[0].x)));
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 1) q.m0[0].i0[1].y = half(uint(q.m1));
    if (t == 2) mg.set_threadgroups_per_grid(uint3(2, 1, 1));
}

struct Vertex22 {
    float4 pos [[position]];
    ushort v0 [[flat]];
    uint v1 [[flat]];
    half v2 [[center_no_perspective]];
    float4 v3 [[centroid_perspective]];
};

struct Primitive22 {
    uint p0;
    ushort3 p1 [[flat]];
};

[[mesh]] void makes_22(constant uint *by [[buffer(0)]], mesh<Vertex22, Primitive22, 11, 5, topology::triangle> m, const object_data Payload22 &q [[payload]], ushort t [[thread_index_in_threadgroup]], uint3 g [[threadgroup_position_in_grid]]) {
    uint4 s = 0;
    { Payload22 held = q; s.z += uint(held.m1); }
    { half2x3 held = q.m0[1].i0; s.w += uint(rint(held[1].y)); }
    { half2x3 held = q.m0[1].i0; s.z += uint(rint(held[0][by[0]])); }
    s += g.x + by[0];
    for (uint i = t; i < 4; i += 2) { uint z = i / 2; Primitive22 o; o.p1 = ushort3((s.w + z * 1 + 6) & 63, (s.y + z * 4 + 4) & 63, (s.y + z * 2 + 6) & 63); o.p0 = uint((s.w + z * 1 + 8) & 63); m.set_primitive(i, o); }
    if (t == 0) m.set_primitive_count(4);
    if (t == 1) { m.set_index(0, uchar(0)); m.set_index(1, uchar(1)); m.set_index(2, uchar(2)); m.set_index(3, uchar(2)); m.set_index(4, uchar(1)); m.set_index(5, uchar(3)); m.set_index(6, uchar(4)); m.set_index(7, uchar(5)); m.set_index(8, uchar(6)); m.set_index(9, uchar(6)); m.set_index(10, uchar(5)); m.set_index(11, uchar(7)); }
    for (uint i = t; i < 8; i += 2) { uint v = i & 3, z = i / 4; Vertex22 o; o.pos = float4(-1.0f + 2.0f * float(((q.who * 2 + g.x) * 2 + z) + (v & 1)) / 4.0f, (v & 2) ? 1.0f : -1.0f, 0.5f, 1.0f); o.v2 = half((s.y + z * 4 + 8) & 63); o.v3 = float4((s.x + z * 4 + 2) & 63, (s.z + z * 1 + 4) & 63, (s.y + z * 3 + 1) & 63, (s.z + z * 4 + 1) & 63); o.v0 = ushort((s.z + z * 3 + 1) & 63); o.v1 = uint((s.z + z * 4 + 3) & 63); m.set_vertex(i, o); }
}

struct Taken22 {
    float4 pos [[position]];
    uint p0 [[flat]];
    ushort v0 [[flat]];
    float4 v3 [[centroid_perspective]];
    uint v1 [[flat]];
    ushort3 p1 [[flat]];
    half v2 [[center_no_perspective]];
};

fragment uint4 tells_22(Taken22 in [[stage_in]]) {
    return uint4(8 * uint(in.p0) + 6 * uint(rint(in.v3.z)) + 8 * uint(in.v1) + 8 * uint(in.p1.y) + 6 * uint(rint(in.v2)), 2 * uint(in.v0) + 2 * uint(in.p1.x), 5 * uint(in.p1.z), 2 * uint(rint(in.v3.x)) + 3 * uint(rint(in.v3.y)) + 4 * uint(rint(in.v3.w)));
}

struct Inner23_1 {
    long4 i0;
    char i1[3];
};

struct Payload23 {
    short3 m4[9];
    uchar3 m3;
    Inner23_1 m1[2];
    char m0[17];
    uint who;
    half4 m2[9];
};

[[object]] void launches_23(uint t [[thread_index_in_threadgroup]], object_data Payload23 &q [[payload]], uint3 g [[threadgroup_position_in_grid]], mesh_grid_properties mg, constant uint *by [[buffer(0)]]) {
    if (t == 2) { uint i = 0; q.m1[1].i0 = long4(long(5 + 0 * g.x + 2 * i), long(1 + 1 * g.x + 2 * i), long(3 + 1 * g.x + 0 * i), long(5 + 0 * g.x + 2 * i)); }
    if (t == 6) for (uint i = 0; i < 17; i++) q.m0[i] = char(2 + 1 * g.x + 1 * i);
    if (t == 3) for (uint i = 0; i < 3; i++) q.m1[0].i1[i] = char(10 + 0 * g.x + 2 * i);
    for (uint i = t; i < 9; i += 7) q.m4[i] = short3(short(1 + 0 * g.x + 0 * i), short(5 + 1 * g.x + 1 * i), short(10 + 2 * g.x + 2 * i));
    if (t == 0) for (uint i = 0; i < 3; i++) q.m1[1].i1[i] = char(1 + 2 * g.x + 2 * i);
    for (uint i = t; i < 9; i += 7) q.m2[i] = half4(half(8 + 0 * g.x + 0 * i), half(11 + 2 * g.x + 2 * i), half(7 + 2 * g.x + 2 * i), half(8 + 1 * g.x + 1 * i));
    if (t == 6) { uint i = 0; q.m1[0].i0 = long4(long(8 + 0 * g.x + 1 * i), long(11 + 1 * g.x + 1 * i), long(1 + 1 * g.x + 0 * i), long(1 + 1 * g.x + 2 * i)); }
    if (t == 0) { uint i = 0; q.m3 = uchar3(uchar(7 + 0 * g.x + 1 * i), uchar(1 + 1 * g.x + 0 * i), uchar(6 + 0 * g.x + 0 * i)); }
    if (t == 3) q.who = g.x + by[0];
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 4) q.m0[by[13]] = char(q.m0[by[13]] + char(2));
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 0) q.m1[1].i1[by[1]] = char(uint(q.m4[(by[1] * 11) % 9].z));
    threadgroup_barrier(mem_flags::mem_object_data);
    if (t == 2) q.m2[8][by[1]] = half(q.m2[8][by[1]] + half(1));
    if (t == 2) mg.set_threadgroups_per_grid(uint3(2, 1, 1));
}

struct Vertex23 {
    float4 pos [[position]];
    uint3 v0 [[flat]];
    ushort v1 [[flat]];
    short3 v2 [[flat]];
};

static void sets_23(mesh<Vertex23, void, 16, 9, topology::triangle> m, uint4 s, uint t, uint3 g, const object_data Payload23 &q) {
    if (t == 0) m.set_primitive_count(8);
    if (t == 1) { m.set_index(0, uchar(0)); m.set_index(1, uchar(1)); m.set_index(2, uchar(2)); m.set_index(3, uchar(2)); m.set_index(4, uchar(1)); m.set_index(5, uchar(3)); m.set_index(6, uchar(4)); m.set_index(7, uchar(5)); m.set_index(8, uchar(6)); m.set_index(9, uchar(6)); m.set_index(10, uchar(5)); m.set_index(11, uchar(7)); m.set_index(12, uchar(8)); m.set_index(13, uchar(9)); m.set_index(14, uchar(10)); m.set_index(15, uchar(10)); m.set_index(16, uchar(9)); m.set_index(17, uchar(11)); m.set_index(18, uchar(12)); m.set_index(19, uchar(13)); m.set_index(20, uchar(14)); m.set_index(21, uchar(14)); m.set_index(22, uchar(13)); m.set_index(23, uchar(15)); }
    for (uint i = t; i < 16; i += 2) { uint v = i & 3, z = i / 4; Vertex23 o; o.pos = float4(-1.0f + 2.0f * float(((q.who * 2 + g.x) * 4 + z) + (v & 1)) / 16.0f, (v & 2) ? 1.0f : -1.0f, 0.5f, 1.0f); o.v1 = ushort((s.x + z * 1 + 5) & 63); o.v2 = short3((s.z + z * 2 + 2) & 63, (s.w + z * 3 + 8) & 63, (s.z + z * 1 + 8) & 63); o.v0 = uint3((s.y + z * 4 + 8) & 63, (s.y + z * 3 + 5) & 63, (s.y + z * 3 + 3) & 63); m.set_vertex(i, o); }
}

[[mesh]] void makes_23(ushort t [[thread_index_in_threadgroup]], mesh<Vertex23, void, 16, 9, topology::triangle> m, uint3 g [[threadgroup_position_in_grid]], const object_data Payload23 &q [[payload]], constant uint *by [[buffer(0)]]) {
    uint4 s = 0;
    s.z += 2 * uint(rint(q.m2[by[1]].z));
    for (uint i = 0; i < 17; i++) s.z += uint(q.m0[i]);
    s.w += 1 * uint(q.m1[0].i0[by[1]]);
    { Payload23 held = q; s.x += uint(held.m4[(by[1] * 14) % 9][by[0]]); }
    s.y += 1 * uint(q.m1[1].i1[(by[1] * 3) % 3]);
    s.x += 3 * uint(q.m1[1].i0[by[3]]);
    if (uint(q.m1[1].i0[by[1]]) > 4) s.x += 3 * uint(rint(q.m2[by[6]].x));
    s.y += 1 * uint(q.m1[0].i1[(by[1] * 3) % 3]);
    s.x += 1 * uint(q.m1[0].i1[2]);
    s += g.x + by[0];
    sets_23(m, s, t, g, q);
}

struct Taken23 {
    float4 pos [[position]];
    ushort v1 [[flat]];
    uint3 v0 [[flat]];
    short3 v2 [[flat]];
};

fragment uint4 tells_23(Taken23 in [[stage_in]]) {
    return uint4(2 * uint(in.v0.x), 6 * uint(in.v0.z), 5 * uint(in.v1) + 4 * uint(in.v2.x), 1 * uint(in.v0.y) + 3 * uint(in.v2.y) + 1 * uint(in.v2.z));
}
