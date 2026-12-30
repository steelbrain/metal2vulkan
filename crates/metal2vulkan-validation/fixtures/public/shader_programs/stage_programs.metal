// metal-std: metal4.0
//
// Owned fixture: draws of whole small programs, drawn by lot by
// scripts/drawn-programs/stage_functions.py. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// The two triangles that cover a target.
vertex float4 covers(uint v [[vertex_id]]) {
    return float4(float(v & 1u) * 2.0f - 1.0f, float(v >> 1u) * 2.0f - 1.0f, 0.0f, 1.0f);
}

struct Two { half x; float2 y; };
struct Rec { float a; half3 b; packed_float2 c; half d; packed_float3 e; int4 g; packed_half4 h; float i[3]; float4 m[3]; uchar4 n; Two q; packed_short3 r; ushort s[3]; ulong u; };
constexpr sampler near(filter::nearest, address::clamp_to_edge, coord::pixel);
// A multiple of 1/8 in [-16, 16).
template <typename T> static T fold(T x) { x = floor(x * 8) / 8; return x - 32 * floor(x / 32) - 16; }
// A multiple of 1/2 in [-2, 2).
template <typename T> static T few(T x) { x = floor(x * 2) / 2; return x - 4 * floor(x / 4) - 2; }
// What a buffer or a texture held, whatever it was.
static float tame(float x) { return fold(float(as_type<int>(x) >> 12 & 1023)); }
static half tame(half x) { return fold(half(as_type<short>(x) >> 2 & 127)); }
template <typename T> static vec<T, 2> tame(vec<T, 2> x) { return vec<T, 2>(tame(x.x), tame(x.y)); }
template <typename T> static vec<T, 3> tame(vec<T, 3> x) { return vec<T, 3>(tame(x.x), tame(x.y), tame(x.z)); }
template <typename T> static vec<T, 4> tame(vec<T, 4> x) { return vec<T, 4>(tame(x.x), tame(x.y), tame(x.z), tame(x.w)); }
static float unsigned_zero(float x) { return float(int(rint(x * 8))) / 8; }
static half unsigned_zero(half x) { return half(int(rint(x * 8))) / 8; }
template <typename T, int N> static vec<T, N> unsigned_zero(vec<T, N> x) { return vec<T, N>(vec<int, N>(rint(x * 8))) / 8; }
template <typename T> static T copysign_(T a, T b) { return select(-abs(a), abs(a), b >= T(0)); }
template <typename T> static void turn(thread T &x, T y) { T z = x; x = y; if (all(z == x)) x = z; }
template <typename T> __attribute__((noinline)) static void pass(thread T &x, T y) { x = max(x, y); }
template <typename T, int C, int N> static matrix<T, C, N> fewer(matrix<T, C, N> m) { for (int i = 0; i < C; i++) m[i] = few(m[i]); return m; }
struct Mix { float2 p; half3 q; int r; uchar4 s; float3x2 m; short t[3]; ulong u; packed_float3 v; bool w; };
struct Flat { float2 a; int2 b; half4 c; uint2 d; };
constant float TABLE_float[5] = { 0.5, -3.25, 7, 15.875, -16 };
constant half3 TABLE_half3[3] = { half3(1, -2.5, 3), half3(0.125h), half3(-7, 0, 4.5) };
constant short TABLE_short[5] = { 5, -7, 300, -32768, 32767 };
constant uint TABLE_uint[5] = { 0, 1, 0x80000000, 0xffffffff, 77 };
constant uchar TABLE_uchar[5] = { 0, 255, 7, 128, 33 };
constant long TABLE_long[5] = { -1, 0x123456789abcdef, 5, -0x7fffffffffffffff, 1l << 40 };
static Mix made(float a, int b) {
    Mix x = { float2(a, 1), half3(few(half(a))), b, uchar4(b, b >> 8, 3, 4), float3x2(1), { short(b), 2, short(b >> 3) }, ulong(b) * 0x100000001ul, packed_float3(a, 2, a), b > 5 };
    return x;
}
__attribute__((always_inline)) static Mix turned(Mix x, uint n) {
    x.p = x.p.yx; x.r = int(uint(x.r) + n); x.t[n % 3] = short(x.r); x.m[n % 3] = few(x.p); x.w = !x.w; x.v[n % 3] = few(x.v.x);
    return x;
}
static void bump(thread Mix &x, int n) { x.u += ulong(n); x.s = x.s.wzyx; x.q[uint(n) % 3u] = 2.5h; thread short *t = x.t + uint(n) % 3u; *t = short(*t ^ n); }
static float sum(thread const Mix &x) { return fold(x.p.x + x.p.y + float(x.q.x + x.q.y) + float(x.q.z) + float(x.r & 15) + float(x.t[1] & 7) + x.m[2].x + x.v.y + (x.w ? 1 : 0)); }
static float weight(device const Rec &r) { return fold(tame(r.i[1]) + tame(r.m[1].z) + float(r.r[2] & 7) + float(r.u & 3)); }

fragment void drawn_0(device const float *words [[buffer(0)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], device atomic_uint *au [[buffer(4)]], device atomic_int *ai [[buffer(5)]], float4 pixel [[position]], texture2d<half> t0 [[texture(0)]], depth2d<float> t2 [[texture(2)]]) {
    uint tid = uint(pixel.y) * 8u + uint(pixel.x);
    uint lid = tid % 16u;
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    for (uint c6 = 0; c6 < 2u; c6++) {
        Mix s7 = made(float(half(1.5h)), (any(bool2(false, true)) ? int(v4 | v4) : int(uint(v4) + uint(v4))));
        v3 = fmod(fold((fold(round(v3)) + float3(1))), float3(2));
        uint v8 = atomic_load_explicit(&au[32u + tid], memory_order_relaxed);
        for (uint c9 = 0; c9 < 4u && !atomic_compare_exchange_weak_explicit(&au[32u + tid], &v8, uint(v8 ^ as_type<uint>(abs(v1))), memory_order_relaxed, memory_order_relaxed); c9++) { }
        float2 v10 = fold((float2(select(bool2(false, true), bool2(false, false), bool2(false, true))) - float2(tame(t2.sample(near, (float2(uint2(uint(120)) % uint2(2u, 1u)) + 0.5f), int2(1, -1))))));
        float3x4 m11 = float3x4(few(float4(15)), few(fold((float4(0.5) + float4(1)))), few(select(float4(-1), float4(-1), bool4(false))));
        half v12 = fold((round(fold(fma(half(-1), few(half(0.125h)), half(1)))) + step(rint(half(-7.5h)), tame(t0.read(uint2(uint(31), uint(5)) % uint2(4u))).w)));
        if ((long(-1) <= long(15))) break;
    }
    Mix s13 = made(float(half(15)), int(uint(int(min(uint(7), uint(0xffff0000u)) / uint((uint(7) & uint(15)) + uint(1)))) + uint(ctz(int(2)))));
    if (any((bool3(true, false, false) || bool3(true, false, true)))) {
        keep[tid].r = short3(uchar3(uchar3(uchar(5)) / uchar3((uchar3(uchar(7), uchar(1), uchar(31)) & uchar3(15)) + uchar3(1))));
        float4x4 m14 = float4x4(few(float4(15)), few(fmod(float4(-0.5), float4(1))), few(fold(ldexp(float4(0.25), int4(-1)))), few((float4(15) - float4(1))));
        v5[(as_type<uint>(abs(float(4)))) % 2u] = ushort(ushort(ushort(3) / ushort((ushort(100) & ushort(15)) + ushort(1))) | ushort(ushort(0) / ushort((ushort(-1) & ushort(15)) + ushort(1))));
        m14[(mad24((lid & uint(0xfff)), (uint(-1) & uint(0x7ff)), tid)) % 4u][(uint(min(lid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1)))) % 4u] = m14[(uint(120)) % 4u][(lid) % 4u];
        int2 v16; float2 v15 = fold(frexp((abs(float2(tame(t2.sample(near, (float2(uint2(uint(3)) % uint2(2u, 1u)) + 0.5f))))) + float2(1)), v16));
    }
    v3 = fold(ldexp(fold((v3 + float3(float(0), v1, float(0)))), int3(1)));
    long2 v17 = long2(ulong2(long2(select(bool2(true), bool2(false), bool2(false, true)))) + ulong2(long2(ulong2(bool2(true, true)) / ulong2((ulong2(ulong2(ulong(31), ulong(120)) / ulong2((ulong2(ulong(-1), ulong(-1)) & ulong2(15)) + ulong2(1))) & ulong2(15)) + ulong2(1)))));
    packed_float3 k18 = packed_float3(float3(tame(t0.sample(near, (float2(uint2(uint(-1)) % uint2(4u)) + 0.5f), level(0.0f))).wxz));
    ulong4 v19 = min(ulong4(floor(float4(bool4(false))) + 16), ulong4(ulong4(ulong4(ulong(15), ulong(15), ulong(2), ulong(5)) / ulong4((ulong4(ulong(-1)) & ulong4(15)) + ulong4(1)))));
    int v20 = atomic_load_explicit(&ai[32u + tid], memory_order_relaxed);
    for (uint c21 = 0; c21 < 4u && !atomic_compare_exchange_weak_explicit(&ai[32u + tid], &v20, int(v20 ^ rhadd(v4, v4)), memory_order_relaxed, memory_order_relaxed); c21++) { }
    v5 = rotate(ushort2((float2(4) > float2(2))), ushort2(select(v5, v5, bool2(true))));
    s13.t[(uint(min(tid, uint(0xffff0000u)) / uint((uint(-1) & uint(15)) + uint(1)))) % 3u] = short(7);
    short v22 = s13.t[(as_type<uint>(abs(v1))) % 3u];
    atomic_fetch_min_explicit(&au[8u + (uint(uint(lid) - uint(uint(7)))) % 4u], uint(floor(fmod(v1, float(1))) + 16), memory_order_relaxed);
    half v23 = tame(t0.sample(near, (float2(uint2(uint2(uint2(uint(7), uint(31))) * uint2(uint2(uint(2), uint(7)))) % uint2(4u)) + 0.5f), int2(2, 0))).z;
    float3x3 m24 = float3x3(few(fold((float3(-2) * few(v3)))), few(v3), few(fold(mix(v3, v3, float3(0.5)))));
    atomic_fetch_add_explicit(&au[0u + (as_type<uint>(abs(v1))) % 4u], uint(uint(uint(tid) - uint(tid)) | uint(char(2))), memory_order_relaxed);
    uint h = 2166136261u;
    h = (h ^ uint(s13.r) ^ uint(s13.u >> 32) ^ as_type<uint>(s13.s) ^ uint(ushort(s13.t[0])) << 8 ^ uint(s13.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s13) * 8))) * 16777619u;
    h = (h ^ uint(int(dot(m24[0] * 2, float3(1)) + 0))) * 16777619u;
    h = (h ^ uint(int(dot(m24[1] * 2, float3(1)) + 1))) * 16777619u;
    h = (h ^ uint(int(dot(m24[2] * 2, float3(1)) + 2))) * 16777619u;
    h = (h ^ uint(int(k18[0] * 8))) * 16777619u;
    h = (h ^ uint(int(k18[1] * 8))) * 16777619u;
    h = (h ^ uint(int(k18[2] * 8))) * 16777619u;
    h = (h ^ uint(int(rint(v1 * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.w * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.z * 8)))) * 16777619u;
    h = (h ^ uint(v4)) * 16777619u;
    h = (h ^ uint(v5.x)) * 16777619u;
    h = (h ^ uint(v5.y)) * 16777619u;
    h = (h ^ uint(v17.x)) * 16777619u;
    h = (h ^ uint(ulong(v17.x) >> 32)) * 16777619u;
    h = (h ^ uint(v17.y)) * 16777619u;
    h = (h ^ uint(ulong(v17.y) >> 32)) * 16777619u;
    h = (h ^ uint(v19.x)) * 16777619u;
    h = (h ^ uint(ulong(v19.x) >> 32)) * 16777619u;
    h = (h ^ uint(v19.y)) * 16777619u;
    h = (h ^ uint(ulong(v19.y) >> 32)) * 16777619u;
    h = (h ^ uint(v19.z)) * 16777619u;
    h = (h ^ uint(ulong(v19.z) >> 32)) * 16777619u;
    h = (h ^ uint(v19.w)) * 16777619u;
    h = (h ^ uint(ulong(v19.w) >> 32)) * 16777619u;
    h = (h ^ uint(v20)) * 16777619u;
    h = (h ^ uint(v22)) * 16777619u;
    h = (h ^ uint(int(rint(v23 * 8)))) * 16777619u;
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    keep[tid].r[0] = short(tid);
    atomic_fetch_add_explicit(&au[31], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&ai[31], 1, memory_order_relaxed);
    h = h * 31u + uint(t0.read(uint2(tid & 1u, 0u)).x * 8);
    h = h * 31u + uint(t2.read(uint2(tid & 1u, 0u)) * 8);
    out[tid] = h;
}


vertex void drawn_1(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device uint *out [[buffer(3)]], uint tid [[vertex_id]], texture2d<half> t0 [[texture(0)]]) {
    uint lid = tid % 16u;
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    Mix s6 = made(fold(fma(v1, few(v1), v1)), ((false ? false : false) ? int(uint(v4) - uint(v4)) : int(uint(v4) * uint(v4))));
    uint v7 = as_type<uint>(abs(fold((v1 - fma(v1, few(v1), v1)))));
    s6.t[(uint(uint(lid) + uint(v7))) % 3u] = short(-1);
    short v8 = s6.t[(uint(min(tid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1)))) % 3u];
    float v9 = fold(((float(true) - dot(float2(15), few(float2(2)))) - fmax(v1, (v1 + v1))));
    uchar4 v10 = uchar4(uchar(uchar(uchar(-1)) * uchar(uchar(-1))), uchar(false), uchar(uchar(3) / uchar((uchar(0) & uchar(15)) + uchar(1))), popcount(uchar(0)));
    float v11 = tame(float(in[(clz(uint(2))) % 16u].i[1]));
    half3x3 m12 = half3x3(few(fold(ldexp(half3(7), int3(0)))), few(tame(t0.sample(near, (float2(uint2(uint(120), uint(-1)) % uint2(4u)) + 0.5f), int2(1, 1))).zyx), few(half3(v3)));
    v3 = fold(select(float3(v1, v11, v11), fma(fold((v3 * few(v3))), few(fold((v3 * few(v3)))), v3), select(!(bool3(true)), (ulong3(ulong(-1), ulong(100), ulong(-1)) == ulong3(ulong(100))), (bool3(true) || bool3(true)))));
    uchar4 v13 = uchar4(uchar4(uchar4(v10 >> (v10 & uchar4(7))) / uchar4((uchar4(v10 / uchar4((v10 & uchar4(15)) + uchar4(1))) & uchar4(15)) + uchar4(1))) / uchar4((uchar4(uchar(15), uchar(120), uchar(31), uchar(-1)) & uchar4(15)) + uchar4(1)));
    uint h = 2166136261u;
    h = (h ^ uint(s6.r) ^ uint(s6.u >> 32) ^ as_type<uint>(s6.s) ^ uint(ushort(s6.t[0])) << 8 ^ uint(s6.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s6) * 8))) * 16777619u;
    h = (h ^ uint(int(dot(m12[0] * 2, half3(1)) + 0))) * 16777619u;
    h = (h ^ uint(int(dot(m12[1] * 2, half3(1)) + 1))) * 16777619u;
    h = (h ^ uint(int(dot(m12[2] * 2, half3(1)) + 2))) * 16777619u;
    h = (h ^ uint(int(rint(v1 * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.w * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.z * 8)))) * 16777619u;
    h = (h ^ uint(v4)) * 16777619u;
    h = (h ^ uint(v5.x)) * 16777619u;
    h = (h ^ uint(v5.y)) * 16777619u;
    h = (h ^ uint(v7)) * 16777619u;
    h = (h ^ uint(v8)) * 16777619u;
    h = (h ^ uint(int(rint(v9 * 8)))) * 16777619u;
    h = (h ^ uint(v10.x)) * 16777619u;
    h = (h ^ uint(v10.y)) * 16777619u;
    h = (h ^ uint(v10.z)) * 16777619u;
    h = (h ^ uint(v10.w)) * 16777619u;
    h = (h ^ uint(int(rint(v11 * 8)))) * 16777619u;
    h = (h ^ uint(v13.x)) * 16777619u;
    h = (h ^ uint(v13.y)) * 16777619u;
    h = (h ^ uint(v13.z)) * 16777619u;
    h = (h ^ uint(v13.w)) * 16777619u;
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    h = h * 31u + uint(in[tid % 16u].g.x);
    h = h * 31u + uint(t0.read(uint2(tid & 1u, 0u)).x * 8);
    out[tid] = h;
}


fragment void drawn_2(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], float4 pixel [[position]]) {
    uint tid = uint(pixel.y) * 8u + uint(pixel.x);
    uint lid = tid % 16u;
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    Mix s6 = made(fold((v1 / 0.25)), int(uint(int(uint(v4) - uint(v4))) + uint(int(ushort(5)))));
    uint3 v7 = uint3(min(uint3(as_type<uint3>(abs(v3)) | uint3(uint3(uint(2), uint(120), uint(-1)) ^ uint3(uint(120)))), uint3(0xffff0000u)) / uint3((uint3(uint(-1), uint(1), uint(-1)) & uint3(15)) + uint3(1)));
    char v8 = char(31);
    keep[tid].u = ulong(reverse_bits(ulong(31)) >> (ulong(floor(half(1)) + 16.0h) & ulong(63)));
    v8 = (bool(uchar(uchar(15) / uchar((uchar(-1) & uchar(15)) + uchar(1))) & 1) ? ((short(100) >= short(-1)) ? char(uchar(5) / uchar((uchar(3) & uchar(15)) + uchar(1))) : clz(v8)) : char(uchar(uchar(5) / uchar((uchar(120) & uchar(15)) + uchar(1))) / uchar((uchar(false) & uchar(15)) + uchar(1))));
    float3 v9 = float3(7);
    v8 = char(uchar(char(uchar(uchar(1) / uchar((uchar(3) & uchar(15)) + uchar(1))) / uchar(((true ? uchar(-1) : uchar(100)) & uchar(15)) + uchar(1)))) - uchar(char(TABLE_uchar[(tid) % 5u] / uchar((uchar(uchar(uchar(1)) + uchar(uchar(120))) & uchar(15)) + uchar(1)))));
    device const Rec &r10 = in[(uint(min(lid, uint(0xffff0000u)) / uint((uint(0) & uint(15)) + uint(1)))) % 16u];
    float v11 = tame(float(r10.i[1]));
    float v12 = weight(r10);
    uint4 a13[5] = { uint4(lid, tid, lid, lid), uint4(lid, lid, lid, lid), uint4(tid, tid, lid, uint(100)), uint4(uint4(uint(-1), uint(-1), uint(-1), uint(100)) >> (uint4(uint(31)) & uint4(31))), uint4(uint4(uint(0)) >> (uint4(uint(2)) & uint4(31))) };
    v2 = fold((sign((half2x4(few(half4(0.125h)), few(v2)) * few(half2(-2)))) - half4(half(3), half(1), half(1), half(4))));
    bool2 a14[5] = { bool2(false, true), (half2(3) != half2(0)), (float2(1.5) > float2(-0.5)), (bool2(false, true) && bool2(true, true)), bool2(false) };
    Mix s15 = made(v12, int(int(v4 >> (v4 & int(31))) & int(long(-1))));
    ushort4 a16[5] = { ushort4(ushort4(ushort(-1)) / ushort4((ushort4(ushort(31), ushort(0), ushort(31), ushort(-1)) & ushort4(15)) + ushort4(1))), ushort4(ushort4(ushort4(ushort(100))) - ushort4(ushort4(ushort(15), ushort(-1), ushort(1), ushort(5)))), ushort4(ushort4(ushort(31)) / ushort4((ushort4(ushort(-1), ushort(0), ushort(1), ushort(-1)) & ushort4(15)) + ushort4(1))), v5.yyyx, min(ushort4(ushort(2), ushort(5), ushort(0), ushort(3)), ushort4(ushort(-1))) };
    uint h = 2166136261u;
    h = (h ^ uint(s6.r) ^ uint(s6.u >> 32) ^ as_type<uint>(s6.s) ^ uint(ushort(s6.t[0])) << 8 ^ uint(s6.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s6) * 8))) * 16777619u;
    h = (h ^ uint(s15.r) ^ uint(s15.u >> 32) ^ as_type<uint>(s15.s) ^ uint(ushort(s15.t[0])) << 8 ^ uint(s15.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s15) * 8))) * 16777619u;
    h = (h ^ uint(int(rint(v1 * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.w * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.z * 8)))) * 16777619u;
    h = (h ^ uint(v4)) * 16777619u;
    h = (h ^ uint(v5.x)) * 16777619u;
    h = (h ^ uint(v5.y)) * 16777619u;
    h = (h ^ uint(v7.x)) * 16777619u;
    h = (h ^ uint(v7.y)) * 16777619u;
    h = (h ^ uint(v7.z)) * 16777619u;
    h = (h ^ uint(v8)) * 16777619u;
    h = (h ^ uint(int(rint(v9.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v9.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v9.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v11 * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v12 * 8)))) * 16777619u;
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    h = h * 31u + uint(in[tid % 16u].g.x);
    keep[tid].r[0] = short(tid);
    out[tid] = h;
}


vertex void drawn_3(device const float *words [[buffer(0)]], device uint *out [[buffer(3)]], uint tid [[vertex_id]], texture2d<half> t0 [[texture(0)]]) {
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    short4 v6 = short4(short(-1));
    v2 = clamp((fmax(v2, v2) - tame(t0.sample(near, (float2(uint2(uint(1), uint(3)) % uint2(4u)) + 0.5f), level(0.0f))).xwyw), half4(-4), half4(0.5));
    v3 = cross(few(fold((v3.zyz * few(fold((v3 - v3)))))), few(fold((fold(ldexp(v3, int3(0))) * few(fmod(float3(7), float3(2)))))));
    char v7 = char(uchar((false ? uchar(-1) : uchar(5)) / uchar((uchar(uchar(uchar(5)) - uchar(uchar(100))) & uchar(15)) + uchar(1))) / uchar((uchar(2) & uchar(15)) + uchar(1)));
    short3 a8[2] = { short3(ushort3(ushort(1)) / ushort3((ushort3(ushort(-1), ushort(-1), ushort(-1)) & ushort3(15)) + ushort3(1))), short3(short(-1)) };
    v5[(tid) % 2u] = as_type<ushort>(abs(half(v1)));
    uint h = 2166136261u;
    h = (h ^ uint(int(rint(v1 * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.w * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.z * 8)))) * 16777619u;
    h = (h ^ uint(v4)) * 16777619u;
    h = (h ^ uint(v5.x)) * 16777619u;
    h = (h ^ uint(v5.y)) * 16777619u;
    h = (h ^ uint(v6.x)) * 16777619u;
    h = (h ^ uint(v6.y)) * 16777619u;
    h = (h ^ uint(v6.z)) * 16777619u;
    h = (h ^ uint(v6.w)) * 16777619u;
    h = (h ^ uint(v7)) * 16777619u;
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    h = h * 31u + uint(t0.read(uint2(tid & 1u, 0u)).x * 8);
    out[tid] = h;
}


fragment void drawn_4(device const float *words [[buffer(0)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], float4 pixel [[position]]) {
    uint tid = uint(pixel.y) * 8u + uint(pixel.x);
    uint lid = tid % 16u;
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    v2[(uint(uint(lid) + uint(tid))) % 4u] = fold(sign((half(-7.5h) * few(half(7)))));
    long2 a6[6] = { long2(ulong2(ulong(7)) / ulong2((ulong2(ulong(1)) & ulong2(15)) + ulong2(1))), long2(ulong2(ulong(2), ulong(15)) / ulong2((ulong2(ulong(100)) & ulong2(15)) + ulong2(1))), long2(long(2), long(120)), long2(long(31), long(15)), long2(int2(int(2), int(-1))), long2(ulong2(ulong(-1), ulong(3)) / ulong2((ulong2(ulong(7), ulong(-1)) & ulong2(15)) + ulong2(1))) };
    Mix s7 = made(fmax(v1, v1), int(uint(int(ulong(31))) * uint(min(v4, v4))));
    a6[(uint(uint(lid) * uint(lid))) % 6u] = long2(ulong2(long2(long2(long(100)) >> (long2(long(-1), long(7)) & long2(63)))) - ulong2(long2(ulong2(long2(long(5))) + ulong2(long2(long(5))))));
    long2 v8 = a6[(as_type<uint>(abs(float(3)))) % 6u];
    s7 = turned(s7, uint(min(uint(-1), uint(0xffff0000u)) / uint((uint(-1) & uint(15)) + uint(1))));
    turn(v2, fold((v2 - v2)));
    v1 = v1;
    keep[tid].e = unsigned_zero(v3.zxx);
    for (uint c9 = 0; c9 < 4u; c9++) {
        char v10 = char(uchar(uchar(uchar(long(7))) + uchar(uchar(uchar(1) / uchar((uchar(2) & uchar(15)) + uchar(1))))) / uchar((min(uchar(uchar(uchar(2)) + uchar(uchar(7))), (false ? uchar(100) : uchar(2))) & uchar(15)) + uchar(1)));
    }
    Mix s11 = made(fold(rint(v1)), int(int(min(lid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1))) >> (int(min(lid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1))) & int(31))));
    char v12 = char(uchar(short(5)) / uchar((min(min(uchar(120), uchar(2)), uchar(uchar(-1) / uchar((uchar(0) & uchar(15)) + uchar(1)))) & uchar(15)) + uchar(1)));
    ushort3 v13 = ushort3((true ? ushort(120) : ushort(100)), ushort(floor(half(0)) + 16.0h), ushort(false));
    uint h = 2166136261u;
    h = (h ^ uint(s7.r) ^ uint(s7.u >> 32) ^ as_type<uint>(s7.s) ^ uint(ushort(s7.t[0])) << 8 ^ uint(s7.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s7) * 8))) * 16777619u;
    h = (h ^ uint(s11.r) ^ uint(s11.u >> 32) ^ as_type<uint>(s11.s) ^ uint(ushort(s11.t[0])) << 8 ^ uint(s11.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s11) * 8))) * 16777619u;
    h = (h ^ uint(int(rint(v1 * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.w * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.z * 8)))) * 16777619u;
    h = (h ^ uint(v4)) * 16777619u;
    h = (h ^ uint(v5.x)) * 16777619u;
    h = (h ^ uint(v5.y)) * 16777619u;
    h = (h ^ uint(v8.x)) * 16777619u;
    h = (h ^ uint(ulong(v8.x) >> 32)) * 16777619u;
    h = (h ^ uint(v8.y)) * 16777619u;
    h = (h ^ uint(ulong(v8.y) >> 32)) * 16777619u;
    h = (h ^ uint(v12)) * 16777619u;
    h = (h ^ uint(v13.x)) * 16777619u;
    h = (h ^ uint(v13.y)) * 16777619u;
    h = (h ^ uint(v13.z)) * 16777619u;
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    keep[tid].r[0] = short(tid);
    out[tid] = h;
}


vertex void drawn_5(device const float *words [[buffer(0)]], device uint *out [[buffer(3)]], uint tid [[vertex_id]], texture2d<half> t0 [[texture(0)]], texture2d<float> t1 [[texture(1)]]) {
    uint lid = tid % 16u;
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    v5 = ushort2(ushort2(ushort2(v5 / ushort2((v5 & ushort2(15)) + ushort2(1))) / ushort2((as_type<ushort2>(abs(half2(3))) & ushort2(15)) + ushort2(1))) / ushort2((ushort2(ushort2(v5) * ushort2(ushort2(ushort(100), ushort(1)))) & ushort2(15)) + ushort2(1)));
    Mix s6 = made(fold(mix(v1, v1, float(0.5))), extract_bits(as_type<int>(abs(v1)), 3u, 3u));
    uchar v7 = uchar(uchar(popcount(uchar(15)) / uchar((uchar(uchar(15) / uchar((uchar(15) & uchar(15)) + uchar(1))) & uchar(15)) + uchar(1))) / uchar((min(uchar(uchar(3) ^ uchar(1)), uchar(100)) & uchar(15)) + uchar(1)));
    pass(v3, fract(v3));
    v2.x = fold(((half(1) + half(0.125h)) + half(ulong(-1) & ulong(15))));
    v5.x = ushort(-1);
    s6.p = fold((fold((float2(4) + float2(1))) + float2(1)));
    for (uint c8 = 0; c8 < 3u; c8++) {
        s6 = ((false || false) ? s6 : s6);
        half v9 = tame(t0.sample(near, (float2(reverse_bits(uint2(uint(-1))) % uint2(4u)) + 0.5f))).w;
        v3 = v3.yzx;
        float2x4 m10 = float2x4(few(float4(v1, float(-0.5), v1, v1)), few(fold((float4(-2) + float4(1)))));
        for (uint c11 = 0; c11 < 2u; c11++) {
            v4 = v4;
            long3 v12 = long3(long3(select(bool3(true), bool3(true, true, false), bool3(true, true, true))) & long3(ulong3(ulong(7)) / ulong3((ulong3(ulong3(ulong3(ulong(2), ulong(-1), ulong(0))) * ulong3(ulong3(ulong(3), ulong(31), ulong(3)))) & ulong3(15)) + ulong3(1))));
            s6 = ((true && true) ? s6 : s6);
            v5 = ushort2(popcount(ushort2(v5 / ushort2((v5 & ushort2(15)) + ushort2(1)))) / ushort2((v5 & ushort2(15)) + ushort2(1)));
            int v14; float v13 = fold(frexp((abs(fold(((ulong(15) >= ulong(0)) ? (v1 * few(v1)) : tame(t1.sample(near, (float2(uint2(uint(7)) % uint2(2u, 1u)) + 0.5f), int2(0, -2))).z))) + float(1)), v14));
            if ((true && true)) continue;
        }
        s6.m[(uint(lid & lid)) % 3u] = few(clamp(select(float2(-7.5), float2(1), bool2(false)), float2(-1.5), float2(0.5)));
        float2 v15 = s6.m[(uint(absdiff(lid, tid))) % 3u];
        half4 a16[2] = { tame(t0.read(uint2(uint(2), uint(1)) % uint2(4u))).wxwx, fold((v2 / half4(0.5))) };
    }
    packed_ushort2 k17 = packed_ushort2(max(ushort2(bool2(false)), select(v5, ushort2(ushort(5), ushort(0)), bool2(true))));
    float2 v18 = tame(t1.sample(near, (float2(as_type<uint2>(abs(float2(-7.5))) % uint2(2u, 1u)) + 0.5f))).xx;
    float4 a19[5] = { fmax(float4(3), float4(0.5)), float4(bool4(false)), (float4(4) + float4(0.125)), fold((float4(0) / 0.5)), v3.zzyx };
    half4 v20 = half4(v2[uint(-1) % 4u], fract(half(0.125h)), fold(fma(half(-0.5h), few(half(-7.5h)), half(0.25h))), fold(ldexp(half(0.5h), int(-1))));
    uint h = 2166136261u;
    h = (h ^ uint(s6.r) ^ uint(s6.u >> 32) ^ as_type<uint>(s6.s) ^ uint(ushort(s6.t[0])) << 8 ^ uint(s6.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s6) * 8))) * 16777619u;
    h = (h ^ uint(int(k17[0]))) * 16777619u;
    h = (h ^ uint(int(k17[1]))) * 16777619u;
    h = (h ^ uint(int(rint(v1 * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.w * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.z * 8)))) * 16777619u;
    h = (h ^ uint(v4)) * 16777619u;
    h = (h ^ uint(v5.x)) * 16777619u;
    h = (h ^ uint(v5.y)) * 16777619u;
    h = (h ^ uint(v7)) * 16777619u;
    h = (h ^ uint(int(rint(v18.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v18.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v20.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v20.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v20.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v20.w * 8)))) * 16777619u;
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    h = h * 31u + uint(t0.read(uint2(tid & 1u, 0u)).x * 8);
    h = h * 31u + uint(t1.read(uint2(tid & 1u, 0u)).x * 8);
    out[tid] = h;
}


fragment void drawn_6(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], device atomic_uint *au [[buffer(4)]], device atomic_int *ai [[buffer(5)]], float4 pixel [[position]], depth2d<float> t2 [[texture(2)]], texture_buffer<uint, access::read_write> t4 [[texture(4)]]) {
    uint tid = uint(pixel.y) * 8u + uint(pixel.x);
    uint lid = tid % 16u;
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    Mix s6 = made(fmod(v1, float(8)), int(min(tid, uint(0xffff0000u)) / uint((clz(tid) & uint(15)) + uint(1))));
    bool3 v7 = (int3(uint3(ctz(int3(int(1), int(120), int(1)))) * uint3(int3(int3(int(-1), int(0), int(2)) | int3(int(15), int(0), int(-1))))) > as_type<int3>(abs(fold(fma(float3(-0.5), few(v3), v3)))));
    half2 v8 = fold((half2(0.25h) + half2(1)));
    s6 = turned(s6, uint(min(lid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1))));
    if ((fold(round(v1)) == min(v1, v1))) {
        bump(s6, int(uint(v4) * uint(int(1))));
        v8 = half2(sum(s6));
        short3 v9 = (short3(in[(extract_bits(lid, 13u, 13u)) % 16u].r));
        atomic_fetch_and_explicit(&au[12u + (madsat(max((lid & uint(0xfff)), uint(1)), max((tid & uint(0x7ff)), uint(1)), lid)) % 4u], uint(min(char(3), char(0))), memory_order_relaxed);
        v5[(uint(uint(lid) - uint(tid))) % 2u] = ushort((false ? ulong(100) : ulong(1)));
    }
    atomic_fetch_add_explicit(&ai[0u + (uint(false)) % 4u], int(7), memory_order_relaxed);
    s6.w = false;
    float3 a10[6] = { fold((v3 * few(v3))), fold((v3 - v3)), fold(fma(v3, few(v3), v3)), float3(tame(t2.read(uint2(uint(5)) % uint2(2u, 1u)))), float3(float(0.5), v1, v1), (float2x3(few(v3), few(v3)) * few(float2(3))) };
    ulong3 v11 = ulong3(ulong(0), ulong(7), ulong(-1));
    s6 = s6;
    if (any((ulong2(ulong(7)) == ulong2(ulong(0))))) {
        short v12 = short(ushort(2) / ushort((ushort(ushort(ushort(ushort(15)) + ushort(ushort(7))) / ushort((ushort(ushort(3) / ushort((ushort(31) & ushort(15)) + ushort(1))) & ushort(15)) + ushort(1))) & ushort(15)) + ushort(1)));
        for (uint c13 = 0; c13 < 3u; c13++) {
            a10[(uint(uint(tid) - uint(tid))) % 6u] = float3((v7 || v7));
            float3 v14 = a10[(uint(min(tid, uint(0xffff0000u)) / uint((uint(-1) & uint(15)) + uint(1)))) % 6u];
            keep[tid].m[2] = unsigned_zero(float4(v1, v1, v1, v1));
            if ((half(-1) >= half(-7.5h))) break;
        }
    } else {
        Mix s15 = made(fold((v1 - v1)), (any(v7) ? popcount(v4) : int(min(lid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1)))));
        for (uint c16 = 0; c16 < 2u; c16++) {
            Mix s17 = made(float(half(-0.5h)), as_type<int>(abs(fold(fma(v1, few(v1), v1)))));
            half4 v18 = tame(half4(in[(uint(false)) % 16u].h));
            short2 v19 = short2(floor(max(fmax(float2(1), float2(0)), sign(float2(1.5)))));
            device const Rec &r20 = in[(uint(min(c16, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1)))) % 16u];
            float v21 = tame(float(r20.a));
            float v22 = weight(r20);
            bool2 v23 = (v8 > fold(round(fold(fma(v8, few(v8), half2(1))))));
        }
        t4.write(uint4(uint(bool(uchar(3) & 1))), tid);
        t4.fence();
        uint v24 = t4.read(tid).x;
        v3.xz = fract(v3.zy);
        ulong v25 = ulong(clamp(ulong(ulong(ulong(3)) * ulong(ulong(5))), ulong(2), ulong(3)) / ulong((ulong(ulong(ulong(ulong(31)) * ulong(ulong(2))) / ulong((ulong(ulong(-1) / ulong((ulong(3) & ulong(15)) + ulong(1))) & ulong(15)) + ulong(1))) & ulong(15)) + ulong(1)));
        Mix s26 = made(fmin(v1, v1), min(v4, int(uint(v4) - uint(v4))));
        v24 = lid;
    }
    half2 v27 = fract((fold((v8 - v8)) + half2(1)));
    switch ((uint(TABLE_uchar[(tid) % 5u])) % 4u) {
    case 3u: {
        v27.yx = saturate(max(v27, v27));
        if ((max(lid, tid) != uint(min(tid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1))))) {
            device Flat *flat = (device Flat *)&keep[tid].m[0];
            flat->b = int2(floor(fold((half2(0.5h) + v27))));
            long a28[4] = { long(char(2)), long(uchar(31)), long(ulong(1) / ulong((ulong(1) & ulong(15)) + ulong(1))), ctz(long(-1)) };
        }
        uchar4 v29 = s6.s;
        for (uint c30 = 0; c30 < 2u; c30++) {
            if (bool(int(char(120)) & 1)) {
                pass(v5, ushort2(v5 / ushort2((ushort2(ushort(7), ushort(3)) & ushort2(15)) + ushort2(1))));
            } else {
                v29 = v29;
                v5 = popcount(ushort2(ushort2(absdiff(v5, v5)) / ushort2((ushort2(v5 / ushort2((v5 & ushort2(15)) + ushort2(1))) & ushort2(15)) + ushort2(1))));
                v29 = uchar4(uchar4(floor(step(half4(15), v2)) + 16.0h) / uchar4((uchar4(popcount(char4(char(7), char(120), char(3), char(15)))) & uchar4(15)) + uchar4(1)));
            }
            v8[(uint(min(tid, uint(0xffff0000u)) / uint((c30 & uint(15)) + uint(1)))) % 2u] = fmod(fold((half(2) + half(1))), half(4));
            Mix s31 = made(v1, v4);
            half v32 = min(half((false ? false : true)), trunc((half(0) - half(0.5h))));
            if (all(bool2(false))) continue;
        }
    } break;
    case 1u: {
        for (uint c33 = 0; c33 < 4u; c33++) {
            v5 = ushort2(ushort(ushort(2) / ushort((ushort(3) & ushort(15)) + ushort(1))), ushort(floor(half(4)) + 16.0h));
        }
        float v34 = tame(float(in[(uint(min(tid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1)))) % 16u].a));
        for (uint c35 = 0; c35 < 3u; c35++) {
            thread half3 *p36 = ((ushort(1) < ushort(2))) ? &s6.q : &s6.q;
            *p36 = fold(((half3(3) + half3(1)) + select(half3(1), half3(2), v7)));
            half3 v37 = s6.q;
            a10[(lid) % 6u] = fold((-(v3) * few(fold((v3 + v3)))));
            float3 v38 = a10[(uint(lid & tid)) % 6u];
            if ((fold((half(15) - half(4))) == ceil(half(0.25h)))) {
                Mix s39 = made(fold(ceil(v34)), int((ushort(-1) < ushort(7))));
                v7 = (rotate(ctz(uchar3(uchar(3), uchar(-1), uchar(1))), select(uchar3(uchar(7)), uchar3(uchar(31)), v7)) != rotate(uchar3(uchar3(uchar(-1), uchar(31), uchar(15)) / uchar3((uchar3(uchar(5)) & uchar3(15)) + uchar3(1))), uchar3(uchar3(uchar(7), uchar(7), uchar(1)) >> (uchar3(uchar(7), uchar(120), uchar(2)) & uchar3(7)))));
                packed_float3 k40 = packed_float3(floor(cross(few(v38), few(v3))));
                v38 = round(clamp(sign(v3), float3(-1.5), float3(7.25)));
            }
            s6.t[(uint(uint(tid) + uint(tid))) % 3u] = short(ushort(ushort(ushort(3)) - ushort(ushort(-1))) / ushort((ushort(-1) & ushort(15)) + ushort(1)));
            short v41 = s6.t[(uint(min(c35, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1)))) % 3u];
            long a42[3] = { long(ulong(3) / ulong((ulong(3) & ulong(15)) + ulong(1))), long(ulong(7) / ulong((ulong(0) & ulong(15)) + ulong(1))), long(ulong(long(100)) - ulong(long(120))) };
            long4 a43[6] = { long4(long(120), long(2), long(-1), long(31)), hadd(long4(long(3), long(1), long(-1), long(120)), long4(long(100))), long4(ulong4(ulong(100), ulong(-1), ulong(2), ulong(31)) / ulong4((ulong4(ulong(-1), ulong(100), ulong(-1), ulong(-1)) & ulong4(15)) + ulong4(1))), long4(ulong4(long4(long(0), long(1), long(3), long(100))) + ulong4(long4(long(15), long(7), long(-1), long(7)))), long4(long(3), long(0), long(1), long(-1)), long4(bool4(false, false, false, true)) };
            if (true) break;
        }
        float2x3 m44 = float2x3(few(fold(ldexp(v3, int3(-2)))), few(fold(ldexp(v3, int3(-2)))));
        short2 v45 = select(short2(short(2), short(-1)), short2(ushort2(short2(ushort2(short2(short(15))) * ushort2(short2(short(-1))))) * ushort2(rhadd(short2(short(-1)), short2(short(100))))), (fold((float2(4) * few(float2(-2)))) >= fold((float2(0) / 2))));
    } break;
    case 2u: {
        long2 v46 = addsat(long2(long2(long(100), long(31)) & long2(ulong2(long2(long(120))) - ulong2(long2(long(120), long(-1))))), long2(ulong2(bool2(true, true)) / ulong2((ulong2(int2(int(100), int(31))) & ulong2(15)) + ulong2(1))));
        Mix s47 = made(fract(float(-2)), clz(int(int(5) >> (v4 & int(31)))));
        v1 = v1;
        packed_float3 k48 = packed_float3(fold(((float3(-0.5) - float3(-7.5)) * few(v3.yxx))));
        uchar v49 = uchar(uchar(uchar(uchar(uchar(100) / uchar((uchar(5) & uchar(15)) + uchar(1)))) - uchar(uchar(uchar(-1) / uchar((uchar(2) & uchar(15)) + uchar(1))))) / uchar((ctz(uchar(uchar(100) / uchar((uchar(1) & uchar(15)) + uchar(1)))) & uchar(15)) + uchar(1)));
        Mix a50[2] = { made(fold((v1 + float(1))), int(min(uint(long(7)), uint(0xffff0000u)) / uint((extract_bits(tid, 18u, 3u) & uint(15)) + uint(1)))), s47 };
        a50[(as_type<uint>(abs(float(15)))) % 2u].t[(uint(false)) % 3u] += short((false ? v4 : v4));
        a50[(insert_bits(tid, lid, 14u, 1u)) % 2u].p.y = fold((float(3) + float(1)));
        Mix s51 = a50[(tid) % 2u];
        ushort2 v52 = ushort2(min(ushort(120), ushort(31)), ushort(ushort(1) / ushort((ushort(0) & ushort(15)) + ushort(1))));
    } break;
    }
    v7 = (uchar3(uchar3(short3(short(1), short(7), short(5))) / uchar3((min(uchar3(uchar(7), uchar(0), uchar(100)), uchar3(uchar(-1), uchar(100), uchar(5))) & uchar3(15)) + uchar3(1))) == uchar3((v7 || v7)));
    uint h = 2166136261u;
    h = (h ^ uint(s6.r) ^ uint(s6.u >> 32) ^ as_type<uint>(s6.s) ^ uint(ushort(s6.t[0])) << 8 ^ uint(s6.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s6) * 8))) * 16777619u;
    h = (h ^ uint(int(rint(v1 * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.w * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.z * 8)))) * 16777619u;
    h = (h ^ uint(v4)) * 16777619u;
    h = (h ^ uint(v5.x)) * 16777619u;
    h = (h ^ uint(v5.y)) * 16777619u;
    h = (h ^ uint(v7.x)) * 16777619u;
    h = (h ^ uint(v7.y)) * 16777619u;
    h = (h ^ uint(v7.z)) * 16777619u;
    h = (h ^ uint(int(rint(v8.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v8.y * 8)))) * 16777619u;
    h = (h ^ uint(v11.x)) * 16777619u;
    h = (h ^ uint(ulong(v11.x) >> 32)) * 16777619u;
    h = (h ^ uint(v11.y)) * 16777619u;
    h = (h ^ uint(ulong(v11.y) >> 32)) * 16777619u;
    h = (h ^ uint(v11.z)) * 16777619u;
    h = (h ^ uint(ulong(v11.z) >> 32)) * 16777619u;
    h = (h ^ uint(int(rint(v27.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v27.y * 8)))) * 16777619u;
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    h = h * 31u + uint(in[tid % 16u].g.x);
    keep[tid].r[0] = short(tid);
    atomic_fetch_add_explicit(&au[31], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&ai[31], 1, memory_order_relaxed);
    h = h * 31u + uint(t2.read(uint2(tid & 1u, 0u)) * 8);
    t4.write(uint4(h), tid);
    out[tid] = h;
}


vertex void drawn_7(device const float *words [[buffer(0)]], device uint *out [[buffer(3)]], uint tid [[vertex_id]], depth2d<float> t2 [[texture(2)]]) {
    uint lid = tid % 16u;
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    Mix s6 = made(clamp(v1, float(-1.5), float(3)), int(ulong(ulong(5) / ulong((ulong(2) & ulong(15)) + ulong(1)))));
    ushort a7[4] = { ushort(ushort(ushort(-1)) - ushort(ushort(100))), ushort(ushort(-1) ^ ushort(7)), max(ushort(-1), ushort(120)), as_type<ushort>(abs(half(0))) };
    thread packed_float3 *p8 = ((half(1.5h) < half(0.5h))) ? &s6.v : &s6.v;
    *p8 = fold((ldexp(float3(1), int3(0)) + (v3 - v3)));
    float3 v9 = s6.v;
    half2 v11; half2 v10 = fold(modf(half2(half(1.5h), half(2)), v11));
    a7[(tid) % 4u] = ((v1 != v1) ? ushort(ushort(-1) / ushort((ushort(120) & ushort(15)) + ushort(1))) : (false ? ushort(7) : ushort(2)));
    ushort v12 = a7[(uint(tid >> (lid & uint(31)))) % 4u];
    float3 v14; float3 v13 = fold(modf(fold(select(mix(v9, v3, float3(0)), (v9 + float3(1)), bool3(false, true, false))), v14));
    Mix a15[2] = { s6, made(fold((v1 + float(1.5))), int(ulong(ulong(7) / ulong((ulong(-1) & ulong(15)) + ulong(1))))) };
    a15[(uint(floor(half(1)) + 16.0h)) % 2u].t[(uint(uint(uint(-1)) * uint(lid))) % 3u] += short((true ? int(5) : v4));
    a15[(uint(min(uint(-1), uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1)))) % 2u].p.y = float(tame(t2.sample(near, (float2(uint2(uint(1), uint(120)) % uint2(2u, 1u)) + 0.5f), level(0.0f))));
    Mix s16 = a15[(as_type<uint>(abs(float(0.125)))) % 2u];
    char4 v17 = char4(uchar4(uchar(3)) / uchar4((uchar4(select(uchar4(uchar(7)), uchar4(uchar(120)), bool4(true)) / uchar4((uchar4(uchar4(uchar4(uchar(-1), uchar(2), uchar(-1), uchar(0))) * uchar4(uchar4(uchar(0), uchar(31), uchar(1), uchar(7)))) & uchar4(15)) + uchar4(1))) & uchar4(15)) + uchar4(1)));
    ushort v18 = ushort(floor(fmod(fabs(v1), float(1))) + 16);
    uint h = 2166136261u;
    h = (h ^ uint(s6.r) ^ uint(s6.u >> 32) ^ as_type<uint>(s6.s) ^ uint(ushort(s6.t[0])) << 8 ^ uint(s6.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s6) * 8))) * 16777619u;
    h = (h ^ uint(s16.r) ^ uint(s16.u >> 32) ^ as_type<uint>(s16.s) ^ uint(ushort(s16.t[0])) << 8 ^ uint(s16.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s16) * 8))) * 16777619u;
    h = (h ^ uint(int(rint(v1 * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.w * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.z * 8)))) * 16777619u;
    h = (h ^ uint(v4)) * 16777619u;
    h = (h ^ uint(v5.x)) * 16777619u;
    h = (h ^ uint(v5.y)) * 16777619u;
    h = (h ^ uint(int(rint(v9.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v9.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v9.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v10.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v10.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v11.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v11.y * 8)))) * 16777619u;
    h = (h ^ uint(v12)) * 16777619u;
    h = (h ^ uint(int(rint(v13.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v13.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v13.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v14.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v14.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v14.z * 8)))) * 16777619u;
    h = (h ^ uint(v17.x)) * 16777619u;
    h = (h ^ uint(v17.y)) * 16777619u;
    h = (h ^ uint(v17.z)) * 16777619u;
    h = (h ^ uint(v17.w)) * 16777619u;
    h = (h ^ uint(v18)) * 16777619u;
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    h = h * 31u + uint(t2.read(uint2(tid & 1u, 0u)) * 8);
    out[tid] = h;
}


fragment void drawn_8(device const float *words [[buffer(0)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], float4 pixel [[position]], texture2d<half> t0 [[texture(0)]]) {
    uint tid = uint(pixel.y) * 8u + uint(pixel.x);
    uint lid = tid % 16u;
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    Mix s6 = made(fabs(float(-1)), int((char(1) >= char(7))));
    v5 = ushort2(ushort2(ushort2(ulong2(ulong(-1))) & ushort2(v5 | v5)) / ushort2((ushort2(uchar2(uchar2(uchar(5), uchar(1)) >> (uchar2(uchar(100), uchar(0)) & uchar2(7)))) & ushort2(15)) + ushort2(1)));
    long v7 = ((short(short(0) >> (short(15) & short(15))) < short(ushort(short(100)) + ushort(short(3)))) ? min(long(true), long(ulong(long(100)) - ulong(long(-1)))) : long(ulong(long(15)) - ulong(long(ulong(long(2)) + ulong(long(1))))));
    Mix s8 = made(fold((v1 + v1)), int(uint(int(uint(int(2)) * uint(v4))) * uint(int(min(tid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1))))));
    for (uint c9 = 0; c9 < 5u; c9++) {
        v3 = fold(((v3 - (v3 - v3)) - mix((float4x3(few(v3), few(v3), few(v3), few(v3)) * few(float4(1.5))), fmod(v3, float3(4)), float3(0))));
        half4 v10 = fold(fma(v2.wxxw, few(fold((fold((v2 / half4(0.25))) + tame(t0.read(uint2(uint(15), uint(15)) % uint2(4u))).wwxw))), tame(t0.read(uint2(uint(1), uint(100)) % uint2(4u))).xxwy));
        bump(s8, int(min(uint(-1), uint(0xffff0000u)) / uint((uint(31) & uint(15)) + uint(1))));
    }
    s6.r = int(uint(extract_bits(int(2), 15u, 2u)) + uint(int(v4 >> (v4 & int(31)))));
    float3 v11 = fold(fabs(mix((float3(15) - float3(0.25)), float3(sum(s8)), float3(0.25))));
    thread float2 *p12 = ((true ? true : true)) ? &s6.p : &s8.p;
    *p12 = fold((v11.zx * few((float2(15) - float2(0.25)))));
    float2 v13 = s6.p;
    half2 v14 = fract(fmod(half2(0.5h), half2(2)));
    char v15 = char(uchar(char(max(ushort(5), ushort(1)))) + uchar(char(uchar(char(3)) + uchar(char(false)))));
    half2x2 m16 = half2x2(few(fold((v14 * few(v14)))), few(fold(mix(v14, half2(-1), half2(1)))));
    keep[tid].i[1] = unsigned_zero(float(v2[uint(15) % 4u]));
    short3 a17[6] = { mulhi(short3(short(-1), short(31), short(0)), short3(short(5))), short3(short3(short(0)) | short3(short(31), short(0), short(31))), short3(ushort3(ushort(-1), ushort(15), ushort(31)) / ushort3((ushort3(ushort(3)) & ushort3(15)) + ushort3(1))), short3(bool3(true)), short3(short3(short(120)) >> (short3(short(120)) & short3(15))), select(short3(short(-1), short(31), short(100)), short3(short(1), short(-1), short(100)), bool3(true)) };
    uint h = 2166136261u;
    h = (h ^ uint(s6.r) ^ uint(s6.u >> 32) ^ as_type<uint>(s6.s) ^ uint(ushort(s6.t[0])) << 8 ^ uint(s6.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s6) * 8))) * 16777619u;
    h = (h ^ uint(s8.r) ^ uint(s8.u >> 32) ^ as_type<uint>(s8.s) ^ uint(ushort(s8.t[0])) << 8 ^ uint(s8.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s8) * 8))) * 16777619u;
    h = (h ^ uint(int(dot(m16[0] * 2, half2(1)) + 0))) * 16777619u;
    h = (h ^ uint(int(dot(m16[1] * 2, half2(1)) + 1))) * 16777619u;
    h = (h ^ uint(int(rint(v1 * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.w * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.z * 8)))) * 16777619u;
    h = (h ^ uint(v4)) * 16777619u;
    h = (h ^ uint(v5.x)) * 16777619u;
    h = (h ^ uint(v5.y)) * 16777619u;
    h = (h ^ uint(v7)) * 16777619u;
    h = (h ^ uint(ulong(v7) >> 32)) * 16777619u;
    h = (h ^ uint(int(rint(v11.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v11.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v11.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v13.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v13.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v14.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v14.y * 8)))) * 16777619u;
    h = (h ^ uint(v15)) * 16777619u;
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    keep[tid].r[0] = short(tid);
    h = h * 31u + uint(t0.read(uint2(tid & 1u, 0u)).x * 8);
    out[tid] = h;
}


vertex void drawn_9(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device uint *out [[buffer(3)]], uint tid [[vertex_id]], texture2d<float> t1 [[texture(1)]]) {
    uint lid = tid % 16u;
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    Mix s6 = made(fold((v1 - v1)), as_type<int>(abs(copysign_(float(-0.5), float(3)))));
    int3 v7 = rotate(int3(min(uint3(long3(long(-1))), uint3(0xffff0000u)) / uint3((uint3(min(uint3(uint(100)), uint3(0xffff0000u)) / uint3((uint3(uint(2)) & uint3(15)) + uint3(1))) & uint3(15)) + uint3(1))), int3(int(5), int(3), int(2)));
    float2x3 m8 = float2x3(few(abs(float3(1))), few(tame(t1.sample(near, (float2(uint2(uint(120), uint(5)) % uint2(2u, 1u)) + 0.5f))).yzw));
    bool v9 = (bool(reverse_bits(short(5)) & 1) || ((half(-7.5h) == half(1)) ? (false || true) : (ulong(3) <= ulong(0))));
    s6.m[(uint(tid ^ tid)) % 3u] = few(float2(v1, float(0.5)));
    float2 v10 = s6.m[(addsat(lid, lid)) % 3u];
    half4 v11 = tame(half4(in[(tid) % 16u].h));
    bool2 v12 = (!((v10 == v10)) || (ushort2(ushort2(v5) + ushort2(v5)) != v5));
    ulong3 v13 = ulong3(ulong3(hadd(ulong3(ulong(120)), ulong3(ulong(120))) / ulong3((ulong3(ulong3(ulong(7)) / ulong3((ulong3(ulong(120)) & ulong3(15)) + ulong3(1))) & ulong3(15)) + ulong3(1))) / ulong3((ulong3(ulong3(ulong3(ulong3(ulong(15)) / ulong3((ulong3(ulong(3), ulong(1), ulong(31)) & ulong3(15)) + ulong3(1)))) + ulong3(ulong3(ulong3(ulong(0)) / ulong3((ulong3(ulong(2), ulong(120), ulong(100)) & ulong3(15)) + ulong3(1))))) & ulong3(15)) + ulong3(1)));
    half2x4 m14 = half2x4(few(fold(mix(v2, v11, half4(0.25)))), few(half4(half(-1), half(1), half(15), half(3))));
    v11 = v2;
    uint h = 2166136261u;
    h = (h ^ uint(s6.r) ^ uint(s6.u >> 32) ^ as_type<uint>(s6.s) ^ uint(ushort(s6.t[0])) << 8 ^ uint(s6.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s6) * 8))) * 16777619u;
    h = (h ^ uint(int(dot(m8[0] * 2, float3(1)) + 0))) * 16777619u;
    h = (h ^ uint(int(dot(m8[1] * 2, float3(1)) + 1))) * 16777619u;
    h = (h ^ uint(int(dot(m14[0] * 2, half4(1)) + 0))) * 16777619u;
    h = (h ^ uint(int(dot(m14[1] * 2, half4(1)) + 1))) * 16777619u;
    h = (h ^ uint(int(rint(v1 * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.w * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.z * 8)))) * 16777619u;
    h = (h ^ uint(v4)) * 16777619u;
    h = (h ^ uint(v5.x)) * 16777619u;
    h = (h ^ uint(v5.y)) * 16777619u;
    h = (h ^ uint(v7.x)) * 16777619u;
    h = (h ^ uint(v7.y)) * 16777619u;
    h = (h ^ uint(v7.z)) * 16777619u;
    h = (h ^ uint(v9)) * 16777619u;
    h = (h ^ uint(int(rint(v10.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v10.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v11.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v11.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v11.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v11.w * 8)))) * 16777619u;
    h = (h ^ uint(v12.x)) * 16777619u;
    h = (h ^ uint(v12.y)) * 16777619u;
    h = (h ^ uint(v13.x)) * 16777619u;
    h = (h ^ uint(ulong(v13.x) >> 32)) * 16777619u;
    h = (h ^ uint(v13.y)) * 16777619u;
    h = (h ^ uint(ulong(v13.y) >> 32)) * 16777619u;
    h = (h ^ uint(v13.z)) * 16777619u;
    h = (h ^ uint(ulong(v13.z) >> 32)) * 16777619u;
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    h = h * 31u + uint(in[tid % 16u].g.x);
    h = h * 31u + uint(t1.read(uint2(tid & 1u, 0u)).x * 8);
    out[tid] = h;
}


fragment void drawn_10(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device uint *out [[buffer(3)]], device atomic_uint *au [[buffer(4)]], float4 pixel [[position]], texture2d<float> t1 [[texture(1)]]) {
    uint tid = uint(pixel.y) * 8u + uint(pixel.x);
    uint lid = tid % 16u;
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    float4 v6 = fold((float4(ushort4(ushort4(ushort4(ushort(7), ushort(-1), ushort(5), ushort(100))) * ushort4(ushort4(ushort(-1)))) & ushort4(15)) - ((float4(3) - float4(-7.5)) - v3.xxzy)));
    Mix s7 = made(v1, v4);
    float3 v8 = tame(float3(in[(extract_bits(tid, 7u, 8u)) % 16u].e));
    s7.v = sign((v8 - float3(-2)));
    atomic_fetch_xor_explicit(&au[20u + (uint(min(uint(15), uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1)))) % 4u], as_type<uint>(abs(fract(v1))), memory_order_relaxed);
    if ((bool(lid & 1) ? (ushort(7) < ushort(-1)) : (false || true))) {
        for (uint c9 = 0; c9 < 2u; c9++) {
            turn(v1, saturate(v1));
            half2x4 m10 = half2x4(few(fold((v2 * few(v2)))), few(fold((v2 / half4(0.25)))));
            short a11[4] = { min(short(3), short(31)), short(true), (true ? short(0) : short(-1)), short(ushort(short(15)) + ushort(short(-1))) };
            bump(s7, int(uint(v4) - uint(v4)));
            pass(v3, v3);
            v6 = fold(mix(float4(3), fold(mix(float4(v2), fold(trunc(v6)), float4(1))), float4(0)));
        }
        Mix a12[2] = { made(tame(t1.sample(near, (float2(uint2(uint(-1), uint(31)) % uint2(2u, 1u)) + 0.5f))).x, clz(v4)), made(float(sum(s7)), ((v1 <= v1) ? extract_bits(v4, 15u, 11u) : int(min(tid, uint(0xffff0000u)) / uint((uint(1) & uint(15)) + uint(1))))) };
        a12[((true ? tid : tid)) % 2u].t[(lid) % 3u] += short(int(int(120) & v4));
        a12[(uint(min(tid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1)))) % 2u].p.y = fold(mix(v1, fold((v1 - v1)), float(0.5)));
        Mix s13 = a12[(max(tid, tid)) % 2u];
        half v14 = step((fold((half(1.5h) + half(1))) * few(half(short(15) & short(15)))), step(fold(fma(half(1), few(half(0.125h)), half(3))), (half(-7.5h) + half(-2))));
    }
    bool v15 = (char(uchar(char(uchar(char(120)) - uchar(char(5)))) + uchar(clz(char(0)))) >= char(uchar(-1) / uchar((uchar(uchar(7) / uchar((uchar(-1) & uchar(15)) + uchar(1))) & uchar(15)) + uchar(1))));
    Mix s16 = made(fmax(v1, v1), int(min(uint(uint(lid) * uint(lid)), uint(0xffff0000u)) / uint((uint(min(tid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1))) & uint(15)) + uint(1))));
    ulong4 v17 = ulong4(select(ulong4(ulong(31), ulong(100), ulong(15), ulong(31)), ulong4(ulong4(ulong(120)) >> (ulong4(ulong(31)) & ulong4(63))), bool4(true)) / ulong4((ulong4(ulong4(ulong4(ulong4(ulong(0))) + ulong4(ulong4(ulong(-1), ulong(2), ulong(-1), ulong(7)))) / ulong4((ulong4(ulong4(ulong(31), ulong(3), ulong(31), ulong(31)) / ulong4((ulong4(ulong(-1), ulong(1), ulong(-1), ulong(100)) & ulong4(15)) + ulong4(1))) & ulong4(15)) + ulong4(1))) & ulong4(15)) + ulong4(1)));
    uint h = 2166136261u;
    h = (h ^ uint(s7.r) ^ uint(s7.u >> 32) ^ as_type<uint>(s7.s) ^ uint(ushort(s7.t[0])) << 8 ^ uint(s7.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s7) * 8))) * 16777619u;
    h = (h ^ uint(s16.r) ^ uint(s16.u >> 32) ^ as_type<uint>(s16.s) ^ uint(ushort(s16.t[0])) << 8 ^ uint(s16.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s16) * 8))) * 16777619u;
    h = (h ^ uint(int(rint(v1 * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.w * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.z * 8)))) * 16777619u;
    h = (h ^ uint(v4)) * 16777619u;
    h = (h ^ uint(v5.x)) * 16777619u;
    h = (h ^ uint(v5.y)) * 16777619u;
    h = (h ^ uint(int(rint(v6.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v6.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v6.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v6.w * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v8.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v8.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v8.z * 8)))) * 16777619u;
    h = (h ^ uint(v15)) * 16777619u;
    h = (h ^ uint(v17.x)) * 16777619u;
    h = (h ^ uint(ulong(v17.x) >> 32)) * 16777619u;
    h = (h ^ uint(v17.y)) * 16777619u;
    h = (h ^ uint(ulong(v17.y) >> 32)) * 16777619u;
    h = (h ^ uint(v17.z)) * 16777619u;
    h = (h ^ uint(ulong(v17.z) >> 32)) * 16777619u;
    h = (h ^ uint(v17.w)) * 16777619u;
    h = (h ^ uint(ulong(v17.w) >> 32)) * 16777619u;
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    h = h * 31u + uint(in[tid % 16u].g.x);
    atomic_fetch_add_explicit(&au[31], 1u, memory_order_relaxed);
    h = h * 31u + uint(t1.read(uint2(tid & 1u, 0u)).x * 8);
    out[tid] = h;
}


vertex void drawn_11(device const float *words [[buffer(0)]], device uint *out [[buffer(3)]], uint tid [[vertex_id]], texture2d<half> t0 [[texture(0)]]) {
    uint lid = tid % 16u;
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    Mix s6 = made(float(ulong(5) & ulong(15)), int((ushort(3) == ushort(1))));
    turn(v5, rotate(ushort2(ushort(1)), v5));
    v1 = float(v2[uint(absdiff(uint(7), tid)) % 4u]);
    turn(v3, float3(ulong3(ulong(-1)) & ulong3(15)));
    int2 v8; half2 v7 = fold(frexp((abs(half2(7)) + half2(1)), v8));
    v2[(uint(min(uint(7), uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1)))) % 4u] = fold((tame(t0.sample(near, (float2(uint2(uint(1), uint(2)) % uint2(4u)) + 0.5f), level(0.0f))).y + fold((half(0.5h) * few(half(-1))))));
    ulong v9 = s6.u;
    half4 v10 = fold((saturate(fract(v2)) - fold((tame(t0.read(uint2(uint(3), uint(120)) % uint2(4u))).yxwx / half4(0.5)))));
    turn(v2, fold(mix(half4(1.5h), v10, half4(0.25))));
    Mix s11 = made(fold((v1 * few(v1))), v8[uint(min(uint(15), uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1))) % 2u]);
    char2 a12[6] = { char2(uchar2(char2(char(0), char(2))) + uchar2(char2(char(120), char(0)))), char2(uchar2(uchar(3), uchar(5)) / uchar2((uchar2(uchar(-1)) & uchar2(15)) + uchar2(1))), char2(uchar2(char2(char(1))) + uchar2(char2(char(3), char(3)))), reverse_bits(char2(char(1))), char2(char2(char(3), char(31)) >> (char2(char(31), char(1)) & char2(7))), char2(char(15), char(0)) };
    uint h = 2166136261u;
    h = (h ^ uint(s6.r) ^ uint(s6.u >> 32) ^ as_type<uint>(s6.s) ^ uint(ushort(s6.t[0])) << 8 ^ uint(s6.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s6) * 8))) * 16777619u;
    h = (h ^ uint(s11.r) ^ uint(s11.u >> 32) ^ as_type<uint>(s11.s) ^ uint(ushort(s11.t[0])) << 8 ^ uint(s11.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s11) * 8))) * 16777619u;
    h = (h ^ uint(int(rint(v1 * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.w * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.z * 8)))) * 16777619u;
    h = (h ^ uint(v4)) * 16777619u;
    h = (h ^ uint(v5.x)) * 16777619u;
    h = (h ^ uint(v5.y)) * 16777619u;
    h = (h ^ uint(int(rint(v7.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v7.y * 8)))) * 16777619u;
    h = (h ^ uint(v8.x)) * 16777619u;
    h = (h ^ uint(v8.y)) * 16777619u;
    h = (h ^ uint(v9)) * 16777619u;
    h = (h ^ uint(ulong(v9) >> 32)) * 16777619u;
    h = (h ^ uint(int(rint(v10.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v10.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v10.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v10.w * 8)))) * 16777619u;
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    h = h * 31u + uint(t0.read(uint2(tid & 1u, 0u)).x * 8);
    out[tid] = h;
}


fragment void drawn_12(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], device atomic_uint *au [[buffer(4)]], float4 pixel [[position]]) {
    uint tid = uint(pixel.y) * 8u + uint(pixel.x);
    uint lid = tid % 16u;
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    Mix s6 = made(float(ulong(0) & ulong(15)), int(min(uint(uchar(0)), uint(0xffff0000u)) / uint((uint(lid >> (lid & uint(31))) & uint(15)) + uint(1))));
    float v7 = fmod(fold(-((v1 + float(1)))), float(2));
    packed_short3 k8 = packed_short3(short3(max(ushort3(ushort(2)), ushort3(ushort(3))) / ushort3((ushort3(ushort3(ushort(15), ushort(3), ushort(2)) / ushort3((ushort3(ushort(-1), ushort(-1), ushort(2)) & ushort3(15)) + ushort3(1))) & ushort3(15)) + ushort3(1))));
    v3 = float3(popcount(select(uint3(uint(100), uint(5), uint(5)), uint3(uint(31), uint(31), uint(2)), bool3(true, true, true))) & uint3(15));
    uchar4 v9 = (uchar4(in[(uint(min(tid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1)))) % 16u].n));
    bool a10[4] = { any(bool3(true, false, true)), any(bool4(true)), any(bool2(false, true)), all(bool3(false, true, false)) };
    s6.t[(uint(min(tid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1)))) % 3u] = popcount(min(short(31), short(5)));
    short v11 = s6.t[(uint(char(120))) % 3u];
    v5.x = ushort(ushort(ushort(ushort(ushort(7)) - ushort(ushort(1)))) * ushort(ushort(ushort(2) / ushort((ushort(-1) & ushort(15)) + ushort(1)))));
    long4 v12 = long4(ulong4(ulong4(ulong4(ulong4(ulong(31), ulong(15), ulong(3), ulong(120))) - ulong4(ulong4(ulong(120)))) / ulong4((min(ulong4(ulong(120)), ulong4(ulong(15))) & ulong4(15)) + ulong4(1))) / ulong4((ulong4(ulong4(subsat(ulong4(ulong(120), ulong(3), ulong(120), ulong(120)), ulong4(ulong(-1), ulong(2), ulong(5), ulong(5)))) * ulong4(ulong4(ulong4(ulong4(ulong(15))) * ulong4(ulong4(ulong(15), ulong(-1), ulong(15), ulong(120)))))) & ulong4(15)) + ulong4(1)));
    if (((half(-0.5h) <= half(15)) ? all(bool3(false, false, false)) : (v1 <= v7))) {
        atomic_fetch_min_explicit(&au[8u + (uint(min(tid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1)))) % 4u], uint(reverse_bits(tid) & ctz(lid)), memory_order_relaxed);
    }
    v9.zy = ctz(uchar2(uchar2(uchar2(uchar(2))) + uchar2(uchar2(uchar(-1), uchar(3)))));
    s6.m[(lid) % 3u] = few(float2(4));
    float2 v13 = s6.m[(uint(min(tid, uint(0xffff0000u)) / uint((uint(31) & uint(15)) + uint(1)))) % 3u];
    int4 v14 = (int4(in[(uint(min(tid, uint(0xffff0000u)) / uint((uint(0) & uint(15)) + uint(1)))) % 16u].g));
    if (bool(long(false) & 1)) {
        s6.m[(uint(-1)) % 3u] = few(fold(select(ldexp(v13, int2(1)), fma(v13, few(v13), v13), bool2(true, true))));
        float2 v15 = s6.m[(uint(floor(v7) + 16)) % 3u];
        ulong3 v16 = ulong3(ulong(false), ulong(lid), ulong(ulong(-1) & ulong(2)));
        keep[tid].i[1] = unsigned_zero(fold((fold((v7 + v1)) * few(fold((v7 + float(1)))))));
        s6.t[(min(lid, tid)) % 3u] = popcount(short(uchar(0)));
        short v17 = s6.t[(uint(min(tid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1)))) % 3u];
        bool v18 = (bool(ulong(ulong(ulong(-1)) + ulong(ulong(100))) & 1) || (uchar(uchar(-1) / uchar((uchar(-1) & uchar(15)) + uchar(1))) <= uchar(uchar(15) / uchar((uchar(100) & uchar(15)) + uchar(1)))));
    } else {
        for (uint c19 = 0; c19 < 4u; c19++) {
            float3 v20 = s6.v;
            a10[(uint(floor(half(7)) + 16.0h)) % 4u] = ((ushort(3) <= ushort(-1)) && (false ? true : true));
            bool v21 = a10[(reverse_bits(uint(3))) % 4u];
            for (uint c22 = 0; c22 < 2u; c22++) {
                Mix a23[2] = { s6, s6 };
                a23[(ctz(tid)) % 2u].t[(uint(min(c19, uint(0xffff0000u)) / uint((c22 & uint(15)) + uint(1)))) % 3u] += short(int(min(c22, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1))));
                a23[(uint(min(c22, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1)))) % 2u].p.y = float(ulong(ulong(ulong(1)) * ulong(ulong(5))) & ulong(15));
                Mix s24 = a23[(uint(absdiff(c22, lid))) % 2u];
                keep[tid].g = v14;
                int4 v25 = (int4(in[(uint(min(c19, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1)))) % 16u].g));
                keep[tid].a = unsigned_zero(step((float(1.5) + float(1)), floor(v1)));
                if (v21) break;
            }
        }
        int4 v27; float4 v26 = fold(frexp((abs(float4(float(0.25), float(7), v7, v7)) + float4(1)), v27));
        k8 = packed_short3(short3(short(15)));
        if (true) {
            bool v28 = s6.w;
            if ((short(ushort(2) / ushort((ushort(-1) & ushort(15)) + ushort(1))) < short(v11 >> (v11 & short(15))))) {
                turn(v11, TABLE_short[(lid) % 5u]);
            }
            s6.m[(lid) % 3u] = few(fold(floor(v13)));
            float2 v29 = s6.m[(uint(min(tid, uint(0xffff0000u)) / uint((uint(120) & uint(15)) + uint(1)))) % 3u];
            float v30 = v13[tid % 2u];
            v1 = v30;
        } else {
            atomic_fetch_add_explicit(&au[0u + (uint(uint(tid) + uint(tid))) % 4u], reverse_bits(addsat(lid, lid)), memory_order_relaxed);
            device const Rec *r31 = in + (uint(min(uint(2), uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1)))) % 16u;
            short3 v32 = (short3(r31->r));
            float v33 = weight(*r31);
            char3 a34[4] = { max(char3(char(120), char(5), char(0)), char3(char(0), char(15), char(120))), char3(char3(char(3), char(1), char(15)) >> (char3(char(3)) & char3(7))), char3(uchar3(uchar(3)) / uchar3((uchar3(uchar(7)) & uchar3(15)) + uchar3(1))), popcount(char3(char(3))) };
            Mix s35 = turned(s6, uint(min(tid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1))));
            for (uint c36 = 0; c36 < 2u; c36++) {
                v27 = int4(min(uint4(uint4(uint4(uint(5), uint(-1), uint(31), uint(31))) * uint4(uint4(uint4(uint4(uint(120))) - uint4(uint4(uint(1)))))), uint4(0xffff0000u)) / uint4((uint4(min(max(uint4(uint(2), uint(3), uint(0), uint(7)), uint4(uint(-1), uint(3), uint(31), uint(7))), uint4(0xffff0000u)) / uint4((select(uint4(uint(0)), uint4(uint(5), uint(7), uint(7), uint(15)), bool4(true, false, true, false)) & uint4(15)) + uint4(1))) & uint4(15)) + uint4(1)));
            }
        }
    }
    uint h = 2166136261u;
    h = (h ^ uint(s6.r) ^ uint(s6.u >> 32) ^ as_type<uint>(s6.s) ^ uint(ushort(s6.t[0])) << 8 ^ uint(s6.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s6) * 8))) * 16777619u;
    h = (h ^ uint(int(k8[0]))) * 16777619u;
    h = (h ^ uint(int(k8[1]))) * 16777619u;
    h = (h ^ uint(int(k8[2]))) * 16777619u;
    h = (h ^ uint(int(rint(v1 * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.w * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.z * 8)))) * 16777619u;
    h = (h ^ uint(v4)) * 16777619u;
    h = (h ^ uint(v5.x)) * 16777619u;
    h = (h ^ uint(v5.y)) * 16777619u;
    h = (h ^ uint(int(rint(v7 * 8)))) * 16777619u;
    h = (h ^ uint(v9.x)) * 16777619u;
    h = (h ^ uint(v9.y)) * 16777619u;
    h = (h ^ uint(v9.z)) * 16777619u;
    h = (h ^ uint(v9.w)) * 16777619u;
    h = (h ^ uint(v11)) * 16777619u;
    h = (h ^ uint(v12.x)) * 16777619u;
    h = (h ^ uint(ulong(v12.x) >> 32)) * 16777619u;
    h = (h ^ uint(v12.y)) * 16777619u;
    h = (h ^ uint(ulong(v12.y) >> 32)) * 16777619u;
    h = (h ^ uint(v12.z)) * 16777619u;
    h = (h ^ uint(ulong(v12.z) >> 32)) * 16777619u;
    h = (h ^ uint(v12.w)) * 16777619u;
    h = (h ^ uint(ulong(v12.w) >> 32)) * 16777619u;
    h = (h ^ uint(int(rint(v13.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v13.y * 8)))) * 16777619u;
    h = (h ^ uint(v14.x)) * 16777619u;
    h = (h ^ uint(v14.y)) * 16777619u;
    h = (h ^ uint(v14.z)) * 16777619u;
    h = (h ^ uint(v14.w)) * 16777619u;
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    h = h * 31u + uint(in[tid % 16u].g.x);
    keep[tid].r[0] = short(tid);
    atomic_fetch_add_explicit(&au[31], 1u, memory_order_relaxed);
    out[tid] = h;
}


vertex void drawn_13(device const float *words [[buffer(0)]], device uint *out [[buffer(3)]], uint tid [[vertex_id]]) {
    uint lid = tid % 16u;
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    uchar4 a6[3] = { uchar4(uchar4(uchar(100), uchar(-1), uchar(15), uchar(31)) / uchar4((uchar4(uchar(3), uchar(15), uchar(7), uchar(-1)) & uchar4(15)) + uchar4(1))), uchar4(floor(v2) + 16.0h), uchar4(uchar4(uchar(5)) / uchar4((uchar4(uchar(2)) & uchar4(15)) + uchar4(1))) };
    Mix s7 = made(fold(ldexp(v1, int(-2))), max(int(15), v4));
    long v8 = long(popcount(insert_bits(v4, v4, 2u, 8u)));
    for (uint c9 = 0; c9 < 4u; c9++) {
        half2 v10 = fold((floor(half2(-1)) + half2(1)));
        v8 = long(ctz(ulong(ulong(0) / ulong((ulong(-1) & ulong(15)) + ulong(1)))) / ulong((ulong(ulong(ulong(120) / ulong((ulong(-1) & ulong(15)) + ulong(1))) / ulong((ulong(ulong(100) / ulong((ulong(1) & ulong(15)) + ulong(1))) & ulong(15)) + ulong(1))) & ulong(15)) + ulong(1)));
        a6[(c9) % 3u] = uchar4(select(bool4(false), bool4(false), bool4(true)));
        uchar4 v11 = a6[(lid) % 3u];
    }
    for (uint c12 = 0; c12 < 5u; c12++) {
        for (uint c13 = 0; c13 < 3u; c13++) {
            v5[(uint(min(c13, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1)))) % 2u] = ushort(ushort(ushort(ushort(5)) * ushort(ushort(7))) / ushort((ushort(ushort(-1) / ushort((ushort(3) & ushort(15)) + ushort(1))) & ushort(15)) + ushort(1)));
        }
    }
    if ((any(bool2(true)) && (ulong(7) >= ulong(100)))) {
        packed_short3 k14 = packed_short3(short3(ushort3(short3(ushort3(ushort(-1)) / ushort3((ushort3(ushort(1), ushort(0), ushort(7)) & ushort3(15)) + ushort3(1)))) - ushort3(short3(short(-1), short(15), short(-1)))));
        half2 a15[6] = { fold((half2(-1) + half2(1))), half2(7), (half2(-0.5h) + half2(0.25h)), fold(mix(half2(-0.5h), half2(-0.5h), half2(1))), fold(ldexp(half2(0.25h), int2(-2))), step(half2(7), half2(2)) };
        s7 = s7;
        ulong3 v16 = ulong3(ulong(5));
        uint v17 = tid;
        Mix s18 = made(float(uchar(31) & uchar(15)), int(absdiff(int(v17), int(min(lid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1))))));
        v1 = v1;
    }
    packed_half3 k19 = packed_half3(clamp((half3(15) + half3(1)), half3(-4), half3(7.25)));
    uint v20 = uint((bool(v4 & 1) ? (true ? uint(1) : uint(-1)) : uint(min(uint(15), uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1)))) ^ (bool(uchar(0) & 1) ? uint(tid | lid) : uint(min(tid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1)))));
    uint h = 2166136261u;
    h = (h ^ uint(s7.r) ^ uint(s7.u >> 32) ^ as_type<uint>(s7.s) ^ uint(ushort(s7.t[0])) << 8 ^ uint(s7.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s7) * 8))) * 16777619u;
    h = (h ^ uint(int(k19[0] * 8))) * 16777619u;
    h = (h ^ uint(int(k19[1] * 8))) * 16777619u;
    h = (h ^ uint(int(k19[2] * 8))) * 16777619u;
    h = (h ^ uint(int(rint(v1 * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v2.w * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v3.z * 8)))) * 16777619u;
    h = (h ^ uint(v4)) * 16777619u;
    h = (h ^ uint(v5.x)) * 16777619u;
    h = (h ^ uint(v5.y)) * 16777619u;
    h = (h ^ uint(v8)) * 16777619u;
    h = (h ^ uint(ulong(v8) >> 32)) * 16777619u;
    h = (h ^ uint(v20)) * 16777619u;
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    out[tid] = h;
}

