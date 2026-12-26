// Owned fixture: kernels drawn by lot from what MSL holds, by scripts/drawn-programs/drawn_programs.py.
// Every float is a multiple of 1/8 below 16 and each step exact in its type, every index and shift is
// kept in range and no divisor is zero, so any two right compilations agree in each bit. Written for
// this repository; no third-party source.
// metal-std: metal4.1
// metal-optimize: off
#include <metal_stdlib>
using namespace metal;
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
__attribute__((noinline)) static Mix turned(Mix x, uint n) {
    x.p = x.p.yx; x.r = int(uint(x.r) + n); x.t[n % 3] = short(x.r); x.m[n % 3] = few(x.p); x.w = !x.w; x.v[n % 3] = few(x.v.x);
    return x;
}
static void bump(thread Mix &x, int n) { x.u += ulong(n); x.s = x.s.wzyx; x.q[uint(n) % 3u] = 2.5h; thread short *t = x.t + uint(n) % 3u; *t = short(*t ^ n); }
static float sum(thread const Mix &x) { return fold(x.p.x + x.p.y + float(x.q.x + x.q.y) + float(x.q.z) + float(x.r & 15) + float(x.t[1] & 7) + x.m[2].x + x.v.y + (x.w ? 1 : 0)); }
static float weight(device const Rec &r) { return fold(tame(r.i[1]) + tame(r.m[1].z) + float(r.r[2] & 7) + float(r.u & 3)); }

kernel void drawn_0(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], device atomic_uint *au [[buffer(4)]], device atomic_int *ai [[buffer(5)]], uint tid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]], texture2d<float> t1 [[texture(1)]], depth2d<float> t2 [[texture(2)]]) {
    threadgroup uint tg0[16];
    tg0[lid] = uint(lid % 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    keep[tid].e = unsigned_zero(v3);
    Mix s6 = made(fold((v1 - v1)), int(true));
    for (uint c7 = 0; c7 < 3u; c7++) {
        for (uint c8 = 0; c8 < 3u; c8++) {
            v4 = int(min(((true || false) ? uint(floor(v1) + 16) : uint(min(tid, uint(0xffff0000u)) / uint((uint(-1) & uint(15)) + uint(1)))), uint(0xffff0000u)) / uint((uint(ushort(absdiff(ushort(7), ushort(-1)))) & uint(15)) + uint(1)));
            if (all(bool4(true, true, true, false))) break;
        }
        thread half3 *p9 = ((uchar(2) == uchar(2))) ? &s6.q : &s6.q;
        *p9 = fold((fmin(half3(-2), half3(0.5h)) + half3(v3)));
        half3 v10 = s6.q;
        v1 = fold(mix(float(char(uchar(-1) / uchar((uchar(1) & uchar(15)) + uchar(1))) & char(15)), fold(mix(tame(t1.sample(near, (float2(uint2(uint(1), uint(31)) % uint2(2u, 1u)) + 0.5f), level(0.0f), int2(-2, -1))).w, fold((v1 + float(1))), float(1))), float(0.25)));
    }
    half2x3 m11 = half2x3(round(half3(0.25h)), few(fmod(half3(7), half3(2))));
    ulong3 v12 = ulong3(ulong(100), ulong(2), ulong(-1));
    ushort4 v13 = ushort4(ushort4(ushort4(int4(uint4(int4(int(2))) + uint4(int4(int(7), int(100), int(7), int(-1)))))) + ushort4(ushort4(ushort(31), ushort(31), ushort(31), ushort(0))));
    int v14 = int(int(min(uint(uint(uint(2)) * uint(lid)), uint(0xffff0000u)) / uint(((false ? lid : lid) & uint(15)) + uint(1))) & int(floor(TABLE_float[(lid) % 5u])));
    for (uint c15 = 0; c15 < 3u; c15++) {
        device Flat *flat = (device Flat *)&keep[tid].m[0];
        flat->a = unsigned_zero(saturate(float2(short2(short(7), short(120)) & short2(15))));
        if ((bool(uchar(0) & 1) ? (v14 >= v4) : (char(2) >= char(7)))) {
            for (uint c16 = 0; c16 < 5u; c16++) {
                v4 = rhadd(int(uint(int(uint(int(120)) - uint(v14))) + uint(int(uint(v14) + uint(v4)))), int((c15 >= lid)));
            }
            float3x2 m17 = float3x2(few(fmod(float2(0), float2(2))), few(tame(t1.read(uint2(uint(-1), uint(31)) % uint2(2u, 1u))).wz), few(float2(v1, v1)));
            v13 = select(min(ushort4(ushort4(ushort(31)) / ushort4((v13 & ushort4(15)) + ushort4(1))), ushort4(v13 / ushort4((ushort4(ushort(2), ushort(15), ushort(31), ushort(7)) & ushort4(15)) + ushort4(1)))), ushort4(ushort(-1), ushort(31), ushort(0), ushort(120)), ((bool4(true) || bool4(false, false, true, false)) && select(bool4(true), bool4(false), bool4(true))));
            bump(s6, int(v4 ^ int(-1)));
            int3 v18 = int3(uint3(rotate(int3(min(uint3(uint(7), uint(-1), uint(100)), uint3(0xffff0000u)) / uint3((uint3(uint(31), uint(5), uint(5)) & uint3(15)) + uint3(1))), int3(v14, v14, v14))) - uint3(popcount(int3(floor(float3(1.5))))));
        }
        Mix s19 = made(fold((v1 - v1)), (all(bool2(true)) ? int(uint(v4) + uint(v14)) : int(min(lid, uint(0xffff0000u)) / uint((c15 & uint(15)) + uint(1)))));
        ushort2 a20[4] = { ushort2(bool2(false, false)), as_type<ushort2>(abs(half2(2))), v5.yy, ushort2(ushort2(ushort(120)) / ushort2((v5 & ushort2(15)) + ushort2(1))) };
        int v21 = atomic_load_explicit(&ai[32u + tid], memory_order_relaxed);
        for (uint c22 = 0; c22 < 4u && !atomic_compare_exchange_weak_explicit(&ai[32u + tid], &v21, int(v21 ^ int(uint(v21) - uint(v4))), memory_order_relaxed, memory_order_relaxed); c22++) { }
        pass(v3, v3.yyy);
        bool v23 = (bool(short(ushort(2) / ushort((ushort(-1) & ushort(15)) + ushort(1))) & 1) ? ((short(31) >= short(100)) || (ushort(31) > ushort(15))) : (char(true) >= char(uchar(-1) / uchar((uchar(15) & uchar(15)) + uchar(1)))));
    }
    uint h = 2166136261u;
    h = (h ^ uint(s6.r) ^ uint(s6.u >> 32) ^ as_type<uint>(s6.s) ^ uint(ushort(s6.t[0])) << 8 ^ uint(s6.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s6) * 8))) * 16777619u;
    h = (h ^ uint(int(dot(m11[0] * 2, half3(1)) + 0))) * 16777619u;
    h = (h ^ uint(int(dot(m11[1] * 2, half3(1)) + 1))) * 16777619u;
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
    h = (h ^ uint(v12.x)) * 16777619u;
    h = (h ^ uint(ulong(v12.x) >> 32)) * 16777619u;
    h = (h ^ uint(v12.y)) * 16777619u;
    h = (h ^ uint(ulong(v12.y) >> 32)) * 16777619u;
    h = (h ^ uint(v12.z)) * 16777619u;
    h = (h ^ uint(ulong(v12.z) >> 32)) * 16777619u;
    h = (h ^ uint(v13.x)) * 16777619u;
    h = (h ^ uint(v13.y)) * 16777619u;
    h = (h ^ uint(v13.z)) * 16777619u;
    h = (h ^ uint(v13.w)) * 16777619u;
    h = (h ^ uint(v14)) * 16777619u;
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    keep[tid].r[0] = short(tid);
    atomic_fetch_add_explicit(&ai[31], 1, memory_order_relaxed);
    h = h * 31u + uint(t1.read(uint2(tid & 1u, 0u)).x * 8);
    out[tid] = h;
}

kernel void drawn_1(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], device atomic_uint *au [[buffer(4)]], device atomic_int *ai [[buffer(5)]], uint tid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]], texture2d<half> t0 [[texture(0)]], texture2d<float> t1 [[texture(1)]]) {
    threadgroup half2 tg0[16];
    tg0[lid] = half2(lid % 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    half3 v6 = fold(copysign_(abs((half3(4) * few(half3(7)))), (v2.xzy - tame(t0.sample(near, (float2(uint2(uint(-1)) % uint2(4u)) + 0.5f), level(0.0f), int2(-2, -1))).xzx)));
    Mix s7 = made((true ? float(1) : float(-0.5)), int(long(ulong(1) / ulong((ulong(3) & ulong(15)) + ulong(1)))));
    switch ((uint((true ? ushort(100) : ushort(31)))) % 4u) {
    case 0u: {
        Mix s8 = turned(s7, uint(min(lid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1))));
        keep[tid].e = unsigned_zero(fold(clamp((v3 * few(float3(-7.5))), float3(-1.5), float3(3))));
    } break;
    case 1u: {
        v6 = fold(ceil(select(v6, tame(t0.sample(near, (float2(uint2(uint(100)) % uint2(4u)) + 0.5f), level(0.0f))).xwx, bool3(false, false, true))));
        for (uint c9 = 0; c9 < 3u; c9++) {
            keep[tid].q.y = unsigned_zero(fold((fold((float2(0) + float2(1))) * few((float2(-0.5) + float2(2))))));
            packed_int3 k10 = packed_int3(insert_bits(min(int3(int(3)), int3(int(1), int(100), int(7))), int3(v4, v4, v4), 15u, 8u));
            short4 v11 = short4(short(-1), short(15), short(-1), short(0));
            if (((short(-1) >= short(120)) ? (true ? false : true) : (true && true))) {
                s7.v = step((v3 - v3), ldexp(v3, int3(-1)));
                v11 = v11;
            }
            s7 = turned(s7, ctz(tid));
            int v12 = int(min(rotate(uint(uint(-1) | c9), as_type<uint>(abs(v1))), uint(0xffff0000u)) / uint((uint((false || false)) & uint(15)) + uint(1)));
        }
        half2 v13 = tame(t0.read(uint2(uint2(uint2(uint(3), uint(-1))) * uint2(uint2(uint(120), uint(31)))) % uint2(4u))).ww;
        bump(s7, int(long(15)));
        uchar a14[4] = { uchar(0), uchar(uchar(-1) / uchar((uchar(3) & uchar(15)) + uchar(1))), min(uchar(-1), uchar(-1)), popcount(uchar(-1)) };
    }
    case 3u: {
        thread half3 *p15 = (false) ? &s7.q : &s7.q;
        *p15 = fold(mix(fold((v6 * few(v6))), v6, half3(0.5)));
        half3 v16 = s7.q;
        bool4 v17 = (fold((abs(v2) - sign(v2))) <= half4(half(4), half(2), half(2), half(0.5h)));
        if (bool(ushort(ushort(0) / ushort((ushort(1) & ushort(15)) + ushort(1))) & 1)) {
            packed_uint2 k18 = packed_uint2(uint2(min(uint2(min(uint2(uint(120)), uint2(0xffff0000u)) / uint2((uint2(uint(-1), uint(31)) & uint2(15)) + uint2(1))), uint2(0xffff0000u)) / uint2((uint2(min(uint2(uint(1)), uint2(0xffff0000u)) / uint2((uint2(uint(0)) & uint2(15)) + uint2(1))) & uint2(15)) + uint2(1))));
            v16 = fold((cross(few(fold((v6 * few(half3(2))))), few(v6.yxz)) + fold((fold(mix(v6, v6, half3(0))) * few(tame(t0.read(uint2(uint(15)) % uint2(4u))).zyx)))));
            keep[tid].q.y = unsigned_zero(float2(-1));
            keep[tid].i[1] = unsigned_zero(fold((fract(v1) - (v1 - v1))));
        } else {
            bump(s7, int(true));
            keep[tid].s[2] = ushort(ushort(ushort(1) / ushort((ushort(5) & ushort(15)) + ushort(1))) / ushort((ushort(ushort(15) / ushort((ushort(2) & ushort(15)) + ushort(1))) & ushort(15)) + ushort(1)));
        }
        int v20; float v19 = fold(frexp((abs(float(sum(s7))) + float(1)), v20));
    } break;
    }
    short a21[2] = { clamp(short(-1), short(1), short(40)), max(short(-1), short(31)) };
    packed_short3 k22 = packed_short3(short3(ushort3(as_type<short3>(abs(v6))) + ushort3(short3(ushort3(ushort(-1)) / ushort3((ushort3(ushort(31), ushort(2), ushort(2)) & ushort3(15)) + ushort3(1))))));
    for (uint c23 = 0; c23 < 2u; c23++) {
        Mix s24 = made(fold((v1 - v1)), int(uint(int(min(tid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1)))) + uint(min(v4, v4))));
        if ((clz(ushort(15)) <= ushort(ushort(120)))) {
            packed_ushort2 k25 = packed_ushort2(ushort2(ushort2(v5 / ushort2((v5 & ushort2(15)) + ushort2(1))) / ushort2((v5.xx & ushort2(15)) + ushort2(1))));
            int v26 = int(min(c23, uint(0xffff0000u)) / uint((uint(120) & uint(15)) + uint(1)));
            if (bool(uchar(uchar(15) / uchar((uchar(15) & uchar(15)) + uchar(1))) & 1)) {
                uchar4 v27 = ctz(uchar4(select(uchar4(uchar(2)), uchar4(uchar(5)), bool4(true, false, false, true)) & uchar4(uchar4(uchar(15)) / uchar4((uchar4(uchar(-1), uchar(-1), uchar(-1), uchar(2)) & uchar4(15)) + uchar4(1)))));
            } else {
                half3 v28 = fold(round(v6));
                half3 v29 = s7.q;
                v5[(mad24((lid & uint(0xfff)), (c23 & uint(0x7ff)), lid)) % 2u] = ushort(floor(half(-7.5h)) + 16.0h);
                atomic_fetch_or_explicit(&au[16u + (tid) % 4u], uint(uint(uint(min(lid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1)))) * uint(uint(tid >> (uint(-1) & uint(31))))), memory_order_relaxed);
            }
        }
    }
    s7 = turned(s7, uint(tid & lid));
    pass(v1, fold((v1 - float(0.125))));
    int v30 = int(min(uint(min(rotate(lid, tid), uint(0xffff0000u)) / uint((uint(uint(lid) * uint(lid)) & uint(15)) + uint(1))), uint(0xffff0000u)) / uint((uint(uint(as_type<uint>(abs(float(0.5)))) + uint(uint(uint(5) & tid))) & uint(15)) + uint(1)));
    int v31 = atomic_fetch_min_explicit(&ai[32u + tid], int(uint(int(1)) * uint(ctz(int(120)))), memory_order_relaxed);
    bool2 v32 = (ushort2(ushort2(v5 >> (v5 & ushort2(15))) / ushort2((select(v5, v5, bool2(false)) & ushort2(15)) + ushort2(1))) > ushort2(floor(fabs(float2(0.25))) + 16));
    keep[tid].b = unsigned_zero((half2x3(few(v6), few(v6)) * few(tame(t0.sample(near, (float2(uint2(uint(0), uint(1)) % uint2(4u)) + 0.5f), int2(2, -2))).zy)));
    uint h = 2166136261u;
    h = (h ^ uint(s7.r) ^ uint(s7.u >> 32) ^ as_type<uint>(s7.s) ^ uint(ushort(s7.t[0])) << 8 ^ uint(s7.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s7) * 8))) * 16777619u;
    h = (h ^ uint(int(k22[0]))) * 16777619u;
    h = (h ^ uint(int(k22[1]))) * 16777619u;
    h = (h ^ uint(int(k22[2]))) * 16777619u;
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
    h = (h ^ uint(v30)) * 16777619u;
    h = (h ^ uint(v31)) * 16777619u;
    h = (h ^ uint(v32.x)) * 16777619u;
    h = (h ^ uint(v32.y)) * 16777619u;
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    keep[tid].r[0] = short(tid);
    atomic_fetch_add_explicit(&au[31], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&ai[31], 1, memory_order_relaxed);
    h = h * 31u + uint(t0.read(uint2(tid & 1u, 0u)).x * 8);
    out[tid] = h;
}

kernel void drawn_2(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], device atomic_uint *au [[buffer(4)]], device atomic_int *ai [[buffer(5)]], uint tid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]], texture2d<half> t0 [[texture(0)]], depth2d<float> t2 [[texture(2)]]) {
    threadgroup half tg0[16];
    threadgroup float2 tg1[16];
    tg0[lid] = half(lid % 8u);
    tg1[lid] = float2(lid % 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    Mix s6 = made(fold(round(v1)), int(min(ctz(tid), uint(0xffff0000u)) / uint((uint(true) & uint(15)) + uint(1))));
    atomic_fetch_xor_explicit(&ai[20u + ((false ? uint(0) : tid)) % 4u], clz(int(uchar(100))), memory_order_relaxed);
    v2.y = v2.x;
    int v7 = atomic_fetch_max_explicit(&ai[32u + tid], int(min(reverse_bits(lid), uint(0xffff0000u)) / uint((uint(lid >> (lid & uint(31))) & uint(15)) + uint(1))), memory_order_relaxed);
    if ((any(bool2(false, false)) ? (true && true) : (uchar(5) >= uchar(31)))) {
        uchar4 a8[2] = { uchar4(uchar(3), uchar(15), uchar(15), uchar(15)), uchar4(uchar4(uchar(31), uchar(0), uchar(7), uchar(7)) / uchar4((uchar4(uchar(3)) & uchar4(15)) + uchar4(1))) };
    }
    atomic_fetch_max_explicit(&au[4u + (uint(min(lid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1)))) % 4u], lid, memory_order_relaxed);
    v1 = float(tame(t2.read(select(uint2(uint(5)), uint2(uint(-1)), bool2(true)) % uint2(2u, 1u))));
    turn(v5, reverse_bits(v5));
    for (uint c9 = 0; c9 < 3u; c9++) {
        device Flat *flat = (device Flat *)&keep[tid].m[0];
        flat->a = unsigned_zero(fold(select((float2(7) + float2(-2)), (float2(-2) + float2(1)), (bool2(false) || bool2(true, false)))));
        turn(v1, fold((v1 - v1)));
        float4 v10 = fold(((round(float4(4)) / 0.25) + (float4(sum(s6)) - float4(v1, v1, v1, v1))));
        half2x4 m11 = half2x4(few(tame(t0.read(uint2(uint(120), uint(-1)) % uint2(4u))).ywwy), few(half4(half(7), half(7), half(0.25h), half(3))));
        atomic_fetch_and_explicit(&ai[12u + (uint(uint(uint(-1)) - uint(c9))) % 4u], int(min(extract_bits(tid, 5u, 1u), uint(0xffff0000u)) / uint((ctz(lid) & uint(15)) + uint(1))), memory_order_relaxed);
    }
    Mix s12 = made(fold((v1 * few(v1))), as_type<int>(abs(fract(v1))));
    int3 v14; half3 v13 = fold(frexp((abs(fold(((half3(2) + half3(-2)) * few(fract(half3(1)))))) + half3(1)), v14));
    packed_half4 k15 = packed_half4(tame(t0.sample(near, (float2(uint2(uint(-1), uint(3)) % uint2(4u)) + 0.5f), level(0.0f))).wyzz);
    int4 v17; float4 v16 = fold(frexp((abs(fold(fma((float4(-1) + float4(0.25)), few(fold((float4(-1) * few(float4(0.25))))), floor(float4(15))))) + float4(1)), v17));
    uint h = 2166136261u;
    h = (h ^ uint(s6.r) ^ uint(s6.u >> 32) ^ as_type<uint>(s6.s) ^ uint(ushort(s6.t[0])) << 8 ^ uint(s6.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s6) * 8))) * 16777619u;
    h = (h ^ uint(s12.r) ^ uint(s12.u >> 32) ^ as_type<uint>(s12.s) ^ uint(ushort(s12.t[0])) << 8 ^ uint(s12.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s12) * 8))) * 16777619u;
    h = (h ^ uint(int(k15[0] * 8))) * 16777619u;
    h = (h ^ uint(int(k15[1] * 8))) * 16777619u;
    h = (h ^ uint(int(k15[2] * 8))) * 16777619u;
    h = (h ^ uint(int(k15[3] * 8))) * 16777619u;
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
    h = (h ^ uint(int(rint(v13.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v13.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v13.z * 8)))) * 16777619u;
    h = (h ^ uint(v14.x)) * 16777619u;
    h = (h ^ uint(v14.y)) * 16777619u;
    h = (h ^ uint(v14.z)) * 16777619u;
    h = (h ^ uint(int(rint(v16.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v16.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v16.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v16.w * 8)))) * 16777619u;
    h = (h ^ uint(v17.x)) * 16777619u;
    h = (h ^ uint(v17.y)) * 16777619u;
    h = (h ^ uint(v17.z)) * 16777619u;
    h = (h ^ uint(v17.w)) * 16777619u;
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    keep[tid].r[0] = short(tid);
    atomic_fetch_add_explicit(&au[31], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&ai[31], 1, memory_order_relaxed);
    h = h * 31u + uint(t0.read(uint2(tid & 1u, 0u)).x * 8);
    h = h * 31u + uint(t2.read(uint2(tid & 1u, 0u)) * 8);
    out[tid] = h;
}

kernel void drawn_3(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], device atomic_uint *au [[buffer(4)]], device atomic_int *ai [[buffer(5)]], uint tid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]], texture2d<half> t0 [[texture(0)]], texture2d_array<uint, access::read_write> t3 [[texture(3)]]) {
    threadgroup int3 tg0[16];
    threadgroup ulong3 tg1[16];
    tg0[lid] = int3(lid % 8u);
    tg1[lid] = ulong3(lid % 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    Mix s6 = made(v1, extract_bits(int(v4 >> (v4 & int(31))), 19u, 4u));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tg1[lid] = ulong3(ulong3(ulong3(ulong3(ulong(-1), ulong(1), ulong(31)) / ulong3((ulong3(ulong(120), ulong(3), ulong(2)) & ulong3(15)) + ulong3(1)))) + ulong3(ulong3(ulong3(ulong3(ulong(0), ulong(100), ulong(-1))) - ulong3(ulong3(ulong(-1), ulong(2), ulong(15))))));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong3 v7 = tg1[(uint(false)) % 16u];
    half4 v8 = fold(floor(fold((half4(half(0), half(0.125h), half(0), half(2)) / half4(2)))));
    half3x3 m9 = half3x3(step(half3(0.125h), half3(0.25h)), few(v8.zyw), few(half3(half(0.25h), half(4), half(1.5h))));
    float4 a10[2] = { v3.yyzy, fmod(float4(-7.5), float4(4)) };
    thread packed_float3 *p11 = (bool(ulong(-1) & 1)) ? &s6.v : &s6.v;
    *p11 = v3;
    float3 v12 = s6.v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tg1[lid] = ulong3(ulong3(v7 / ulong3((v7 & ulong3(15)) + ulong3(1))) >> (v7.zyy & ulong3(63)));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong3 v13 = tg1[(tid) % 16u];
    s6 = ((true ? false : true) ? s6 : s6);
    uchar2 a14[6] = { min(uchar2(uchar(31)), uchar2(uchar(7))), uchar2(uchar2(uchar(120), uchar(0)) / uchar2((uchar2(uchar(7), uchar(-1)) & uchar2(15)) + uchar2(1))), uchar2(uchar2(uchar2(uchar(15))) * uchar2(uchar2(uchar(0), uchar(120)))), uchar2(uchar2(uchar2(uchar(2), uchar(5))) + uchar2(uchar2(uchar(0)))), uchar2(uchar2(uchar(15), uchar(3)) & uchar2(uchar(-1), uchar(-1))), uchar2(floor(float2(0)) + 16) };
    long4 v15 = long4(ulong4(ulong(-1), ulong(2), ulong(3), ulong(120)) / ulong4((ulong4(ulong(2), ulong(0), ulong(100), ulong(120)) & ulong4(15)) + ulong4(1)));
    int v16 = atomic_load_explicit(&ai[32u + tid], memory_order_relaxed);
    for (uint c17 = 0; c17 < 4u && !atomic_compare_exchange_weak_explicit(&ai[32u + tid], &v16, int(v16 ^ int(min(tid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1)))), memory_order_relaxed, memory_order_relaxed); c17++) { }
    half v18 = fold(((mulhi(short(-1), short(15)) < short(ushort(short(7)) + ushort(short(120)))) ? clamp(rint(half(0.125h)), half(-1.5), half(0.5)) : (v2.w * few(half(0.25h)))));
    t3.write(uint4(lid), uint2(tid % 4u, tid / 4u % 4u), tid / 16u);
    t3.fence();
    uint v19 = t3.read(uint2(tid % 4u, tid / 4u % 4u), tid / 16u).x;
    half v21; half v20 = fold(modf(fold(mix(v18, v18, half(1))), v21));
    Rec r22 = in[(uint(min(lid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1)))) % 16u];
    float2 v23 = tame(float2(r22.q.y));
    float v24 = tame(r22.m[(uint(min(uint(31), uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1)))) % 3u][(uint(uint(uint(0)) + uint(v19))) % 4u]);
    v3.zyx = float3(char3(uchar3(uchar(1)) / uchar3((uchar3(uchar(2), uchar(120), uchar(15)) & uchar3(15)) + uchar3(1))) & char3(15));
    Mix s25 = turned(s6, uint(uint(120)));
    uint v26 = uint(floor(fold(rint((float(-0.5) + v1)))) + 16);
    uint h = 2166136261u;
    h = (h ^ uint(s6.r) ^ uint(s6.u >> 32) ^ as_type<uint>(s6.s) ^ uint(ushort(s6.t[0])) << 8 ^ uint(s6.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s6) * 8))) * 16777619u;
    h = (h ^ uint(s25.r) ^ uint(s25.u >> 32) ^ as_type<uint>(s25.s) ^ uint(ushort(s25.t[0])) << 8 ^ uint(s25.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s25) * 8))) * 16777619u;
    h = (h ^ uint(int(dot(m9[0] * 2, half3(1)) + 0))) * 16777619u;
    h = (h ^ uint(int(dot(m9[1] * 2, half3(1)) + 1))) * 16777619u;
    h = (h ^ uint(int(dot(m9[2] * 2, half3(1)) + 2))) * 16777619u;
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
    h = (h ^ uint(ulong(v7.x) >> 32)) * 16777619u;
    h = (h ^ uint(v7.y)) * 16777619u;
    h = (h ^ uint(ulong(v7.y) >> 32)) * 16777619u;
    h = (h ^ uint(v7.z)) * 16777619u;
    h = (h ^ uint(ulong(v7.z) >> 32)) * 16777619u;
    h = (h ^ uint(int(rint(v8.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v8.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v8.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v8.w * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v12.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v12.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v12.z * 8)))) * 16777619u;
    h = (h ^ uint(v13.x)) * 16777619u;
    h = (h ^ uint(ulong(v13.x) >> 32)) * 16777619u;
    h = (h ^ uint(v13.y)) * 16777619u;
    h = (h ^ uint(ulong(v13.y) >> 32)) * 16777619u;
    h = (h ^ uint(v13.z)) * 16777619u;
    h = (h ^ uint(ulong(v13.z) >> 32)) * 16777619u;
    h = (h ^ uint(v15.x)) * 16777619u;
    h = (h ^ uint(ulong(v15.x) >> 32)) * 16777619u;
    h = (h ^ uint(v15.y)) * 16777619u;
    h = (h ^ uint(ulong(v15.y) >> 32)) * 16777619u;
    h = (h ^ uint(v15.z)) * 16777619u;
    h = (h ^ uint(ulong(v15.z) >> 32)) * 16777619u;
    h = (h ^ uint(v15.w)) * 16777619u;
    h = (h ^ uint(ulong(v15.w) >> 32)) * 16777619u;
    h = (h ^ uint(v16)) * 16777619u;
    h = (h ^ uint(int(rint(v18 * 8)))) * 16777619u;
    h = (h ^ uint(v19)) * 16777619u;
    h = (h ^ uint(int(rint(v20 * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v21 * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v23.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v23.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v24 * 8)))) * 16777619u;
    h = (h ^ uint(v26)) * 16777619u;
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    h = h * 31u + uint(in[tid % 16u].g.x);
    atomic_fetch_add_explicit(&ai[31], 1, memory_order_relaxed);
    t3.write(uint4(h), uint2(tid % 4u, tid / 4u % 4u), tid / 16u);
    out[tid] = h;
}

kernel void drawn_4(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], device atomic_uint *au [[buffer(4)]], device atomic_int *ai [[buffer(5)]], uint tid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]], texture2d<half> t0 [[texture(0)]], texture2d<float> t1 [[texture(1)]], depth2d<float> t2 [[texture(2)]], texture_buffer<uint, access::read_write> t4 [[texture(4)]]) {
    threadgroup float tg0[16];
    threadgroup half3 tg1[16];
    tg0[lid] = float(lid % 8u);
    tg1[lid] = half3(lid % 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    Mix s6 = made(fold((v1 * few(v1))), int(uint(int(uint(v4) - uint(v4))) - uint(int(min(tid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1))))));
    for (uint c7 = 0; c7 < 4u; c7++) {
        float v8 = tame(t1.sample(near, (float2(uint2(uint(1)) % uint2(2u, 1u)) + 0.5f), int2(1, -1))).x;
        ulong v9 = s6.u;
        uchar a10[2] = { popcount(uchar(120)), uchar(uchar(5) / uchar((uchar(-1) & uchar(15)) + uchar(1))) };
    }
    uchar v11 = uchar(uchar(uchar(uchar(15) / uchar((uchar(31) & uchar(15)) + uchar(1))) / uchar((uchar(false) & uchar(15)) + uchar(1))) / uchar((uchar(uchar(uchar(uchar(120) / uchar((uchar(-1) & uchar(15)) + uchar(1)))) + uchar(uchar(short(-1)))) & uchar(15)) + uchar(1)));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tg0[lid] = fold(fmin(float(half(7)), (v1 - v1)));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v12 = tg0[(addsat(tid, lid)) % 16u];
    for (uint c13 = 0; c13 < 4u; c13++) {
        uchar v14 = uchar(uchar(floor(fold((v1 * few(v1)))) + 16) / uchar((uchar(uchar(uchar(v11 / uchar((uchar(5) & uchar(15)) + uchar(1)))) + uchar(uchar(v11 / uchar((v11 & uchar(15)) + uchar(1))))) & uchar(15)) + uchar(1)));
        if ((int(uint(v4) * uint(v4)) == popcount(v4))) {
            t4.write(uint4(clz(uint(lid >> (uint(15) & uint(31))))), tid);
            t4.fence();
            uint v15 = t4.read(tid).x;
            v14 = uchar(min(ctz(v14), uchar(true)) | ((true && false) ? min(uchar(-1), v11) : uchar(uchar(v11) * uchar(v11))));
            int2 v17; float2 v16 = fold(frexp((abs(sign((float2(0.125) + float2(4)))) + float2(1)), v17));
            float v18 = tame(float(in[(uint(min(uint(7), uint(0xffff0000u)) / uint((c13 & uint(15)) + uint(1)))) % 16u].a));
        }
        ushort v19 = ushort(ushort(ushort(ushort(ushort(3) >> (ushort(-1) & ushort(15)))) + ushort(ushort(floor(float(0.125)) + 16))) / ushort((min(ushort(long(-1)), ushort(ushort(3) / ushort((ushort(120) & ushort(15)) + ushort(1)))) & ushort(15)) + ushort(1)));
    }
    if (((true ? false : true) ? (true || false) : (half(0.125h) > half(7)))) {
        v3 = fold((float3(tame(t2.sample(near, (float2(uint2(uint(7), uint(-1)) % uint2(2u, 1u)) + 0.5f)))) / 2));
    } else {
        half3x2 m20 = half3x2(few(fmin(half2(0.25h), half2(0.125h))), step(half2(4), half2(-2)), few(fold(ldexp(half2(0.5h), int2(0)))));
        long2 a21[2] = { reverse_bits(long2(long(1))), long2(long(2), long(5)) };
        float2 v22 = tame(float2(in[(uint(tid ^ tid)) % 16u].c));
    }
    pass(v12, fold((v12 + v12)));
    short v23 = short(3);
    v5[(uint(true)) % 2u] = ushort(floor(tame(t1.sample(near, (float2(uint2(uint(31)) % uint2(2u, 1u)) + 0.5f), level(0.0f))).z) + 16);
    float4x3 m24 = float4x3(few(tame(t1.read(uint2(uint(3), uint(100)) % uint2(2u, 1u))).ywx), few(fold((v3 * few(v3)))), few(fract(v3)), few(fold((float3(15) * few(v3)))));
    turn(v3, fold((v3 * few(v3))));
    turn(v2, tame(t0.sample(near, (float2(uint2(uint(31), uint(-1)) % uint2(4u)) + 0.5f), level(0.0f), int2(1, 0))).yxxz);
    uint h = 2166136261u;
    h = (h ^ uint(s6.r) ^ uint(s6.u >> 32) ^ as_type<uint>(s6.s) ^ uint(ushort(s6.t[0])) << 8 ^ uint(s6.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s6) * 8))) * 16777619u;
    h = (h ^ uint(int(dot(m24[0] * 2, float3(1)) + 0))) * 16777619u;
    h = (h ^ uint(int(dot(m24[1] * 2, float3(1)) + 1))) * 16777619u;
    h = (h ^ uint(int(dot(m24[2] * 2, float3(1)) + 2))) * 16777619u;
    h = (h ^ uint(int(dot(m24[3] * 2, float3(1)) + 3))) * 16777619u;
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
    h = (h ^ uint(v11)) * 16777619u;
    h = (h ^ uint(int(rint(v12 * 8)))) * 16777619u;
    h = (h ^ uint(v23)) * 16777619u;
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    h = h * 31u + uint(in[tid % 16u].g.x);
    h = h * 31u + uint(t0.read(uint2(tid & 1u, 0u)).x * 8);
    h = h * 31u + uint(t1.read(uint2(tid & 1u, 0u)).x * 8);
    h = h * 31u + uint(t2.read(uint2(tid & 1u, 0u)) * 8);
    t4.write(uint4(h), tid);
    out[tid] = h;
}

kernel void drawn_5(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], device atomic_uint *au [[buffer(4)]], device atomic_int *ai [[buffer(5)]], uint tid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]], texture2d<half> t0 [[texture(0)]], texture2d<float> t1 [[texture(1)]], depth2d<float> t2 [[texture(2)]]) {
    threadgroup atomic_uint shared;
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    Mix s6 = made(v1, int(min(TABLE_uint[(tid) % 5u], uint(0xffff0000u)) / uint((uint(uint(tid) - uint(lid)) & uint(15)) + uint(1))));
    bool2 v7 = bool2((long(100) >= long(-1)), bool(ulong(31) & 1));
    char2 v8 = char2(rotate(char(7), char(120)), char(uchar(120) / uchar((uchar(15) & uchar(15)) + uchar(1))));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_store_explicit(&shared, 7u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_fetch_or_explicit(&shared, uint(floor(half(0.5h)) + 16.0h), memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v9 = atomic_load_explicit(&shared, memory_order_relaxed);
    int2 v11; half2 v10 = fold(frexp((abs(max(half2(2), rint(half2(2)))) + half2(1)), v11));
    Mix s12 = made(fold((v1 * few(v1))), int(min(uint(uint(tid) * uint(tid)), uint(0xffff0000u)) / uint((uint(uint(v9) - uint(v9)) & uint(15)) + uint(1))));
    uchar3 a13[5] = { uchar3(uchar3(uchar(-1)) / uchar3((uchar3(uchar(2), uchar(5), uchar(-1)) & uchar3(15)) + uchar3(1))), uchar3(uchar3(uchar(7), uchar(5), uchar(-1)) / uchar3((uchar3(uchar(3)) & uchar3(15)) + uchar3(1))), uchar3(ushort3(ushort(0))), uchar3(uchar3(uchar3(uchar(15))) - uchar3(uchar3(uchar(15)))), uchar3(uchar3(uchar(15), uchar(100), uchar(3)) / uchar3((uchar3(uchar(5), uchar(100), uchar(-1)) & uchar3(15)) + uchar3(1))) };
    a13[(uint(tid | uint(31))) % 5u] = uchar3(min(char3(char(100), char(7), char(15)), char3(char(3), char(15), char(2))));
    uchar3 v14 = a13[(extract_bits(v9, 0u, 21u)) % 5u];
    uint v15 = atomic_fetch_or_explicit(&au[32u + tid], uint(uint(min(tid, uint(0xffff0000u)) / uint((uint(3) & uint(15)) + uint(1))) >> (uint(min(v9, uint(0xffff0000u)) / uint((v9 & uint(15)) + uint(1))) & uint(31))), memory_order_relaxed);
    atomic_fetch_and_explicit(&ai[12u + (max(v9, tid)) % 4u], insert_bits(v4, as_type<int>(abs(v1)), 4u, 13u), memory_order_relaxed);
    thread ulong *p16 = ((v4 <= v4)) ? &s6.u : &s12.u;
    *p16 = max(ulong(floor(half(-7.5h)) + 16.0h), clz(ulong(7)));
    ulong v17 = s12.u;
    ulong v18 = ulong(ulong(((float(0) >= v1) ? ulong(v17 / ulong((v17 & ulong(15)) + ulong(1))) : ulong(tid))) - ulong(ulong(ulong(ulong(v17) * ulong(v17)) ^ ulong(v17 / ulong((v17 & ulong(15)) + ulong(1))))));
    pass(v2, (half3x4(few(v2), few(v2), few(v2)) * few(half3(0.125h))));
    s12.r = int(uchar(uchar(-1) & uchar(31)));
    half4 v19 = trunc(fract(half4(half(3), half(-2), half(0.125h), half(0.5h))));
    half2 v20 = half2(saturate(float2(1)));
    uint h = 2166136261u;
    h = (h ^ uint(s6.r) ^ uint(s6.u >> 32) ^ as_type<uint>(s6.s) ^ uint(ushort(s6.t[0])) << 8 ^ uint(s6.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s6) * 8))) * 16777619u;
    h = (h ^ uint(s12.r) ^ uint(s12.u >> 32) ^ as_type<uint>(s12.s) ^ uint(ushort(s12.t[0])) << 8 ^ uint(s12.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s12) * 8))) * 16777619u;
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
    h = (h ^ uint(v8.x)) * 16777619u;
    h = (h ^ uint(v8.y)) * 16777619u;
    h = (h ^ uint(v9)) * 16777619u;
    h = (h ^ uint(int(rint(v10.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v10.y * 8)))) * 16777619u;
    h = (h ^ uint(v11.x)) * 16777619u;
    h = (h ^ uint(v11.y)) * 16777619u;
    h = (h ^ uint(v14.x)) * 16777619u;
    h = (h ^ uint(v14.y)) * 16777619u;
    h = (h ^ uint(v14.z)) * 16777619u;
    h = (h ^ uint(v15)) * 16777619u;
    h = (h ^ uint(v17)) * 16777619u;
    h = (h ^ uint(ulong(v17) >> 32)) * 16777619u;
    h = (h ^ uint(v18)) * 16777619u;
    h = (h ^ uint(ulong(v18) >> 32)) * 16777619u;
    h = (h ^ uint(int(rint(v19.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v19.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v19.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v19.w * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v20.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v20.y * 8)))) * 16777619u;
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    atomic_fetch_add_explicit(&au[31], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&ai[31], 1, memory_order_relaxed);
    out[tid] = h;
}
