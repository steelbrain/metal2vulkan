// Owned fixture: kernels drawn by lot from what MSL holds, by scripts/drawn-programs/drawn_programs.py.
// Every float is a multiple of 1/8 below 16 and each step exact in its type, every index and shift is
// kept in range and no divisor is zero, so any two right compilations agree in each bit. Written for
// this repository; no third-party source.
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

kernel void drawn_0(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], device atomic_uint *au [[buffer(4)]], device atomic_int *ai [[buffer(5)]], uint tid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]], texture2d<half> t0 [[texture(0)]], texture_buffer<uint, access::read_write> t4 [[texture(4)]]) {
    threadgroup uchar3 tg0[16];
    tg0[lid] = uchar3(lid % 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    Mix s6 = made(fract(float(15)), insert_bits(int(v4 ^ v4), int(min(lid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1))), 7u, 20u));
    bool v7 = any((char4(char(31), char(0), char(120), char(1)) >= popcount(char4(char(15)))));
    switch (((bool(short(1) & 1) ? clz(tid) : uint(min(lid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1))))) % 4u) {
    case 1u: {
        int v8 = atomic_load_explicit(&ai[32u + tid], memory_order_relaxed);
        for (uint c9 = 0; c9 < 4u && !atomic_compare_exchange_weak_explicit(&ai[32u + tid], &v8, int(v8 ^ min(v4, v4)), memory_order_relaxed, memory_order_relaxed); c9++) { }
        short v10 = short(floor(fmod(fold((v1 + v1)), float(4))));
        thread ulong *p11 = (any(bool3(true))) ? &s6.u : &s6.u;
        *p11 = ulong(ulong(ulong(ulong(100)) - ulong(ulong(3))) / ulong((ulong(v7) & ulong(15)) + ulong(1)));
        ulong v12 = s6.u;
        uint v13 = tid;
        v2 = fold((round(half4(half(0.25h), half(-7.5h), half(-0.5h), half(-2))) - half4(half(15), half(-7.5h), half(15), half(4))));
    }
    case 3u: {
        v1 = saturate((all(bool4(true)) ? (v1 + float(1)) : (v1 + v1)));
    } break;
    case 2u: {
        uchar4 v14 = s6.s;
        float v15 = tame(float(in[(min(tid, tid)) % 16u].a));
    } break;
    }
    v2 = fold(((half4(half(2), half(0.5h), half(-7.5h), half(-7.5h)) + half4(half(0.125h), half(1), half(0.5h), half(4))) - (fold((v2 * few(v2))) - fold((half4(1.5h) + v2)))));
    packed_half4 k16 = packed_half4(half4(2));
    uchar4 v17 = uchar4(uchar4(floor(fold(fma(v2, few(v2), v2))) + 16.0h) / uchar4((uchar4(!(bool4(false, false, true, true))) & uchar4(15)) + uchar4(1)));
    ulong v18 = ulong(ulong(100) | ulong(long(ulong(120) / ulong((ulong(-1) & ulong(15)) + ulong(1)))));
    bool v19 = (bool(char(uchar(31) / uchar((uchar(100) & uchar(15)) + uchar(1))) & 1) || (v1 <= fold(round(v1))));
    int v20 = atomic_fetch_min_explicit(&ai[32u + tid], int(int(min(uint(7), uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1))) & int(absdiff(v4, v4))), memory_order_relaxed);
    for (uint c21 = 0; c21 < 4u; c21++) {
        if ((fold(round(v1)) != fold((v1 / 4)))) {
            t4.write(uint4(uint(min(uint(7), uint(0xffff0000u)) / uint((uint(uint(c21) + uint(c21)) & uint(15)) + uint(1)))), tid);
            t4.fence();
            uint v22 = t4.read(tid).x;
            atomic_fetch_and_explicit(&ai[12u + (as_type<uint>(short2(short(120)))) % 4u], (all(bool2(false)) ? hadd(v20, v20) : v20), memory_order_relaxed);
            atomic_fetch_max_explicit(&ai[4u + (as_type<uint>(abs(v1))) % 4u], int(min(uint(min(uint(3), uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1))), uint(0xffff0000u)) / uint((TABLE_uint[(lid) % 5u] & uint(15)) + uint(1))), memory_order_relaxed);
        } else {
            Mix a23[3] = { s6, s6, s6 };
            a23[(reverse_bits(tid)) % 3u].t[(uint(c21 >> (lid & uint(31)))) % 3u] += short(as_type<int>(abs(v1)));
            a23[((v19 ? tid : tid)) % 3u].p.y = fold((fold((v1 - v1)) / 0.25));
            Mix s24 = a23[(uint(min(c21, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1)))) % 3u];
            if (all(!(bool4(true, true, true, false)))) {
                bool v25 = s6.w;
                half3x2 m26 = half3x2(few(sign(half2(-2))), few(half2(sum(s24))), few(half2(7)));
                v5 = v5;
            } else {
                device const Rec &r27 = in[(uint(uchar(3))) % 16u];
                ulong v28 = (ulong(r27.u));
                float v29 = weight(r27);
                half3 v30 = tame(half3(in[(uint(tid | c21)) % 16u].b));
                s24.m[(uint(min(c21, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1)))) % 3u] = few(float2(0.125));
                float2 v31 = s24.m[(uint(short(120))) % 3u];
            }
            int2 v32 = int2(uint2(max(select(int2(int(1)), int2(int(0), int(5)), bool2(true, true)), int2(int(100), v20))) + uint2(select(int2(bool2(true, true)), int2(uint2(int2(int(0), int(1))) + uint2(int2(int(2)))), bool2(v7, v19))));
        }
        for (uint c33 = 0; c33 < 3u; c33++) {
            pass(v1, float(15));
            float4 v34 = tame(float4(in[(hadd(lid, uint(-1))) % 16u].m[2]));
            packed_half3 k35 = packed_half3(fold((rint(half3(15)) * few(fold(ldexp(half3(1), int3(-2)))))));
            for (uint c36 = 0; c36 < 5u; c36++) {
                uchar v37 = uchar(uchar(100) / uchar((max(popcount(uchar(31)), v17.w) & uchar(15)) + uchar(1)));
                float2 v38 = s6.p;
                atomic_fetch_max_explicit(&ai[4u + (uint(floor(float(2)) + 16)) % 4u], int(int(min(c36, uint(0xffff0000u)) / uint((c36 & uint(15)) + uint(1))) >> (int(floor(half(0.5h))) & int(31))), memory_order_relaxed);
                bump(s6, ctz(v4));
                ushort3 v39 = ushort3(ushort(5), ushort(100), ushort(-1));
            }
        }
    }
    device Flat *flat = (device Flat *)&keep[tid].m[0];
    flat->d = uint2(uint(100), tid);
    s6.t[(uint(min(tid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1)))) % 3u] = short(ushort(ushort(ushort(1)) + ushort(ushort(-1))) / ushort((ushort(ushort(15) / ushort((ushort(2) & ushort(15)) + ushort(1))) & ushort(15)) + ushort(1)));
    short v40 = s6.t[(uint(uint(lid) - uint(tid))) % 3u];
    v5[(uint(uint(tid) - uint(uint(7)))) % 2u] = ushort(ushort(floor(v1) + 16) / ushort((ushort(ushort(1)) & ushort(15)) + ushort(1)));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tg0[lid] = select(uchar3(uchar3(uchar3(uchar(-1), uchar(2), uchar(120))) * uchar3(uchar3(uchar(3), uchar(31), uchar(2)))), uchar3(ushort3(ushort(-1), ushort(120), ushort(1))), (long3(long(1), long(100), long(100)) >= long3(long(15))));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uchar3 v41 = tg0[(uint(min(tid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1)))) % 16u];
    uint h = 2166136261u;
    h = (h ^ uint(s6.r) ^ uint(s6.u >> 32) ^ as_type<uint>(s6.s) ^ uint(ushort(s6.t[0])) << 8 ^ uint(s6.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s6) * 8))) * 16777619u;
    h = (h ^ uint(int(k16[0] * 8))) * 16777619u;
    h = (h ^ uint(int(k16[1] * 8))) * 16777619u;
    h = (h ^ uint(int(k16[2] * 8))) * 16777619u;
    h = (h ^ uint(int(k16[3] * 8))) * 16777619u;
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
    h = (h ^ uint(v17.x)) * 16777619u;
    h = (h ^ uint(v17.y)) * 16777619u;
    h = (h ^ uint(v17.z)) * 16777619u;
    h = (h ^ uint(v17.w)) * 16777619u;
    h = (h ^ uint(v18)) * 16777619u;
    h = (h ^ uint(ulong(v18) >> 32)) * 16777619u;
    h = (h ^ uint(v19)) * 16777619u;
    h = (h ^ uint(v20)) * 16777619u;
    h = (h ^ uint(v40)) * 16777619u;
    h = (h ^ uint(v41.x)) * 16777619u;
    h = (h ^ uint(v41.y)) * 16777619u;
    h = (h ^ uint(v41.z)) * 16777619u;
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    h = h * 31u + uint(in[tid % 16u].g.x);
    keep[tid].r[0] = short(tid);
    atomic_fetch_add_explicit(&ai[31], 1, memory_order_relaxed);
    t4.write(uint4(h), tid);
    out[tid] = h;
}

kernel void drawn_1(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], device atomic_uint *au [[buffer(4)]], device atomic_int *ai [[buffer(5)]], uint tid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]], texture2d<half> t0 [[texture(0)]], texture2d<float> t1 [[texture(1)]]) {
    threadgroup atomic_uint shared;
    threadgroup half2 tg0[16];
    threadgroup ushort4 tg1[16];
    tg0[lid] = half2(lid % 8u);
    tg1[lid] = ushort4(lid % 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    Mix s6 = made(float(char(0) & char(15)), v4);
    int v8; float v7 = fold(frexp((abs(v3.y) + float(1)), v8));
    for (uint c9 = 0; c9 < 4u; c9++) {
        atomic_fetch_xor_explicit(&ai[20u + (uint(tid >> (lid & uint(31)))) % 4u], int((uchar(120) <= uchar(1))), memory_order_relaxed);
        atomic_fetch_min_explicit(&au[8u + (c9) % 4u], uint(floor(fold((half(3) - half(15)))) + 16.0h), memory_order_relaxed);
        float3x2 m10 = float3x2(few(fold(ldexp(float2(0.25), int2(-2)))), few(float2(0.25)), few(float2(v1, v7)));
        ushort4 v11 = ushort4(ushort4(ushort4(ushort4(floor(v2) + 16.0h)) + ushort4(ushort4(ushort4(ushort(-1), ushort(31), ushort(100), ushort(-1)) / ushort4((ushort4(ushort(100), ushort(-1), ushort(5), ushort(-1)) & ushort4(15)) + ushort4(1))))) / ushort4((ushort4(short4(short(31), short(3), short(120), short(100))) & ushort4(15)) + ushort4(1)));
    }
    half4 v12 = (half3x4(few(sign(v2)), few(fold((v2 - v2))), few(fold(trunc(v2)))) * few(fold(ldexp(floor(half3(0.125h)), int3(-1)))));
    device Flat *flat = (device Flat *)&keep[tid].m[0];
    flat->c = unsigned_zero(tame(t0.read(uint2(uint(1)) % uint2(4u))).yyzy);
    switch ((uint(uint(uint(uint(uint(0)) + uint(tid))) * uint(uint(tid >> (uint(5) & uint(31)))))) % 4u) {
    case 0u: {
        v3.yx = float2(v1, float(15));
        float3 v13 = s6.v;
        ulong4 v14 = ulong4(max(ulong4(ulong(0), ulong(-1), ulong(15), ulong(-1)), ulong4(ulong4(ulong(-1)) / ulong4((ulong4(ulong(120), ulong(120), ulong(100), ulong(-1)) & ulong4(15)) + ulong4(1)))) / ulong4((ulong4((float4(7) > float4(4))) & ulong4(15)) + ulong4(1)));
    }
    case 3u: {
        half4x4 m15 = half4x4(few(fold((v2 - v2))), few(clamp(v2, half4(0), half4(7.25))), few(fold(ldexp(v12, int4(0)))), half4(bool4(true, false, false, false)));
        half2 a16[4] = { fold(fma(half2(3), few(half2(7)), half2(1.5h))), v12.wy, step(half2(-7.5h), half2(-7.5h)), tame(t0.sample(near, (float2(uint2(uint(2), uint(1)) % uint2(4u)) + 0.5f))).wx };
        float3x4 m17 = float3x4(few(tame(t1.read(uint2(uint(15), uint(15)) % uint2(2u, 1u))).ywzx), few(fold((float4(0) * few(float4(-1))))), few((float4(0.25) - float4(0.5))));
        v1 = fold(clamp(((v1 + v1) - (float(7) * few(float(0.5)))), float(-4), float(3)));
        v2.wzx = half3(half(0.5h), half(1.5h), half(0.125h));
    } break;
    case 1u: {
        if (((v1 < float(-2)) || true)) {
            s6 = (false ? s6 : s6);
            v2 = tame(t0.sample(near, (float2(uint2(min(uint2(uint(15)), uint2(0xffff0000u)) / uint2((uint2(uint(7)) & uint2(15)) + uint2(1))) % uint2(4u)) + 0.5f))).xwxy;
            s6 = ((half(0.25h) < half(-0.5h)) ? s6 : s6);
            v4 = reverse_bits(int(min(uint(min(tid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1))), uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1))));
            device const Rec *r18 = in + (lid) % 16u;
            float3 v19 = tame(float3(r18->e));
            float v20 = weight(*r18);
            v5 = select(ushort2(ushort2(floor(float2(7)) + 16) / ushort2((ushort2(v5 / ushort2((ushort2(ushort(0), ushort(31)) & ushort2(15)) + ushort2(1))) & ushort2(15)) + ushort2(1))), ushort2(ushort2(v5 / ushort2((v5 & ushort2(15)) + ushort2(1))) >> (ushort2(ushort2(ushort2(ushort(120))) - ushort2(v5)) & ushort2(15))), (ceil(float2(15)) <= clamp(float2(0.125), float2(0), float2(3))));
            int v21 = atomic_fetch_and_explicit(&ai[32u + tid], int(int(uint(v8) - uint(v8)) >> (int(uint(v4) + uint(v4)) & int(31))), memory_order_relaxed);
            int v23; half v22 = fold(frexp((abs(half(sum(s6))) + half(1)), v23));
        } else {
            for (uint c24 = 0; c24 < 4u; c24++) {
                atomic_fetch_xor_explicit(&ai[20u + (uint(lid ^ uint(15))) % 4u], int(reverse_bits(v8) ^ mad24(int(15) & int(0xfff), v8 & int(0x7ff), int(uint(v4) >> 2u))), memory_order_relaxed);
            }
            uint v25 = atomic_exchange_explicit(&au[32u + tid], ctz(uint(min(tid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1)))), memory_order_relaxed);
            v8 = max(clamp(int(3), int(0), int(40)), clamp(int(v4), int(2), int(99)));
            int4 v27; float4 v26 = fold(frexp((abs(fold(((float4(0.125) - float4(15)) + float4(1)))) + float4(1)), v27));
        }
        pass(v5, ushort2(ushort2(ushort2(ushort(120))) - ushort2(ushort2(ushort(-1)))));
    }
    }
    half2x3 m28 = half2x3(few(fold(mix(half3(-1), half3(15), half3(1)))), few(fold((half3(-0.5h) * few(half3(-7.5h))))));
    atomic_fetch_max_explicit(&ai[4u + (clamp(tid, uint(0), uint(40))) % 4u], popcount(int(min(tid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1)))), memory_order_relaxed);
    long v29 = long(ulong(ulong(true) >> (ulong(ulong(1) / ulong((ulong(-1) & ulong(15)) + ulong(1))) & ulong(63))) / ulong((min(min(ulong(15), ulong(100)), ulong(7)) & ulong(15)) + ulong(1)));
    Mix s30 = made(fold((v1 - v7)), int(min(TABLE_uint[(lid) % 5u], uint(0xffff0000u)) / uint((mulhi(tid, uint(1)) & uint(15)) + uint(1))));
    short2 v31 = as_type<short2>(abs(fold((sign(half2(1.5h)) + half2(1)))));
    int v32 = atomic_exchange_explicit(&ai[32u + tid], int(min(uint(floor(half(7)) + 16.0h), uint(0xffff0000u)) / uint((popcount(lid) & uint(15)) + uint(1))), memory_order_relaxed);
    atomic_fetch_add_explicit(&ai[0u + (reverse_bits(tid)) % 4u], int(uint(int(min(uint(0), uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1)))) + uint(as_type<int>(abs(v7)))), memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_store_explicit(&shared, 7u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_fetch_max_explicit(&shared, uint(min(tid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1))), memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v33 = atomic_load_explicit(&shared, memory_order_relaxed);
    float3 v34 = float3(sum(s6));
    for (uint c35 = 0; c35 < 4u; c35++) {
        v1 = fold(fma(fold(trunc(v1)), few(v7), -(TABLE_float[(uint(5)) % 5u])));
        ushort v36 = ushort(rotate(as_type<ushort>(abs(half(-0.5h))), as_type<ushort>(abs(half(0)))) / ushort((ushort(ushort(max(ushort(-1), ushort(2))) - ushort(ushort(ushort(-1) / ushort((ushort(-1) & ushort(15)) + ushort(1))))) & ushort(15)) + ushort(1)));
        ushort4 v37 = ushort4(as_type<int4>(abs(float4(0.25))));
    }
    v34.yzx = -(clamp(v34, float3(0), float3(7.25)));
    uint h = 2166136261u;
    h = (h ^ uint(s6.r) ^ uint(s6.u >> 32) ^ as_type<uint>(s6.s) ^ uint(ushort(s6.t[0])) << 8 ^ uint(s6.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s6) * 8))) * 16777619u;
    h = (h ^ uint(s30.r) ^ uint(s30.u >> 32) ^ as_type<uint>(s30.s) ^ uint(ushort(s30.t[0])) << 8 ^ uint(s30.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s30) * 8))) * 16777619u;
    h = (h ^ uint(int(dot(m28[0] * 2, half3(1)) + 0))) * 16777619u;
    h = (h ^ uint(int(dot(m28[1] * 2, half3(1)) + 1))) * 16777619u;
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
    h = (h ^ uint(v8)) * 16777619u;
    h = (h ^ uint(int(rint(v12.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v12.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v12.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v12.w * 8)))) * 16777619u;
    h = (h ^ uint(v29)) * 16777619u;
    h = (h ^ uint(ulong(v29) >> 32)) * 16777619u;
    h = (h ^ uint(v31.x)) * 16777619u;
    h = (h ^ uint(v31.y)) * 16777619u;
    h = (h ^ uint(v32)) * 16777619u;
    h = (h ^ uint(v33)) * 16777619u;
    h = (h ^ uint(int(rint(v34.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v34.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v34.z * 8)))) * 16777619u;
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    h = h * 31u + uint(in[tid % 16u].g.x);
    keep[tid].r[0] = short(tid);
    atomic_fetch_add_explicit(&au[31], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&ai[31], 1, memory_order_relaxed);
    h = h * 31u + uint(t0.read(uint2(tid & 1u, 0u)).x * 8);
    h = h * 31u + uint(t1.read(uint2(tid & 1u, 0u)).x * 8);
    out[tid] = h;
}

kernel void drawn_2(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], device atomic_uint *au [[buffer(4)]], device atomic_int *ai [[buffer(5)]], uint tid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]], texture2d<float> t1 [[texture(1)]], texture2d_array<uint, access::read_write> t3 [[texture(3)]]) {
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    Mix s6 = made(fmod(v1, float(4)), int(min(lid, uint(0xffff0000u)) / uint((uint(7) & uint(15)) + uint(1))));
    keep[tid].u = ulong(floor(fold((half(1) * few(half(0.125h))))) + 16.0h);
    Mix a7[2] = { s6, s6 };
    a7[(uint(min(lid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1)))) % 2u].t[(hadd(lid, tid)) % 3u] += short(clz(int(-1)));
    a7[(min(lid, uint(31))) % 2u].p.y = fold((fabs(v1) - v3[uint(0) % 3u]));
    Mix s8 = a7[(lid) % 2u];
    ushort2 v9 = ushort2(ushort2(v5) * ushort2(ushort2(ushort2(floor(float2(4)) + 16) / ushort2((ushort2(v5 >> (v5 & ushort2(15))) & ushort2(15)) + ushort2(1)))));
    keep[tid].u = ulong(ulong(true) / ulong(((true ? ulong(0) : ulong(3)) & ulong(15)) + ulong(1)));
    packed_float3 k10 = packed_float3(fold(round((v3 + v3))));
    half3 v12; half3 v11 = fold(modf(clamp(step(half3(0.25h), half3(1)), half3(-4), half3(0.5)), v12));
    v11.zxy = half3(sum(s8));
    half3 v13 = half3(uint3(lid, tid, lid) & uint3(15));
    switch ((uint(TABLE_uint[(uint(0)) % 5u] ^ uint(uint(tid) * uint(tid)))) % 4u) {
    case 2u: {
        float a14[3] = { max(v1, v1), fold(ldexp(float(0), int(2))), fold((v1 + float(0.25))) };
        keep[tid].r = rotate(short3(short(120), short(0), short(120)), short3(ushort3(ushort(3)) / ushort3((ushort3(ushort(2), ushort(120), ushort(7)) & ushort3(15)) + ushort3(1))));
        packed_half3 k15 = packed_half3(half3(half(-7.5h), half(0.25h), half(7)));
        float2 v16 = tame(float2(in[(uint(min(lid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1)))) % 16u].c));
    } break;
    case 0u: {
        s8.t[(uint(uint(tid) * uint(lid))) % 3u] = short(ushort(short(floor(half(-1)))) - ushort(as_type<short>(abs(half(0.25h)))));
        short v17 = s8.t[(as_type<uint>(abs(v1))) % 3u];
        ulong2 v18 = ulong2(ulong(long(7)), ulong(ulong(2) / ulong((ulong(2) & ulong(15)) + ulong(1))));
        if ((ushort(ushort(5) / ushort((ushort(0) & ushort(15)) + ushort(1))) >= ushort(120))) {
            s8.m[(uint(lid >> (tid & uint(31)))) % 3u] = few(tame(t1.sample(near, (float2(uint2(uint(15)) % uint2(2u, 1u)) + 0.5f))).yz);
            float2 v19 = s8.m[(uint(floor(half(2)) + 16.0h)) % 3u];
            atomic_fetch_xor_explicit(&ai[20u + (uint(min(tid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1)))) % 4u], int(v4 >> (as_type<int>(abs(v1)) & int(31))), memory_order_relaxed);
            packed_short3 k20 = packed_short3(short3(short(31), short(120), short(31)));
            for (uint c21 = 0; c21 < 5u; c21++) {
                t3.write(uint4(uint(min(uint(floor(half(1.5h)) + 16.0h), uint(0xffff0000u)) / uint(((true ? lid : tid) & uint(15)) + uint(1)))), uint2(tid % 4u, tid / 4u % 4u), tid / 16u);
                t3.fence();
                uint v22 = t3.read(uint2(tid % 4u, tid / 4u % 4u), tid / 16u).x;
                if ((true && true)) break;
            }
        }
        Mix s23 = turned(s8, uint(min(tid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1))));
        if ((tame(t1.read(uint2(uint(15), uint(15)) % uint2(2u, 1u))).x >= fold((v1 - v1)))) {
            v3 = step(tame(t1.sample(near, (float2(uint2(uint(100), uint(5)) % uint2(2u, 1u)) + 0.5f), level(0.0f), int2(1, -2))).xyz, tame(t1.read(uint2(uint(7)) % uint2(2u, 1u))).xxz);
            Mix s24 = turned(s8, uint(lid | lid));
            for (uint c25 = 0; c25 < 5u; c25++) {
                int v26 = int(uint(int(min(uint(uint(tid) * uint(uint(0))), uint(0xffff0000u)) / uint(((false ? c25 : lid) & uint(15)) + uint(1)))) + uint(((half(-0.5h) > half(-0.5h)) ? popcount(int(0)) : min(v4, v4))));
                float4x3 m27 = float4x3(few(tame(t1.read(uint2(uint(2)) % uint2(2u, 1u))).zxz), few(min(float3(0.25), v3)), few(fmod(v3, float3(8))), few(float3(sum(s8))));
            }
            if (bool(ushort(-1) & 1)) {
                packed_int3 k28 = packed_int3(int3(bool3(true, true, true)));
            } else {
                device Flat *flat = (device Flat *)&keep[tid].m[0];
                flat->c = unsigned_zero(fold(rint(fmin(v2, v2))));
                v5 = ushort2(long2(ulong2(v18 / ulong2((v18 & ulong2(15)) + ulong2(1)))));
                k10[(uint(uint(lid) - uint(tid))) % 3u] = fold((fold((v1 + float(1))) + float(1)));
                keep[tid].e = unsigned_zero(fold((fract(v3) * few(fmin(v3, v3)))));
                keep[tid].d = unsigned_zero(fold(((half(0.125h) + half(2)) * few(floor(half(-2))))));
            }
            float4 v29 = tame(float4(in[(tid) % 16u].m[2]));
        } else {
            s8 = s8;
            if ((fold((float(15) - float(1.5))) < sign(v1))) {
                packed_int3 k30 = packed_int3(int3(v4, v4, v4));
                half4 v31 = fold(fma(fold((v2 + abs(half4(15)))), few(fold((v2 - v2))), step(fold(mix(v2, v2, half4(1))), half4(1.5h))));
            } else {
                v3[(as_type<uint>(abs(v1))) % 3u] = fold((v1 + float(1)));
            }
            float2 v32 = tame(float2(in[(uint(floor(half(-1)) + 16.0h)) % 16u].q.y));
            v1 = fold((abs(ceil(float(1))) * few((float(true) + fmod(v1, float(2))))));
            keep[tid].d = unsigned_zero(half(-2));
        }
    } break;
    case 3u: {
        uint v33 = atomic_load_explicit(&au[32u + tid], memory_order_relaxed);
        for (uint c34 = 0; c34 < 4u && !atomic_compare_exchange_weak_explicit(&au[32u + tid], &v33, uint(v33 ^ as_type<uint>(abs(v1))), memory_order_relaxed, memory_order_relaxed); c34++) { }
        half2 v36; half2 v35 = fold(modf(fold((fold((half2(0.125h) * few(half2(2)))) + rint(half2(0.125h)))), v36));
        v9[(insert_bits(v33, v33, 1u, 8u)) % 2u] = ushort(floor(tame(t1.read(uint2(uint(120), uint(1)) % uint2(2u, 1u))).z) + 16);
    }
    }
    s6.t[(uint(tid | lid)) % 3u] = clz(TABLE_short[(tid) % 5u]);
    short v37 = s6.t[(uint(uint(tid) + uint(lid))) % 3u];
    int v38 = int(min(lid, uint(0xffff0000u)) / uint((uint(min(uint(uint(uint(15)) + uint(tid)), uint(0xffff0000u)) / uint((rotate(tid, uint(1)) & uint(15)) + uint(1))) & uint(15)) + uint(1)));
    packed_ushort2 k39 = packed_ushort2(min(ushort2(ushort2(ushort2(ushort(-1))) * ushort2(v9)), as_type<ushort2>(abs(half2(3)))));
    for (uint c40 = 0; c40 < 4u; c40++) {
        int v41 = ((fmod(half(1.5h), half(2)) == (half(0.125h) - half(1))) ? int(reverse_bits(v38) >> (max(v38, v4) & int(31))) : as_type<int>(abs(fold(mix(v1, v1, float(0.25))))));
        bool3 v42 = !((select(bool3(false, false, true), bool3(true), bool3(true)) || (v13 < v13)));
        if (any(bool4(true))) continue;
    }
    uint h = 2166136261u;
    h = (h ^ uint(s6.r) ^ uint(s6.u >> 32) ^ as_type<uint>(s6.s) ^ uint(ushort(s6.t[0])) << 8 ^ uint(s6.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s6) * 8))) * 16777619u;
    h = (h ^ uint(s8.r) ^ uint(s8.u >> 32) ^ as_type<uint>(s8.s) ^ uint(ushort(s8.t[0])) << 8 ^ uint(s8.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s8) * 8))) * 16777619u;
    h = (h ^ uint(int(k10[0] * 8))) * 16777619u;
    h = (h ^ uint(int(k10[1] * 8))) * 16777619u;
    h = (h ^ uint(int(k10[2] * 8))) * 16777619u;
    h = (h ^ uint(int(k39[0]))) * 16777619u;
    h = (h ^ uint(int(k39[1]))) * 16777619u;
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
    h = (h ^ uint(v9.x)) * 16777619u;
    h = (h ^ uint(v9.y)) * 16777619u;
    h = (h ^ uint(int(rint(v11.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v11.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v11.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v12.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v12.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v12.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v13.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v13.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v13.z * 8)))) * 16777619u;
    h = (h ^ uint(v37)) * 16777619u;
    h = (h ^ uint(v38)) * 16777619u;
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    h = h * 31u + uint(in[tid % 16u].g.x);
    keep[tid].r[0] = short(tid);
    atomic_fetch_add_explicit(&au[31], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&ai[31], 1, memory_order_relaxed);
    h = h * 31u + uint(t1.read(uint2(tid & 1u, 0u)).x * 8);
    t3.write(uint4(h), uint2(tid % 4u, tid / 4u % 4u), tid / 16u);
    out[tid] = h;
}

kernel void drawn_3(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], device atomic_uint *au [[buffer(4)]], device atomic_int *ai [[buffer(5)]], uint tid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]], texture2d<half> t0 [[texture(0)]], texture2d<float> t1 [[texture(1)]], depth2d<float> t2 [[texture(2)]], texture_buffer<uint, access::read_write> t4 [[texture(4)]]) {
    threadgroup uint tg0[16];
    tg0[lid] = uint(lid % 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    Mix s6 = made(v1, clamp(int(uint(v4) - uint(v4)), int(2), int(99)));
    if (all((long4(long(2)) <= long4(long(1))))) {
    }
    v3 = fold((trunc((v3 / 0.5)) - (float3(half3(-0.5h)) * few(tame(t1.sample(near, (float2(uint2(uint(120), uint(15)) % uint2(2u, 1u)) + 0.5f))).zxw))));
    s6.p = fold((float2(3) / 4));
    float v7 = v1;
    for (uint c8 = 0; c8 < 4u; c8++) {
        packed_float3 k9 = packed_float3(v3);
        v4 = int(min(uint(uint(madsat(max((c8 & uint(0xfff)), uint(1)), max((c8 & uint(0x7ff)), uint(1)), tid)) * uint(uint(uint(uint(7)) + uint(c8)))), uint(0xffff0000u)) / uint((uint(min(uint(7), uint(0xffff0000u)) / uint((uint(min(tid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1))) & uint(15)) + uint(1))) & uint(15)) + uint(1)));
        s6.t[(uint(long(120))) % 3u] = TABLE_short[(uint(uint(lid) + uint(lid))) % 5u];
        short v10 = s6.t[(uint(min(c8, uint(0xffff0000u)) / uint((uint(15) & uint(15)) + uint(1)))) % 3u];
        v3 = fold((((v3 + float3(1.5)) - (v3 * few(v3))) - fma(step(v3, v3), few(fmod(v3, float3(2))), fold((v3 * few(v3))))));
        pass(v5, ushort2(ushort(1), ushort(-1)));
    }
    atomic_fetch_xor_explicit(&ai[20u + (uint(uint(tid) + uint(tid))) % 4u], ctz(extract_bits(int(31), 5u, 6u)), memory_order_relaxed);
    device Flat *flat = (device Flat *)&keep[tid].m[0];
    flat->b = int2(floor(tame(t1.read(uint2(uint(0), uint(-1)) % uint2(2u, 1u))).zw));
    v2 = half4(sum(s6));
    for (uint c11 = 0; c11 < 3u; c11++) {
        bump(s6, int(v4 >> (v4 & int(31))));
        if ((fold(fma(v7, few(v7), v7)) >= fold(fma(float(0.25), few(v7), float(0))))) {
            thread packed_float3 *p12 = ((v4 < v4)) ? &s6.v : &s6.v;
            *p12 = float3(v7, v1, v7);
            float3 v13 = s6.v;
            ushort v14 = ushort(all(!(bool3(false, true, false))));
            v3.zyx = (float3x3(few(float3(4)), few(v3), few(v13)) * few(fold(floor(v13))));
            s6.p = clamp(v13.xz, float2(-1.5), float2(3));
            for (uint c15 = 0; c15 < 4u; c15++) {
                ushort4 v16 = ushort4(char4(char(5)));
                v3.yzx = fold((clamp(v13, float3(-1.5), float3(7.25)) - float3(ushort3(ushort(100), ushort(5), ushort(3)) & ushort3(15))));
                Mix s17 = turned(s6, uint(uint(c15) - uint(c11)));
                uchar2 v18 = uchar2(uchar(7), uchar(-1));
                if (all(bool2(true))) break;
            }
            flat->b = int2(ulong2(floor(float2(0.25)) + 16));
            v5.yx = ushort2(ushort(5), ushort(120));
        } else {
            turn(v1, fold(floor(v7)));
            switch ((uint(min(as_type<uint>(abs(float(3))), uint(0xffff0000u)) / uint((uint(true) & uint(15)) + uint(1)))) % 4u) {
            case 1u: {
                Rec r19 = in[(lid) % 16u];
                uchar4 v20 = (uchar4(r19.n));
                float v21 = tame(r19.m[(uint(c11 & tid)) % 3u][(as_type<uint>(abs(v7))) % 4u]);
                float v22 = tame(float(in[(tid) % 16u].a));
                atomic_fetch_xor_explicit(&au[20u + (uint(min(tid, uint(0xffff0000u)) / uint((c11 & uint(15)) + uint(1)))) % 4u], uint(min(reverse_bits(tid), uint(0xffff0000u)) / uint((uint(min(uint(120), uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1))) & uint(15)) + uint(1))), memory_order_relaxed);
            } break;
            case 3u: {
                ulong v23 = s6.u;
                half2 v24 = fold((half2(half(7), half(0.5h)) + copysign_(fold(fma(half2(3), few(half2(0.5h)), half2(0.25h))), half2(0.5h))));
                uint v25 = atomic_fetch_sub_explicit(&au[32u + tid], uint(uint(max(c11, lid)) * uint(uint(true))), memory_order_relaxed);
                atomic_fetch_or_explicit(&ai[16u + (uint(min(v25, uint(0xffff0000u)) / uint((v25 & uint(15)) + uint(1)))) % 4u], int(min(uint(100), uint(0xffff0000u)) / uint((uint(false) & uint(15)) + uint(1))), memory_order_relaxed);
            } break;
            case 2u: {
                float3 v26 = s6.v;
                v1 = float(fold((rint(half(-7.5h)) * few((half(1.5h) + half(-2))))));
                v4 = int(min(uint(min(uint(uint(lid) - uint(tid)), uint(0xffff0000u)) / uint(((true ? lid : c11) & uint(15)) + uint(1))), uint(0xffff0000u)) / uint((uint(min(uchar(1), uchar(2))) & uint(15)) + uint(1)));
                Mix s27 = turned(s6, insert_bits(uint(100), c11, 18u, 3u));
                v26 = float3((bool3(true, false, true) || select(bool3(true), bool3(true), bool3(false, true, true))));
            } break;
            }
            t4.write(uint4(uint(min(uint(min(tid, uint(0xffff0000u)) / uint((c11 & uint(15)) + uint(1))), uint(0xffff0000u)) / uint((uint(31) & uint(15)) + uint(1)))), tid);
            t4.fence();
            uint v28 = t4.read(tid).x;
            int v30; half v29 = fold(frexp((abs(fold((fmin(half(7), half(-1)) * step(half(-7.5h), half(0.25h))))) + half(1)), v30));
        }
        float v31 = float((ulong(ulong(1) / ulong((ulong(-1) & ulong(15)) + ulong(1))) <= clz(ulong(-1))));
        half4x3 m32 = half4x3(few((half3(1.5h) + half3(7))), few(tame(t0.sample(near, (float2(uint2(uint(7), uint(3)) % uint2(4u)) + 0.5f), int2(0, 2))).wzz), step(half3(-2), half3(0.5h)), few(fold(ldexp(half3(-2), int3(2)))));
        float v33 = fold((fma(v7, few(float(tame(t2.read(uint2(uint(7)) % uint2(2u, 1u))))), v1) + ((true || true) ? float(true) : tame(t1.read(uint2(uint(5)) % uint2(2u, 1u))).y)));
        if (bool(v4 & 1)) break;
    }
    half3x4 m34 = half3x4(few(fold((half4(0.125h) - v2))), few(abs(v2)), half4(bool4(true)));
    atomic_fetch_min_explicit(&ai[8u + (uint(tid | tid)) % 4u], v4, memory_order_relaxed);
    Mix s35 = made(float(half(0.125h)), int(any(bool4(false))));
    v2.x = fold((step(half(3), half(0.5h)) * few(fold((half(0.125h) * few(half(1)))))));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tg0[lid] = uint(uint(uint(min(lid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1)))) + uint(uint(uint(lid) * uint(tid))));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v36 = tg0[(insert_bits(lid, uint(1), 6u, 10u)) % 16u];
    Mix s37 = made(fmod(v1, float(1)), int(v4 >> (int(uint(v4) * uint(v4)) & int(31))));
    half4 v38 = fold((fold((v2 / half4(0.5))) * few(v2.ywyz)));
    uint h = 2166136261u;
    h = (h ^ uint(s6.r) ^ uint(s6.u >> 32) ^ as_type<uint>(s6.s) ^ uint(ushort(s6.t[0])) << 8 ^ uint(s6.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s6) * 8))) * 16777619u;
    h = (h ^ uint(s35.r) ^ uint(s35.u >> 32) ^ as_type<uint>(s35.s) ^ uint(ushort(s35.t[0])) << 8 ^ uint(s35.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s35) * 8))) * 16777619u;
    h = (h ^ uint(s37.r) ^ uint(s37.u >> 32) ^ as_type<uint>(s37.s) ^ uint(ushort(s37.t[0])) << 8 ^ uint(s37.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s37) * 8))) * 16777619u;
    h = (h ^ uint(int(dot(m34[0] * 2, half4(1)) + 0))) * 16777619u;
    h = (h ^ uint(int(dot(m34[1] * 2, half4(1)) + 1))) * 16777619u;
    h = (h ^ uint(int(dot(m34[2] * 2, half4(1)) + 2))) * 16777619u;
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
    h = (h ^ uint(v36)) * 16777619u;
    h = (h ^ uint(int(rint(v38.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v38.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v38.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v38.w * 8)))) * 16777619u;
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    h = h * 31u + uint(in[tid % 16u].g.x);
    keep[tid].r[0] = short(tid);
    atomic_fetch_add_explicit(&au[31], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&ai[31], 1, memory_order_relaxed);
    h = h * 31u + uint(t0.read(uint2(tid & 1u, 0u)).x * 8);
    h = h * 31u + uint(t1.read(uint2(tid & 1u, 0u)).x * 8);
    h = h * 31u + uint(t2.read(uint2(tid & 1u, 0u)) * 8);
    t4.write(uint4(h), tid);
    out[tid] = h;
}

kernel void drawn_4(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], device atomic_uint *au [[buffer(4)]], device atomic_int *ai [[buffer(5)]], uint tid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]], texture2d<half> t0 [[texture(0)]], depth2d<float> t2 [[texture(2)]]) {
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    for (uint c6 = 0; c6 < 3u; c6++) {
        Mix s7 = made(fract(v1), int(v4 | min(v4, v4)));
        v2[(uint(c6 >> (c6 & uint(31)))) % 4u] = fold(floor((half(-2) + half(1))));
        s7.r = ((true && false) ? int(ulong(31)) : int(int(1) ^ v4));
        keep[tid].h = unsigned_zero(v2.xwwx);
        half v8 = fold((sign(trunc(half(-7.5h))) * few(tame(t0.read(uint2(uint(0), uint(5)) % uint2(4u))).x)));
        float3 a9[4] = { cross(few(v3), few(v3)), abs(v3), float3(half3(3)), clamp(v3, float3(-1.5), float3(7.25)) };
    }
    Mix s10 = made(clamp(v1, float(-4), float(7.25)), int(int(min(lid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1))) & int(short(2))));
    ushort3 v11 = ushort3(ushort3(uint3(uint3(uint3(uint(7))) * uint3(uint3(uint(1), uint(31), uint(7))))) / ushort3((ushort3(ushort3(as_type<ushort3>(abs(half3(0)))) - ushort3(ushort3(ulong3(ulong(-1), ulong(31), ulong(2))))) & ushort3(15)) + ushort3(1)));
    Mix s12 = turned(s10, lid);
    keep[tid].d = unsigned_zero(step(clamp(half(0.5h), half(0), half(7.25)), max(half(-1), half(15))));
    float2x4 m13 = float2x4(few((float3x4(few(float4(-1)), few(float4(7)), few(float4(-1))) * few(v3))), few(float4(0)));
    if (all((bool2(false, false) && bool2(false)))) {
        for (uint c14 = 0; c14 < 2u; c14++) {
            ulong4 v15 = ulong4(popcount(ulong4(ulong(5), ulong(100), ulong(0), ulong(-1))) / ulong4((ulong4(ulong4(ulong4(ulong(100)) / ulong4((ulong4(ulong(5)) & ulong4(15)) + ulong4(1))) >> (ulong4(ulong4(ulong(3)) >> (ulong4(ulong(0), ulong(1), ulong(1), ulong(0)) & ulong4(63))) & ulong4(63))) & ulong4(15)) + ulong4(1)));
            s12.t[(uint(min(tid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1)))) % 3u] = short(short(15) >> (short(ushort(-1) / ushort((ushort(7) & ushort(15)) + ushort(1))) & short(15)));
            short v16 = s12.t[(TABLE_uint[(uint(120)) % 5u]) % 3u];
            float4 v17 = float4(tame(t2.sample(near, (float2(uint2(tid, lid) % uint2(2u, 1u)) + 0.5f))));
            ushort v18 = (ushort(in[(clamp(tid, uint(0), uint(40))) % 16u].s[2]));
            packed_uint2 k19 = packed_uint2(uint2(min(uint2(uint2(uint2(uint(120), uint(1))) - uint2(uint2(uint(3), uint(1)))), uint2(0xffff0000u)) / uint2((as_type<uint2>(abs(float2(4))) & uint2(15)) + uint2(1))));
            v18 = as_type<ushort>(abs(fold(fmin((half(0.25h) + half(1)), tame(t0.read(uint2(uint(31)) % uint2(4u))).w))));
        }
        int4 v20 = (int4(in[(uint(min(tid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1)))) % 16u].g));
        if (all((v3 < v3))) {
            device Flat *flat = (device Flat *)&keep[tid].m[0];
            flat->c = unsigned_zero(fold(round((half2x4(few(v2), few(v2)) * few(half2(0))))));
            uchar4 v21 = (uchar4(in[(uint(min(uint(120), uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1)))) % 16u].n));
            v11[(uint(uint(uint(-1)) * uint(tid))) % 3u] = ushort(2);
            v2 = fold(fmin(fold(mix(fold(ldexp(v2, int4(0))), fold((v2 + v2)), half4(0.25))), min(ceil(v2), (v2 - v2))));
        }
        int v22 = atomic_load_explicit(&ai[32u + tid], memory_order_relaxed);
        for (uint c23 = 0; c23 < 4u && !atomic_compare_exchange_weak_explicit(&ai[32u + tid], &v22, int(v22 ^ int(uint(v22) * uint(int(-1)))), memory_order_relaxed, memory_order_relaxed); c23++) { }
        v5 = select(v5, v11.yz, !(!(bool2(false))));
    }
    if (all(!(bool2(false, false)))) {
        bool2 v24 = ((fold((float2(0) * few(float2(0)))) >= ceil(float2(-2))) || (uint2(uint2(uint(7)) >> (uint2(uint(31)) & uint2(31))) < uint2(min(uint2(uint(1)), uint2(0xffff0000u)) / uint2((uint2(uint(15)) & uint2(15)) + uint2(1)))));
        half3 v25 = s10.q;
        if (bool(ushort(ushort(ushort(1)) + ushort(ushort(2))) & 1)) {
            int v26 = v4;
            v24 = (select(!(v24), !(v24), (ulong2(ulong(120)) < ulong2(ulong(120)))) && !(!(v24)));
            uint v27 = atomic_load_explicit(&au[32u + tid], memory_order_relaxed);
            for (uint c28 = 0; c28 < 4u && !atomic_compare_exchange_weak_explicit(&au[32u + tid], &v27, uint(v27 ^ uint(min(lid, uint(0xffff0000u)) / uint((v27 & uint(15)) + uint(1)))), memory_order_relaxed, memory_order_relaxed); c28++) { }
            ushort v29 = ushort(0);
        } else {
            Mix a30[3] = { s12, s12, s10 };
            a30[(tid) % 3u].t[(uint(min(uint(-1), uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1)))) % 3u] += short(int(false));
            a30[(uint(uint(uint(5)) + uint(lid))) % 3u].p.y = float(0.25);
            Mix s31 = a30[(uint(tid & uint(3))) % 3u];
            ushort2 v32 = as_type<ushort2>(abs(half2((float2(0.25) == float2(-2)))));
        }
    }
    pass(v5, ushort2(v5 / ushort2((v5 & ushort2(15)) + ushort2(1))));
    uint h = 2166136261u;
    h = (h ^ uint(s10.r) ^ uint(s10.u >> 32) ^ as_type<uint>(s10.s) ^ uint(ushort(s10.t[0])) << 8 ^ uint(s10.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s10) * 8))) * 16777619u;
    h = (h ^ uint(s12.r) ^ uint(s12.u >> 32) ^ as_type<uint>(s12.s) ^ uint(ushort(s12.t[0])) << 8 ^ uint(s12.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s12) * 8))) * 16777619u;
    h = (h ^ uint(int(dot(m13[0] * 2, float4(1)) + 0))) * 16777619u;
    h = (h ^ uint(int(dot(m13[1] * 2, float4(1)) + 1))) * 16777619u;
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
    h = (h ^ uint(v11.x)) * 16777619u;
    h = (h ^ uint(v11.y)) * 16777619u;
    h = (h ^ uint(v11.z)) * 16777619u;
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    h = h * 31u + uint(in[tid % 16u].g.x);
    keep[tid].r[0] = short(tid);
    atomic_fetch_add_explicit(&au[31], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&ai[31], 1, memory_order_relaxed);
    h = h * 31u + uint(t0.read(uint2(tid & 1u, 0u)).x * 8);
    h = h * 31u + uint(t2.read(uint2(tid & 1u, 0u)) * 8);
    out[tid] = h;
}

kernel void drawn_5(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], device atomic_uint *au [[buffer(4)]], device atomic_int *ai [[buffer(5)]], uint tid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]], texture2d<float> t1 [[texture(1)]]) {
    threadgroup char3 tg0[16];
    threadgroup float3 tg1[16];
    tg0[lid] = char3(lid % 8u);
    tg1[lid] = float3(lid % 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    v2 = sign(fract(half4(half(-1), half(3), half(0.25h), half(7))));
    Mix s6 = made(fold(fma(v1, few(float(4)), v1)), addsat(int(uint(int(5)) - uint(v4)), int(v4 ^ v4)));
    turn(v2, fmin(v2, v2));
    Mix s7 = turned(s6, (true ? tid : lid));
    for (uint c8 = 0; c8 < 4u; c8++) {
        bool a9[3] = { (false || false), bool(long(3) & 1), (true ? true : false) };
        for (uint c10 = 0; c10 < 5u; c10++) {
            Mix s11 = made(tame(t1.read(uint2(uint(2), uint(100)) % uint2(2u, 1u))).x, int(uint(reverse_bits(v4)) + uint(int(uint(v4) * uint(v4)))));
            turn(v1, sign(v1));
            float v12 = tame(float(in[(uint(min(lid, uint(0xffff0000u)) / uint((c10 & uint(15)) + uint(1)))) % 16u].a));
            Mix a13[2] = { s11, s11 };
            a13[(uint(ushort(-1))) % 2u].t[(uint(false)) % 3u] += short(int(uint(v4) - uint(v4)));
            a13[(lid) % 2u].p.y = fract(TABLE_float[(c8) % 5u]);
            Mix s14 = a13[(uint(min(tid, uint(0xffff0000u)) / uint((c8 & uint(15)) + uint(1)))) % 2u];
            int4 v15 = (int4(in[(uint(uint(tid) - uint(lid))) % 16u].g));
            Mix s16 = made(fold((v12 * few(v12))), as_type<int>(abs(min(v12, v12))));
            v15 = as_type<int4>(abs((fract(float4(-2)) - fmod(float4(7), float4(1)))));
        }
        if (any(bool2(false))) continue;
    }
    v5[(min(tid, tid)) % 2u] = reverse_bits(ushort(ushort(5) / ushort((ushort(100) & ushort(15)) + ushort(1))));
    float4 v17 = tame(float4(in[(lid) % 16u].m[2]));
    long2 v18 = select(long2(long(2), long(-1)), long2(long2(long(1), long(0)) >> (long2(ulong2(ulong(31))) & long2(63))), (select(int2(int(100), int(2)), int2(int(120)), bool2(true)) != int2(v4, v4)));
    device Flat *flat = (device Flat *)&keep[tid].m[0];
    flat->b = int2(int(-1));
    s6 = ((float(-2) <= v1) ? s6 : s7);
    for (uint c19 = 0; c19 < 4u; c19++) {
        v2.yx = step((half2(1) + half2(1)), ceil(half2(-2)));
        ulong3 v20 = ulong3(ulong(-1));
    }
    Mix s21 = made(step(v1, float(1)), int(uint(int(v4 >> (v4 & int(31)))) + uint(int(min(tid, uint(0xffff0000u)) / uint((uint(5) & uint(15)) + uint(1))))));
    if (false) {
        flat->d = uint2(lid, lid);
        v5[(uint(uint(lid) + uint(lid))) % 2u] = ushort(ushort(0) >> (rhadd(ushort(5), ushort(-1)) & ushort(15)));
    } else {
        Mix a22[3] = { s6, s6, s6 };
        a22[(uint(uint(tid) + uint(lid))) % 3u].t[(popcount(lid)) % 3u] += short(int(false));
        a22[(uint(min(lid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1)))) % 3u].p.y = fmod(fold((float(0.5) - v1)), float(1));
        Mix s23 = a22[(tid) % 3u];
        short v24 = short(ushort(ushort(ushort(ushort(7)) * ushort(ushort(7))) / ushort((ushort(ushort(3) & ushort(-1)) & ushort(15)) + ushort(1))) / ushort((ushort(2) & ushort(15)) + ushort(1)));
        s23.m[(uint(uint(tid) - uint(lid))) % 3u] = few(float2(1.5));
        float2 v25 = s23.m[(uint(0)) % 3u];
        float2 v27; float2 v26 = fold(modf(fold(round(v25)), v27));
        Mix s28 = turned(s21, uint(min(tid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1))));
        short3 a29[4] = { max(short3(short(15)), short3(short(-1), short(15), short(-1))), short3(ushort3(short3(short(15), short(1), short(120))) + ushort3(short3(short(7)))), rhadd(short3(short(3)), short3(short(7), short(3), short(120))), as_type<short3>(abs(half3(4))) };
        Mix s30 = made(fold((v1 + v1)), int((v1 > v1)));
        half3 v31 = (half2x3(few((half3(0.125h) + half3(-7.5h))), few(half3(uint3(uint(5), uint(120), uint(31)) & uint3(15)))) * few(half2(sum(s23))));
    }
    uint h = 2166136261u;
    h = (h ^ uint(s6.r) ^ uint(s6.u >> 32) ^ as_type<uint>(s6.s) ^ uint(ushort(s6.t[0])) << 8 ^ uint(s6.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s6) * 8))) * 16777619u;
    h = (h ^ uint(s7.r) ^ uint(s7.u >> 32) ^ as_type<uint>(s7.s) ^ uint(ushort(s7.t[0])) << 8 ^ uint(s7.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s7) * 8))) * 16777619u;
    h = (h ^ uint(s21.r) ^ uint(s21.u >> 32) ^ as_type<uint>(s21.s) ^ uint(ushort(s21.t[0])) << 8 ^ uint(s21.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s21) * 8))) * 16777619u;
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
    h = (h ^ uint(int(rint(v17.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v17.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v17.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v17.w * 8)))) * 16777619u;
    h = (h ^ uint(v18.x)) * 16777619u;
    h = (h ^ uint(ulong(v18.x) >> 32)) * 16777619u;
    h = (h ^ uint(v18.y)) * 16777619u;
    h = (h ^ uint(ulong(v18.y) >> 32)) * 16777619u;
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    h = h * 31u + uint(in[tid % 16u].g.x);
    keep[tid].r[0] = short(tid);
    h = h * 31u + uint(t1.read(uint2(tid & 1u, 0u)).x * 8);
    out[tid] = h;
}

kernel void drawn_6(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], device atomic_uint *au [[buffer(4)]], device atomic_int *ai [[buffer(5)]], uint tid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]], depth2d<float> t2 [[texture(2)]], texture2d_array<uint, access::read_write> t3 [[texture(3)]], texture_buffer<uint, access::read_write> t4 [[texture(4)]]) {
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    Mix s6 = made(fold((v1 - v1)), int((false ? false : true)));
    float3 v7 = fold(floor(floor((v3 + v3))));
    float4x2 m8 = float4x2(few(fold((float2(0) * few(float2(0.125))))), few(float2(sum(s6))), few(float2(2)), float2(bool2(true, false)));
    char a9[5] = { char(char(3) >> (char(5) & char(7))), popcount(char(120)), char(uchar(31) / uchar((uchar(1) & uchar(15)) + uchar(1))), char(uchar(2) / uchar((uchar(2) & uchar(15)) + uchar(1))), char(char(2) & char(100)) };
    if (((v1 >= float(0.5)) ? (true ? true : true) : false)) {
        if (bool(long(ulong(long(-1)) + ulong(long(15))) & 1)) {
            a9[((true ? tid : tid)) % 5u] = char(max(ulong(5), ulong(7)));
            char v10 = a9[(as_type<uint>(abs(v1))) % 5u];
            v5[(as_type<uint>(abs(v1))) % 2u] = ushort(bool(long(-1) & 1));
            if (true) {
                m8 = fewer(m8 - m8);
                packed_int3 k11 = packed_int3(int3(min(uint3(uint3(uint3(uint(-1))) + uint3(uint3(uint(3), uint(0), uint(31)))), uint3(0xffff0000u)) / uint3((uint3(min(uint3(uint(-1), uint(5), uint(120)), uint3(0xffff0000u)) / uint3((uint3(uint(-1), uint(0), uint(3)) & uint3(15)) + uint3(1))) & uint3(15)) + uint3(1))));
                thread float2 *p12 = ((true ? true : false)) ? &s6.p : &s6.p;
                *p12 = float2((bool2(false) || bool2(true)));
                float2 v13 = s6.p;
            } else {
                int3 v15; half3 v14 = fold(frexp((abs(fold((fold((half3(0.125h) * few(half3(-2)))) - fold((half3(1.5h) * few(half3(7))))))) + half3(1)), v15));
            }
        } else {
            switch ((uint(uint(lid) * uint(popcount(uint(7))))) % 4u) {
            case 3u: {
            } break;
            case 1u: {
                t4.write(uint4(extract_bits(uint(min(tid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1))), 4u, 26u)), tid);
                t4.fence();
                uint v16 = t4.read(tid).x;
                keep[tid].i[1] = unsigned_zero(m8[(tid) % 4u][(tid) % 2u]);
                v3 = cross(few(fold((mix(float3(1), v3, float3(0)) - (float2x3(few(v3), few(v7)) * few(float2(0)))))), few(float3(v1, v1, v1)));
            } break;
            case 2u: {
                m8[(uint(true)) % 4u][(uint(min(tid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1)))) % 2u] = few(sign(float(half(15))));
                Mix s17 = made(step(v1, v1), int(min(uint(uint(tid) + uint(tid)), uint(0xffff0000u)) / uint((popcount(lid) & uint(15)) + uint(1))));
                v1 = fold(dot(fold((float3(1.5) - (v7 - v7))), few(fold(select((v7 * few(v7)), (v3 / 0.5), (bool3(false) || bool3(true)))))));
            } break;
            }
            float3x4 m18 = float3x4(few(fold(mix(float4(1), float4(2), float4(0)))), few((float4x4(few(float4(1.5)), few(float4(0.125)), few(float4(0.125)), few(float4(2))) * few(float4(7)))), few(float4(-0.5)));
            short4 a19[6] = { short4(ulong4(ulong(1), ulong(-1), ulong(7), ulong(0))), short4(ushort4(ushort(-1)) / ushort4((ushort4(ushort(15)) & ushort4(15)) + ushort4(1))), short4(floor(float4(0.125))), short4(ushort4(ushort(-1), ushort(2), ushort(2), ushort(-1)) / ushort4((ushort4(ushort(15), ushort(7), ushort(-1), ushort(31)) & ushort4(15)) + ushort4(1))), short4(ushort4(short4(short(5), short(120), short(3), short(-1))) - ushort4(short4(short(2), short(120), short(2), short(1)))), short4(bool4(false)) };
        }
        for (uint c20 = 0; c20 < 5u; c20++) {
            Mix s21 = made(fold((v1 + v1)), as_type<int>(abs(fold((float(1.5) * few(v1))))));
            long4 v22 = long4(ulong4(ulong4(ulong(15)) / ulong4((reverse_bits(ulong4(ulong(5))) & ulong4(15)) + ulong4(1))) / ulong4((clamp(ulong4(bool4(true, true, true, false)), ulong4(0), ulong4(3)) & ulong4(15)) + ulong4(1)));
            if ((half(0) != half(7))) continue;
        }
        uint v23 = atomic_load_explicit(&au[32u + tid], memory_order_relaxed);
        for (uint c24 = 0; c24 < 4u && !atomic_compare_exchange_weak_explicit(&au[32u + tid], &v23, uint(v23 ^ uint(min(tid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1)))), memory_order_relaxed, memory_order_relaxed); c24++) { }
        for (uint c25 = 0; c25 < 3u; c25++) {
            keep[tid].b = unsigned_zero(half3(int3(char3(char(31))) & int3(15)));
        }
    } else {
        t3.write(uint4(uint(min(uint(v4), uint(0xffff0000u)) / uint((extract_bits(tid, 15u, 10u) & uint(15)) + uint(1)))), uint2(tid % 4u, tid / 4u % 4u), tid / 16u);
        t3.fence();
        uint v26 = t3.read(uint2(tid % 4u, tid / 4u % 4u), tid / 16u).x;
        for (uint c27 = 0; c27 < 3u; c27++) {
            if ((int(uint(v4) + uint(int(100))) > int(min(v26, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1))))) {
                packed_ushort2 k28 = packed_ushort2(ushort2(ushort(3), ushort(-1)));
                float3 v29 = float3(fold((v1 + v1)), abs(v1), v1);
            } else {
                keep[tid].g = as_type<int4>(abs(sign(float4(1.5))));
                short v30 = short(short(ushort(ushort(ushort(100)) * ushort(ushort(2))) / ushort((ushort(ushort(7) / ushort((ushort(100) & ushort(15)) + ushort(1))) & ushort(15)) + ushort(1))) >> (short(ushort(ushort(31) / ushort((ushort(1) & ushort(15)) + ushort(1))) / ushort((ushort(-1) & ushort(15)) + ushort(1))) & short(15)));
            }
            if ((false ? false : false)) continue;
        }
    }
    turn(v7, fold(mix(v3, v3, float3(1))));
    bool2 v31 = ((long2(long2(long(5)) >> (long2(long(7), long(15)) & long2(63))) <= popcount(long2(long(31)))) && select(bool2(true, false), (half2(15) != half2(0.25h)), bool2(false, true)));
    m8[(uint(min(tid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1)))) % 4u] = few(fmod(fold(mix(float2(0.5), float2(-0.5), float2(1))), float2(1)));
    half v32 = tame(half(in[(uint(min(tid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1)))) % 16u].d));
    keep[tid].h = unsigned_zero(fold(ldexp(half4(ushort4(ushort(1)) & ushort4(15)), int4(-2))));
    t3.write(uint4(popcount(uint(tid | lid))), uint2(tid % 4u, tid / 4u % 4u), tid / 16u);
    t3.fence();
    uint v33 = t3.read(uint2(tid % 4u, tid / 4u % 4u), tid / 16u).x;
    half3 v34 = fold(ldexp(half3(0.5h), int3(0)));
    uint h = 2166136261u;
    h = (h ^ uint(s6.r) ^ uint(s6.u >> 32) ^ as_type<uint>(s6.s) ^ uint(ushort(s6.t[0])) << 8 ^ uint(s6.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s6) * 8))) * 16777619u;
    h = (h ^ uint(int(dot(m8[0] * 2, float2(1)) + 0))) * 16777619u;
    h = (h ^ uint(int(dot(m8[1] * 2, float2(1)) + 1))) * 16777619u;
    h = (h ^ uint(int(dot(m8[2] * 2, float2(1)) + 2))) * 16777619u;
    h = (h ^ uint(int(dot(m8[3] * 2, float2(1)) + 3))) * 16777619u;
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
    h = (h ^ uint(int(rint(v7.z * 8)))) * 16777619u;
    h = (h ^ uint(v31.x)) * 16777619u;
    h = (h ^ uint(v31.y)) * 16777619u;
    h = (h ^ uint(int(rint(v32 * 8)))) * 16777619u;
    h = (h ^ uint(v33)) * 16777619u;
    h = (h ^ uint(int(rint(v34.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v34.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v34.z * 8)))) * 16777619u;
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    h = h * 31u + uint(in[tid % 16u].g.x);
    keep[tid].r[0] = short(tid);
    atomic_fetch_add_explicit(&au[31], 1u, memory_order_relaxed);
    t3.write(uint4(h), uint2(tid % 4u, tid / 4u % 4u), tid / 16u);
    t4.write(uint4(h), tid);
    out[tid] = h;
}

kernel void drawn_7(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], device atomic_uint *au [[buffer(4)]], device atomic_int *ai [[buffer(5)]], uint tid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]], texture2d<half> t0 [[texture(0)]], depth2d<float> t2 [[texture(2)]], texture_buffer<uint, access::read_write> t4 [[texture(4)]]) {
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    Mix s6 = made(float(1), v4);
    switch ((uint(bool(ulong(1) & 1))) % 4u) {
    case 0u: {
        Mix a7[3] = { s6, s6, s6 };
        a7[(uint(uint(tid) + uint(lid))) % 3u].t[(max(tid, lid)) % 3u] += short(as_type<int>(ushort2(ushort(120), ushort(-1))));
        a7[(uint(5)) % 3u].p.y = fold(trunc((v1 * few(v1))));
        Mix s8 = a7[((true ? tid : uint(31))) % 3u];
        v1 = fold((((v1 + v1) + floor(v1)) - (v1 + float(1))));
        float2 v9 = sign(((float2(1) - float2(0.125)) + (float2(3) - float2(4))));
        Rec r10 = in[(uint(lid | tid)) % 16u];
        half3 v11 = tame(half3(r10.b));
        float v12 = tame(r10.m[(uint(uint(lid) * uint(tid))) % 3u][(uint(min(tid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1)))) % 4u]);
        ulong v13 = ulong(((true ? lid : lid) == min(uint(15), lid)));
    } break;
    case 2u: {
        v2 = fold((fold((round(half4(1.5h)) - half4(half(1.5h), half(15), half(-0.5h), half(-0.5h)))) * few(fold((fold((v2 / half4(2))) * half4(bool4(false, false, false, false)))))));
        keep[tid].s[2] = v5[hadd(lid, lid) % 2u];
        t4.write(uint4(uint(uint(char(7)) >> (uint(min(tid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1))) & uint(31)))), tid);
        t4.fence();
        uint v14 = t4.read(tid).x;
        half4 a15[6] = { min(v2, v2), half4(half(4), half(4), half(0.125h), half(0)), fold((v2 + half4(1))), step(v2, v2), half4(half(-0.5h), half(4), half(15), half(-1)), tame(t0.read(uint2(uint(120), uint(120)) % uint2(4u))).wxxz };
        Mix a16[3] = { s6, made(float(true), int(min(uint(min(tid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1))), uint(0xffff0000u)) / uint((as_type<uint>(abs(v1)) & uint(15)) + uint(1)))), s6 };
        a16[(uint(min(lid, uint(0xffff0000u)) / uint((v14 & uint(15)) + uint(1)))) % 3u].t[(min(tid, lid)) % 3u] += short(int(min(lid, uint(0xffff0000u)) / uint((v14 & uint(15)) + uint(1))));
        a16[(uint(floor(half(-1)) + 16.0h)) % 3u].p.y = fold((v3.z + min(v1, v1)));
        Mix s17 = a16[((true ? lid : v14)) % 3u];
        v4 = int(as_type<int>(min(char4(char(2)), char4(char(5), char(1), char(120), char(5)))) >> (int(int(long(31)) >> (int(v4 >> (v4 & int(31))) & int(31))) & int(31)));
    }
    case 1u: {
        half2x4 m18 = half2x4(few(v2.xwyw), few(fold((v2 - v2))));
        atomic_fetch_and_explicit(&ai[12u + (clz(uint(7))) % 4u], ((half(0.5h) == half(1)) ? int(v4 >> (v4 & int(31))) : min(v4, v4)), memory_order_relaxed);
        Mix s19 = made(float(tame(t2.sample(near, (float2(uint2(uint(-1)) % uint2(2u, 1u)) + 0.5f), int2(0, -1)))), int(uchar(uchar(uchar(5)) * uchar(uchar(1)))));
        float2 v21; float2 v20 = fold(modf(float2(v1, v1), v21));
        if (((false ? true : true) ? (short(31) != short(-1)) : (uchar(7) != uchar(15)))) {
            float v22 = clamp(float(tame(t2.sample(near, (float2(uint2(uint(-1), uint(3)) % uint2(2u, 1u)) + 0.5f), level(0.0f), int2(-1, 1)))), float(-4), float(3));
        }
        Mix s23 = turned(s6, uint(min(uint(15), uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1))));
        char3 v24 = popcount(char3(char(7), char(0), char(1)));
    } break;
    }
    Mix a25[3] = { s6, s6, made(v3.z, ctz(reverse_bits(v4))) };
    a25[(uint(5)) % 3u].t[(uint(ulong(31))) % 3u] += short(popcount(v4));
    a25[(min(uint(-1), uint(100))) % 3u].p.y = float(tame(t2.read(uint2(uint(0)) % uint2(2u, 1u))));
    Mix s26 = a25[(uint(v4)) % 3u];
    uchar v27 = min(uchar(uchar(uchar(short(1))) - uchar(uchar(uchar(120) >> (uchar(3) & uchar(7))))), uchar(TABLE_uchar[(lid) % 5u] / uchar((uchar(uchar(-1) / uchar((uchar(7) & uchar(15)) + uchar(1))) & uchar(15)) + uchar(1))));
    int v28 = s26.r;
    for (uint c29 = 0; c29 < 4u; c29++) {
        s26.t[(uint(uint(2) | tid)) % 3u] = short(ushort(31) / ushort((ushort(15) & ushort(15)) + ushort(1)));
        short v30 = s26.t[(uint(uint(lid) - uint(c29))) % 3u];
        half3 v31 = fract(fmod(TABLE_half3[(c29) % 3u], half3(4)));
        if ((any(bool4(false, false, true, true)) && false)) {
            int4 a32[3] = { int4(v4, v28, int(2), int(7)), int4(uint4(int4(int(100))) - uint4(int4(int(3)))), int4(int(2), int(2), int(-1), int(7)) };
        }
        half v33 = fold((fmod(fold((half(0.25h) * few(half(1)))), half(2)) * few(tame(t0.sample(near, (float2(uint2(uint(5), uint(15)) % uint2(4u)) + 0.5f), level(0.0f))).w)));
        thread int *p34 = ((true || false)) ? &s6.r : &s6.r;
        *p34 = v4;
        int v35 = s6.r;
        switch ((uint(min(min(lid, tid), uint(0xffff0000u)) / uint((min(tid, tid) & uint(15)) + uint(1)))) % 4u) {
        case 2u: {
            int v36 = s26.r;
            char v37 = char(uchar(any(bool2(true))) / uchar((uchar(rotate(v4, v36)) & uchar(15)) + uchar(1)));
        } break;
        case 3u: {
            ulong2 v38 = ulong2(ulong2(ulong2(ulong2(ulong(120)) / ulong2((ulong2(ulong(100), ulong(120)) & ulong2(15)) + ulong2(1)))) + ulong2(ulong2(ulong2(select(ulong2(ulong(5), ulong(-1)), ulong2(ulong(15), ulong(120)), bool2(true))) - ulong2(ulong2(ulong2(ulong2(ulong(15))) - ulong2(ulong2(ulong(120))))))));
            if (all(bool3(false, true, true))) {
            }
            half2x2 m39 = half2x2(few((half2(0) - half2(-2))), few((half2(0.25h) - half2(-7.5h))));
            for (uint c40 = 0; c40 < 3u; c40++) {
                v30 = short(as_type<short>(abs(fold((v33 - v33)))) ^ short((false ? ushort(15) : ushort(-1)) / ushort((ushort(ushort(-1) >> (ushort(120) & ushort(15))) & ushort(15)) + ushort(1))));
                float3 v42; float3 v41 = fold(modf(min(v3, select(v3, v3, bool3(true))), v42));
                half3 v44; half3 v43 = fold(modf(cross(few(fold((v31 + v31))), few(half3(v42))), v44));
            }
            short a45[3] = { short(ushort(15) / ushort((ushort(-1) & ushort(15)) + ushort(1))), short(ushort(0) / ushort((ushort(5) & ushort(15)) + ushort(1))), short(v28) };
        } break;
        case 0u: {
            float4 v46 = fold(((float4(15) + step(float4(-2), float4(15))) + float4(tame(t2.read(uint2(uint(-1), uint(31)) % uint2(2u, 1u))))));
            v46.xywz = fold(((float3x4(few(v46), few(v46), few(v46)) * few(v3)) - v46));
            int v47 = atomic_fetch_or_explicit(&ai[32u + tid], v4, memory_order_relaxed);
            v31 = fold((fold((tame(t0.sample(near, (float2(uint2(uint(7), uint(1)) % uint2(4u)) + 0.5f))).ywy + (v31 + half3(1)))) * few(half3(sum(s26)))));
            int v48 = atomic_fetch_max_explicit(&ai[32u + tid], int(min(uint(uint(uint(100)) + uint(c29)), uint(0xffff0000u)) / uint(((true ? c29 : tid) & uint(15)) + uint(1))), memory_order_relaxed);
            keep[tid].q.y = unsigned_zero(select(float2(-0.5), fract(float2(7)), (bool2(true, false) || bool2(false, false))));
        } break;
        }
    }
    s26.t[(uint(uint(lid) + uint(tid))) % 3u] = popcount(short(short(2) & short(120)));
    short v49 = s26.t[(hadd(uint(100), tid)) % 3u];
    int v50 = int(int(min(extract_bits(tid, 0u, 21u), uint(0xffff0000u)) / uint((min(lid, tid) & uint(15)) + uint(1))) >> (v4 & int(31)));
    s26.m[((false ? lid : lid)) % 3u] = few(fract(saturate(float2(0))));
    float2 v51 = s26.m[(uint(long(-1))) % 3u];
    atomic_fetch_and_explicit(&au[12u + (uint(min(tid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1)))) % 4u], uint(min(uint(false), uint(0xffff0000u)) / uint((uint(min(lid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1))) & uint(15)) + uint(1))), memory_order_relaxed);
    if (bool(char(uchar(7) / uchar((v27 & uchar(15)) + uchar(1))) & 1)) {
        Mix a52[3] = { made(fold(fma(v1, few(v1), v1)), int(uchar(v27 / uchar((v27 & uchar(15)) + uchar(1))))), made(fold(dot(float4(-0.5), few(float4(0.125)))), int(2)), s26 };
        a52[(max(lid, tid)) % 3u].t[(as_type<uint>(abs(v1))) % 3u] += short(int(v4 & v50));
        a52[(max(lid, lid)) % 3u].p.y = fold(floor(v1));
        Mix s53 = a52[(tid) % 3u];
        keep[tid].h = unsigned_zero(half4(ushort4(ushort(2), ushort(100), ushort(0), ushort(15)) & ushort4(15)));
        v49 = short(ushort(reverse_bits(ushort(15)) / ushort((clz(ushort(31)) & ushort(15)) + ushort(1))) / ushort((ushort(floor(v1) + 16) & ushort(15)) + ushort(1)));
    }
    uint h = 2166136261u;
    h = (h ^ uint(s6.r) ^ uint(s6.u >> 32) ^ as_type<uint>(s6.s) ^ uint(ushort(s6.t[0])) << 8 ^ uint(s6.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s6) * 8))) * 16777619u;
    h = (h ^ uint(s26.r) ^ uint(s26.u >> 32) ^ as_type<uint>(s26.s) ^ uint(ushort(s26.t[0])) << 8 ^ uint(s26.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s26) * 8))) * 16777619u;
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
    h = (h ^ uint(v27)) * 16777619u;
    h = (h ^ uint(v28)) * 16777619u;
    h = (h ^ uint(v49)) * 16777619u;
    h = (h ^ uint(v50)) * 16777619u;
    h = (h ^ uint(int(rint(v51.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v51.y * 8)))) * 16777619u;
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    h = h * 31u + uint(in[tid % 16u].g.x);
    keep[tid].r[0] = short(tid);
    atomic_fetch_add_explicit(&au[31], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&ai[31], 1, memory_order_relaxed);
    h = h * 31u + uint(t0.read(uint2(tid & 1u, 0u)).x * 8);
    h = h * 31u + uint(t2.read(uint2(tid & 1u, 0u)) * 8);
    t4.write(uint4(h), tid);
    out[tid] = h;
}

kernel void drawn_8(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], device atomic_uint *au [[buffer(4)]], device atomic_int *ai [[buffer(5)]], uint tid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]], texture2d<half> t0 [[texture(0)]], texture_buffer<uint, access::read_write> t4 [[texture(4)]]) {
    threadgroup short tg0[16];
    tg0[lid] = short(lid % 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    bool v6 = (long(15) == long(ulong(ulong(-1) / ulong((ulong(0) & ulong(15)) + ulong(1))) / ulong(((true ? ulong(5) : ulong(15)) & ulong(15)) + ulong(1))));
    if ((any(bool3(true, true, true)) ? (v6 ? v6 : v6) : (uint(-1) <= lid))) {
        Mix s7 = made(v1, int(min(uint(min(lid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1))), uint(0xffff0000u)) / uint((as_type<uint>(abs(v1)) & uint(15)) + uint(1))));
        float2 v8 = ceil(float2(bool2(v6, v6)));
        uchar v9 = (any((int4(int(-1)) < int4(int(0), int(2), int(-1), int(-1)))) ? uchar(uchar(ushort(0)) / uchar((uchar(uchar(15) / uchar((uchar(100) & uchar(15)) + uchar(1))) & uchar(15)) + uchar(1))) : uchar(uchar(max(uchar(-1), uchar(100))) - uchar(uchar(120))));
    }
    Mix s10 = made(fold((v1 + v1)), reverse_bits(int(uint(v4) * uint(v4))));
    uint4 v11 = reverse_bits(uint4(uint4(uint4(min(uint4(uint(31)), uint4(0xffff0000u)) / uint4((uint4(uint(3), uint(-1), uint(100), uint(15)) & uint4(15)) + uint4(1)))) * uint4(uint4(uint4(uint(100), uint(5), uint(7), uint(5)) >> (uint4(uint(0)) & uint4(31))))));
    s10.m[(uint(min(lid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1)))) % 3u] = few(fold((trunc(float2(0)) / 0.5)));
    float2 v12 = s10.m[(uint(min(lid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1)))) % 3u];
    switch ((uint(v11.y >> (uint(uint(tid) - uint(lid)) & uint(31)))) % 4u) {
    case 1u: {
        Mix s13 = turned(s10, lid);
        half4 v14 = fold((half4(-7.5h) + select(fmax(half4(-1), v2), min(v2, v2), (bool4(false) || bool4(true, false, true, true)))));
    } break;
    case 3u: {
        half2x4 m15 = half2x4(few(fold((v2 + half4(0.25h)))), few(half4(half(4), half(0), half(15), half(-1))));
        ulong2 v16 = ulong2(ulong2(select(ulong2(ulong(15), ulong(5)), ulong2(ulong(5), ulong(15)), bool2(true)) ^ ulong2(floor(v12) + 16)) / ulong2((ulong2(ulong2(ulong2(floor(half2(15)) + 16.0h)) - ulong2(ulong2(ulong(15), ulong(5)))) & ulong2(15)) + ulong2(1)));
        float4 v18; float4 v17 = fold(modf(fold((copysign_(float4(0.125), float4(0)) + (float4(15) + float4(1)))), v18));
        m15[(uint(floor(half(0)) + 16.0h)) % 2u] = few(max(half4(half(0), half(1), half(15), half(1)), clamp(v2, half4(0), half4(7.25))));
        long v19 = long(char(min(uchar(7), uchar(-1)) / uchar((uchar(uchar(15) / uchar((uchar(3) & uchar(15)) + uchar(1))) & uchar(15)) + uchar(1))));
    }
    case 2u: {
        s10.p = fold(((v12 + float2(1)) + (v12 * few(v12))));
        int v20 = int(min(uint(min(uint(min(lid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1))), uint(0xffff0000u)) / uint((uint(min(lid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1))) & uint(15)) + uint(1))), uint(0xffff0000u)) / uint((uint(min(tid, uint(0xffff0000u)) / uint((uint(uint(lid) * uint(tid)) & uint(15)) + uint(1))) & uint(15)) + uint(1)));
    }
    }
    thread float2 *p21 = ((uchar(31) == uchar(3))) ? &s10.p : &s10.p;
    *p21 = fold((step(v12, v12) + float2(1)));
    float2 v22 = s10.p;
    Mix a23[2] = { s10, s10 };
    a23[(uint(min(tid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1)))) % 2u].t[(uint(min(lid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1)))) % 3u] += short(int(v6));
    a23[(TABLE_uint[(lid) % 5u]) % 2u].p.y = fold(saturate((v1 / 0.25)));
    Mix s24 = a23[(min(uint(-1), uint(-1))) % 2u];
    for (uint c25 = 0; c25 < 5u; c25++) {
        int v26 = atomic_exchange_explicit(&ai[32u + tid], int(int(uint(v4) + uint(int(31))) | int(min(c25, uint(0xffff0000u)) / uint((c25 & uint(15)) + uint(1)))), memory_order_relaxed);
        for (uint c27 = 0; c27 < 3u; c27++) {
            uint2 a28[5] = { uint2(min(uint2(uint(120)), uint2(0xffff0000u)) / uint2((uint2(uint(120), uint(120)) & uint2(15)) + uint2(1))), uint2(tid, lid), min(uint2(uint(2), uint(2)), uint2(uint(-1))), insert_bits(uint2(uint(31), uint(0)), uint2(uint(1), uint(120)), 11u, 14u), uint2(uint(-1), uint(7)) };
            v3 = fold(fma(fold((select(v3, v3, bool3(true)) + (v3 * few(float3(-1))))), few(float3(long3(long3(long(0)) | long3(long(15))) & long3(15))), fold(((float3(0.5) + v3) - mix(v3, v3, float3(0))))));
        }
        long v29 = long(long(120) & min(long(ulong(-1) / ulong((ulong(0) & ulong(15)) + ulong(1))), long(ulong(120) / ulong((ulong(0) & ulong(15)) + ulong(1)))));
        Mix s30 = made(v22.y, int(v26 >> (int(floor(v1)) & int(31))));
        for (uint c31 = 0; c31 < 4u; c31++) {
            if (v6) {
                float3 v32 = float3(fold((fold((half3(-0.5h) * few(half3(4)))) + max(half3(15), half3(2)))));
                v5[(insert_bits(tid, c25, 5u, 24u)) % 2u] = ushort(min(ushort(-1), ushort(15)) / ushort((ushort(ushort(-1) / ushort((ushort(2) & ushort(15)) + ushort(1))) & ushort(15)) + ushort(1)));
            } else {
                int v33 = min(int(min(uint(min(lid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1))), uint(0xffff0000u)) / uint((as_type<uint>(abs(v1)) & uint(15)) + uint(1))), int(min(uint(floor(float(-1)) + 16), uint(0xffff0000u)) / uint((popcount(lid) & uint(15)) + uint(1))));
                Mix s34 = made(fold((v1 + float(1))), int(any(bool3(true))));
                s34.m[(v11[c25 % 4u]) % 3u] = few((float2x2(few(v12), few(v12)) * few(fold((v22 * few(float2(-1)))))));
                float2 v35 = s34.m[(uint(floor(half(0)) + 16.0h)) % 3u];
                long2 v36 = long2(char2(max(uchar2(uchar(-1), uchar(7)), uchar2(uchar(1), uchar(3))) / uchar2((uchar2(uchar2(uchar(15)) / uchar2((uchar2(uchar(15)) & uchar2(15)) + uchar2(1))) & uchar2(15)) + uchar2(1))));
            }
            v6 = bool(ulong(ulong(short(1)) / ulong((ulong(ulong(ulong(3)) - ulong(ulong(-1))) & ulong(15)) + ulong(1))) & 1);
            Mix a37[2] = { made(fold((v1 + float(1))), int(uchar(uchar(uchar(-1)) + uchar(uchar(-1))))), s24 };
            a37[(uint(uint(tid) * uint(lid))) % 2u].t[(uint(uint(tid) + uint(c25))) % 3u] += short(as_type<int>(uchar4(uchar(-1), uchar(100), uchar(0), uchar(3))));
            a37[(uint(ulong(15))) % 2u].p.y = fold(mix(fold((v1 - v1)), v1, float(0)));
            Mix s38 = a37[(c31) % 2u];
            uchar a39[6] = { uchar(uchar(0) / uchar((uchar(100) & uchar(15)) + uchar(1))), uchar(char(7)), uchar(0), ctz(uchar(15)), uchar(uchar(7) >> (uchar(5) & uchar(7))), uchar(uchar(-1) >> (uchar(100) & uchar(7))) };
            if ((half(1.5h) == half(0))) break;
        }
    }
    Mix a40[2] = { s10, s10 };
    a40[(uint(v6)) % 2u].t[(max(lid, lid)) % 3u] += short(clamp(v4, int(2), int(3)));
    a40[(uint(lid | tid)) % 2u].p.y = fold(((v6 ? v1 : v1) * few(v1)));
    Mix s41 = a40[(uint(short(-1))) % 2u];
    for (uint c42 = 0; c42 < 2u; c42++) {
        t4.write(uint4(uint(floor(step(half(-1), half(7))) + 16.0h)), tid);
        t4.fence();
        uint v43 = t4.read(tid).x;
        int2 v44 = int2(int(-1), int(3));
        Mix a45[3] = { s41, s41, s41 };
        a45[(uint(min(c42, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1)))) % 3u].t[(as_type<uint>(abs(v1))) % 3u] += short(mad24(v4 & int(0xfff), int(7) & int(0x7ff), int(uint(v4) >> 2u)));
        a45[(as_type<uint>(abs(v1))) % 3u].p.y = float(uchar(v6) & uchar(15));
        Mix s46 = a45[(uint(min(lid, uint(0xffff0000u)) / uint((v43 & uint(15)) + uint(1)))) % 3u];
        bool3 v47 = (bool3(false, true, true) && (as_type<short3>(abs(half3(15))) <= short3(short(-1), short(2), short(3))));
        short3 v48 = short3(floor(fold(((v3 + float3(1)) + (v3 * few(v3))))));
        uint v49 = atomic_fetch_sub_explicit(&au[32u + tid], lid, memory_order_relaxed);
        atomic_fetch_xor_explicit(&au[20u + ((v6 ? c42 : v43)) % 4u], uint(uchar(uchar(100) / uchar((uchar(7) & uchar(15)) + uchar(1)))), memory_order_relaxed);
    }
    s41.m[(v11[lid % 4u]) % 3u] = few(fold((fma(v12, few(v12), v22) - select(v12, float2(-7.5), bool2(true, false)))));
    float2 v50 = s41.m[(uint(ushort(15))) % 3u];
    v22.x = fold(max((v1 + v1), (v1 * few(v1))));
    bump(s24, int(min(lid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1))));
    long v51 = long(uchar(char(char(3) ^ char(100))));
    uint h = 2166136261u;
    h = (h ^ uint(s10.r) ^ uint(s10.u >> 32) ^ as_type<uint>(s10.s) ^ uint(ushort(s10.t[0])) << 8 ^ uint(s10.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s10) * 8))) * 16777619u;
    h = (h ^ uint(s24.r) ^ uint(s24.u >> 32) ^ as_type<uint>(s24.s) ^ uint(ushort(s24.t[0])) << 8 ^ uint(s24.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s24) * 8))) * 16777619u;
    h = (h ^ uint(s41.r) ^ uint(s41.u >> 32) ^ as_type<uint>(s41.s) ^ uint(ushort(s41.t[0])) << 8 ^ uint(s41.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s41) * 8))) * 16777619u;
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
    h = (h ^ uint(v6)) * 16777619u;
    h = (h ^ uint(v11.x)) * 16777619u;
    h = (h ^ uint(v11.y)) * 16777619u;
    h = (h ^ uint(v11.z)) * 16777619u;
    h = (h ^ uint(v11.w)) * 16777619u;
    h = (h ^ uint(int(rint(v12.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v12.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v22.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v22.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v50.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v50.y * 8)))) * 16777619u;
    h = (h ^ uint(v51)) * 16777619u;
    h = (h ^ uint(ulong(v51) >> 32)) * 16777619u;
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    atomic_fetch_add_explicit(&au[31], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&ai[31], 1, memory_order_relaxed);
    t4.write(uint4(h), tid);
    out[tid] = h;
}

kernel void drawn_9(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], device atomic_uint *au [[buffer(4)]], device atomic_int *ai [[buffer(5)]], uint tid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]], texture2d<half> t0 [[texture(0)]], depth2d<float> t2 [[texture(2)]]) {
    threadgroup ushort tg0[16];
    threadgroup int3 tg1[16];
    tg0[lid] = ushort(lid % 8u);
    tg1[lid] = int3(lid % 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    Mix s6 = made(fold(floor(v1)), int(-1));
    v2 = v2;
    for (uint c7 = 0; c7 < 5u; c7++) {
        char3 v8 = min(char3(uchar3(uchar3(uchar(3)) / uchar3((uchar3(uchar(-1)) & uchar3(15)) + uchar3(1))) / uchar3((uchar3(uchar3(uchar(31)) / uchar3((uchar3(uchar(5), uchar(120), uchar(7)) & uchar3(15)) + uchar3(1))) & uchar3(15)) + uchar3(1))), char3(char3(char(1), char(120), char(120)) >> (select(char3(char(15)), char3(char(31)), bool3(false, false, false)) & char3(7))));
        device const Rec &r9 = in[(as_type<uint>(abs(v1))) % 16u];
        half4 v10 = tame(half4(r9.h));
        float v11 = weight(r9);
        float2 v12 = float2(fold((fold(ldexp(half2(4), int2(-2))) + (half2(2) + half2(1)))));
        Mix s13 = turned(s6, uint(uint(lid) * uint(c7)));
        ulong2 v14 = ulong2(ulong2(select(bool2(false), bool2(false, true), bool2(false))) / ulong2((ulong2(ulong(100)) & ulong2(15)) + ulong2(1)));
        if ((v4 != int(100))) break;
    }
    if (((tid <= tid) && (true ? true : false))) {
        device const Rec *r15 = in + (as_type<uint>(abs(v1))) % 16u;
        half v16 = tame(half(r15->d));
        float v17 = weight(*r15);
        uchar v18 = uchar(uchar(uchar(3) / uchar((uchar(uchar(31) / uchar((uchar(0) & uchar(15)) + uchar(1))) & uchar(15)) + uchar(1))) >> (clamp(uchar(false), uchar(1), uchar(3)) & uchar(7)));
        half2 v19 = half2(ulong2(extract_bits(int2(int(1)), 9u, 22u)) & ulong2(15));
        int a20[5] = { int(v4 & v4), int(uint(v4) + uint(v4)), v4, int(v4 >> (int(5) & int(31))), int(min(tid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1))) };
    } else {
        ulong4 a21[5] = { reverse_bits(ulong4(ulong(3), ulong(100), ulong(31), ulong(-1))), ulong4(ulong4(ulong(120)) / ulong4((ulong4(ulong(120)) & ulong4(15)) + ulong4(1))), ulong4(ulong4(ulong(120), ulong(1), ulong(-1), ulong(3)) / ulong4((ulong4(ulong(7), ulong(120), ulong(-1), ulong(5)) & ulong4(15)) + ulong4(1))), ulong4(ulong(31), ulong(7), ulong(120), ulong(0)), ulong4(ulong4(ulong(0), ulong(100), ulong(-1), ulong(0)) / ulong4((ulong4(ulong(7)) & ulong4(15)) + ulong4(1))) };
        packed_half4 k22 = packed_half4(fold((tame(t0.read(uint2(uint(120), uint(0)) % uint2(4u))).yyxw + tame(t0.read(uint2(uint(5)) % uint2(4u))).ywxy)));
        atomic_fetch_min_explicit(&au[8u + (uint(uint(lid) + uint(tid))) % 4u], uint(uint(uint(tid) + uint(lid)) ^ lid), memory_order_relaxed);
        Mix s23 = made(fract(v1), int((tid <= tid)));
        v1 = fold((fold((step(v1, v1) + float(1))) / 0.25));
        float3 v24 = s6.v;
        keep[tid].c = unsigned_zero(fold(fma(fold((float2(-2) * few(float2(4)))), few(float2(-1)), (float2(-0.5) + float2(0.125)))));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tg0[lid] = min(ushort(120), ushort(ushort(5) ^ ushort(0)));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ushort v25 = tg0[(uint(min(tid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1)))) % 16u];
    Mix s26 = made(fold(mix(v1, v1, float(0))), int(floor(fold(trunc(v1)))));
    switch ((hadd(uint(min(tid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1))), uint(120))) % 4u) {
    case 3u: {
        long2 a27[6] = { long2(long2(long(-1), long(3)) >> (long2(long(15), long(120)) & long2(63))), long2(ulong2(long2(long(2), long(-1))) * ulong2(long2(long(120)))), long2(long(2), long(7)), long2(long(0), long(-1)), long2(ulong2(ulong(-1), ulong(7)) / ulong2((ulong2(ulong(-1)) & ulong2(15)) + ulong2(1))), long2(long(1), long(-1)) };
        packed_half3 k28 = packed_half3(half3(half(-2), half(4), half(-0.5h)));
        float v29 = float(sum(s6));
        thread half3 *p30 = ((true ? true : true)) ? &s26.q : &s6.q;
        *p30 = step((half3x3(few(half3(0)), few(half3(-7.5h)), few(half3(7))) * few(half3(0.5h))), max(half3(4), half3(0.125h)));
        half3 v31 = s6.q;
        v2.zxw = half3(char3(char(7)) & char3(15));
    } break;
    case 2u: {
        v2 = tame(t0.sample(near, (float2(uint2(uint(100), uint(-1)) % uint2(4u)) + 0.5f), level(0.0f))).yzyw;
        keep[tid].m[2] = unsigned_zero(copysign_(select(float4(-7.5), float4(4), bool4(false, true, true, false)), (float4(-2) + float4(7))));
    } break;
    case 1u: {
        float v32 = fmod(float(char(char(7) | char(1)) & char(15)), float(1));
        long4 v33 = select(long4(floor(v3.xyzz)), min(long4(long4(long(1), long(1), long(2), long(2)) >> (long4(long(15), long(31), long(31), long(5)) & long4(63))), long4(ulong4(long4(long(31))) - ulong4(long4(long(2))))), ((float4(2) <= float4(-1)) && !(bool4(true))));
        thread float2 *p34 = ((float(15) < v32)) ? &s26.p : &s26.p;
        *p34 = round(step(float2(-1), float2(0.5)));
        float2 v35 = s26.p;
        turn(v1, float(sum(s26)));
    } break;
    }
    for (uint c36 = 0; c36 < 3u; c36++) {
        if ((fold((float(-2) + float(1))) < fold(fma(v1, few(v1), float(-1))))) {
            int3 v37 = max(int3(min(uint3(lid, c36, uint(120)), uint3(0xffff0000u)) / uint3((uint3(c36, uint(7), lid) & uint3(15)) + uint3(1))), int3(int(31), int(2), int(31)));
        } else {
            s26.m[(uint(v4)) % 3u] = few(floor(step(float2(0.25), float2(3))));
            float2 v38 = s26.m[(uint(min(lid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1)))) % 3u];
            v1 = fold(dot(fract(v3), few(fold((v3.zzy + fract(v3))))));
            ushort4 v39 = ushort4(ushort4(ushort4(bool4(false, true, true, true)) / ushort4((ushort4(v25, v25, ushort(0), ushort(2)) & ushort4(15)) + ushort4(1))) / ushort4((ushort4(bool4(true, false, true, true)) & ushort4(15)) + ushort4(1)));
            v4 = int(floor(v1));
        }
        if ((v4 != v4)) continue;
    }
    uint h = 2166136261u;
    h = (h ^ uint(s6.r) ^ uint(s6.u >> 32) ^ as_type<uint>(s6.s) ^ uint(ushort(s6.t[0])) << 8 ^ uint(s6.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s6) * 8))) * 16777619u;
    h = (h ^ uint(s26.r) ^ uint(s26.u >> 32) ^ as_type<uint>(s26.s) ^ uint(ushort(s26.t[0])) << 8 ^ uint(s26.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s26) * 8))) * 16777619u;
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
    h = (h ^ uint(v25)) * 16777619u;
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    h = h * 31u + uint(in[tid % 16u].g.x);
    keep[tid].r[0] = short(tid);
    atomic_fetch_add_explicit(&au[31], 1u, memory_order_relaxed);
    h = h * 31u + uint(t0.read(uint2(tid & 1u, 0u)).x * 8);
    out[tid] = h;
}

kernel void drawn_10(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], device atomic_uint *au [[buffer(4)]], device atomic_int *ai [[buffer(5)]], uint tid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]], texture2d<half> t0 [[texture(0)]]) {
    threadgroup long tg0[16];
    threadgroup uchar tg1[16];
    tg0[lid] = long(lid % 8u);
    tg1[lid] = uchar(lid % 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    Mix s6 = made(float(half(0.25h)), as_type<int>(abs(fold((v1 + float(1))))));
    if (all((bool3(false) || bool3(false, true, true)))) {
        thread packed_float3 *p7 = ((true && false)) ? &s6.v : &s6.v;
        *p7 = cross(float3(bool3(true, false, false)), few(fold(mix(v3, v3, float3(0)))));
        float3 v8 = s6.v;
        v8[((false ? lid : tid)) % 3u] = clamp(abs(v1), float(-1.5), float(3));
        uint v9 = atomic_load_explicit(&au[32u + tid], memory_order_relaxed);
        for (uint c10 = 0; c10 < 4u && !atomic_compare_exchange_weak_explicit(&au[32u + tid], &v9, uint(v9 ^ subsat(v9, lid)), memory_order_relaxed, memory_order_relaxed); c10++) { }
        pass(v4, int(min(uint(31), uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1))));
    }
    float4 v12; float4 v11 = fold(modf(fold((float4(-0.5) / 0.25)), v12));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tg0[lid] = long((v1 < v1));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    long v13 = tg0[(uint(min(uint(-1), uint(0xffff0000u)) / uint((uint(0) & uint(15)) + uint(1)))) % 16u];
    Mix s14 = made(v1, min(int(31), int(min(lid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1)))));
    float v15 = tame(float(in[(uint(uint(tid) + uint(tid))) % 16u].a));
    Mix s16 = made(v11.y, ((ushort(3) != ushort(-1)) ? v4 : (false ? v4 : int(3))));
    uchar4 a17[3] = { uchar4(bool4(true)), uchar4(uchar4(uchar(31)) / uchar4((uchar4(uchar(5), uchar(-1), uchar(15), uchar(-1)) & uchar4(15)) + uchar4(1))), uchar4(uchar(-1)) };
    s6.r = int(floor(clamp(half(4), half(0), half(7.25))));
    half2 v18 = fold((half2(4) * few(fold(ldexp(fold((half2(15) - half2(-2))), int2(-2))))));
    uint h = 2166136261u;
    h = (h ^ uint(s6.r) ^ uint(s6.u >> 32) ^ as_type<uint>(s6.s) ^ uint(ushort(s6.t[0])) << 8 ^ uint(s6.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s6) * 8))) * 16777619u;
    h = (h ^ uint(s14.r) ^ uint(s14.u >> 32) ^ as_type<uint>(s14.s) ^ uint(ushort(s14.t[0])) << 8 ^ uint(s14.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s14) * 8))) * 16777619u;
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
    h = (h ^ uint(int(rint(v11.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v11.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v11.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v11.w * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v12.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v12.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v12.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v12.w * 8)))) * 16777619u;
    h = (h ^ uint(v13)) * 16777619u;
    h = (h ^ uint(ulong(v13) >> 32)) * 16777619u;
    h = (h ^ uint(int(rint(v15 * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v18.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v18.y * 8)))) * 16777619u;
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    h = h * 31u + uint(in[tid % 16u].g.x);
    atomic_fetch_add_explicit(&au[31], 1u, memory_order_relaxed);
    out[tid] = h;
}

kernel void drawn_11(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], device atomic_uint *au [[buffer(4)]], device atomic_int *ai [[buffer(5)]], uint tid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]], texture2d<half> t0 [[texture(0)]], texture2d_array<uint, access::read_write> t3 [[texture(3)]]) {
    threadgroup half tg0[16];
    threadgroup half4 tg1[16];
    tg0[lid] = half(lid % 8u);
    tg1[lid] = half4(lid % 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    Mix s6 = made(saturate(v1), int(int(min(lid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1))) >> (v4 & int(31))));
    bool v7 = all((bool2(false, false) && bool2(true, false)));
    float2 v8 = s6.p;
    if ((rhadd(uchar(120), uchar(5)) <= uchar(120))) {
        ulong v9 = (ulong(in[(lid) % 16u].u));
        Mix a10[3] = { s6, made(fold((v1 - v1)), as_type<int>(abs(fold(mix(v1, v1, float(1)))))), s6 };
        a10[(uint(uint(lid) + uint(tid))) % 3u].t[(lid) % 3u] += short(v4);
        a10[(uint(min(lid, uint(0xffff0000u)) / uint((uint(-1) & uint(15)) + uint(1)))) % 3u].p.y = fold((fold(trunc(v1)) * few(float(half(1)))));
        Mix s11 = a10[(uint(min(tid, uint(0xffff0000u)) / uint((uint(7) & uint(15)) + uint(1)))) % 3u];
        v3[(uint(tid | uint(7))) % 3u] = fold((fmod(v1, float(1)) + float(1)));
        s11 = s11;
        float4 a12[3] = { fold((float4(-0.5) + float4(1))), fold((float4(7) - float4(15))), fold(ldexp(float4(-7.5), int4(1))) };
    } else {
        switch ((uint(uint(madsat(max((uint(-1) & uint(0xfff)), uint(1)), max((tid & uint(0x7ff)), uint(1)), lid)) + uint(max(tid, lid)))) % 4u) {
        case 1u: {
            uint v13 = atomic_fetch_and_explicit(&au[32u + tid], uint(floor(half(sum(s6))) + 16.0h), memory_order_relaxed);
            if (any(!(bool4(true, false, false, true)))) {
                int3 v15; half3 v14 = fold(frexp((abs(fold((v2.yxz + fract(half3(-0.5h))))) + half3(1)), v15));
                s6 = turned(s6, uint(v4));
                v2 = fmod(fold((half4(15) / half4(0.5))), half4(8));
                v5 = ushort2(ushort2(select(v5.yy, ushort2(ushort(3), ushort(0)), (bool2(true, false) || bool2(false, false)))) * ushort2(ushort2(ushort(2), ushort(1))));
            }
            s6.r = reverse_bits(int(uint(v4) + uint(v4)));
            int v17; float v16 = fold(frexp((abs(fold(((v1 + float(0)) - (v1 / 4)))) + float(1)), v17));
            thread float2 *p18 = ((lid < lid)) ? &s6.p : &s6.p;
            *p18 = v8.yy;
            float2 v19 = s6.p;
            for (uint c20 = 0; c20 < 2u; c20++) {
                v8 = v19;
            }
            float4 a21[6] = { max(float4(-1), float4(7)), select(float4(-1), float4(2), bool4(false, false, true, false)), copysign_(float4(1.5), float4(2)), (float4(15) - float4(0)), (float4(7) + float4(-2)), fabs(float4(3)) };
        } break;
        case 2u: {
            thread float2 *p22 = (bool(ushort(100) & 1)) ? &s6.p : &s6.p;
            *p22 = fold(fma(fold((v8 * few(v8))), few(fold(fma(v8, few(v8), v8))), fold(trunc(v8))));
            float2 v23 = s6.p;
            keep[tid].a = unsigned_zero(fold(trunc(fma(v1, few(v1), float(1.5)))));
            v7 = v7;
        } break;
        case 3u: {
            v1 = float((uint(tid >> (tid & uint(31))) == (v7 ? tid : lid)));
            v3.z = float(half(false));
            ushort4 v24 = ushort4(floor(trunc((float4(0.5) - float4(7)))) + 16);
            for (uint c25 = 0; c25 < 5u; c25++) {
                int v26 = atomic_load_explicit(&ai[32u + tid], memory_order_relaxed);
                for (uint c27 = 0; c27 < 4u && !atomic_compare_exchange_weak_explicit(&ai[32u + tid], &v26, int(v26 ^ int(min(c25, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1)))), memory_order_relaxed, memory_order_relaxed); c27++) { }
                v8 = fold((fold((v8.yy + (float2(15) + float2(1)))) + float2(1)));
            }
        }
        }
    }
    ulong a28[2] = { (false ? ulong(15) : ulong(5)), ulong(ulong(-1) / ulong((ulong(120) & ulong(15)) + ulong(1))) };
    device Flat *flat = (device Flat *)&keep[tid].m[0];
    flat->c = unsigned_zero(half4(uint4(ushort4(ushort(2))) & uint4(15)));
    atomic_fetch_min_explicit(&ai[8u + (min(lid, lid)) % 4u], as_type<int>(abs(float(sum(s6)))), memory_order_relaxed);
    if (v7) {
        Rec r29 = in[(uint(min(tid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1)))) % 16u];
        half3 v30 = tame(half3(r29.b));
        float v31 = tame(r29.m[(uint(min(tid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1)))) % 3u][(extract_bits(tid, 15u, 15u)) % 4u]);
        switch ((uint((v7 ? uchar(2) : uchar(100)))) % 4u) {
        case 2u: {
            Mix a32[2] = { s6, made(fold((v1 + float(1))), int(uint(int(v4 >> (int(120) & int(31)))) + uint(popcount(int(3))))) };
            a32[(tid) % 2u].t[(uint(min(lid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1)))) % 3u] += short(int(min(lid, uint(0xffff0000u)) / uint((uint(-1) & uint(15)) + uint(1))));
            a32[(uint(uint(lid) * uint(uint(2)))) % 2u].p.y = fold(trunc((v1 * few(v1))));
            Mix s33 = a32[(uint(uint(lid) + uint(tid))) % 2u];
            if (((v7 ? v7 : false) ? (v7 || v7) : (v7 ? v7 : v7))) {
                v4 = as_type<int>(abs(fold((fold(dot(v3, few(float3(4)))) + float(1)))));
                v8 = fold(((float3x2(few(v8), few(v8), few(v8)) * few(fold(fma(v3, few(v3), v3)))) / 0.25));
            }
            switch ((min(uint(floor(v1) + 16), uint(min(lid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1))))) % 4u) {
            case 1u: {
                s6.m[(min(uint(100), tid)) % 3u] = few(v8);
                float2 v34 = s6.m[(uint(uint(uint(-1)) + uint(tid))) % 3u];
                int3 v35 = int3(floor(select(saturate(v30), copysign_(v30, v30), bool3(v7, v7, v7))));
                Mix s36 = turned(s6, lid);
                v31 = v3[popcount(uint(ulong(0))) % 3u];
                v5 = ushort2(ushort2(ushort2(ctz(ushort2(ushort(7), ushort(7))) | ushort2(ushort(15), ushort(2)))) - ushort2(v5.yx));
            } break;
            case 3u: {
                v5 = ushort2(v5 / ushort2((v5 & ushort2(15)) + ushort2(1)));
                packed_short3 k37 = packed_short3(short3(ushort3(ushort3(ushort(15), ushort(7), ushort(-1)) / ushort3((ushort3(ushort(3)) & ushort3(15)) + ushort3(1))) / ushort3((ushort3(ushort3(ushort(-1)) / ushort3((ushort3(ushort(-1)) & ushort3(15)) + ushort3(1))) & ushort3(15)) + ushort3(1))));
                a28[(lid) % 2u] = clamp(ulong(ulong(-1) / ulong((ulong(-1) & ulong(15)) + ulong(1))), ulong(2), ulong(99));
                ulong v38 = a28[(mad24((uint(-1) & uint(0xfff)), (tid & uint(0x7ff)), lid)) % 2u];
                float4x3 m39 = float4x3(few(fold((v3 + float3(1)))), few(fold((v3 / 4))), few(fold((v3 + float3(1)))), few(min(v3, v3)));
                v38 = ulong(ulong(floor(fract(half(3))) + 16.0h) / ulong((ulong(ulong(ulong(v38 >> (v38 & ulong(63)))) - ulong(ulong(v38 >> (v38 & ulong(63))))) & ulong(15)) + ulong(1)));
            } break;
            case 0u: {
                Mix s40 = made(fmin(v1, v31), int(min(uint(uint(tid) + uint(tid)), uint(0xffff0000u)) / uint(((v7 ? lid : tid) & uint(15)) + uint(1))));
                v31 = fold((fold(mix(fold((v1 + v31)), float(sum(s40)), float(0))) * few(fold((v3.z * few(fold((v1 * few(v31)))))))));
                Mix a41[3] = { s33, s33, s33 };
                a41[(uint(min(lid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1)))) % 3u].t[(uint(absdiff(tid, lid))) % 3u] += short(as_type<int>(abs(v1)));
                a41[(uint(uint(tid) * uint(lid))) % 3u].p.y = float(uchar(uchar(120) ^ uchar(3)) & uchar(15));
                Mix s42 = a41[((v7 ? lid : tid)) % 3u];
                atomic_fetch_and_explicit(&au[12u + (lid) % 4u], uint(uchar(120)), memory_order_relaxed);
            } break;
            }
        } break;
        case 1u: {
            bump(s6, v4);
            v2 = fold(mix(fold((rint(v2) + fmin(v2, v2))), rint(sign(v2)), half4(1)));
            v8[(uint(min(tid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1)))) % 2u] = fold(floor(float(int(-1) & int(15))));
        } break;
        case 3u: {
            keep[tid].r = as_type<short3>(abs(cross(few(v30), few(v30))));
            Mix a43[2] = { s6, s6 };
            a43[(uint(uint(tid) * uint(lid))) % 2u].t[(tid) % 3u] += short(int(uint(v4) + uint(v4)));
            a43[(uint(v7)) % 2u].p.y = fold((float(half(7)) + (v1 + float(1))));
            Mix s44 = a43[(uint(min(lid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1)))) % 2u];
            uchar v45 = TABLE_uchar[(uint(uint(min(lid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1))) >> (as_type<uint>(abs(v1)) & uint(31)))) % 5u];
            Mix s46 = made(float(sum(s44)), int(min(uint(lid >> (uint(-1) & uint(31))), uint(0xffff0000u)) / uint((uint(uint(uint(7)) * uint(tid)) & uint(15)) + uint(1))));
            pass(v5, v5.yx);
            half4 a47[5] = { fold(floor(v2)), saturate(v2), sign(v2), (half2x4(few(v2), few(v2)) * few(half2(0.5h))), fold(ldexp(half4(0.25h), int4(2))) };
        } break;
        }
    }
    t3.write(uint4(uint(min(rotate(tid, lid), uint(0xffff0000u)) / uint((min(tid, tid) & uint(15)) + uint(1)))), uint2(tid % 4u, tid / 4u % 4u), tid / 16u);
    t3.fence();
    uint v48 = t3.read(uint2(tid % 4u, tid / 4u % 4u), tid / 16u).x;
    v48 = TABLE_uint[(uint(short(ushort(100) / ushort((ushort(120) & ushort(15)) + ushort(1))))) % 5u];
    s6.m[(uint(lid >> (v48 & uint(31)))) % 3u] = few(fold(select(select(v8, v8, bool2(false)), (v8 + v8), bool2(v7, false))));
    float2 v49 = s6.m[(uint(min(lid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1)))) % 3u];
    for (uint c50 = 0; c50 < 4u; c50++) {
        float2 v51 = tame(float2(in[(uint(min(tid, uint(0xffff0000u)) / uint((uint(3) & uint(15)) + uint(1)))) % 16u].q.y));
    }
    s6 = s6;
    for (uint c52 = 0; c52 < 5u; c52++) {
        thread ulong *p53 = ((half(1) < half(0))) ? &s6.u : &s6.u;
        *p53 = ulong(ulong(ulong(1) / ulong((ulong(2) & ulong(15)) + ulong(1))) / ulong((reverse_bits(ulong(3)) & ulong(15)) + ulong(1)));
        ulong v54 = s6.u;
        v3[(uint(min(tid, uint(0xffff0000u)) / uint((c52 & uint(15)) + uint(1)))) % 3u] = v1;
        thread float2 *p55 = ((v7 && true)) ? &s6.p : &s6.p;
        *p55 = fold((fma(v8, few(v8), v8) - rint(v49)));
        float2 v56 = s6.p;
        uchar v57 = clz(uchar((v7 || v7)));
        if ((v7 ? v7 : v7)) break;
    }
    v3 = v49.yyx;
    bump(s6, int(v4 >> (v4 & int(31))));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tg1[lid] = fold(trunc((v2 + v2)));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    half4 v58 = tg1[((false ? v48 : tid)) % 16u];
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
    h = (h ^ uint(v7)) * 16777619u;
    h = (h ^ uint(int(rint(v8.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v8.y * 8)))) * 16777619u;
    h = (h ^ uint(v48)) * 16777619u;
    h = (h ^ uint(int(rint(v49.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v49.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v58.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v58.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v58.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v58.w * 8)))) * 16777619u;
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    h = h * 31u + uint(in[tid % 16u].g.x);
    keep[tid].r[0] = short(tid);
    atomic_fetch_add_explicit(&au[31], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&ai[31], 1, memory_order_relaxed);
    t3.write(uint4(h), uint2(tid % 4u, tid / 4u % 4u), tid / 16u);
    out[tid] = h;
}

kernel void drawn_12(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], device atomic_uint *au [[buffer(4)]], device atomic_int *ai [[buffer(5)]], uint tid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]], texture2d<half> t0 [[texture(0)]]) {
    threadgroup uint3 tg0[16];
    threadgroup ulong tg1[16];
    tg0[lid] = uint3(lid % 8u);
    tg1[lid] = ulong(lid % 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    v5[(min(lid, tid)) % 2u] = ushort(ushort(ushort(ushort(-1) / ushort((ushort(7) & ushort(15)) + ushort(1)))) - ushort(ushort(ushort(15) / ushort((ushort(15) & ushort(15)) + ushort(1)))));
    v4 = int(min(as_type<uint>(abs(fold((v1 * few(float(3)))))), uint(0xffff0000u)) / uint((uint(TABLE_short[(tid) % 5u]) & uint(15)) + uint(1)));
    pass(v2, v2);
    Mix s6 = made(trunc(float(-7.5)), clz(int(uint(v4) - uint(v4))));
    v2[(rhadd(lid, lid)) % 4u] = fmod(half(-1), half(8));
    for (uint c7 = 0; c7 < 4u; c7++) {
        float2 v8 = s6.p;
        v2.yzw = half3(sum(s6));
        uchar2 v9 = uchar2(select((short2(short(15), short(-1)) == short2(short(-1), short(-1))), bool2(false, false), bool2(true, true)));
    }
    v2 = saturate(half4(half(7), half(0.25h), half(-7.5h), half(-2)));
    long a10[5] = { popcount(long(31)), long(floor(v1)), long(long(1) ^ long(7)), reverse_bits(long(3)), long(ulong(7) / ulong((ulong(15) & ulong(15)) + ulong(1))) };
    float3 v11 = tame(float3(in[(uint(min(uint(31), uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1)))) % 16u].e));
    turn(v1, v1);
    Mix s12 = made(fold((v1 + float(1))), popcount(addsat(v4, v4)));
    half4 a13[6] = { (half4(1.5h) - half4(1.5h)), v2, fold((v2 + v2)), fold(mix(v2, half4(0), half4(1))), half4(bool4(true, true, true, false)), half4(half(0.25h), half(1.5h), half(-7.5h), half(-7.5h)) };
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
    h = (h ^ uint(int(rint(v11.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v11.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v11.z * 8)))) * 16777619u;
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    h = h * 31u + uint(in[tid % 16u].g.x);
    out[tid] = h;
}

kernel void drawn_13(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], device atomic_uint *au [[buffer(4)]], device atomic_int *ai [[buffer(5)]], uint tid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]], texture2d<half> t0 [[texture(0)]], texture2d<float> t1 [[texture(1)]]) {
    threadgroup uint2 tg0[16];
    threadgroup half3 tg1[16];
    tg0[lid] = uint2(lid % 8u);
    tg1[lid] = half3(lid % 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    float v6 = fold(sign((round(float(7)) * few(fold(mix(v1, v1, float(0.5)))))));
    v5 = ushort2(ulong2(extract_bits(uint2(uint(7), uint(0)), 7u, 7u)));
    Mix s7 = made(fract(v1), int((lid != lid)));
    float v8 = fold(((fabs(float(-2)) * few(tame(t1.read(uint2(uint(-1)) % uint2(2u, 1u))).z)) - ldexp(fold(ldexp(v6, int(2))), int(1))));
    if (((v6 >= v8) ? (char(100) >= char(5)) : (false || true))) {
        bump(s7, int(min(lid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1))));
        v5 = v5.xy;
        char v9 = char(uchar(char((true ? false : false))) + uchar(char(char(char(3) >> (char(15) & char(7))) >> (char(uchar(31) / uchar((uchar(100) & uchar(15)) + uchar(1))) & char(7)))));
        float4 a10[5] = { fold((float4(-2) * few(float4(1)))), float4(v6, v8, v1, v8), fold(fma(float4(3), few(float4(-2)), float4(2))), clamp(float4(0.5), float4(-4), float4(3)), (float4(-0.5) + float4(4)) };
    } else {
        float3 v11 = s7.v;
        v2 = fold(round(half4(fold(fma(float4(0.5), few(float4(3)), float4(0.125))))));
    }
    Mix s12 = made(float(true), max(int(min(tid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1))), (true ? v4 : v4)));
    ulong2 v13 = ulong2(ulong2(popcount(char2(char(0)))) / ulong2((ulong2(ulong2(ulong2(ulong(15), ulong(15)) / ulong2((ulong2(ulong(5)) & ulong2(15)) + ulong2(1))) / ulong2((ulong2(ulong2(ulong(0), ulong(3)) ^ ulong2(ulong(-1), ulong(15))) & ulong2(15)) + ulong2(1))) & ulong2(15)) + ulong2(1)));
    float3 v15; float3 v14 = fold(modf(v3.xxx, v15));
    uint h = 2166136261u;
    h = (h ^ uint(s7.r) ^ uint(s7.u >> 32) ^ as_type<uint>(s7.s) ^ uint(ushort(s7.t[0])) << 8 ^ uint(s7.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s7) * 8))) * 16777619u;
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
    h = (h ^ uint(int(rint(v6 * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v8 * 8)))) * 16777619u;
    h = (h ^ uint(v13.x)) * 16777619u;
    h = (h ^ uint(ulong(v13.x) >> 32)) * 16777619u;
    h = (h ^ uint(v13.y)) * 16777619u;
    h = (h ^ uint(ulong(v13.y) >> 32)) * 16777619u;
    h = (h ^ uint(int(rint(v14.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v14.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v14.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v15.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v15.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v15.z * 8)))) * 16777619u;
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    h = h * 31u + uint(t1.read(uint2(tid & 1u, 0u)).x * 8);
    out[tid] = h;
}
