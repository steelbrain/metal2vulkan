// Owned fixture: kernels drawn by lot from what MSL holds, by scripts/drawn-programs/drawn_programs.py.
// Every float is a multiple of 1/8 below 16 and each step exact in its type, every index and shift is
// kept in range and no divisor is zero, so any two right compilations agree in each bit. Written for
// this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;
constant uint fc_word [[function_constant(0)]];
constant short fc_short [[function_constant(1)]];
constant uchar fc_byte [[function_constant(2)]];
constant float fc_value [[function_constant(3)]];
constant float2 fc_pair [[function_constant(4)]];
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
    threadgroup ushort3 tg0[16];
    tg0[lid] = ushort3(lid % 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    for (uint c6 = 0; c6 < 4u; c6++) {
        uint a7[3] = { max(c6, c6), tid, (true ? lid : lid) };
        if (bool(short(3) & 1)) continue;
    }
    Mix s8 = made(float(tame(t2.read(uint2(uint(1)) % uint2(2u, 1u)))), mulhi(int(uint(v4) + uint(v4)), int(min(lid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1)))));
    half2 v9 = v2.wx;
    Mix s10 = turned(s8, ctz(tid));
    float v11 = fold(((fmax(v1, v1) + mix(v1, v1, float(0.25))) + v1));
    bool4 a12[2] = { bool4(true), (v2 >= v2) };
    for (uint c13 = 0; c13 < 5u; c13++) {
        v4 = int(min(uint(any(bool2(true))), uint(0xffff0000u)) / uint((rhadd(uint(uint(c13) - uint(lid)), uint(tid | tid)) & uint(15)) + uint(1)));
        s10 = (all(bool2(false)) ? s10 : s10);
        ulong v14 = (ulong(in[(uint(min(c13, uint(0xffff0000u)) / uint((c13 & uint(15)) + uint(1)))) % 16u].u));
        ulong2 v15 = ulong2(ulong(v14 / ulong((v14 & ulong(15)) + ulong(1))), ulong(v14 / ulong((v14 & ulong(15)) + ulong(1))));
    }
    half4x2 m16 = half4x2(few(fold(fma(v9, few(half2(0)), v9))), few(fold(trunc(v9))), few(half2(half(0.125h), half(4))), few(v9));
    for (uint c17 = 0; c17 < 4u; c17++) {
        v5 = max(ushort2(max(ushort2(ushort(120), ushort(15)), v5) / ushort2((v5.yx & ushort2(15)) + ushort2(1))), ushort2(ushort2(long2(long(2))) >> (ushort2(bool2(false)) & ushort2(15))));
        device Flat *flat = (device Flat *)&keep[tid].m[0];
        flat->d = uint2(fc_word);
        int a18[6] = { int(uint(v4) - uint(v4)), int(v4 | v4), int(tid), as_type<int>(uchar4(uchar(3))), int(min(uint(2), uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1))), int(floor(half(1))) };
        if ((ulong(31) != ulong(15))) continue;
    }
    keep[tid].d = unsigned_zero(half(uint(uint(lid) * uint(lid)) & uint(15)));
    uint h = 2166136261u;
    h = (h ^ uint(s8.r) ^ uint(s8.u >> 32) ^ as_type<uint>(s8.s) ^ uint(ushort(s8.t[0])) << 8 ^ uint(s8.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s8) * 8))) * 16777619u;
    h = (h ^ uint(s10.r) ^ uint(s10.u >> 32) ^ as_type<uint>(s10.s) ^ uint(ushort(s10.t[0])) << 8 ^ uint(s10.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s10) * 8))) * 16777619u;
    h = (h ^ uint(int(dot(m16[0] * 2, half2(1)) + 0))) * 16777619u;
    h = (h ^ uint(int(dot(m16[1] * 2, half2(1)) + 1))) * 16777619u;
    h = (h ^ uint(int(dot(m16[2] * 2, half2(1)) + 2))) * 16777619u;
    h = (h ^ uint(int(dot(m16[3] * 2, half2(1)) + 3))) * 16777619u;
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
    h = (h ^ uint(int(rint(v11 * 8)))) * 16777619u;
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    h = h * 31u + uint(in[tid % 16u].g.x);
    keep[tid].r[0] = short(tid);
    h = h * 31u + uint(t2.read(uint2(tid & 1u, 0u)) * 8);
    out[tid] = h;
}

kernel void drawn_1(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], device atomic_uint *au [[buffer(4)]], device atomic_int *ai [[buffer(5)]], uint tid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]], texture2d<float> t1 [[texture(1)]], depth2d<float> t2 [[texture(2)]], texture2d_array<uint, access::read_write> t3 [[texture(3)]]) {
    threadgroup atomic_uint shared;
    threadgroup long2 tg0[16];
    tg0[lid] = long2(lid % 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    Mix s6 = made(float(fc_value), int(floor(float(tame(t2.sample(near, (float2(uint2(uint(0)) % uint2(2u, 1u)) + 0.5f), level(0.0f)))))));
    half v7 = step(trunc((half(4) + half(1))), half(1.5h));
    half3x3 m8 = half3x3(floor(half3(0.5h)), few(sign(half3(4))), few(fold((half3(0.25h) * few(half3(3))))));
    v3 = fold(clamp((float3(fc_pair.x) * few(float3(tame(t2.sample(near, (float2(uint2(uint(120)) % uint2(2u, 1u)) + 0.5f), int2(1, 0)))))), float3(-1.5), float3(3)));
    Mix s9 = turned(s6, uint(lid | lid));
    int v10 = (any((uint2(uint(15)) < uint2(uint(-1)))) ? as_type<int>(abs(fold((v1 - v1)))) : int(min(uint(uint(tid) * uint(uint(15))), uint(0xffff0000u)) / uint((uint(ushort(15)) & uint(15)) + uint(1))));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_store_explicit(&shared, 7u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_fetch_or_explicit(&shared, uint(uint(tid) - uint(uint(2))), memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v11 = atomic_load_explicit(&shared, memory_order_relaxed);
    uint2 v12 = uint2(uint(lid >> (tid & uint(31))), uint(uint(tid) * uint(uint(100))));
    half4 v13 = tame(half4(in[(uint(uint(v11) * uint(uint(3)))) % 16u].h));
    t3.write(uint4(uint(min(tid, uint(0xffff0000u)) / uint((uint(15) & uint(15)) + uint(1)))), uint2(tid % 4u, tid / 4u % 4u), tid / 16u);
    t3.fence();
    uint v14 = t3.read(uint2(tid % 4u, tid / 4u % 4u), tid / 16u).x;
    turn(v3, v3.xyy);
    device Flat *flat = (device Flat *)&keep[tid].m[0];
    flat->b = int2(min(uint2(uint2(v12) - uint2(v12)), uint2(0xffff0000u)) / uint2((uint2(uint2(v12) - uint2(v12)) & uint2(15)) + uint2(1)));
    float v15 = float(tame(t2.read(v12.xy % uint2(2u, 1u))));
    uint h = 2166136261u;
    h = (h ^ uint(s6.r) ^ uint(s6.u >> 32) ^ as_type<uint>(s6.s) ^ uint(ushort(s6.t[0])) << 8 ^ uint(s6.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s6) * 8))) * 16777619u;
    h = (h ^ uint(s9.r) ^ uint(s9.u >> 32) ^ as_type<uint>(s9.s) ^ uint(ushort(s9.t[0])) << 8 ^ uint(s9.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s9) * 8))) * 16777619u;
    h = (h ^ uint(int(dot(m8[0] * 2, half3(1)) + 0))) * 16777619u;
    h = (h ^ uint(int(dot(m8[1] * 2, half3(1)) + 1))) * 16777619u;
    h = (h ^ uint(int(dot(m8[2] * 2, half3(1)) + 2))) * 16777619u;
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
    h = (h ^ uint(v10)) * 16777619u;
    h = (h ^ uint(v11)) * 16777619u;
    h = (h ^ uint(v12.x)) * 16777619u;
    h = (h ^ uint(v12.y)) * 16777619u;
    h = (h ^ uint(int(rint(v13.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v13.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v13.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v13.w * 8)))) * 16777619u;
    h = (h ^ uint(v14)) * 16777619u;
    h = (h ^ uint(int(rint(v15 * 8)))) * 16777619u;
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    h = h * 31u + uint(in[tid % 16u].g.x);
    keep[tid].r[0] = short(tid);
    h = h * 31u + uint(t2.read(uint2(tid & 1u, 0u)) * 8);
    t3.write(uint4(h), uint2(tid % 4u, tid / 4u % 4u), tid / 16u);
    out[tid] = h;
}

kernel void drawn_2(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], device atomic_uint *au [[buffer(4)]], device atomic_int *ai [[buffer(5)]], uint tid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]], texture2d<half> t0 [[texture(0)]], texture2d<float> t1 [[texture(1)]], depth2d<float> t2 [[texture(2)]], texture_buffer<uint, access::read_write> t4 [[texture(4)]]) {
    threadgroup ulong tg0[16];
    threadgroup float4 tg1[16];
    tg0[lid] = ulong(lid % 8u);
    tg1[lid] = float4(lid % 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    Mix s6 = made(fold(ceil(v1)), int(min(tid, uint(0xffff0000u)) / uint((uint(min(lid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1))) & uint(15)) + uint(1))));
    bool v7 = (char(uchar(char(120)) * uchar(char(7))) > char(uchar(char(uchar(15) / uchar((uchar(5) & uchar(15)) + uchar(1)))) - uchar(char(fc_byte))));
    half3 v8 = half3(3);
    long4 v9 = long4(long(-1), long(3), long(-1), long(2));
    v4 = rotate(int(uint(clz(int(31))) - uint((v7 ? v4 : v4))), int(uint(as_type<int>(abs(float(3)))) * uint(int(min(tid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1))))));
    t4.write(uint4(extract_bits(uint(min(tid, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1))), 13u, 7u)), tid);
    t4.fence();
    uint v10 = t4.read(tid).x;
    ulong4 v11 = ulong4(ulong4(ulong(100), ulong(-1), ulong(2), ulong(-1)));
    int2 v12 = int2(min(ctz(rotate(uint2(uint(2), uint(0)), uint2(uint(5), uint(120)))), uint2(0xffff0000u)) / uint2((uint2(floor((half2(1.5h) - half2(2))) + 16.0h) & uint2(15)) + uint2(1)));
    v5 = as_type<ushort2>(int(min(min(tid, v10), uint(0xffff0000u)) / uint((uint(min(lid, uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1))) & uint(15)) + uint(1))));
    v8 = half3(fold((half(1) * few(half(3)))), (v7 ? half(-0.5h) : half(4)), half(sum(s6)));
    for (uint c13 = 0; c13 < 2u; c13++) {
        Mix a14[3] = { s6, s6, s6 };
        a14[((v7 ? c13 : v10)) % 3u].t[(uint(tid >> (lid & uint(31)))) % 3u] += short(min(v4, v4));
        a14[(uint(tid >> (uint(1) & uint(31)))) % 3u].p.y = v1;
        Mix s15 = a14[(uint(uint(lid) + uint(tid))) % 3u];
        for (uint c16 = 0; c16 < 2u; c16++) {
            bump(s6, max(v4, v4));
            int3 v18; half3 v17 = fold(frexp((abs(fold((fold((v8 + v8)) + half3(1)))) + half3(1)), v18));
            t4.write(uint4(c16), tid);
            t4.fence();
            uint v19 = t4.read(tid).x;
            v9.yzx = long3(long(-1));
            Mix s20 = turned(s15, uint(min(c13, uint(0xffff0000u)) / uint((c13 & uint(15)) + uint(1))));
            bool v21 = any((select(bool2(true), bool2(true, false), bool2(true)) || bool2(false, v7)));
            if ((uchar(120) >= uchar(-1))) continue;
        }
    }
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
    h = (h ^ uint(int(rint(v8.z * 8)))) * 16777619u;
    h = (h ^ uint(v9.x)) * 16777619u;
    h = (h ^ uint(ulong(v9.x) >> 32)) * 16777619u;
    h = (h ^ uint(v9.y)) * 16777619u;
    h = (h ^ uint(ulong(v9.y) >> 32)) * 16777619u;
    h = (h ^ uint(v9.z)) * 16777619u;
    h = (h ^ uint(ulong(v9.z) >> 32)) * 16777619u;
    h = (h ^ uint(v9.w)) * 16777619u;
    h = (h ^ uint(ulong(v9.w) >> 32)) * 16777619u;
    h = (h ^ uint(v10)) * 16777619u;
    h = (h ^ uint(v11.x)) * 16777619u;
    h = (h ^ uint(ulong(v11.x) >> 32)) * 16777619u;
    h = (h ^ uint(v11.y)) * 16777619u;
    h = (h ^ uint(ulong(v11.y) >> 32)) * 16777619u;
    h = (h ^ uint(v11.z)) * 16777619u;
    h = (h ^ uint(ulong(v11.z) >> 32)) * 16777619u;
    h = (h ^ uint(v11.w)) * 16777619u;
    h = (h ^ uint(ulong(v11.w) >> 32)) * 16777619u;
    h = (h ^ uint(v12.x)) * 16777619u;
    h = (h ^ uint(v12.y)) * 16777619u;
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    t4.write(uint4(h), tid);
    out[tid] = h;
}

kernel void drawn_3(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], device atomic_uint *au [[buffer(4)]], device atomic_int *ai [[buffer(5)]], uint tid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]], depth2d<float> t2 [[texture(2)]]) {
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    Mix s6 = made(fold((v1 + float(1))), as_type<int>(uchar4(uchar4(uchar4(uchar(3), uchar(7), uchar(-1), uchar(100))) * uchar4(uchar4(uchar(1), uchar(-1), uchar(15), uchar(7))))));
    for (uint c7 = 0; c7 < 3u; c7++) {
        float2 v9; float2 v8 = fold(modf(fold((fold((float2(15) + float2(1))) * few(float2(tame(t2.read(uint2(uint(-1)) % uint2(2u, 1u))))))), v9));
        half4 v10 = tame(half4(in[(uint(true)) % 16u].h));
        if (any(select(bool2(true, false), bool2(true, false), bool2(true, false)))) {
            for (uint c11 = 0; c11 < 2u; c11++) {
                atomic_fetch_add_explicit(&au[0u + (max(lid, tid)) % 4u], mad24((TABLE_uint[(tid) % 5u] & uint(0xfff)), (max(c7, c11) & uint(0x7ff)), uint(uint(c11) * uint(c11))), memory_order_relaxed);
                half4x3 m12 = half4x3(few(copysign_(half3(0.125h), half3(7))), few(fmin(half3(0.25h), half3(2))), few(-(half3(-2))), few(half3(1.5h)));
                Mix a13[3] = { s6, s6, s6 };
                a13[(uint(min(c7, uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1)))) % 3u].t[(min(lid, c7)) % 3u] += short(int(floor(half(3))));
                a13[(as_type<uint>(abs(v1))) % 3u].p.y = v8.y;
                Mix s14 = a13[(uint(uint(c7) + uint(uint(31)))) % 3u];
                v5 = ushort2(floor(fabs(float2(15))) + 16);
                int2 v15 = int2(int(31), int(15));
            }
            atomic_fetch_max_explicit(&au[4u + (uint(fc_byte)) % 4u], uint(uint(uint(uint(c7) + uint(tid))) + uint(c7)), memory_order_relaxed);
            for (uint c16 = 0; c16 < 3u; c16++) {
                v3[(uint(uint(tid) + uint(c7))) % 3u] = max(fmod(float(-7.5), float(4)), (float(0.125) - float(-2)));
                packed_int3 k17 = packed_int3(ctz(reverse_bits(int3(int(100)))));
                v1 = fold(max(float((false || false)), trunc(float(tame(t2.sample(near, (float2(uint2(uint(3), uint(7)) % uint2(2u, 1u)) + 0.5f), level(0.0f)))))));
                v1 = fmod(fold(fabs(floor(v1))), float(1));
                turn(v5, ushort2(v5 & ushort2(ushort(2), ushort(1))));
                if (bool(uint(120) & 1)) break;
            }
        }
        half4 v19; half4 v18 = fold(modf(fold((fold((v2 + half4(1))) / half4(0.25))), v19));
        if ((true ? false : false)) continue;
    }
    float4x3 m20 = float4x3(few(v3.zyz), few(v3), few(float3(v1, float(-7.5), float(0))), few(float3(sum(s6))));
    uchar3 a21[6] = { uchar3(uchar3(uchar(3), uchar(3), uchar(-1)) >> (uchar3(uchar(7), uchar(120), uchar(5)) & uchar3(7))), uchar3(uchar3(uchar(1), uchar(31), uchar(100)) / uchar3((uchar3(uchar(15)) & uchar3(15)) + uchar3(1))), uchar3(uchar(100), uchar(1), uchar(2)), uchar3(uchar3(uchar(100), uchar(15), uchar(0)) / uchar3((uchar3(uchar(7), uchar(7), uchar(15)) & uchar3(15)) + uchar3(1))), uchar3(uchar3(uchar(5)) & uchar3(uchar(3))), uchar3(uchar3(uchar(7), uchar(7), uchar(3)) / uchar3((uchar3(uchar(1)) & uchar3(15)) + uchar3(1))) };
    v4 = int(min(uint(floor((false ? half(7) : half(-1))) + 16.0h), uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1)));
    v3 = fold((ceil((v3 - v3)) - float3(v1, v1, v1)));
    Mix a22[2] = { s6, s6 };
    a22[((true ? lid : lid)) % 2u].t[(uint(min(lid, uint(0xffff0000u)) / uint((uint(0) & uint(15)) + uint(1)))) % 3u] += short(v4);
    a22[(uint(fc_short)) % 2u].p.y = fold((saturate(v1) - float(tame(t2.sample(near, (float2(uint2(uint(15)) % uint2(2u, 1u)) + 0.5f))))));
    Mix s23 = a22[(max(tid, tid)) % 2u];
    v2 = v2;
    Mix a24[2] = { s23, made(fabs(v1), int(min(insert_bits(lid, tid, 17u, 3u), uint(0xffff0000u)) / uint((uint(min(uint(-1), uint(0xffff0000u)) / uint((lid & uint(15)) + uint(1))) & uint(15)) + uint(1)))) };
    a24[(TABLE_uint[(lid) % 5u]) % 2u].t[(max(lid, lid)) % 3u] += short(int(min(uint(0), uint(0xffff0000u)) / uint((tid & uint(15)) + uint(1))));
    a24[(mulhi(tid, lid)) % 2u].p.y = fold((rint(v1) - (true ? v1 : v1)));
    Mix s25 = a24[(uint(tid >> (tid & uint(31)))) % 2u];
    uint h = 2166136261u;
    h = (h ^ uint(s6.r) ^ uint(s6.u >> 32) ^ as_type<uint>(s6.s) ^ uint(ushort(s6.t[0])) << 8 ^ uint(s6.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s6) * 8))) * 16777619u;
    h = (h ^ uint(s23.r) ^ uint(s23.u >> 32) ^ as_type<uint>(s23.s) ^ uint(ushort(s23.t[0])) << 8 ^ uint(s23.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s23) * 8))) * 16777619u;
    h = (h ^ uint(s25.r) ^ uint(s25.u >> 32) ^ as_type<uint>(s25.s) ^ uint(ushort(s25.t[0])) << 8 ^ uint(s25.t[2])) * 16777619u;
    h = (h ^ uint(int(sum(s25) * 8))) * 16777619u;
    h = (h ^ uint(int(dot(m20[0] * 2, float3(1)) + 0))) * 16777619u;
    h = (h ^ uint(int(dot(m20[1] * 2, float3(1)) + 1))) * 16777619u;
    h = (h ^ uint(int(dot(m20[2] * 2, float3(1)) + 2))) * 16777619u;
    h = (h ^ uint(int(dot(m20[3] * 2, float3(1)) + 3))) * 16777619u;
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
    h = h * 31u + uint(as_type<int>(words[tid % 64u]));
    h = h * 31u + uint(in[tid % 16u].g.x);
    atomic_fetch_add_explicit(&au[31], 1u, memory_order_relaxed);
    h = h * 31u + uint(t2.read(uint2(tid & 1u, 0u)) * 8);
    out[tid] = h;
}
