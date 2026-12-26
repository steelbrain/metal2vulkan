// Owned fixture: kernels drawn by lot from the statements, operators and library functions of MSL over
// each scalar and vector type, structures, tables, threadgroup memory, atomics and textures.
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
template <typename T> static T copysign_(T a, T b) { return select(-abs(a), abs(a), b >= T(0)); }
template <typename T> static void turn(thread T &x, T y) { T z = x; x = y; if (all(z == x)) x = z; }
template <typename T> __attribute__((noinline)) static void pass(thread T &x, T y) { x = max(x, y); }

kernel void drawn_0(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], device atomic_uint *au [[buffer(4)]], device atomic_int *ai [[buffer(5)]], uint tid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]], texture2d<float> t1 [[texture(1)]], depth2d<float> t2 [[texture(2)]]) {
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    keep[tid].r = short3(ushort3(as_type<short3>(abs(half3(0)))) - ushort3(short3(short3(short(7)) & short3(short(1)))));
    uchar a6[4] = { uchar(uchar(uchar(1)) * uchar(uchar(7))), uchar(uchar(0) / uchar((uchar(5) & uchar(15)) + uchar(1))), uchar(true), uchar(uchar(-1) / uchar((uchar(31) & uchar(15)) + uchar(1))) };
    switch ((uint(uint(lid) + uint(lid))) % 4u) {
    case 3u: {
        turn(v1, fold((v1 / 0.25)));
        v2 = sign(half4((float4(-0.5) - float4(1))));
        atomic_fetch_add_explicit(&ai[0u + (uint(lid / uint((lid & uint(15)) + uint(1)))) % 4u], int(uint(31) / uint((uint(lid | tid) & uint(15)) + uint(1))), memory_order_relaxed);
    } break;
    case 1u: {
        uint2 v7 = uint2(ulong2(ulong2(ulong2(ulong(1))) * ulong2(ulong2(ulong(5), ulong(120)))));
    }
    case 2u: {
        atomic_fetch_add_explicit(&au[0u + (uint(tid / uint((uint(2) & uint(15)) + uint(1)))) % 4u], uint(min(lid, tid) / uint((uint(uint(tid) + uint(tid)) & uint(15)) + uint(1))), memory_order_relaxed);
        if ((ulong(false) == ulong(char(2)))) {
            half2 v9; half2 v8 = fold(modf(half2(uchar2(uchar(100)) & uchar2(15)), v9));
        }
        for (uint c10 = 0; c10 < 3u; c10++) {
            int2 v12; float2 v11 = fold(frexp((abs(fold(fract(mix(float2(15), float2(1.5), float2(0))))) + float2(1)), v12));
            ulong3 v13 = select(ctz(ulong3(ulong3(ulong(100)) / ulong3((ulong3(ulong(1)) & ulong3(15)) + ulong3(1)))), ulong3(ulong3(ulong3(ulong3(ulong(5), ulong(7), ulong(-1)) / ulong3((ulong3(ulong(3)) & ulong3(15)) + ulong3(1)))) + ulong3(ulong3(ulong(7), ulong(2), ulong(7)))), (short3(short(120), short(0), short(-1)) >= short3(ushort3(ushort(3)) / ushort3((ushort3(ushort(-1)) & ushort3(15)) + ushort3(1)))));
            ushort3 v14 = ushort3(ushort(short(-1)), ushort(ushort(-1) & ushort(5)), ushort(ushort(1) / ushort((ushort(5) & ushort(15)) + ushort(1))));
            if ((half(1.5h) <= half(4))) continue;
        }
        half2 v15 = step(clamp(fmod(half2(-2), half2(1)), half2(-1.5), half2(0.5)), (fract(half2(-0.5h)) + half2(1)));
    }
    }
    v3 = fold((saturate((float3(7) + v3)) * few(fold((round(v3) - saturate(v3))))));
    for (uint c16 = 0; c16 < 3u; c16++) {
        v3 = saturate(v3.yzy);
    }
    bool3 v17 = bool3((half(-7.5h) < half(-1)), all(bool2(true)), true);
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
    h = (h ^ uint(v17.x)) * 16777619u;
    h = (h ^ uint(v17.y)) * 16777619u;
    h = (h ^ uint(v17.z)) * 16777619u;
    out[tid] = h;
}

kernel void drawn_1(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], device atomic_uint *au [[buffer(4)]], device atomic_int *ai [[buffer(5)]], uint tid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]], texture2d<half> t0 [[texture(0)]], texture2d<float> t1 [[texture(1)]]) {
    threadgroup int3 tg0[16];
    tg0[lid] = int3(lid % 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    long v6 = long(long(ulong(ulong(-1) / ulong((ulong(5) & ulong(15)) + ulong(1))) / ulong((ulong(ulong(-1) | ulong(120)) & ulong(15)) + ulong(1))) >> (long(long(ulong(120) / ulong((ulong(3) & ulong(15)) + ulong(1))) >> (long(true) & long(63))) & long(63)));
    for (uint c7 = 0; c7 < 5u; c7++) {
        char3 a8[2] = { reverse_bits(char3(char(15))), char3(char(1), char(3), char(100)) };
        pass(v3, round(float3(-7.5)));
        uchar2 v9 = uchar2(uchar2(uchar2(uchar2(uchar2(uchar2(uchar(0), uchar(5))) - uchar2(uchar2(uchar(31), uchar(0)))) / uchar2((uchar2(uchar2(uchar(3)) / uchar2((uchar2(uchar(1), uchar(15)) & uchar2(15)) + uchar2(1))) & uchar2(15)) + uchar2(1)))) + uchar2(uchar2(int2(uint2(uint(3)) / uint2((uint2(uint(-1)) & uint2(15)) + uint2(1))))));
        half4 a10[6] = { fold((half4(2) * few(v2))), select(v2, v2, bool4(false)), clamp(v2, half4(-1.5), half4(0.5)), fold((half4(7) + half4(1))), fold((v2 + v2)), tame(t0.sample(near, (float2(uint2(uint(-1), uint(15)) % uint2(4u)) + 0.5f), level(0.0f))).yyyx };
    }
    uchar2 v11 = uchar2(int2(int2(uint2(int2(int(120))) * uint2(int2(int(15)))) >> (int2(uint2(int2(int(100), int(-1))) + uint2(int2(int(2)))) & int2(31))));
    ushort v12 = ushort(ushort(-1) ^ ushort(floor(round(half(-0.5h))) + 16.0h));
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
    h = (h ^ uint(v6)) * 16777619u; h = (h ^ uint(ulong(v6) >> 32)) * 16777619u;
    h = (h ^ uint(v11.x)) * 16777619u;
    h = (h ^ uint(v11.y)) * 16777619u;
    h = (h ^ uint(v12)) * 16777619u;
    out[tid] = h;
}

kernel void drawn_2(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], device atomic_uint *au [[buffer(4)]], device atomic_int *ai [[buffer(5)]], uint tid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]], texture2d<half> t0 [[texture(0)]], texture2d<float> t1 [[texture(1)]], depth2d<float> t2 [[texture(2)]]) {
    threadgroup char3 tg0[16];
    tg0[lid] = char3(lid % 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    uchar3 v6 = uchar3(uchar(uchar(5) / uchar((uchar(120) & uchar(15)) + uchar(1))), uchar(uchar(100) / uchar((uchar(120) & uchar(15)) + uchar(1))), uchar(3));
    ushort v7 = ushort(ushort(ushort(false) / ushort((ushort(31) & ushort(15)) + ushort(1))));
    switch ((uint(uint(uint(tid / uint((tid & uint(15)) + uint(1)))) - uint(uint(tid / uint((lid & uint(15)) + uint(1)))))) % 4u) {
    case 2u: {
        half v9; half v8 = fold(modf((sign(half(1.5h)) - step(half(15), half(0))), v9));
        pass(v3, float3(v1, float(0), float(3)));
        v5.x = reverse_bits(ushort(long(-1)));
        v3 = float3(-7.5);
    } break;
    case 3u: {
        for (uint c10 = 0; c10 < 5u; c10++) {
            v3 = float3(select((half3(-0.5h) < half3(-7.5h)), (bool3(false) || bool3(false)), (char3(char(120)) > char3(char(2), char(2), char(1)))));
            bool3 a11[3] = { (bool3(true) || bool3(false, false, true)), (bool3(true) || bool3(false, false, false)), bool3(true, true, false) };
            if (((true ? false : false) ? (v1 == v1) : (true && false))) {
                half4 v12 = fold(mix(fold((half4(int4(int(5)) & int4(15)) + half4(1))), fold(((v2 - v2) + tame(t0.sample(near, (float2(uint2(uint(5)) % uint2(4u)) + 0.5f))).yxzx)), half4(0.5)));
            }
        }
        for (uint c13 = 0; c13 < 3u; c13++) {
            char a14[6] = { char(char(100) >> (char(0) & char(7))), char(uchar(-1) / uchar((uchar(-1) & uchar(15)) + uchar(1))), char(uchar(char(0)) + uchar(char(5))), char(uchar(15) / uchar((uchar(-1) & uchar(15)) + uchar(1))), min(char(100), char(1)), char(v7) };
            if ((false || true)) break;
        }
    } break;
    case 0u: {
        if ((uint(v7) <= uint(tid / uint((tid & uint(15)) + uint(1))))) {
            uint2 a15[6] = { uint2(uint2(uint(15)) | uint2(uint(1))), uint2(lid, lid), uint2(uint2(uint(-1)) / uint2((uint2(uint(120)) & uint2(15)) + uint2(1))), uint2(uint2(uint2(uint(-1))) * uint2(uint2(uint(3), uint(-1)))), uint2(uint2(uint(2)) / uint2((uint2(uint(-1)) & uint2(15)) + uint2(1))), uint2(uint2(uint(-1)) / uint2((uint2(uint(5)) & uint2(15)) + uint2(1))) };
            if ((ushort(v7 & v7) <= ushort(v7 / ushort((v7 & ushort(15)) + ushort(1))))) {
            } else {
                pass(v7, ushort(ushort(v7) * ushort(v7)));
                float v16 = float(ushort(short(short(-1))) & ushort(15));
            }
            short4 v17 = as_type<short4>(abs(fold(fma(fold((v2 + v2)), few(fold((v2 + v2))), fold((half4(0) + half4(1)))))));
            long a18[5] = { long(long(100) ^ long(7)), long(ulong(long(100)) * ulong(long(2))), reverse_bits(long(5)), max(long(0), long(3)), long(ulong(0) / ulong((ulong(7) & ulong(15)) + ulong(1))) };
        } else {
            long4 a19[5] = { popcount(long4(long(-1), long(15), long(-1), long(120))), long4(ulong4(ulong(3), ulong(-1), ulong(31), ulong(100)) / ulong4((ulong4(ulong(-1), ulong(3), ulong(2), ulong(15)) & ulong4(15)) + ulong4(1))), select(long4(long(-1)), long4(long(5)), bool4(true)), long4(ulong4(ulong(2), ulong(5), ulong(3), ulong(5)) / ulong4((ulong4(ulong(100), ulong(-1), ulong(-1), ulong(1)) & ulong4(15)) + ulong4(1))), long4(char4(char(1))) };
            atomic_fetch_xor_explicit(&au[20u + (uint(true)) % 4u], ((false && true) ? uint(lid ^ uint(3)) : (true ? lid : lid)), memory_order_relaxed);
        }
    }
    }
    v2 = tame(t0.sample(near, (float2(uint2(uint2(uint(120)) / uint2((uint2(uint(5), uint(7)) & uint2(15)) + uint2(1))) % uint2(4u)) + 0.5f))).xzzy;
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
    h = (h ^ uint(v7)) * 16777619u;
    out[tid] = h;
}

kernel void drawn_3(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], device atomic_uint *au [[buffer(4)]], device atomic_int *ai [[buffer(5)]], uint tid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]], texture2d<half> t0 [[texture(0)]], texture2d<float> t1 [[texture(1)]], depth2d<float> t2 [[texture(2)]]) {
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    int4 v6 = (int4(in[(uint(true)) % 16u].g));
    switch ((uint(uint(uint(tid) * uint(lid)) / uint((uint(tid / uint((lid & uint(15)) + uint(1))) & uint(15)) + uint(1)))) % 4u) {
    case 1u: {
        int4 v8; half4 v7 = fold(frexp((abs(half4(-7.5h)) + half4(1)), v8));
    } break;
    case 3u: {
        for (uint c9 = 0; c9 < 2u; c9++) {
            uchar v10 = uchar(uchar(-1) | ((uint(2) >= lid) ? uchar(0) : uchar(0)));
            for (uint c11 = 0; c11 < 4u; c11++) {
                v4 = (((true || true) && bool(long(0) & 1)) ? int((false ? lid : tid) / uint((uint(uint(31) / uint((lid & uint(15)) + uint(1))) & uint(15)) + uint(1))) : int(max(uint(15), uint(120)) / uint((uint(c9 & tid) & uint(15)) + uint(1))));
            }
            if ((true && false)) continue;
        }
    } break;
    case 2u: {
    } break;
    }
    half2 v12 = fold(ldexp(fold((rint(half2(4)) / half2(0.5))), int2(-1)));
    if (all(bool2(true))) {
        for (uint c13 = 0; c13 < 5u; c13++) {
            v6 = ctz(v6);
            bool v14 = (fold(rint(tame(t0.sample(near, (float2(uint2(uint(0)) % uint2(4u)) + 0.5f), level(0.0f))).x)) == tame(t0.sample(near, (float2(uint2(uint(-1), uint(2)) % uint2(4u)) + 0.5f), int2(0, -2))).x);
            v12 = half2(float2(15));
            if ((char(3) < char(7))) continue;
        }
        uchar3 a15[3] = { uchar3(uchar3(uchar3(uchar(-1))) + uchar3(uchar3(uchar(100)))), uchar3(uchar(7), uchar(-1), uchar(1)), uchar3(uchar3(uchar(3)) / uchar3((uchar3(uchar(2)) & uchar3(15)) + uchar3(1))) };
        float v16 = fold((fold(((true && true) ? (v1 * few(v1)) : abs(v1))) / 0.5));
        char3 v17 = char3(uchar3(clz(uchar3(uchar(7))) ^ uchar3(uchar3(uchar(7)) / uchar3((uchar3(uchar(7), uchar(31), uchar(2)) & uchar3(15)) + uchar3(1)))) / uchar3((clz(uchar3(uchar3(uchar(15), uchar(3), uchar(0)) / uchar3((uchar3(uchar(100), uchar(-1), uchar(100)) & uchar3(15)) + uchar3(1)))) & uchar3(15)) + uchar3(1)));
    } else {
        if (bool(int(floor(v1)) & 1)) {
            if (true) {
                ulong v18 = (ulong(in[(uint(lid / uint((uint(7) & uint(15)) + uint(1)))) % 16u].u));
            } else {
                pass(v4, as_type<int>(abs(v1)));
            }
        }
    }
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
    h = (h ^ uint(int(rint(v12.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v12.y * 8)))) * 16777619u;
    out[tid] = h;
}

kernel void drawn_4(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], device atomic_uint *au [[buffer(4)]], device atomic_int *ai [[buffer(5)]], uint tid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]], texture2d<half> t0 [[texture(0)]], texture2d<float> t1 [[texture(1)]], depth2d<float> t2 [[texture(2)]]) {
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    v3 = fmod(fold(((v3 / 4) - mix(v3, v3, float3(0.25)))), float3(4));
    atomic_fetch_add_explicit(&ai[0u + (uint(uint(tid) + uint(lid))) % 4u], v4, memory_order_relaxed);
    half2 v6 = floor(half2(1.5h));
    atomic_fetch_min_explicit(&ai[8u + (uint(uint(lid) + uint(tid))) % 4u], v4, memory_order_relaxed);
    switch ((as_type<uint>(abs((false ? v1 : v1)))) % 4u) {
    case 2u: {
        switch ((min(min(tid, uint(-1)), uint(uint(tid) - uint(lid)))) % 4u) {
        case 3u: {
            ushort4 v7 = reverse_bits(ushort4(ushort(7), ushort(-1), ushort(3), ushort(7)));
        } break;
        case 0u: {
            int3 v9; half3 v8 = fold(frexp((abs(fold((tame(t0.read(uint2(uint(-1)) % uint2(4u))).yyy * few(fold((half3(-2) * few(half3(1)))))))) + half3(1)), v9));
            v6 = v6.yx;
        } break;
        case 2u: {
            long4 v10 = long4(ulong4(long4(long(5))) - ulong4(select(long4(long(7), long(100), long(0), long(-1)), long4(ulong4(ulong(15), ulong(120), ulong(-1), ulong(7))), (bool4(false) && bool4(false)))));
            char2 v11 = char2(uchar2(uchar(-1), uchar(100)) / uchar2((uchar2(uchar2(uchar2(uchar2(uchar(2), uchar(100))) - uchar2(uchar2(uchar(-1)))) & uchar2(uchar2(uchar(1), uchar(-1)) / uchar2((uchar2(uchar(120)) & uchar2(15)) + uchar2(1)))) & uchar2(15)) + uchar2(1)));
            v3 = fold((tame(t1.sample(near, (float2(uint2(uint(3), uint(7)) % uint2(2u, 1u)) + 0.5f), int2(0, -1))).wwz + ((v3 + v3) - (v3 + v3))));
        }
        }
    } break;
    case 0u: {
        if (((true || true) && (short(31) > short(-1)))) {
            switch ((min(uint(uint(lid) - uint(tid)), uint(floor(v1) + 16))) % 4u) {
            case 2u: {
                uchar4 v12 = (uchar4(in[(tid) % 16u].n));
                float v13 = tame(float(in[(uint(uint(-1) / uint((lid & uint(15)) + uint(1)))) % 16u].a));
            } break;
            case 3u: {
                uchar v14 = uchar(uchar(uchar(uchar(1) / uchar((uchar(15) & uchar(15)) + uchar(1))) / uchar(((false ? uchar(1) : uchar(1)) & uchar(15)) + uchar(1))) / uchar((uchar(uchar(uchar(floor(float(2)) + 16)) + uchar(ctz(uchar(100)))) & uchar(15)) + uchar(1)));
            } break;
            case 0u: {
                uint4 v15 = uint4(floor(fold(round(float4(v2)))) + 16);
            } break;
            }
            float v16 = tame(float(in[(max(lid, lid)) % 16u].i[1]));
            half3 a17[4] = { copysign_(half3(0.25h), half3(0)), fold(mix(half3(-1), half3(-0.5h), half3(0.25))), (half3(4) - half3(7)), v6.yyy };
            switch ((uint(-1)) % 4u) {
            case 2u: {
                half v18 = fold(fma(half(float(half(-2))), few(fold(trunc(half(char(31) & char(15))))), fold(((half(1) + half(1)) / half(0.5)))));
                long v19 = long(ulong(ulong(false) / ulong((ulong(ulong(0) / ulong((ulong(1) & ulong(15)) + ulong(1))) & ulong(15)) + ulong(1))) / ulong((ulong(floor(v2.x) + 16.0h) & ulong(15)) + ulong(1)));
            }
            case 0u: {
                half3 v20 = fold(trunc(half3(float3(v16, v1, v1))));
            } break;
            case 3u: {
                char2 v21 = char2(ulong2(ulong(2), ulong(5)));
                a17[(uint(lid / uint((tid & uint(15)) + uint(1)))) % 4u] = step(select(half3(-1), half3(-2), bool3(true)), max(half3(4), half3(-1)));
                half3 v22 = a17[(popcount(tid)) % 4u];
                uchar2 v23 = uchar2(uchar2(uchar(31)) / uchar2((min(select(uchar2(uchar(2)), uchar2(uchar(120), uchar(31)), bool2(true)), uchar2(uchar2(uchar(0), uchar(2)) | uchar2(uchar(15), uchar(2)))) & uchar2(15)) + uchar2(1)));
            } break;
            }
        }
        ulong v24 = ulong(ulong(ulong(ushort(1)) / ulong((ulong(ulong(ulong(2)) * ulong(ulong(2))) & ulong(15)) + ulong(1))) | reverse_bits((true ? ulong(120) : ulong(120))));
        v2[(uint(floor(v1) + 16)) % 4u] = fold((-(half(3)) / half(0.5)));
    } break;
    case 1u: {
        char v25 = max(char(uchar(char(char(3) >> (char(31) & char(7)))) * uchar(char(uchar(5) / uchar((uchar(-1) & uchar(15)) + uchar(1))))), char(uchar(false) / uchar((uchar(uchar(-1) / uchar((uchar(3) & uchar(15)) + uchar(1))) & uchar(15)) + uchar(1))));
        short3 v26 = short3((min(half3(4), half3(-1)) < fold(fma(half3(0.5h), few(half3(0.5h)), half3(1)))));
        switch ((uint(uint((false ? uint(-1) : tid)) * uint(uint(tid / uint((lid & uint(15)) + uint(1)))))) % 4u) {
        case 0u: {
            float3 v27 = float3(tame(t2.sample(near, (float2(max(uint2(uint(1)), uint2(uint(-1))) % uint2(2u, 1u)) + 0.5f), level(0.0f), int2(1, -2))));
        }
        case 3u: {
            char v28 = char(7);
            v3 = clamp(step((v3 - v3), (v3 * few(v3))), float3(0), float3(7.25));
        } break;
        case 1u: {
            v3.xz = tame(t1.sample(near, (float2(uint2(uint(5)) % uint2(2u, 1u)) + 0.5f), level(0.0f))).wx;
        }
        }
        v6[(uint(lid >> (uint(15) & uint(31)))) % 2u] = v2[uint(false) % 4u];
    }
    }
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
    h = (h ^ uint(int(rint(v6.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v6.y * 8)))) * 16777619u;
    out[tid] = h;
}

kernel void drawn_5(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], device atomic_uint *au [[buffer(4)]], device atomic_int *ai [[buffer(5)]], uint tid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]], texture2d<half> t0 [[texture(0)]], texture2d<float> t1 [[texture(1)]], depth2d<float> t2 [[texture(2)]]) {
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    if ((copysign_(half(4), half(-7.5h)) >= half(char(5) & char(15)))) {
        keep[tid].b = fold((fabs(half3(4)) - half3(v3)));
        if ((int(uchar(2)) != int(lid / uint((lid & uint(15)) + uint(1))))) {
            ushort a6[5] = { ushort(3), clz(ushort(0)), ushort(ushort(3) / ushort((ushort(7) & ushort(15)) + ushort(1))), ushort(ushort(ushort(2)) * ushort(ushort(5))), ushort(ushort(-1) / ushort((ushort(-1) & ushort(15)) + ushort(1))) };
            a6[(uint(ulong(31))) % 5u] = ushort((true ? ushort(1) : ushort(120)) | ushort(ushort(ushort(31)) * ushort(ushort(15))));
            ushort v7 = a6[(as_type<uint>(abs(v1))) % 5u];
        }
        ulong3 v8 = ulong3(ulong3(ulong3(ulong3(ulong(-1)) / ulong3((ulong3(ulong(100)) & ulong3(15)) + ulong3(1))) / ulong3((ulong3(char3(char(120), char(2), char(120))) & ulong3(15)) + ulong3(1))) / ulong3((ulong3(ulong3(ulong3(ulong3(ulong(2), ulong(15), ulong(-1)) / ulong3((ulong3(ulong(2), ulong(1), ulong(120)) & ulong3(15)) + ulong3(1)))) - ulong3(ulong3(ulong(0), ulong(0), ulong(120)))) & ulong3(15)) + ulong3(1)));
    }
    int v9 = int((ulong(ulong(15) / ulong((ulong(-1) & ulong(15)) + ulong(1))) < ulong(true)));
    switch ((uint(uint(uint(uint(lid) * uint(uint(1)))) - uint(tid))) % 4u) {
    case 0u: {
        v2 = half4(3);
        ulong3 v10 = ulong3(ulong(5), ulong(3), ulong(-1));
        half v11 = fold((fold((max(half(-7.5h), half(-1)) + half(1))) * few(fold((dot(few(half2(4)), few(half2(0.5h))) * few(tame(t0.sample(near, (float2(uint2(uint(31), uint(3)) % uint2(4u)) + 0.5f))).z))))));
    } break;
    case 2u: {
        if (any((bool3(false, false, false) || bool3(true, true, true)))) {
        }
    } break;
    case 3u: {
        v4 = int(uint(int((false ? false : true))) - uint((true ? int(true) : popcount(v4))));
        if (bool(ushort(ushort(7) / ushort((ushort(0) & ushort(15)) + ushort(1))) & 1)) {
            if ((ulong(ulong(3) / ulong((ulong(100) & ulong(15)) + ulong(1))) == ulong(ulong(1) / ulong((ulong(0) & ulong(15)) + ulong(1))))) {
                long v12 = long(long(ulong(long(ulong(15) / ulong((ulong(120) & ulong(15)) + ulong(1)))) * ulong(long(ulong(-1) / ulong((ulong(0) & ulong(15)) + ulong(1))))) ^ long(bool(long(31) & 1)));
            } else {
            }
        }
    } break;
    }
    uchar v13 = uchar(uchar(uchar(clz(uchar(120)) / uchar((uchar(uchar(7) / uchar((uchar(2) & uchar(15)) + uchar(1))) & uchar(15)) + uchar(1)))) * uchar(uchar(floor((half(0.125h) + half(-2))) + 16.0h)));
    long v14 = long(uint(floor(fold((v1 * few(v1)))) + 16));
    v3 = fold(fract((v3 + fma(v3, few(v3), v3))));
    half v15 = v2[((true || true) ? uint(uint(tid) * uint(tid)) : tid) % 4u];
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
    h = (h ^ uint(v9)) * 16777619u;
    h = (h ^ uint(v13)) * 16777619u;
    h = (h ^ uint(v14)) * 16777619u; h = (h ^ uint(ulong(v14) >> 32)) * 16777619u;
    h = (h ^ uint(int(rint(v15 * 8)))) * 16777619u;
    out[tid] = h;
}

kernel void drawn_6(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], device atomic_uint *au [[buffer(4)]], device atomic_int *ai [[buffer(5)]], uint tid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]], texture2d<half> t0 [[texture(0)]], texture2d<float> t1 [[texture(1)]], depth2d<float> t2 [[texture(2)]]) {
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    half3 v7; half3 v6 = fold(modf(fold((copysign_(half3(0), half3(0.25h)) + fold(fma(half3(0), few(half3(15)), half3(4))))), v7));
    float4 v8 = fold(min((float4(tame(t2.sample(near, (float2(uint2(uint(100), uint(-1)) % uint2(2u, 1u)) + 0.5f)))) + float4(1)), float4(v1, v1, float(4), v1)));
    v5 = ushort2(ushort2(select(v5, v5, bool2(true, true)) / ushort2((v5.xx & ushort2(15)) + ushort2(1))) / ushort2((ushort2(ushort(120), ushort(15)) & ushort2(15)) + ushort2(1)));
    v3 = float3(tame(t2.sample(near, (float2(uint2(uint2(uint(5), uint(7)) / uint2((uint2(uint(15)) & uint2(15)) + uint2(1))) % uint2(2u, 1u)) + 0.5f), level(0.0f), int2(2, 1))));
    ulong2 a9[3] = { ulong2(ulong(2), ulong(31)), ulong2(ulong2(ulong2(ulong(1))) * ulong2(ulong2(ulong(100)))), ulong2(ulong(120), ulong(15)) };
    atomic_fetch_and_explicit(&au[12u + (uint(lid / uint((tid & uint(15)) + uint(1)))) % 4u], uint(uint(uint(lid) - uint(tid)) / uint((uint(lid / uint((tid & uint(15)) + uint(1))) & uint(15)) + uint(1))), memory_order_relaxed);
    for (uint c10 = 0; c10 < 4u; c10++) {
        for (uint c11 = 0; c11 < 4u; c11++) {
            for (uint c12 = 0; c12 < 4u; c12++) {
            }
            if ((bool(short(15) & 1) || (half(0.25h) >= half(0.25h)))) {
                int v13 = ctz(reverse_bits(int(lid / uint((uint(100) & uint(15)) + uint(1)))));
                keep[tid].q.y = (fmax(float2(2), float2(-1)) - float2(4));
                v5 = ushort2(ushort2(ushort2(ushort2(ushort2(v5) * ushort2(v5))) * ushort2(ushort2(v5 / ushort2((v5 & ushort2(15)) + ushort2(1))))) / ushort2((ushort2(ushort2(ushort2(v5) + ushort2(v5)) / ushort2((ushort2(ushort(2), ushort(120)) & ushort2(15)) + ushort2(1))) & ushort2(15)) + ushort2(1)));
            }
            half4 v15; half4 v14 = fold(modf((half2x4(few(v2), few(half4(3))) * few((half2(15) - half2(-1)))), v15));
        }
        half3 v16 = fold((-((half3(1.5h) - v7)) + (tame(t0.sample(near, (float2(uint2(uint(15)) % uint2(4u)) + 0.5f), int2(1, -1))).zzx - fmin(v7, v6))));
        keep[tid].q.y = sign((float2(-0.5) - float2(-1)));
    }
    uchar3 v17 = uchar3(uchar3(uchar3(uchar3(uchar(2), uchar(0), uchar(100))) + uchar3(uchar3(uchar3(uchar(5), uchar(3), uchar(15)) / uchar3((uchar3(uchar(-1)) & uchar3(15)) + uchar3(1))))) / uchar3((uchar3(uchar3(bool3(true)) / uchar3((uchar3(uchar3(uchar(2)) / uchar3((uchar3(uchar(-1), uchar(15), uchar(5)) & uchar3(15)) + uchar3(1))) & uchar3(15)) + uchar3(1))) & uchar3(15)) + uchar3(1)));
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
    h = (h ^ uint(int(rint(v6.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v6.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v6.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v7.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v7.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v7.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v8.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v8.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v8.z * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v8.w * 8)))) * 16777619u;
    h = (h ^ uint(v17.x)) * 16777619u;
    h = (h ^ uint(v17.y)) * 16777619u;
    h = (h ^ uint(v17.z)) * 16777619u;
    out[tid] = h;
}
