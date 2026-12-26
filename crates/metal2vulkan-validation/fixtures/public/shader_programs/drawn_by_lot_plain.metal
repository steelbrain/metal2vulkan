// Owned fixture: kernels drawn by lot from the statements, operators and library functions of MSL over
// each scalar and vector type, structures, tables, threadgroup memory, atomics and textures, built
// without optimization.
// Every float is a multiple of 1/8 below 16 and each step exact in its type, every index and shift is
// kept in range and no divisor is zero, so any two right compilations agree in each bit. Written for
// this repository; no third-party source.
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
template <typename T> static void turn(thread T &x, T y) { T z = x; x = y; if (all(z == x)) x = z; }
template <typename T> __attribute__((noinline)) static void pass(thread T &x, T y) { x = max(x, y); }

kernel void drawn_0(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], device atomic_uint *au [[buffer(4)]], device atomic_int *ai [[buffer(5)]], uint tid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]], depth2d<float> t2 [[texture(2)]]) {
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    short2 v6 = short2(as_type<ushort2>(abs(half2(half(15), half(-2)))) / ushort2((ushort2(int2(uint2(int2(int(31))) + uint2(int2(int(-1), int(100))))) & ushort2(15)) + ushort2(1)));
    v5 = select(v5, select(as_type<ushort2>(abs(half2(0.25h))), ushort2(v5 / ushort2((v5 & ushort2(15)) + ushort2(1))), (bool2(false, true) && bool2(false, false))), bool2(true, true));
    int v7 = int(floor(half(15)));
    pass(v1, float(tame(t2.sample(near, (float2(uint2(uint(15), uint(1)) % uint2(2u, 1u)) + 0.5f), level(0.0f)))));
    for (uint c8 = 0; c8 < 3u; c8++) {
        ushort3 a9[3] = { ushort3(ushort3(ushort(2), ushort(3), ushort(0)) / ushort3((ushort3(ushort(100), ushort(0), ushort(120)) & ushort3(15)) + ushort3(1))), ushort3(ushort3(ushort(-1)) >> (ushort3(ushort(3), ushort(-1), ushort(15)) & ushort3(15))), ushort3(ushort(-1)) };
        if ((uchar(0) <= uchar(3))) break;
    }
    half3 v10 = fold((round(half3(bool3(false))) * few(v2.xyy)));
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
    h = (h ^ uint(v7)) * 16777619u;
    h = (h ^ uint(int(rint(v10.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v10.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v10.z * 8)))) * 16777619u;
    out[tid] = h;
}

kernel void drawn_1(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], device atomic_uint *au [[buffer(4)]], device atomic_int *ai [[buffer(5)]], uint tid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]], texture2d<float> t1 [[texture(1)]]) {
    threadgroup ulong4 tg0[16];
    threadgroup uchar tg1[16];
    tg0[lid] = ulong4(lid % 8u);
    tg1[lid] = uchar(lid % 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    long4 v6 = long4(ulong4(select(ulong4(ulong(3), ulong(31), ulong(2), ulong(15)), ulong4(ulong(2), ulong(7), ulong(5), ulong(3)), bool4(true, false, true, true)) / ulong4((min(ulong4(ulong(1), ulong(-1), ulong(15), ulong(-1)), ulong4(ulong(7), ulong(7), ulong(31), ulong(100))) & ulong4(15)) + ulong4(1))) / ulong4((ulong4(uchar4(uchar4(uchar(2)) / uchar4((uchar4(uchar(-1), uchar(31), uchar(-1), uchar(-1)) & uchar4(15)) + uchar4(1)))) & ulong4(15)) + ulong4(1)));
    ushort v7 = (((char(15) >= char(2)) && bool(ulong(15) & 1)) ? ushort(floor(float(half(0.25h))) + 16) : ushort(ushort((false ? ushort(0) : ushort(-1))) - ushort(ushort(ushort(ushort(0)) + ushort(ushort(100))))));
    float v8 = float(ulong(ulong(100) >> (ulong(true) & ulong(63))) & ulong(15));
    for (uint c9 = 0; c9 < 4u; c9++) {
        long v10 = reverse_bits(clz(long(ulong(1) / ulong((ulong(-1) & ulong(15)) + ulong(1)))));
        pass(v3, cross(few(v3), few(float3(1))));
        half2 a11[5] = { fmin(half2(0.125h), half2(1)), fold(ldexp(half2(2), int2(0))), fold(ldexp(half2(-1), int2(1))), rint(half2(3)), fold((half2(-7.5h) + half2(1))) };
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
    h = (h ^ uint(v6.x)) * 16777619u; h = (h ^ uint(ulong(v6.x) >> 32)) * 16777619u;
    h = (h ^ uint(v6.y)) * 16777619u; h = (h ^ uint(ulong(v6.y) >> 32)) * 16777619u;
    h = (h ^ uint(v6.z)) * 16777619u; h = (h ^ uint(ulong(v6.z) >> 32)) * 16777619u;
    h = (h ^ uint(v6.w)) * 16777619u; h = (h ^ uint(ulong(v6.w) >> 32)) * 16777619u;
    h = (h ^ uint(v7)) * 16777619u;
    h = (h ^ uint(int(rint(v8 * 8)))) * 16777619u;
    out[tid] = h;
}

kernel void drawn_2(device const float *words [[buffer(0)]], device const Rec *in [[buffer(1)]], device Rec *keep [[buffer(2)]], device uint *out [[buffer(3)]], device atomic_uint *au [[buffer(4)]], device atomic_int *ai [[buffer(5)]], uint tid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]], texture2d<half> t0 [[texture(0)]]) {
    threadgroup float tg0[16];
    tg0[lid] = float(lid % 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v1 = tame(float(words[(tid + 1u) % 64u]));
    half4 v2 = tame(half4(words[(tid + 2u) % 64u]));
    float3 v3 = tame(float3(words[(tid + 3u) % 64u]));
    int v4 = int(uint(tid * 4u + 77u));
    ushort2 v5 = ushort2(uint(tid * 5u + 77u));
    switch ((tid) % 4u) {
    case 0u: {
        atomic_fetch_or_explicit(&ai[16u + (uint(tid / uint((uint(1) & uint(15)) + uint(1)))) % 4u], int(int(uint(v4) + uint(v4)) >> (int(v4 >> (v4 & int(31))) & int(31))), memory_order_relaxed);
        for (uint c6 = 0; c6 < 5u; c6++) {
            half3 v8; half3 v7 = fold(modf(fold(ldexp(fold((half3(3) * few(half3(15)))), int3(1))), v8));
            if (bool(ushort(ushort(120) / ushort((ushort(7) & ushort(15)) + ushort(1))) & 1)) {
                atomic_fetch_or_explicit(&au[16u + (uint(lid / uint((lid & uint(15)) + uint(1)))) % 4u], uint(uint(lid / uint((tid & uint(15)) + uint(1))) | uint(uint(100) / uint((tid & uint(15)) + uint(1)))), memory_order_relaxed);
                keep[tid].u = ulong(ulong(ulong(ulong(-1)) - ulong(ulong(5))) / ulong((ulong(ulong(0) / ulong((ulong(3) & ulong(15)) + ulong(1))) & ulong(15)) + ulong(1)));
                v3 = fold((sign(step(v3, v3)) * few(fold(max(float3(v8), (v3 + float3(1)))))));
            } else {
                v7.zyx = sign(tame(t0.sample(near, (float2(uint2(uint(2)) % uint2(4u)) + 0.5f), level(0.0f))).zzz);
                half v9 = fold(fma(fold((clamp(half(4), half(-1.5), half(7.25)) + half(1))), few(dot(few(v7), few(fold(mix(v7, v8, half3(0.25)))))), fold(((half(0) + half(0.5h)) / half(2)))));
            }
        }
        v3 = fold((v3 - (float3x3(few(v3), few(v3), few(v3)) * float3(bool3(true, true, false)))));
    } break;
    case 1u: {
        keep[tid].m[2] = fold(fma(float4(15), few(float4(v1, v1, v1, v1)), select(float4(3), float4(4), bool4(false))));
        short4 v10 = short4(ushort4(ushort4(ushort4(ushort(120), ushort(15), ushort(100), ushort(7)) / ushort4((ushort4(ushort(-1)) & ushort4(15)) + ushort4(1))) / ushort4((ushort4(ushort4(ushort(5)) / ushort4((ushort4(ushort(-1)) & ushort4(15)) + ushort4(1))) & ushort4(15)) + ushort4(1))));
        keep[tid].u = ulong(floor(fold((float(4) / 2))) + 16);
        uint v11 = uint(uint(tid / uint((uint(tid & uint(7)) & uint(15)) + uint(1))) / uint((uint(uint(uint(tid) * uint(tid)) / uint((uint(lid | lid) & uint(15)) + uint(1))) & uint(15)) + uint(1)));
    }
    case 3u: {
        v5 = ushort2(as_type<ushort2>(abs(half2(half(-1), half(1)))) ^ clz(ushort2(v5 / ushort2((v5 & ushort2(15)) + ushort2(1)))));
    } break;
    }
    int4 v12 = (int4(in[(uint(tid / uint((lid & uint(15)) + uint(1)))) % 16u].g));
    if ((int(false) >= int(lid / uint((lid & uint(15)) + uint(1))))) {
        ulong2 v13 = ulong2(ulong2(ulong(-1), ulong(5)) ^ ulong2(ulong(120), ulong(3)));
        switch ((uint(uint(tid / uint((lid & uint(15)) + uint(1))) / uint(((true ? lid : uint(100)) & uint(15)) + uint(1)))) % 4u) {
        case 2u: {
            int2 a14[6] = { v12.yy, int2(uint2(uint(120), uint(31)) / uint2((uint2(uint(2), uint(7)) & uint2(15)) + uint2(1))), int2(int(0), int(-1)), int2(uint2(int2(int(7))) - uint2(int2(int(31)))), ctz(int2(int(5))), int2(uint2(uint(15)) / uint2((uint2(uint(1), uint(120)) & uint2(15)) + uint2(1))) };
            switch ((uint(floor(half(0)) + 16.0h)) % 4u) {
            case 2u: {
            } break;
            case 1u: {
                ushort2 v15 = ushort2(ushort2(ushort2(ushort2(v5 / ushort2((ushort2(ushort(5), ushort(1)) & ushort2(15)) + ushort2(1))) / ushort2((ushort2(v5 / ushort2((v5 & ushort2(15)) + ushort2(1))) & ushort2(15)) + ushort2(1)))) - ushort2(select(ushort2(v5 / ushort2((v5 & ushort2(15)) + ushort2(1))), ushort2(v5 / ushort2((ushort2(ushort(3)) & ushort2(15)) + ushort2(1))), select(bool2(true), bool2(false, true), bool2(true)))));
            } break;
            case 3u: {
                v5[(uint(uint(1) / uint((uint(100) & uint(15)) + uint(1)))) % 2u] = ushort(ushort(ushort(ushort(ushort(1)) - ushort(ushort(-1)))) - ushort(ushort(ushort(100) / ushort((ushort(0) & ushort(15)) + ushort(1)))));
                v2 = fold((fold(((v2 + half4(2)) + tame(t0.read(uint2(uint(3), uint(3)) % uint2(4u))).wzwy)) + half4(1)));
            } break;
            }
        } break;
        case 0u: {
            v2 = fold(fma(fract(half4(char4(char(3), char(5), char(2), char(2)) & char4(15))), few(v2), half4(half(0.125h), half(-7.5h), half(4), half(0.125h))));
            uint2 v16 = uint2(uint2(uint2(uint2(uint2(uint(100), uint(5)) / uint2((uint2(uint(3), uint(100)) & uint2(15)) + uint2(1)))) - uint2(select(uint2(uint(1)), uint2(uint(-1), uint(-1)), bool2(false, false)))) / uint2((uint2(uint2(uint2(uint2(uint(15), uint(0)) / uint2((uint2(uint(100)) & uint2(15)) + uint2(1)))) - uint2(max(uint2(uint(31), uint(3)), uint2(uint(-1), uint(120))))) & uint2(15)) + uint2(1)));
            v13[(uint(uint(tid) + uint(tid))) % 2u] = ulong(floor(float(3)) + 16);
        }
        case 1u: {
            v13.xy = ulong2(select(ulong2(ulong(0)), v13, bool2(true, false)) / ulong2((max(v13, v13) & ulong2(15)) + ulong2(1)));
            pass(v4, (false ? v4 : v4));
            keep[tid].m[2] = fold((fract(float4(0.25)) * few(min(float4(-2), float4(1.5)))));
        } break;
        }
        int4 v17 = int4(uint4(floor((float4(1) - float4(2))) + 16) / uint4((uint4(lid, uint(-1), uint(0), uint(5)) & uint4(15)) + uint4(1)));
        switch ((lid) % 4u) {
        case 0u: {
            uchar a18[3] = { uchar(uchar(-1) >> (uchar(31) & uchar(7))), uchar(v4), uchar(uchar(uchar(7)) * uchar(uchar(31))) };
            for (uint c19 = 0; c19 < 2u; c19++) {
            }
        }
        case 2u: {
            pass(v2, half4(float4(3)));
            switch ((tid) % 4u) {
            case 3u: {
                v3 = (float3x3(few(v3), few(fold((v3 + float3(1)))), few(fold(mix(v3, v3, float3(0.25))))) * few(v3.zyz));
            } break;
            case 0u: {
                v12[(uint(lid / uint((lid & uint(15)) + uint(1)))) % 4u] = int(uint(tid / uint((uint(31) & uint(15)) + uint(1))) / uint((uint(uint(tid) - uint(lid)) & uint(15)) + uint(1)));
                char v20 = char(uchar(uchar(max(uchar(31), uchar(3))) + uchar(uchar(uchar(1) / uchar((uchar(0) & uchar(15)) + uchar(1))))) / uchar((uchar(uchar(uchar(5) / uchar((uchar(120) & uchar(15)) + uchar(1))) / uchar((uchar(uchar(15) / uchar((uchar(3) & uchar(15)) + uchar(1))) & uchar(15)) + uchar(1))) & uchar(15)) + uchar(1)));
            } break;
            case 1u: {
                uint3 v21 = min(max(uint3(uint(0), tid, uint(5)), uint3(tid, lid, uint(1))), uint3(uint3(short3(short(-1), short(31), short(100))) / uint3((uint3(uint3(uint(5)) / uint3((uint3(uint(-1), uint(5), uint(-1)) & uint3(15)) + uint3(1))) & uint3(15)) + uint3(1))));
            } break;
            }
            int2 v22 = int2(int(1));
            v2.wxzy = half4(half(0.25h), half(-2), half(-1), half(-7.5h));
        }
        case 1u: {
            if (false) {
                v17 = int4((short4(ushort4(ushort(-1)) / ushort4((ushort4(ushort(15), ushort(1), ushort(15), ushort(3)) & ushort4(15)) + ushort4(1))) < short4(ushort4(ushort(-1), ushort(-1), ushort(100), ushort(3)) / ushort4((ushort4(ushort(-1)) & ushort4(15)) + ushort4(1)))));
                short3 v23 = (short3(in[(uint(tid / uint((tid & uint(15)) + uint(1)))) % 16u].r));
            }
            int2 v25; float2 v24 = fold(frexp((abs(fract(float2(v1, v1))) + float2(1)), v25));
            v4 = v4;
            if ((fmin(half(0.5h), half(-7.5h)) == tame(t0.read(uint2(uint(100), uint(-1)) % uint2(4u))).w)) {
                keep[tid].q.y = fold((fold((v24 - v24)) + float2(1)));
            } else {
                turn(v12, max(v17, v17));
                v24.y = fold((v1 - v1));
            }
        } break;
        }
    } else {
        v1 = fold(trunc((all(bool2(false, false)) ? (v1 + float(1)) : float(true))));
    }
    half3 v26 = min(half3(half(0), half(15), half(0.125h)), fold((v2.yxw / half3(4))));
    uint2 v27 = uint2(uint(lid / uint((tid & uint(15)) + uint(1))), reverse_bits(lid));
    for (uint c28 = 0; c28 < 4u; c28++) {
        v5 = v5;
        v26 = fold((fold((fold((v26 + v26)) * few(fold((v26 + v26))))) - fold((fold(rint(v26)) * few(max(v26, v26))))));
        half v29 = saturate(floor(tame(t0.sample(near, (float2(v27 % uint2(4u)) + 0.5f), int2(1, 0))).x));
        int4 v31; float4 v30 = fold(frexp((abs(fold((fold(ldexp(float4(0.5), int4(1))) + float4(1)))) + float4(1)), v31));
    }
    uchar v32 = uchar(uchar(floor(float(true)) + 16) / uchar((min(max(uchar(-1), uchar(5)), uchar(1)) & uchar(15)) + uchar(1)));
    short v33 = short(ushort(ushort(ushort(ushort(-1) | ushort(5))) * ushort(ushort(ushort(-1)))) / ushort((ushort(as_type<ushort>(abs(half(7))) | ushort(ushort(3) / ushort((ushort(-1) & ushort(15)) + ushort(1)))) & ushort(15)) + ushort(1)));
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
    h = (h ^ uint(v12.x)) * 16777619u;
    h = (h ^ uint(v12.y)) * 16777619u;
    h = (h ^ uint(v12.z)) * 16777619u;
    h = (h ^ uint(v12.w)) * 16777619u;
    h = (h ^ uint(int(rint(v26.x * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v26.y * 8)))) * 16777619u;
    h = (h ^ uint(int(rint(v26.z * 8)))) * 16777619u;
    h = (h ^ uint(v27.x)) * 16777619u;
    h = (h ^ uint(v27.y)) * 16777619u;
    h = (h ^ uint(v32)) * 16777619u;
    h = (h ^ uint(v33)) * 16777619u;
    out[tid] = h;
}
