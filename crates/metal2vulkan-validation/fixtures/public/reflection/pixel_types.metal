// Owned fixture: buffers of Metal's sixteen packed pixel types, whose reflection Metal answers: one behind
// a pointer of each type, one of a structure that holds each, an argument buffer of values, of a pointer
// and of arrays of them, and threadgroup memory. Written for this repository; no third-party source.
// Loop-free.
#include <metal_stdlib>
using namespace metal;

struct EachPixelType {
    r8unorm<float> r8unorm_float;
    r8snorm<half> r8snorm_half;
    r16unorm<float> r16unorm_float;
    r16snorm<float> r16snorm_float;
    rg8unorm<half2> rg8unorm_half2;
    rg8snorm<float2> rg8snorm_float2;
    rg16unorm<float2> rg16unorm_float2;
    rg16snorm<float2> rg16snorm_float2;
    rgba8unorm<half4> rgba8unorm_half4;
    srgba8unorm<float4> srgba8unorm_float4;
    rgba8snorm<float4> rgba8snorm_float4;
    rgba16unorm<float4> rgba16unorm_float4;
    rgba16snorm<float4> rgba16snorm_float4;
    rgb10a2<half4> rgb10a2_half4;
    rg11b10f<float3> rg11b10f_float3;
    rgb9e5<half3> rgb9e5_half3;
    rgba8unorm<float4> four[4];
    array<rg11b10f<half3>, 3> three;
};

struct PixelArguments {
    device EachPixelType *all [[id(0)]];
    device rgba8unorm<float4> *colours [[id(1)]];
    constant rgb9e5<float3> *lights [[id(2)]];
    rg16snorm<float2> normal [[id(3)]];
    srgba8unorm<half4> tint [[id(4)]];
    array<device rgb10a2<float4> *, 2> pair [[id(5)]];
    texture2d<float> map [[id(7)]];
};

kernel void reflection_pixel_buffers(device r8unorm<float> *r8unorm_float [[buffer(0)]],
                                     device r8snorm<half> *r8snorm_half [[buffer(1)]],
                                     device r16unorm<float> *r16unorm_float [[buffer(2)]],
                                     device r16snorm<float> *r16snorm_float [[buffer(3)]],
                                     device rg8unorm<half2> *rg8unorm_half2 [[buffer(4)]],
                                     device rg8snorm<float2> *rg8snorm_float2 [[buffer(5)]],
                                     device rg16unorm<float2> *rg16unorm_float2 [[buffer(6)]],
                                     device rg16snorm<float2> *rg16snorm_float2 [[buffer(7)]],
                                     device rgba8unorm<half4> *rgba8unorm_half4 [[buffer(8)]],
                                     device srgba8unorm<float4> *srgba8unorm_float4 [[buffer(9)]],
                                     device rgba8snorm<float4> *rgba8snorm_float4 [[buffer(10)]],
                                     device rgba16unorm<float4> *rgba16unorm_float4 [[buffer(11)]],
                                     device rgba16snorm<float4> *rgba16snorm_float4 [[buffer(12)]],
                                     device rgb10a2<half4> *rgb10a2_half4 [[buffer(13)]],
                                     device rg11b10f<float3> *rg11b10f_float3 [[buffer(14)]],
                                     device rgb9e5<half3> *rgb9e5_half3 [[buffer(15)]],
                                     device float4 *out [[buffer(16)]],
                                     uint i [[thread_position_in_grid]]) {
    float4 sum = 0;
    sum += float4(float(float(r8unorm_float[i])));
    sum += float4(float(half(r8snorm_half[i])));
    sum += float4(float(float(r16unorm_float[i])));
    sum += float4(float(half(r16snorm_float[i])));
    sum += float2(half2(rg8unorm_half2[i])).xyxy;
    sum += float2(float2(rg8snorm_float2[i])).xyxy;
    sum += float2(float2(rg16unorm_float2[i])).xyxy;
    sum += float2(float2(rg16snorm_float2[i])).xyxy;
    sum += float4(half4(rgba8unorm_half4[i]));
    sum += float4(float4(srgba8unorm_float4[i]));
    sum += float4(float4(rgba8snorm_float4[i]));
    sum += float4(float4(rgba16unorm_float4[i]));
    sum += float4(float4(rgba16snorm_float4[i]));
    sum += float4(half4(rgb10a2_half4[i]));
    sum += float3(float3(rg11b10f_float3[i])).xyzx;
    sum += float3(half3(rgb9e5_half3[i])).xyzx;
    out[i] = sum;
}

kernel void reflection_pixel_members(device EachPixelType *all [[buffer(0)]],
                                     constant EachPixelType &one [[buffer(1)]],
                                     uint i [[thread_position_in_grid]]) {
    all[i].rgba8unorm_half4 = half4(one.rgba8unorm_half4) + half4(float4(one.four[i & 3]));
    all[i].rgb9e5_half3 = half3(one.three[i % 3]);
}

kernel void reflection_pixel_arguments(constant PixelArguments &args [[buffer(0)]],
                                       uint i [[thread_position_in_grid]]) {
    args.colours[i] = float4(args.pair[i & 1][i]) + float3(args.lights[i]).xyzx;
    args.all[i].rg16snorm_float2 = float2(args.normal) + float2(half4(args.tint).xy);
    args.pair[0][i] = args.map.read(uint2(i, 0));
}

kernel void reflection_pixel_threadgroup(threadgroup rgba8unorm<half4> *cells [[threadgroup(0)]],
                                         threadgroup EachPixelType *all [[threadgroup(1)]],
                                         device float4 *out [[buffer(0)]],
                                         uint i [[thread_position_in_threadgroup]]) {
    cells[i] = half4(0.5h);
    all[i].rg11b10f_float3 = float3(1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[i] = float4(half4(cells[i ^ 1])) + float3(all[i ^ 1].rg11b10f_float3).xyzx;
}
