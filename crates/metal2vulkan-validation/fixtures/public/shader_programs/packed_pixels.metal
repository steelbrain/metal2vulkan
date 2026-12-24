// Owned fixture: stores to a buffer's packed float pixels, and OpenCL C's multiply-add. Read by the
// conformance suite's `shader_programs` family. Written for this repository.
// air-rename: _Z8mad_oncefff air.mad.f32
// air-rename: _Z8mad_onceDv3_fS_S_ air.mad.v3f32
// air-rename: _Z8mad_onceDv4_fS_S_ air.mad.v4f32
// air-rename: _Z8mad_onceDhDhDh air.mad.f16
// air-rename: _Z8mad_onceDv3_DhS_S_ air.mad.v3f16
// air-rename: _Z8mad_onceDv4_DhS_S_ air.mad.v4f16
#include <metal_stdlib>
using namespace metal;

kernel void pp_rg11b10f(device const float4 *in [[buffer(0)]],
                        device rg11b10f<float3> *out [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
    out[i] = in[i].xyz;
}

kernel void pp_rg11b10f_half(device const float4 *in [[buffer(0)]],
                             device rg11b10f<half3> *out [[buffer(1)]],
                             uint i [[thread_position_in_grid]]) {
    out[i] = half3(in[i].xyz);
}

kernel void pp_rgb9e5(device const float4 *in [[buffer(0)]],
                      device rgb9e5<float3> *out [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    out[i] = in[i].xyz;
}

kernel void pp_rgb9e5_half(device const float4 *in [[buffer(0)]],
                           device rgb9e5<half3> *out [[buffer(1)]],
                           uint i [[thread_position_in_grid]]) {
    out[i] = half3(in[i].xyz);
}

float mad_once(float a, float b, float c);
float3 mad_once(float3 a, float3 b, float3 c);
float4 mad_once(float4 a, float4 b, float4 c);
half mad_once(half a, half b, half c);
half3 mad_once(half3 a, half3 b, half3 c);
half4 mad_once(half4 a, half4 b, half4 c);

// Each width of the multiply-add, over the same three numbers.
kernel void pp_mad(device const float4 *in [[buffer(0)]], device uint *out [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
    float a = in[i].x, b = in[i].y, c = in[i].z;
    float3 v3 = mad_once(float3(a, 1.0f, b), float3(b, a, 1.0f), float3(c));
    float4 v4 = mad_once(float4(a, b, c, a), float4(b, c, a, a), float4(c, a, b, -c));
    half ha = half(a), hb = half(b), hc = half(c);
    half3 h3 = mad_once(half3(ha, hb, hc), half3(hb, hc, ha), half3(hc, ha, hb));
    half4 h4 = mad_once(half4(ha, hb, hc, ha), half4(hb, hc, ha, ha), half4(hc, ha, hb, -hc));
    out[i * 8] = as_type<uint>(mad_once(a, b, c));
    out[i * 8 + 1] = as_type<uint>(v3.x);
    out[i * 8 + 2] = as_type<uint>(v3.z);
    out[i * 8 + 3] = as_type<uint>(v4.y);
    out[i * 8 + 4] = as_type<uint>(v4.w);
    out[i * 8 + 5] = as_type<ushort>(mad_once(ha, hb, hc));
    out[i * 8 + 6] = as_type<uint>(ushort2(as_type<ushort3>(h3).xz));
    out[i * 8 + 7] = as_type<uint>(ushort2(as_type<ushort4>(h4).yw));
}
