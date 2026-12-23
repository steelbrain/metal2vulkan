// Owned fixture: maths functions the Metal library writes inline (`fdim`, `modf`, `copysign`,
// `refract`, `faceforward`, the classifications), the unpacks of a word, and a 64-bit atomic
// minimum and maximum. Thread `i` reads the four words of `in[i]` and writes sixteen; a NaN result
// is written as one word, whichever NaN it is. Compiled without fast math.
// Written for this repository; no third-party source. Loop-free.
// metal-fast-math: off
#include <metal_stdlib>
using namespace metal;

static uint bits(float x) { return isnan(x) ? 0x7fc00000u : as_type<uint>(x); }
static uint bits(half x) { return isnan(x) ? 0x7e00u : uint(as_type<ushort>(x)); }

kernel void edge_floats(const device uint4 *in [[buffer(0)]],
                        device uint4 *out [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
    float x = as_type<float>(in[i].x), y = as_type<float>(in[i].y);
    float z = as_type<float>(in[i].z);
    float whole;
    float rest = modf(x, whole);
    out[4 * i] = uint4(uint(signbit(z)) | uint(isnormal(z)) << 1 | uint(isfinite(z)) << 2 |
                           uint(isinf(z)) << 3 | uint(isnan(z)) << 4,
                       uint(isordered(x, y)) | uint(isunordered(x, y)) << 1,
                       bits(fdim(x, y)), bits(copysign(x, y)));
    out[4 * i + 1] = uint4(bits(rest), bits(whole), bits(trunc(x)), bits(rint(x)));
    out[4 * i + 2] = uint4(bits(round(x)), bits(floor(x)), bits(ceil(x)), bits(sign(x)));
    float3 normal = float3(1.0f, -2.0f, 0.0f);
    float3 faced = faceforward(normal, float3(x, 0.0f, 0.0f), float3(y, 0.0f, 0.0f));
    out[4 * i + 3] = uint4(bits(faced.x), bits(faced.y), bits(fdim(y, x)), bits(copysign(y, x)));
}

kernel void edge_halves(const device uint4 *in [[buffer(0)]],
                        device uint4 *out [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
    half x = as_type<half>(ushort(in[i].x)), y = as_type<half>(ushort(in[i].y));
    half z = as_type<half>(ushort(in[i].z));
    half whole;
    half rest = modf(x, whole);
    out[4 * i] = uint4(uint(signbit(z)) | uint(isnormal(z)) << 1 | uint(isfinite(z)) << 2 |
                           uint(isinf(z)) << 3 | uint(isnan(z)) << 4,
                       uint(isordered(x, y)) | uint(isunordered(x, y)) << 1,
                       bits(fdim(x, y)), bits(copysign(x, y)));
    out[4 * i + 1] = uint4(bits(rest), bits(whole), bits(trunc(x)), bits(rint(x)));
    out[4 * i + 2] = uint4(bits(round(x)), bits(floor(x)), bits(ceil(x)), bits(sign(x)));
    half3 normal = half3(1.0h, -2.0h, 0.0h);
    half3 faced = faceforward(normal, half3(x, 0.0h, 0.0h), half3(y, 0.0h, 0.0h));
    out[4 * i + 3] = uint4(bits(faced.x), bits(faced.y), bits(fdim(y, x)), bits(copysign(y, x)));
}

// The incident direction is `in[i].xy`, the normal +y, and the ratio of the two media `in[i].z`.
kernel void edge_refractions(const device uint4 *in [[buffer(0)]],
                             device uint4 *out [[buffer(1)]],
                             uint i [[thread_position_in_grid]]) {
    float2 incident = as_type<float2>(in[i].xy);
    float ratio = as_type<float>(in[i].z);
    float3 bent = refract(float3(incident, 0.0f), float3(0.0f, 1.0f, 0.0f), ratio);
    float3 back = reflect(float3(incident, 0.0f), float3(0.0f, 1.0f, 0.0f));
    half3 narrow = refract(half3(half2(incident), 0.0h), half3(0.0h, 1.0h, 0.0h), half(ratio));
    out[4 * i] = uint4(bits(bent.x), bits(bent.y), bits(bent.z), bits(back.x));
    out[4 * i + 1] = uint4(bits(back.y), bits(narrow.x), bits(narrow.y), bits(narrow.z));
    out[4 * i + 2] = uint4(0u);
    out[4 * i + 3] = uint4(0u);
}

kernel void edge_unpacks(const device uint4 *in [[buffer(0)]],
                         device uint4 *out [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
    uint word = in[i].x;
    float2 snorm16 = unpack_snorm2x16_to_float(word);
    float2 unorm16 = unpack_unorm2x16_to_float(word);
    float4 snorm8 = unpack_snorm4x8_to_float(word);
    float4 unorm8 = unpack_unorm4x8_to_float(word);
    float3 unorm565 = unpack_unorm565_to_float(ushort(word));
    out[4 * i] = uint4(as_type<uint2>(snorm16), as_type<uint2>(unorm16));
    out[4 * i + 1] = as_type<uint4>(snorm8);
    out[4 * i + 2] = as_type<uint4>(unorm8);
    out[4 * i + 3] = uint4(as_type<uint3>(unorm565), 0u);
}

// Thread `i` folds its 64-bit word `in[i].xy` into one of four pairs of `out`, chosen by `i % 4`: a
// minimum and a maximum.
kernel void edge_wide_extremes(const device uint4 *in [[buffer(0)]],
                               device atomic_ulong *out [[buffer(1)]],
                               uint i [[thread_position_in_grid]]) {
    ulong word = as_type<ulong>(in[i].xy);
    atomic_min_explicit(&out[2 * (i % 4)], word, memory_order_relaxed);
    atomic_max_explicit(&out[2 * (i % 4) + 1], word, memory_order_relaxed);
}
