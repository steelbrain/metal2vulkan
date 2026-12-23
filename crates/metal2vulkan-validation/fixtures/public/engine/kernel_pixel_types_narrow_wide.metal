// Owned fixture (written for this repository): the pixel data types of 8, 16 and 64 bits in
// device memory, whose loads and stores are `air.unpack` and `air.pack` of `unorm1x8`, `unorm2x8`,
// `unorm1x16` and `unorm4x16` and of their `snorm` forms. Thread i loads the pixels of source[i],
// writes their values (r8, rg8 and r16 in `first`, rgba16 in `second`), and stores its four values
// as a pixel of each type in out[i]. The rg8 pixel of a source and of a row lies at an odd address.
// Loop-free.
// metal-std: macos-metal2.3
#include <metal_stdlib>
using namespace metal;

template <typename R8, typename RG8, typename R16, typename RGBA16>
struct Source {
    R8 r8;
    RG8 rg8;
    R16 r16;
    RGBA16 rgba16;
    float4 values;
};

template <typename R8, typename RG8, typename R16, typename RGBA16>
struct Row {
    float4 first;
    float4 second;
    R8 r8;
    RG8 rg8;
    R16 r16;
    RGBA16 rgba16;
};

template <typename S, typename O>
static void load_and_store(device const S &source, device O &out)
{
    const half r8 = source.r8;
    const half2 rg8 = source.rg8;
    const float r16 = source.r16;
    out.first = float4(float(r8), float2(rg8), r16);
    out.second = source.rgba16;
    const float4 v = source.values;
    out.r8 = half(v.x);
    out.rg8 = half2(v.yz);
    out.r16 = v.w;
    out.rgba16 = v.wzyx;
}

using UnormSource = Source<r8unorm<half>, rg8unorm<half2>, r16unorm<float>, rgba16unorm<float4>>;
using UnormRow = Row<r8unorm<half>, rg8unorm<half2>, r16unorm<float>, rgba16unorm<float4>>;
using SnormSource = Source<r8snorm<half>, rg8snorm<half2>, r16snorm<float>, rgba16snorm<float4>>;
using SnormRow = Row<r8snorm<half>, rg8snorm<half2>, r16snorm<float>, rgba16snorm<float4>>;

kernel void pixel_types_unorm(device const UnormSource *source [[buffer(0)]],
                              device UnormRow *out [[buffer(1)]],
                              uint i [[thread_position_in_grid]])
{
    load_and_store(source[i], out[i]);
}

kernel void pixel_types_snorm(device const SnormSource *source [[buffer(0)]],
                              device SnormRow *out [[buffer(1)]],
                              uint i [[thread_position_in_grid]])
{
    load_and_store(source[i], out[i]);
}
