// metal-std: metal4.1
// metal-macos-min: 27.0
// Owned fixture: `frexp` of `float` as Metal 4.1 compiles it, a call of `air.frexp`, which keeps a
// denormal's mantissa and exponent. Each thread reads one input word, a `float`'s bits, and writes
// four: the scalar form's mantissa bits and exponent, and lane 3's of a vector beside other lanes'
// constants. Written for this repository; no third-party source. Loop-free.
#include <metal_stdlib>
using namespace metal;

kernel void frexp_float(device const uint *a [[buffer(0)]],
                        device uint4 *o [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
    float x = as_type<float>(a[i]);
    int e;
    float m = frexp(x, e);
    int4 e4;
    float4 m4 = frexp(float4(0.25f, x, -7.0f, x), e4);
    o[i] = uint4(as_type<uint>(m), uint(e), as_type<uint>(m4.w), uint(e4.w));
}
