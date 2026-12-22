// metal-std: metal4.1
// metal-macos-min: 27.0
// Owned fixture: `ilogb` as Metal 4.1 compiles it, a call of `air.ilogb` that takes the value
// alone. Each thread reads one input word and writes four: the scalar forms, and lane 1 of a
// vector beside other lanes' constants. Written for this repository; no third-party source.
// Loop-free.
#include <metal_stdlib>
using namespace metal;

// Input word `i` is a `float`'s bits. Output words 4i to 4i + 3: ilogb(x), precise::ilogb(x),
// fast::ilogb(x), and ilogb(float3(0.25, x, -7)).y.
kernel void ilogb_float(device const uint *a [[buffer(0)]],
                        device uint4 *o [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
    float x = as_type<float>(a[i]);
    o[i] = uint4(ilogb(x), precise::ilogb(x), fast::ilogb(x), ilogb(float3(0.25f, x, -7.0f)).y);
}

// The same for `half`: input word `i`'s low 16 bits are a `half`'s, and the third word is
// ilogb(half2(-7, x)).y, as `half` has one scalar form.
kernel void ilogb_half(device const uint *a [[buffer(0)]],
                       device uint4 *o [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
    half x = as_type<half>(ushort(a[i]));
    o[i] = uint4(ilogb(x), ilogb(half4(0.25h, x, -7.0h, x)).w, ilogb(half2(-7.0h, x)).y,
                 ilogb(half3(0.25h, x, -7.0h)).y);
}
