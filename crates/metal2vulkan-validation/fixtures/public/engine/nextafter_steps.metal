// metal-std: metal3.1
// metal-macos-min: 14.0
// Owned fixture: `nextafter` of `float` and `half`, scalars and vectors. Thread `i` reads the bits
// of a pair and writes the answers' bits: the scalar's, then a vector's lane that holds the pair
// in one order and a lane that holds it in the other. Written for this repository; no third-party
// source. Loop-free.
#include <metal_stdlib>
using namespace metal;

kernel void nextafter_float(device const uint2 *a [[buffer(0)]],
                            device uint3 *o [[buffer(1)]],
                            uint i [[thread_position_in_grid]]) {
    float x = as_type<float>(a[i].x), y = as_type<float>(a[i].y);
    float4 v = nextafter(float4(1.0f, x, y, -2.0f), float4(2.0f, y, x, -1.0f));
    o[i] = uint3(as_type<uint>(nextafter(x, y)), as_type<uint>(v.y), as_type<uint>(v.z));
}

kernel void nextafter_half(device const uint2 *a [[buffer(0)]],
                           device uint3 *o [[buffer(1)]],
                           uint i [[thread_position_in_grid]]) {
    half x = as_type<half>(ushort(a[i].x)), y = as_type<half>(ushort(a[i].y));
    half3 v = nextafter(half3(1.0h, x, y), half3(2.0h, y, x));
    o[i] = uint3(as_type<ushort>(nextafter(x, y)), as_type<ushort>(v.y), as_type<ushort>(v.z));
}
