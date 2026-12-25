// The sign of a zero that a program's own arithmetic makes, as bits, compiled without fast math:
// thread t writes, of x = in[t], the bits of [0] 0 - x, [1] -x, [2] x * 0 and [3] x + 0. Where x is
// +0 the first is +0 and the second -0; where x is -0 the first is +0, the second +0 and the last
// +0; where x is below 0 the third is -0. A device that computes 0 - x as -x, or x + 0 as x, or
// x * 0 as 0, answers another word.
// metal-fast-math: off
#include <metal_stdlib>
using namespace metal;

kernel void zero_signs(device uint4 *out [[buffer(0)]],
                       device const float *in [[buffer(1)]],
                       uint t [[thread_position_in_grid]]) {
    float x = in[t];
    out[t] = as_type<uint4>(float4(0.0f - x, -x, x * 0.0f, x + 0.0f));
}

// The same signs where another operation takes the zero at once: thread t writes, of x = in[t],
// y = by[t] and z = in[0], which holds +0, the bits of [0] (0 - x) * y, [1] (0 - x) / y,
// [2] (x + 0) * y and [3] z - x. Where x is a zero of either sign the first two and the last hold
// the +0 of the subtraction, with y's sign in a product or a quotient; a device that computes
// (0 - x) * y as -(x * y) or x * -y answers the other sign for an x of +0.
kernel void zero_signs_carried(device uint4 *out [[buffer(0)]],
                               device const float *in [[buffer(1)]],
                               device const float *by [[buffer(2)]],
                               uint t [[thread_position_in_grid]]) {
    float x = in[t], y = by[t], z = in[0];
    out[t] = as_type<uint4>(float4((0.0f - x) * y, (0.0f - x) / y, (x + 0.0f) * y, z - x));
}

// The same where a sum takes the zero: thread t writes, of x, y and m = in[1], which holds -0, the
// bits of [0] the dot product of three lanes 0 - x and three lanes y, [1] fma(0 - x, y, m),
// [2] (0 - x) * y + m and [3] (0 - x) + m. A sum of zeros is -0 only where each of them is.
kernel void zero_signs_summed(device uint4 *out [[buffer(0)]],
                              device const float *in [[buffer(1)]],
                              device const float *by [[buffer(2)]],
                              uint t [[thread_position_in_grid]]) {
    float x = in[t], y = by[t], m = in[1];
    float3 turned = 0.0f - float3(x);
    float summed = dot(turned, float3(y));
    out[t] = as_type<uint4>(float4(summed, fma(0.0f - x, y, m), (0.0f - x) * y + m, (0.0f - x) + m));
}

// The products and sums of half: thread t writes, of x = in[t], y = by[t] and m = in[1], which holds
// -0, the bits of [0] 0 - x, [1] (0 - x) * y, [2] (0 - x) / y, [3] (0 - x) + m and
// [4] fma(0 - x, y, m), then three words of 0.
kernel void zero_signs_half(device ushort4 *out [[buffer(0)]],
                            device const half *in [[buffer(1)]],
                            device const half *by [[buffer(2)]],
                            uint t [[thread_position_in_grid]]) {
    half x = in[t], y = by[t], m = in[1], d = 0.0h - x;
    out[2 * t] = as_type<ushort4>(half4(d, d * y, d / y, d + m));
    out[2 * t + 1] = as_type<ushort4>(half4(fma(d, y, m), 0.0h, 0.0h, 0.0h));
}
