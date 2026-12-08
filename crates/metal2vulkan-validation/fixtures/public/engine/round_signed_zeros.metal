// metal-fast-math: off
// Owned fixture: `round` of values that round to a zero (signed zeros, values in (-0.5, 0) and
// (0, 0.5)), halfway cases and an integral value, in `float` and `half`, scalar and four lanes
// wide, compared by their bits. Fast math is off, so a signed zero asks a defined question. Each of
// 8 threads rounds its own `float` and `half` element; threads 0 and 1 round four of each as one
// vector. out[t] = bits(round(xf[t])), out[8 + t] = bits(round(xh[t])), out[16 + 4t + i] =
// bits(round(vf[t]))[i], out[24 + 4t + i] = bits(round(vh[t]))[i]. Loop-free.
#include <metal_stdlib>
using namespace metal;

kernel void round_signed_zeros(device const float *xf [[buffer(0)]],
                               device const half *xh [[buffer(1)]],
                               device const float4 *vf [[buffer(2)]],
                               device const half4 *vh [[buffer(3)]],
                               device uint *out [[buffer(4)]],
                               uint t [[thread_position_in_grid]]) {
    out[t] = as_type<uint>(round(xf[t]));
    out[8u + t] = uint(as_type<ushort>(round(xh[t])));
    if (t < 2u) {
        uint4 f = as_type<uint4>(round(vf[t]));
        uint4 h = uint4(as_type<ushort4>(round(vh[t])));
        uint b = 16u + 4u * t;
        out[b] = f.x;
        out[b + 1u] = f.y;
        out[b + 2u] = f.z;
        out[b + 3u] = f.w;
        out[b + 8u] = h.x;
        out[b + 9u] = h.y;
        out[b + 10u] = h.z;
        out[b + 11u] = h.w;
    }
}
