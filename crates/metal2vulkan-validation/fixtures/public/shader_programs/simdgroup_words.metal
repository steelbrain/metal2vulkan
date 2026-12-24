// metal-fast-math: off
// Owned fixture: SIMD-group operations beside threadgroup memory, and over NaN lanes. Read by the
// conformance suite's `shader_programs` family. Written for this repository.
#include <metal_stdlib>
using namespace metal;

// An array that fills Metal's 32 KiB of threadgroup memory, whose words live across two masked
// SIMD-group sums: thread `t` writes five words of it, the even threads sum, and each reads two of
// its neighbour's.
kernel void sw_full_array_sums(device uint *out [[buffer(0)]],
                               uint t [[thread_index_in_threadgroup]]) {
    threadgroup uint words[8192];
    words[t * 5] = t + 1000;
    words[t * 5 + 1] = 7;
    words[t * 5 + 2] = 11;
    words[t * 5 + 3] = 13;
    words[t * 5 + 4] = 17;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sum = 0;
    if ((t & 1) == 0) {
        half one = half(words[t * 5 + 1] - 6);
        half4 v = simd_sum(half4(one, one * 2.0h, one * 3.0h, one * 4.0h));
        sum = uint(simd_sum(v).w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint other = (t ^ 1) * 5;
    out[t] = words[other] + words[other + 4] + sum;
}

// The same array beside each kind of exchange. Every thread writes 8 words of it, at both of its
// ends, before the exchanges, and sums a neighbour's after them.
kernel void sw_full_array_exchanges(device uint *out [[buffer(0)]],
                                    uint t [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint words[8192];
    for (uint k = 0; k < 4; ++k) {
        words[t * 4 + k] = t * 16 + k;
        words[8191 - (t * 4 + k)] = t * 16 + k + 8;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint value = t * 7 + 3;
    out[t * 8] = simd_shuffle(value, lane ^ 5);
    out[t * 8 + 1] = simd_broadcast(value, 3);
    out[t * 8 + 2] = simd_prefix_exclusive_sum(value);
    out[t * 8 + 3] = simd_max(value ^ 0x55);
    out[t * 8 + 4] = quad_sum(value);
    out[t * 8 + 5] = simd_shuffle_rotate_down(value, 9);
    out[t * 8 + 6] = simd_sum(value);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sum = 0;
    for (uint k = 0; k < 4; ++k) {
        sum = sum * 3 + words[(t ^ 1) * 4 + k] + words[8191 - ((t ^ 1) * 4 + k)];
    }
    out[t * 8 + 7] = sum;
}

// A pointer to one of three threadgroup arrays, by a switch.
kernel void sw_picked_array(device uint *out [[buffer(0)]], constant uint &pick [[buffer(1)]],
                            uint t [[thread_index_in_threadgroup]]) {
    threadgroup uint first[32], second[32], third[32];
    first[t] = t + 100;
    second[t] = t + 200;
    third[t] = t + 300;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup uint *p;
    switch (pick) {
    case 0: p = first; break;
    case 1: p = second; break;
    default: p = third; break;
    }
    p[t] *= 2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[t] = p[t ^ 3];
    out[t + 32] = first[t] + second[t] + third[t];
}

// The minimum and the maximum of a SIMD-group's lanes, some or all of them NaNs: the bits, or 1
// for a NaN, whose own bits are the device's.
kernel void sw_nan_lanes(device const float *in [[buffer(0)]], device uint *out [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
    float low = simd_min(in[i]);
    float high = simd_max(in[i]);
    half low_half = simd_min(half(in[i]));
    half high_half = simd_max(half(in[i]));
    out[i * 4] = isnan(low) ? 1u : as_type<uint>(low);
    out[i * 4 + 1] = isnan(high) ? 1u : as_type<uint>(high);
    out[i * 4 + 2] = isnan(low_half) ? 1u : as_type<ushort>(low_half);
    out[i * 4 + 3] = isnan(high_half) ? 1u : as_type<ushort>(high_half);
}
