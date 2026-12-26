// Owned fixture: float reductions and scans of a SIMD group in a loop, one of every round inside a
// branch the lanes leave one by one, over a value no reduction was taken of before. Metal answers a
// repeat of a float reduction already taken of the same value with the first one's sum, over every
// lane (`harness/workloads`' `simd_fsum`); this shape it answers over the lanes in the branch.
// Every sum is a whole number below 2^24, exact in any order. Loops of sixteen rounds.
#include <metal_stdlib>
using namespace metal;

kernel void sums_in_a_branch(device const float *whole_values [[buffer(0)]],
                             device const float *branch_values [[buffer(1)]],
                             device float *destination [[buffer(2)]],
                             uint index [[thread_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    float whole = 1.0f;
    float sum = 1.0f;
    float inclusive = 1.0f;
    float exclusive = 1.0f;
    for (uint k = 0; k < 16; ++k) {
        whole += simd_sum(whole_values[16 * index + k]);
        float x = branch_values[16 * index + k];
        if (lane <= 2 * k) {
            sum += simd_sum(x);
        } else {
            inclusive += simd_prefix_inclusive_sum(x);
        }
        float y = branch_values[16 * index + 15 - k] + 3.0f;
        if (lane >= k) {
            exclusive += simd_prefix_exclusive_sum(y);
        }
    }
    destination[4 * index] = whole;
    destination[4 * index + 1] = sum;
    destination[4 * index + 2] = inclusive;
    destination[4 * index + 3] = exclusive;
}
