// Owned fixture: a sum, a difference or a step of 64-bit numbers held at the end of their type by a
// minimum, a maximum or a choice, one to a kernel, and beside each the same with one thing changed that
// makes it none. Thread t reads x = in[t], y = by[t] and z = in[t + 4]. Written for this repository; no
// third-party source.
#include <metal_stdlib>
using namespace metal;

#define KERNEL(NAME, T, ANSWER)                                                                    \
    kernel void NAME(device T *out [[buffer(0)]], device const T *in [[buffer(1)]],                \
                     device const T *by [[buffer(2)]], uint t [[thread_position_in_grid]]) {       \
        T x = in[t], y = by[t], z = in[t + 4];                                                     \
        out[t] = ANSWER;                                                                           \
    }

KERNEL(difference_by_maximum, ulong, max(x, y) - y)
KERNEL(difference_by_minimum, ulong, x - min(x, y))
KERNEL(difference_from_constant, ulong, max(x, 100ul) - 100)
KERNEL(sum_by_minimum, ulong, min(x, ~y) + y)
KERNEL(sum_with_constant, ulong, min(x, ~100ul) + 100)
KERNEL(step_up, ulong, x == ~0ul ? ~0ul : x + 1)
KERNEL(step_down, ulong, x == 0 ? 0 : x - 1)
KERNEL(signed_step_up, long, x == LONG_MAX ? LONG_MAX : x + 1)
KERNEL(sum_over_constant, ulong, x > ~100ul ? ~0ul : x + 100)
KERNEL(sum_under_constant, ulong, x < ~99ul ? x + 100 : ~0ul)
KERNEL(sums_with_constants, ulong4, select(x + ulong4(1, 2, 300, 4), ulong4(~0ul), x > ~ulong4(1, 2, 300, 4)))
KERNEL(differences_from_constants, ulong4, select(ulong4(0), x - ulong4(1, 2, 300, 4), x > ulong4(1, 2, 300, 4)))
KERNEL(differences_under_constants, ulong4, select(x - ulong4(1, 2, 300, 4), ulong4(0), x < ulong4(1, 2, 300, 4)))
KERNEL(sum_below_either, ulong, x + y < x || x + y < y ? ~0ul : x + y)
KERNEL(signed_sum_over_constant, long, x > LONG_MAX - 100 ? LONG_MAX : x + 100)
KERNEL(signed_sum_under_constant, long, x < LONG_MAX - 100 ? x + 100 : LONG_MAX)
KERNEL(signed_sums_with_constants, long4,
       select(as_type<long4>(as_type<ulong4>(x) + ulong4(1, 2, 300, 4)), long4(LONG_MAX),
              x > LONG_MAX - long4(1, 2, 300, 4)))
KERNEL(signed_step_down, long, x == LONG_MIN ? LONG_MIN : x - 1)
KERNEL(signed_difference, long, x < LONG_MIN + 100 ? LONG_MIN : x - 100)
KERNEL(signed_difference_over_constant, long, x > LONG_MIN + 100 ? x - 100 : LONG_MIN)

// The maximum is written too, which changes nothing.
kernel void difference_and_maximum(device ulong *out [[buffer(0)]], device const ulong *in [[buffer(1)]],
                                   device const ulong *by [[buffer(2)]],
                                   uint t [[thread_position_in_grid]]) {
    ulong x = in[t], y = by[t], most = max(x, y);
    out[2 * t] = most - y;
    out[2 * t + 1] = most;
}

// Whether the sum is less than one of its numbers is written too, so Metal's compiler keeps the choice.
kernel void sum_below_one(device ulong *out [[buffer(0)]], device const ulong *in [[buffer(1)]],
                          device const ulong *by [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    ulong x = in[t], y = by[t], sum = x + y;
    bool over = sum < x;
    out[2 * t] = over ? ~0ul : sum;
    out[2 * t + 1] = over;
}

KERNEL(maximum_less_another, ulong, max(x, z) - y)
KERNEL(less_minimum_of_others, ulong, x - min(y, z))
KERNEL(maximum_less_another_constant, ulong, max(x, 100ul) - 101)
KERNEL(minimum_with_another, ulong, min(x, ~z) + y)
KERNEL(minimum_with_another_constant, ulong, min(x, ~100ul) + 101)
KERNEL(signed_maximum, long, max(x, y) - y)
KERNEL(narrow_maximum, uint, max(x, y) - y)
KERNEL(step_up_from_another, ulong, x == ~0ul ? 7 : x + 1)
KERNEL(step_up_at_another, ulong, x == y ? y : x + 1)
KERNEL(step_up_by_two, ulong, x == ~0ul ? ~0ul : x + 2)
KERNEL(step_down_at_one, ulong, x == 1 ? 1 : x - 1)
KERNEL(sum_early, ulong, x > ~200ul ? ~0ul : x + 100)
KERNEL(difference_early, ulong, x < 20 ? 0 : x - 16)
KERNEL(sum_of_another_constant, ulong, x > ~100ul ? ~0ul : x + 102)
KERNEL(sum_below_either_of_others, ulong, x + y < x || x + y < z ? ~0ul : x + y)
KERNEL(sum_below_another, ulong, x + y < z ? ~0ul : x + y)
KERNEL(signed_difference_early, long, x < LONG_MIN + 200 ? LONG_MIN : x - 100)
KERNEL(signed_step_down_by_two, long, x == LONG_MIN ? LONG_MIN : x - 2)
KERNEL(signed_sum_early, long, x > LONG_MAX - 200 ? LONG_MAX : x + 100)
KERNEL(narrow_step_up, uint, x == ~0u ? ~0u : x + 1)
