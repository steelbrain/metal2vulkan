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

// The maximum is written too, which changes nothing.
kernel void difference_and_maximum(device ulong *out [[buffer(0)]], device const ulong *in [[buffer(1)]],
                                   device const ulong *by [[buffer(2)]],
                                   uint t [[thread_position_in_grid]]) {
    ulong x = in[t], y = by[t], most = max(x, y);
    out[2 * t] = most - y;
    out[2 * t + 1] = most;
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
KERNEL(signed_step_down, long, x == LONG_MIN ? LONG_MIN : x - 1)
KERNEL(narrow_step_up, uint, x == ~0u ? ~0u : x + 1)
