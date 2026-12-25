// Owned fixture: a switch whose cases lie inside a loop that runs simdgroup operations, so the loop
// is entered at four places.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// Every thread of a simdgroup enters the loop at the case of its own word. The sums are of one
// value a simdgroup, the largest of what the threads then hold.
kernel void switch_into_a_loop(device const uint *in [[buffer(0)]], device uint *out [[buffer(1)]],
                               uint t [[thread_position_in_grid]]) {
    uint n = in[t], sum = 0, i = 4;
    switch (n & 3) {
    case 0:
        do {
            sum += simd_max(i);
    case 3:
            sum += 10;
    case 2:
            sum += 100 * simd_max(i);
    case 1:
            sum += 1000;
        } while (--i > 0);
    }
    out[t] = sum;
}
