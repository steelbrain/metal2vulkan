// Owned fixture: calls of visible functions of another library (`seldom_callees.metal`): through
// pointers a thread keeps in an array, with a structure the two libraries declare by two names, and
// of a function that reads a buffer bound at program scope.
// Written for this repository; no third-party source.
// metal-std: metal3.2
#include <metal_stdlib>
using namespace metal;

struct Pair {
    uint first;
    uint second;
};

[[visible]] uint rk_twice(uint x);
[[visible]] uint rk_square(uint x);
[[visible]] uint rk_sum(Pair pair);
[[visible]] uint rk_bound(uint i);

kernel void rk_kept(constant uint *which [[buffer(0)]], device uint *out [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
    uint (*kept[4])(uint);
    for (uint n = 0; n < 4; n++) {
        kept[n] = (which[n] & 1) ? rk_square : rk_twice;
    }
    out[i] = kept[which[4 + (i & 3)] & 3](i + 3);
}

kernel void rk_paired(device uint *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    out[i] = rk_sum(Pair{i, i * 10});
}

kernel void rk_scoped(device uint *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    out[i] = rk_bound(i & 7) + 1;
}
