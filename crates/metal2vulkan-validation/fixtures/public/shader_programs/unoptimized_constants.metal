// metal-optimize: off
// Owned fixture: program-scope constants of a library compiled without optimization. Apple's
// compiler writes a function for each and lists one that calls them all, in order: a vector worked
// out from a function constant, one worked out from it, a table and a structure.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

constant uint given [[function_constant(0)]];
constant uint4 steps = uint4(1, 2, 3, 4) * given;
constant uint4 sums = steps + uint4(10, 20, 30, 40);
constant uint2 table[2] = {uint2(given, 5), uint2(given + 1, 7)};

struct Pair {
    uint first;
    float second;
};
constant Pair pair = {given * 3, float(given) * 0.5f};

// Thread `i` of eight reads one lane of each.
kernel void uc_reads(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    uint lane = i & 3;
    out[i] = steps[lane] + sums[lane] * 100 + table[i & 1].x * 10000 + table[i & 1].y * 100000 +
             pair.first * 1000000 + uint(pair.second) * 10000000;
}
