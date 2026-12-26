// metal-optimize: off
// Owned fixture: distances from the start of a program-scope constant, which code compiled
// without optimization works out from the constant's own address in a constant expression.
//   cm_bytes: how many bytes an element lies past the start, by integers;
//   cm_start: the elements past it, by pointers, and whether the first is the constant's own.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

constant float weights[8] = {1, 2, 4, 8, 16, 32, 64, 128};

kernel void cm_bytes(device float *out [[buffer(0)]],
                     constant uint &word [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    constant float *at = &weights[(word + i) & 7];
    out[i] = float(uint(ulong(at) - ulong(&weights[0]))) + *at;
}

kernel void cm_start(device float *out [[buffer(0)]],
                     constant uint &word [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    constant float *at = weights + ((word + i) & 7);
    out[i] = at == weights ? -1.0f : float(at - weights) + *at;
}
