// Owned fixture: the addresses of program-scope constants, kept, compared and passed between
// threads. Slot 0 takes the answers, slot 1 holds eight floats of the case's and slot 2 a word.
//   ca_kept: a pointer to one of two constants, from an array of structs of the kernel's own;
//   ca_passed: one a neighbour left in threadgroup memory;
//   ca_either: a constant's or a buffer's, compared with the buffer's;
//   ca_found: one a search found, or none;
//   ca_span: how far apart two into one constant are, and whether a third is a buffer's;
//   ca_apart: how many bytes a pointer a constant holds lies past a constant's start;
//   ca_held: whether such a pointer is a place in a constant, or another such pointer, and whether
//   the constant it points into meets another.
// The last two are in no comparison with Metal: an M3 Max (macOS 27.0.1) takes a pointer that a
// constant holds as the same number whichever it is where the function compares or measures it, though
// it reads through it right.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

constant float weights[8] = {1, 2, 4, 8, 16, 32, 64, 128};
constant float2 pairs[4] = {{0.5, 1.5}, {2.5, 3.5}, {4.5, 5.5}, {6.5, 7.5}};

struct Run {
    constant float *first;
    uint count;
};

constant Run rows[2] = {{weights + 3, 5}, {weights + 6, 2}};

kernel void ca_kept(device float *out [[buffer(0)]],
                    constant uint &word [[buffer(2)]],
                    uint i [[thread_position_in_grid]]) {
    Run runs[2] = {{weights, 8}, {(constant float *)pairs, 5}};
    Run run = runs[(word + i) & 1];
    out[i] = run.first[(3 * i) % run.count];
}

kernel void ca_passed(device float *out [[buffer(0)]],
                      constant uint &word [[buffer(2)]],
                      uint i [[thread_index_in_threadgroup]]) {
    threadgroup Run runs[8];
    runs[i] = {i & 1 ? weights + word : (constant float *)pairs, i};
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Run run = runs[i ^ 3];
    out[i] = run.first[run.count & 3];
}

kernel void ca_either(device float *out [[buffer(0)]],
                      constant float *own [[buffer(1)]],
                      constant uint &word [[buffer(2)]],
                      uint i [[thread_position_in_grid]]) {
    constant float *from = (word >> i) & 1 ? own : weights;
    out[i] = from == own ? -from[i] : from[i];
}

kernel void ca_found(device float *out [[buffer(0)]],
                     constant float *own [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
    constant float *found = nullptr;
    for (uint k = 0; k < 8; k++) {
        if (weights[k] > own[i]) {
            found = weights + k;
            break;
        }
    }
    out[i] = found == nullptr ? -1.0f : *found;
}

kernel void ca_span(device float *out [[buffer(0)]],
                    constant float *own [[buffer(1)]],
                    constant uint &word [[buffer(2)]],
                    uint i [[thread_position_in_grid]]) {
    constant float *first = weights + (word & 3);
    constant float *last = weights + i;
    float sum = float(last - first);
    for (constant float *at = first; at < last; at++) {
        sum += *at;
    }
    out[i] = last == own + i ? 1000.0f : sum;
}

kernel void ca_apart(device float *out [[buffer(0)]],
                     constant uint &word [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    constant Run &run = rows[(word + i) & 1];
    out[i] = float(uint(ulong(run.first) - ulong(weights))) + run.first[i % run.count];
}

kernel void ca_held(device float *out [[buffer(0)]],
                    constant uint &word [[buffer(2)]],
                    uint i [[thread_position_in_grid]]) {
    constant Run &run = rows[(word + i) & 1];
    constant float *place = weights + (i & 7);
    out[i] = (run.first == weights + 3 ? 1.0f : 0.0f) +
             (run.first == rows[word >> 6 & 1].first ? 2.0f : 0.0f) +
             (place == (constant float *)pairs ? 4.0f : 0.0f) + (run.first == place ? 8.0f : 0.0f);
}
