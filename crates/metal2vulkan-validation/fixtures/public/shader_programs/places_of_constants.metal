// Owned fixture: the addresses of program-scope constants as the threads of a kernel handle them: how
// many bytes apart two in one table are, taken as integers in a function the compiler keeps, and an
// address one thread leaves in a buffer or in threadgroup memory for the next, which reads through it.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

constant float po_threes[3] = {1, 2, 3};
constant float po_fives[5] = {4, 5, 6, 7, 8};

struct Left {
    constant float *at;
};

static __attribute__((noinline)) int apart(constant float *a, constant float *b) {
    return int(reinterpret_cast<ulong>(a) - reinterpret_cast<ulong>(b));
}

kernel void po_apart(device int *out [[buffer(0)]], constant uint *which [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
    const uint at = min(which[i], 2u);
    constant float *table = (i & 1) != 0 ? po_threes : po_fives;
    out[i] = apart(table + at, table);
}

kernel void po_left(device float *out [[buffer(0)]], constant uint *which [[buffer(1)]],
                    device Left *left [[buffer(2)]], uint i [[thread_position_in_threadgroup]]) {
    left[i].at = (which[i] & 1) != 0 ? &po_threes[which[i] >> 1 & 1] : &po_fives[which[i] >> 1 & 3];
    threadgroup_barrier(mem_flags::mem_device);
    out[i] = *left[(i + 1) & 7].at;
}

kernel void po_shared(device float *out [[buffer(0)]], constant uint *which [[buffer(1)]],
                      threadgroup Left *left [[threadgroup(0)]],
                      uint i [[thread_position_in_threadgroup]]) {
    left[i].at = (which[i] & 1) != 0 ? &po_threes[which[i] >> 1 & 1] : &po_fives[which[i] >> 1 & 3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[i] = *left[(i + 1) & 7].at;
}
