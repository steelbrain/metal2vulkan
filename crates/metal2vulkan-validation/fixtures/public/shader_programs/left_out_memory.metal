// Owned fixture: a threadgroup argument that a function constant leaves out, used behind that
// constant and behind a word of the program's. Read by the conformance suite's `words_and_slots`
// family. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

constant bool on [[function_constant(0)]];

static uint handed(threadgroup uint *held, uint t, uint i) {
    held[i] = t * 3 + 1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return held[i ^ 1];
}

kernel void lm_by_the_constant(device uint *out [[buffer(0)]],
                               threadgroup uint *held [[threadgroup(0), function_constant(on)]],
                               uint t [[thread_position_in_grid]],
                               uint i [[thread_index_in_threadgroup]]) {
    out[t] = on ? handed(held, t, i) : t;
}

kernel void lm_by_a_word(device uint *out [[buffer(0)]], constant uint &go [[buffer(1)]],
                         threadgroup uint *held [[threadgroup(0), function_constant(on)]],
                         uint t [[thread_position_in_grid]],
                         uint i [[thread_index_in_threadgroup]]) {
    uint word = t;
    if (go) {
        word = handed(held, t, i);
    }
    out[t] = word;
}
