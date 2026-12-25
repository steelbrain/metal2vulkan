// Owned fixture: the address of a program-scope constant handed to functions that test their pointer
// for null: the compiler keeps the test, and a choice made by it, as constant expressions. Written
// for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

constant float limit = 3;
constant float2 range = {-1, 5};

static float read_or(constant float *from, float other) { return from ? *from : other; }
static float below(float x, constant float2 *within) { return within && x > within->y ? within->y : x; }

kernel void constants_tested_for_null(device const float *in [[buffer(0)]], device float *out [[buffer(1)]],
                                      uint t [[thread_position_in_grid]]) {
    out[t] = below(in[t] * read_or(&limit, 2.0f), &range) + read_or(nullptr, 100.0f);
}

kernel void beside_a_null_test(device uint *out [[buffer(1)]], uint t [[thread_position_in_grid]]) {
    out[t] = 3 * t;
}
