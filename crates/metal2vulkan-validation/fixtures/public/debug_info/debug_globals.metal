// metal-debug-info: full
// Owned fixture: a library of full debug info whose program-scope constant, function constant and
// threadgroup variable are each described to the debugger, as is a function it declares and another
// library defines. Read by the conformance suite's `debug_info_library`. Written for this
// repository.
#include <metal_stdlib>
using namespace metal;

constant float scales[4] = {1, 2, 4, 8};
constant uint pick [[function_constant(0)]];

[[visible]] float dg_elsewhere(float x);

kernel void dg_table(device float *out [[buffer(0)]], uint i [[thread_index_in_threadgroup]]) {
    threadgroup float shared[4];
    shared[i & 3] = scales[i & 3] + float(pick);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[i] = shared[(i + 1) & 3];
}

kernel void dg_calls(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    out[i] = dg_elsewhere(float(i));
}
