// Owned MSL: visible functions that return what a caller calls inside a struct: a function pointer,
// the visible-function table they are passed, or the null table a default constructor makes, each
// beside an integer. A pipeline links them; the kernel only gives the module an entry point.
// Loop-free.
#include <metal_stdlib>
using namespace metal;

using WordOp = uint(uint, uint);

struct HeldCall {
    WordOp *f;
    uint k;
};

struct HeldTable {
    visible_function_table<WordOp> t;
    uint k;
};

[[visible]] uint struct_add(uint a, uint b) { return a + b; }

[[visible]] uint struct_mul(uint a, uint b) { return a * b; }

[[visible]] HeldCall held_call(uint i) {
    return (i & 1u) != 0u ? HeldCall{struct_add, i} : HeldCall{struct_mul, i * 3u};
}

[[visible]] HeldTable held_table(visible_function_table<WordOp> t, uint i) {
    return HeldTable{t, i * 3u};
}

[[visible]] HeldTable no_table(uint i) {
    return HeldTable{visible_function_table<WordOp>(), i * 7u};
}

kernel void struct_call_functions(device uint *out [[buffer(0)]],
                                  uint tid [[thread_position_in_grid]]) {
    out[tid] = tid;
}
