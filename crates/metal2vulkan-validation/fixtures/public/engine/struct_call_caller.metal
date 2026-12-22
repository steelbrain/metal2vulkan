// Owned MSL: kernels that call through a function pointer, and through a visible-function table,
// that a linked visible function returned inside a struct (`struct_call_functions.metal`).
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

[[visible]] HeldCall held_call(uint i);
[[visible]] HeldTable held_table(visible_function_table<WordOp> t, uint i);
[[visible]] HeldTable no_table(uint i);

// The pointer's function of (tid, 5), and the struct's integer above it.
kernel void held_call_dispatch(device uint *out [[buffer(0)]],
                               uint tid [[thread_position_in_grid]]) {
    HeldCall h = held_call(tid);
    out[tid] = h.f(tid, 5u) + (h.k << 16u);
}

// Entry `k % 2` of the bound table of (tid, 5), and the table's size and the struct's integer above
// it.
kernel void held_table_dispatch(device uint *out [[buffer(0)]],
                                visible_function_table<WordOp> table [[buffer(1)]],
                                uint tid [[thread_position_in_grid]]) {
    HeldTable h = held_table(table, tid);
    out[tid] = h.t[h.k & 1u](tid, 5u) + (h.t.size() << 12u) + (h.k << 16u);
}

// The struct's integer inverted where its table is null, as it is on every thread, and entry 0 of
// (tid, 5) elsewhere.
kernel void no_table_dispatch(device uint *out [[buffer(0)]],
                              uint tid [[thread_position_in_grid]]) {
    HeldTable h = no_table(tid);
    out[tid] = is_null_visible_function_table(h.t) ? ~h.k : h.t[0](tid, 5u);
}
