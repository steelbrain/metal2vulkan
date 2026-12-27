// metal-optimize: off
// Owned fixture: a function table's entry kept in a variable and compared with no function.
// Compiled without optimization: the entry lies in the thread's memory from its reading on.
// - `fpc_own_table_entry`: 7 where the entry of the thread is a function, else 40 and the thread.
//   Nothing is called.
// Written for this repository; no third-party source.
// Loop-free.
#include <metal_stdlib>
using namespace metal;

using op_t = uint(uint);

kernel void fpc_own_table_entry(device uint *out [[buffer(0)]],
                                visible_function_table<op_t> table [[buffer(1)]],
                                uint tid [[thread_position_in_grid]]) {
    op_t *f = table[tid & 3u];
    out[tid] = f != nullptr ? 7u : 40u + tid;
}
