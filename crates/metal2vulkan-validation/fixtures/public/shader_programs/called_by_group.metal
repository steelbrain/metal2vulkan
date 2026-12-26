// Owned fixture: calls through a table that name the groups of functions they may reach, as MSL's
// [[function_groups]] states them: on a declaration, on an expression, on a returned value, of one
// group and of two, beside a call that names none. Read by the conformance suite's
// `linked_functions` family. Written for this repository; no third-party source. Loop-free.
#include <metal_stdlib>
using namespace metal;

using Word = uint(uint, uint);

[[visible]] uint group_add(uint a, uint b) { return a + b; }
[[visible]] uint group_less(uint a, uint b) { return a - b; }
[[visible]] uint group_times(uint a, uint b) { return a * b; }

static uint returned(visible_function_table<Word> table, uint at, uint a) {
    [[function_groups("sums", "products")]] return table[at](a, 7) + 1;
}

// Entries 0 and 1 of the table are of the group "sums", and entry 2 is of "products".
kernel void called_by_group(device uint *out [[buffer(0)]],
                            visible_function_table<Word> table [[buffer(1)]],
                            uint tid [[thread_position_in_grid]]) {
    [[function_groups("sums")]] uint word = table[tid & 1](tid * 100, 3);
    [[function_groups("products")]] word += table[2](tid, 1000);
    word ^= returned(table, tid % 3, word) << 1;
    out[tid] = word + table[(tid >> 1) % 3](word, tid);
}
