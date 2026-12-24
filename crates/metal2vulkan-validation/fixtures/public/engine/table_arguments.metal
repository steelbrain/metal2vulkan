// Owned fixture: kernels that pass what they loaded from an argument buffer on to a visible
// function they call through a table: a visible-function table, and a function pointer looked up in
// one. The visible functions a pipeline links are the module's own. Loop-free.
#include <metal_stdlib>
using namespace metal;

using WordOp = uint(uint, uint);
using TableOp = uint(uint, visible_function_table<WordOp>);
using PointerOp = uint(uint, WordOp *);

[[visible]] uint argument_add(uint a, uint b) { return a + b; }

[[visible]] uint argument_mul(uint a, uint b) { return a * b; }

[[visible]] uint through_first(uint x, visible_function_table<WordOp> ops) { return ops[0](x, 3u); }

[[visible]] uint through_last(uint x, visible_function_table<WordOp> ops) {
    return ops[ops.size() - 1u](x, 3u) + 0x100u;
}

[[visible]] uint through_pointer(uint x, WordOp *op) { return op(x, 5u); }

[[visible]] uint through_pointer_twice(uint x, WordOp *op) { return op(op(x, 5u), 7u); }

struct TableArguments {
    visible_function_table<TableOp> calls;
    visible_function_table<WordOp> ops;
};

// Entry `tid % 2` of `calls`, given the thread and the other table.
kernel void table_argument_dispatch(device uint *out [[buffer(0)]],
                                    device const TableArguments &args [[buffer(1)]],
                                    uint tid [[thread_position_in_grid]]) {
    out[tid] = args.calls[tid & 1u](tid, args.ops);
}

struct PointerArguments {
    visible_function_table<PointerOp> calls;
    visible_function_table<WordOp> ops;
};

// Entry `tid % 2` of `calls`, given the thread and one of the other table's functions.
kernel void pointer_argument_dispatch(device uint *out [[buffer(0)]],
                                      device const PointerArguments &args [[buffer(1)]],
                                      uint tid [[thread_position_in_grid]]) {
    out[tid] = args.calls[tid & 1u](tid, args.ops[(tid >> 1) & 1u]);
}
