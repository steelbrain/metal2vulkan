// Owned MSL: visible functions that recurse and pass on a function pointer or a function table
// that differs between their calls, and the kernels that start them. Each writes word `tid` of
// buffer 0, to the depth word `tid` of buffer 2 holds. The pipeline links every visible function
// here. The last kernel chooses between the table it is given and none, and calls no such function.
#include <metal_stdlib>
using namespace metal;

using op_t = uint(uint);
using fp_t = op_t *;
using walk_t = uint(uint, fp_t);
using swap_t = uint(uint, fp_t, fp_t);
using table_t = visible_function_table<op_t>;
using tables_t = uint(uint, table_t, table_t);

struct Tables {
    table_t a;
    table_t b;
};

[[visible]] uint fpp_inc(uint x) { return x + 1u; }
[[visible]] uint fpp_dbl(uint x) { return x * 2u; }
[[visible]] uint fpp_sq(uint x) { return x * x; }

// Calls what it was given, and gives the next call one of three functions by the depth.
[[visible]] uint fpp_walk(uint n, fp_t f) {
    if (n == 0u) {
        return f(5u);
    }
    walk_t *again = fpp_walk;
    fp_t next = n % 3u == 0u ? fpp_inc : n % 3u == 1u ? fpp_dbl : fpp_sq;
    return f(n) + 3u * again(n - 1u, next);
}

// Gives the next call its own two functions the other way round.
[[visible]] uint fpp_swap(uint n, fp_t f, fp_t g) {
    if (n == 0u) {
        fp_t dbl = fpp_dbl;
        return f(3u) + (f == dbl ? 1000u : 0u);
    }
    swap_t *again = fpp_swap;
    return f(n) + 7u * again(n - 1u, g, f);
}

// Gives the next call a function read from its own array, or none, which the last call tests.
[[visible]] uint fpp_pick(uint n, fp_t f) {
    if (f == nullptr) {
        return 500u;
    }
    fp_t next[3] = {fpp_sq, nullptr, fpp_inc};
    walk_t *again = fpp_pick;
    uint rest = n == 0u ? 0u : again(n - 1u, next[n % 3u]);
    return f(n) + 5u * rest;
}

// Gives the next call its own two tables the other way round, either of which may be none.
[[visible]] uint fpp_tables(uint n, table_t a, table_t b) {
    uint called = is_null_visible_function_table(a) ? 40u : a[n % a.size()](n);
    if (n == 0u) {
        return called;
    }
    tables_t *again = fpp_tables;
    return called + 3u * again(n - 1u, b, a);
}

kernel void fpp_walk_dispatch(device uint *out [[buffer(0)]],
                              device const uint *depth [[buffer(2)]],
                              uint tid [[thread_position_in_grid]]) {
    out[tid] = fpp_walk(depth[tid], (tid & 1u) != 0u ? fpp_inc : fpp_sq);
}

kernel void fpp_swap_dispatch(device uint *out [[buffer(0)]],
                              device const uint *depth [[buffer(2)]],
                              uint tid [[thread_position_in_grid]]) {
    out[tid] = fpp_swap(depth[tid], fpp_dbl, (tid & 1u) != 0u ? fpp_inc : fpp_sq);
}

kernel void fpp_pick_dispatch(device uint *out [[buffer(0)]],
                              device const uint *depth [[buffer(2)]],
                              uint tid [[thread_position_in_grid]]) {
    out[tid] = fpp_pick(depth[tid], fpp_dbl);
}

kernel void fpp_tables_dispatch(device uint *out [[buffer(0)]], constant Tables &args [[buffer(1)]],
                                device const uint *depth [[buffer(2)]],
                                uint tid [[thread_position_in_grid]]) {
    out[tid] = fpp_tables(depth[tid], args.a, args.b);
}

kernel void fpp_table_or_none_dispatch(device uint *out [[buffer(0)]], table_t ops [[buffer(1)]],
                                       device const uint *depth [[buffer(2)]],
                                       uint tid [[thread_position_in_grid]]) {
    out[tid] = fpp_tables(depth[tid], ops, table_t());
}

kernel void fpp_either_table(device uint *out [[buffer(0)]], table_t given [[buffer(1)]],
                             uint tid [[thread_position_in_grid]]) {
    table_t ops = (tid & 1u) != 0u ? given : table_t();
    out[tid] = is_null_visible_function_table(ops) ? 90u + tid : ops[tid % ops.size()](tid);
}
