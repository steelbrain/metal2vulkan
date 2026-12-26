// Owned MSL: kernels that call through function pointers a program-scope constant holds, at an
// index only the run knows, or compare them. The visible functions come from `fpc_pointer_functions.metal`, which
// the pipeline links; the `own_*` functions are this module's and not visible. Each kernel writes
// word `tid` of buffer 0.
#include <metal_stdlib>
using namespace metal;

using op_t = uint(uint);
using fp_t = op_t *;

[[visible]] uint fpc_inc(uint x);
[[visible]] uint fpc_dbl(uint x);
[[visible]] uint fpc_sq(uint x);

static uint own_inc(uint x) { return x + 1u; }
static uint own_dbl(uint x) { return x * 2u; }
static uint own_sq(uint x) { return x * x; }

struct Step {
    op_t *f;
    uint k;
};

struct Pair {
    uint k;
    op_t *f[2];
};

constant fp_t linked_table[3] = {fpc_inc, fpc_dbl, fpc_sq};
constant fp_t own_table[3] = {own_inc, own_dbl, own_sq};
constant fp_t gaps[4] = {own_inc, nullptr, own_sq, nullptr};
constant Step steps[3] = {{fpc_inc, 100u}, {fpc_dbl, 200u}, {fpc_sq, 300u}};
constant Pair pairs[2] = {{10u, {own_inc, own_dbl}}, {20u, {own_sq, own_inc}}};

// An array of linked functions.
kernel void fpc_constant_table(device uint *out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    out[tid] = linked_table[tid % 3u](tid);
}

// An array of the module's own functions.
kernel void fpc_own_constant_table(device uint *out [[buffer(0)]],
                                   uint tid [[thread_position_in_grid]]) {
    out[tid] = own_table[tid % 3u](tid);
}

// An array of structs, a function beside a number: the two fields of two elements.
kernel void fpc_constant_steps(device uint *out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    out[tid] = steps[tid % 3u].f(tid) + steps[(tid / 2u) % 3u].k;
}

// Pointers in an array in a struct in an array, each index the run's.
kernel void fpc_own_constant_pairs(device uint *out [[buffer(0)]],
                                   uint tid [[thread_position_in_grid]]) {
    constant Pair &pair = pairs[(tid >> 1) & 1u];
    out[tid] = pair.f[tid & 1u](tid) + pair.k;
}

// Null where the table has no function, and compared with a function's address.
kernel void fpc_own_constant_gaps(device uint *out [[buffer(0)]],
                                  uint tid [[thread_position_in_grid]]) {
    op_t *f = gaps[tid & 3u];
    op_t *inc_p = own_inc;
    out[tid] = (f != nullptr ? f(tid) : 1000u) + (f == inc_p ? 2000u : 0u);
}

// Pointers of constants compared with one another, and none called. Only what the M3 Max answers by
// the functions: `pairs[1].f[1]` and `own_table[0]`, both `own_inc`, are not equal to it, and a pointer
// chosen between two constants is null to it.
kernel void fpc_own_constant_matches(device uint *out [[buffer(0)]],
                                     uint tid [[thread_position_in_grid]]) {
    constant Pair &pair = pairs[(tid >> 1) & 1u];
    op_t *f = own_table[tid % 3u];
    op_t *g = gaps[(tid >> 1) & 3u];
    out[tid] = (f == g ? 1u : 0u) + (pair.f[0] != pair.f[1] ? 2u : 0u);
}
