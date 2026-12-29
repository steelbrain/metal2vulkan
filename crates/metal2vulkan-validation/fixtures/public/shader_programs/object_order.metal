// Owned fixture: pointers into threadgroup arrays and constant tables, ordered and compared. Within
// one array the order is that of the elements. Two arrays never hold one address, and which of them
// comes first is not defined, so what a kernel writes there is the same either way: both picks of a
// choice made by the order, and whether the order agrees with itself. The compiler makes most of
// these comparisons, and what is chosen by them, constants of the module.

#include <metal_stdlib>
using namespace metal;

constant uint low[4] = {3, 5, 7, 11};
constant uint high[4] = {130, 170, 190, 230};
constant uint more[4] = {1009, 1013, 1019, 1021};

template <typename P> static uint first_and_last(P a, P b, uint i) {
    return (a < b ? a : b)[i] * 31 + (a < b ? b : a)[i] + (a > b ? a : b)[i] * 31 + (a > b ? b : a)[i];
}

/// Two arrays of the threadgroup, each picked first and last by their order.
kernel void oo_groups(device uint *out [[buffer(0)]],
                      device const uint *in [[buffer(1)]],
                      uint t [[thread_position_in_grid]]) {
    threadgroup uint a[8], b[8];
    a[t] = in[t];
    b[t] = in[t] ^ 0x55555555;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[t] = first_and_last((threadgroup uint *)a, (threadgroup uint *)b, (t + 1) & 7);
}

/// The same of constant tables.
kernel void oo_tables(device uint *out [[buffer(0)]],
                      device const uint *in [[buffer(1)]],
                      uint t [[thread_position_in_grid]]) {
    out[t] = first_and_last(low + 0, high + 0, in[t] & 3);
}

/// A place the thread picks in one of two arrays, compared with places the compiler knows.
kernel void oo_places(device uint *out [[buffer(0)]],
                      device const uint *in [[buffer(1)]],
                      uint t [[thread_position_in_grid]]) {
    threadgroup uint a[8], b[8];
    a[t] = in[t];
    b[t] = in[t] + 1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool one = in[t] & 1;
    threadgroup uint *p = one ? a : b;
    p += (in[t] >> 1) & 7;
    uint found = 0;
    found = found * 2 + (p == a + 3);
    found = found * 2 + (p == b + 3);
    found = found * 2 + (one ? p < a + 4 : p < b + 4);
    found = found * 2 + (one ? p >= a + 2 : p > b + 2);
    // The run's order of the arrays is the compiler's.
    found = found * 2 + ((p < b) == (one && a < b));
    found = found * 2 + ((p >= a) == (one || !(b < a)));
    out[t] = found * 65536 + (*p & 0xffff);
}

/// The same of constant tables.
kernel void oo_rows(device uint *out [[buffer(0)]],
                    device const uint *in [[buffer(1)]],
                    uint t [[thread_position_in_grid]]) {
    bool one = in[t] & 1;
    constant uint *p = one ? low : high;
    p += (in[t] >> 1) & 3;
    uint found = 0;
    found = found * 2 + (p == low + 1);
    found = found * 2 + (p == high + 1);
    found = found * 2 + (one ? p < low + 2 : p < high + 2);
    found = found * 2 + (one ? p >= low + 1 : p > high + 1);
    found = found * 2 + ((p < high) == (one && low < high));
    found = found * 2 + ((p >= low) == (one || !(high < low)));
    out[t] = found * 65536 + *p;
}

/// Three tables put in order and read from the first to the last; what is written does not say
/// which order that is.
kernel void oo_sorted(device uint *out [[buffer(0)]],
                      device const uint *in [[buffer(1)]],
                      uint t [[thread_position_in_grid]]) {
    constant uint *at[3] = {more, low, high};
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2 - i; ++j) {
            if (at[j + 1] < at[j]) {
                constant uint *kept = at[j];
                at[j] = at[j + 1];
                at[j + 1] = kept;
            }
        }
    }
    uint i = in[t] & 3;
    bool ordered = at[0] < at[1] && at[1] < at[2] && at[0] < at[2];
    out[t] = at[0][i] + at[1][i] + at[2][i] + (ordered ? 100000 : 0);
}
