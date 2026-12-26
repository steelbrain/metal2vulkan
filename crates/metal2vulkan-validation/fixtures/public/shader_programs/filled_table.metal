// Owned fixture: program-scope constants worked out from a function constant beside one another: a
// table that a function clears and then writes, one that starts from a list, a sum by a loop in a
// function out of line, an element of a table and the address of another, an array of vectors, and
// a vector chosen lane by lane. Read by the conformance suite's `refused_constants` family. Written
// for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

constant uint n [[function_constant(0)]];

struct Table {
    uint words[8];
};

static Table filled(uint n) {
    Table table = {};
    table.words[n & 7] = 5;
    table.words[2] = n;
    return table;
}

constant Table table = filled(n);

static Table listed(uint n) {
    Table table = {{1, 2, 3, 4, 5, 6, 7, 8}};
    table.words[n & 7] = 9;
    return table;
}

constant Table list = listed(n);
constant uint2 pairs[2] = {uint2(n, 1), uint2(2, n)};

__attribute__((noinline)) static int summed(int rounds, int step) {
    int sum = 1;
    for (int i = 0; i < rounds; i++) {
        sum = sum * step + i;
    }
    return sum;
}

constant int by_rounds = summed(int(n & 31), 3);

constant uint primes[4] = {3, 5, 7, 11};
constant uint picked = primes[n & 3];
constant uint *constant place = &primes[(n + 1) & 3];
constant uint4 lanes = select(uint4(1, 2, 3, 4), uint4(n), bool4(n & 1, false, true, n > 4));

kernel void ft_table(device uint *out [[buffer(0)]], uint t [[thread_position_in_grid]]) {
    out[t] = table.words[t & 7];
}

kernel void ft_list(device uint *out [[buffer(0)]], uint t [[thread_position_in_grid]]) {
    out[t] = list.words[t & 7];
}

kernel void ft_pairs(device uint *out [[buffer(0)]], uint t [[thread_position_in_grid]]) {
    out[t] = pairs[t & 1][t >> 1 & 1];
}

kernel void ft_beside(device uint *out [[buffer(0)]], uint t [[thread_position_in_grid]]) {
    const uint words[4] = {uint(by_rounds), picked, *place, primes[t & 3]};
    out[t] = t < 4 ? words[t] : lanes[t & 3];
}
