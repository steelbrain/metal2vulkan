// Owned fixture: program-scope constants worked out by a branch and by an index into a table,
// each from function constants. Read by the conformance suite's `words_and_slots` family. Written
// for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

constant int x [[function_constant(0)]];
constant uint n [[function_constant(1)]];
constant bool on [[function_constant(2)]];

// The division runs on one way alone.
constant int divided = on ? int(n) / x : 7;

struct Pair {
    uint2 v;
    uint w[2];
};

static Pair filled(uint n, bool on) {
    Pair p;
    if (on) {
        p.v = uint2(n, 1);
        p.w[0] = n / (n + 1);
        p.w[1] = 3;
    } else {
        p.v = uint2(9);
        p.w[0] = 1;
        p.w[1] = n;
    }
    return p;
}

constant Pair by_ways = filled(n, on);

constant uint primes[4] = {3, 5, 7, 11};
constant uint picked = primes[n & 3];

kernel void bc_read(device uint *out [[buffer(0)]], constant uint &i [[buffer(1)]]) {
    out[0] = uint(divided);
    out[1] = by_ways.v[i & 1];
    out[2] = by_ways.w[i & 1];
    out[3] = picked;
    out[4] = primes[i & 3];
}
