// Owned fixture: halves of the 32-bit lanes of a program-scope constant worked out from a function
// constant. Read by the conformance suite's `refused_constants` family. Written for this repository;
// no third-party source.
#include <metal_stdlib>
using namespace metal;

constant uint n [[function_constant(0)]];

struct Pair {
    uint2 v;
    uint w[2];
};

static Pair paired(uint n) {
    Pair p;
    p.v = uint2(n, n + 0x10001);
    p.w[0] = n > 3 ? 5 : 6;
    p.w[1] = n > 9 ? 1 : 2;
    return p;
}

constant Pair pair = paired(n);
constant half low = ((constant half *)&pair.v)[0];
constant half high = ((constant half *)&pair.v)[1];
constant ushort of_the_next = ((constant ushort *)&pair.v)[3];
constant uchar byte = ((constant uchar *)&pair.v)[6];

kernel void sl_split(device uint *out [[buffer(0)]], uint t [[thread_position_in_grid]]) {
    const uint words[8] = {as_type<ushort>(low), as_type<ushort>(high), of_the_next, byte,
                           pair.v[t & 1],        pair.w[t & 1],         n,           7};
    out[t] = words[t & 7];
}
