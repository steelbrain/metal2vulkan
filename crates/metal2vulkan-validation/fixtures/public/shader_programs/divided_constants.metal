// Owned fixture: program-scope constants that are quotients and remainders of vectors, whose divisors
// the function constant `n` gives. Of a lane divided by zero MSL states an unspecified value and no
// fault, so `dc_guarded` reads the quotients only where `n` is not 0, and `dc_lanes` the lanes `n`
// does not divide. Written for this repository.
#include <metal_stdlib>
using namespace metal;

constant int a [[function_constant(0)]];
constant int n [[function_constant(1)]];

constant int4 shares = int4(a) / int4(n, 1, n, 2);
constant int4 rests = int4(a) % int4(n, 3, 5, n);
constant uint2 whole = uint2(uint(a), 77u) / uint2(uint(n));

kernel void dc_guarded(device int *out [[buffer(0)]]) {
    out[0] = n;
    if (n != 0) {
        *(device packed_int4 *)(out + 1) = shares;
        *(device packed_int4 *)(out + 5) = rests;
        out[9] = int(whole.x);
        out[10] = int(whole.y);
    } else {
        out[1] = a;
    }
}

kernel void dc_lanes(device int *out [[buffer(0)]]) {
    out[0] = shares.y;
    out[1] = shares.w;
    out[2] = rests.y;
    out[3] = rests.z;
}
