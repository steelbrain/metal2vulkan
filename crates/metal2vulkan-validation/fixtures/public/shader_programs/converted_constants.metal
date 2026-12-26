// Owned fixture: program-scope constants converted from function constants of another type. Read by
// the conformance suite's `refused_constants` family. Written for this repository; no third-party
// source.
#include <metal_stdlib>
using namespace metal;

constant float x [[function_constant(0)]];
constant uint n [[function_constant(1)]];

constant int whole = int(x);
constant uint unsigned_whole = uint(x);
constant uchar byte = uchar(x);
constant half narrow = half(x);
constant int4 wholes = int4(float4(x, x * 2, -x, 1));
constant float4 floats = float4(uint4(n, n + 1, n * 3, 7));
constant half2 halves = half2(int2(n, -int(n)));
constant bool less = x < 1.0f;

kernel void cv_read(device uint *out [[buffer(0)]], uint t [[thread_position_in_grid]]) {
    const uint words[8] = {uint(whole), unsigned_whole, byte, as_type<ushort>(narrow),
                           as_type<ushort>(halves.x), as_type<ushort>(halves.y), less, n};
    out[3 * t] = words[t & 7];
    out[3 * t + 1] = uint(wholes[t & 3]);
    out[3 * t + 2] = as_type<uint>(floats[t & 3]);
}
