// Owned fixture: program-scope constants worked out of function constants by sums that stop at a
// type's end, differences that stop at 0, turned words and absolute values, all written out, which
// the compiler reads as one operation each. Read by the conformance suite's `refused_constants`
// family. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

constant uint a [[function_constant(0)]];
constant uint b [[function_constant(1)]];
constant int c [[function_constant(2)]];

constant uint above = a - (a < 3837577722u ? a : 3837577722u);
constant uint between = a > b ? a - b : 0u;
constant uint most = a > 0xFFFFFFFFu - b ? 0xFFFFFFFFu : a + b;
constant uint turned = (a << 7) | (a >> 25);
constant uint joined = (a << 9) | (b >> 23);
constant uint turned_by = (a << (b & 31u)) | (a >> ((32u - b) & 31u));
constant uint size = uint(c < 0 ? -c : c);
constant uint2 pair = uint2(a, b) - select(uint2(700u, 9u), uint2(a, b), uint2(a, b) < uint2(700u, 9u));
constant uint2 pair_turned = (uint2(a, b) << 5) | (uint2(a, b) >> 27);
constant ushort narrow = ushort(ushort(a) > 0xFF00u ? 0xFFFFu : ushort(a) + 0xFFu);
constant ulong wide = ulong(a) * b > 77ul ? ulong(a) * b - 77ul : 0ul;

kernel void sc_read(device uint *out [[buffer(0)]], uint t [[thread_position_in_grid]]) {
    const uint words[16] = {above, between, most, turned, joined, turned_by, size, pair.x, pair.y,
                            pair_turned.x, pair_turned.y, narrow, uint(wide), uint(wide >> 32), 7u, 5u};
    out[2 * t] = words[t & 7];
    out[2 * t + 1] = words[8 + (t & 7)];
}
