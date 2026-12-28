// Owned fixture: unsigned differences held at 0, between a condition worked out before them and the
// choice or the branch that reads it behind them. Each of 64 threads reads two operands and two
// numbers for the condition from slot 0 and writes ten words to slot 1: subsat of 32 and of 16
// bits, the same as a comparison and a choice, of a vector, in a branch and past one, of a constant,
// in a branch beside a load, and of a function's answer. Read by the conformance suite's
// `shader_words` family. Written for this repository.
// metal-std: metal3.2
#include <metal_stdlib>
using namespace metal;
constant uint WORDS = 10;

[[gnu::noinline]] static uint less(uint a, uint b) { return a - b; }

kernel void differences(constant uint4 *given [[buffer(0)]], device uint *all [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
    device uint *out = all + i * WORDS;
    uint a = given[i].x, b = given[i].y, x = given[i].z, y = given[i].w;
    bool c = x == 3u || y == 5u;
    bool e = x > 4u && y > 4u;

    uint words = subsat(a, b);
    out[0] = c ? words : y;

    uint chosen = a < b ? 0u : a - b;
    out[1] = e ? chosen : x;

    uint shorts = subsat(ushort(a), ushort(b));
    out[2] = c ? shorts : y;

    ushort s = ushort(a), t = ushort(b);
    ushort narrow = s < t ? ushort(0) : ushort(s - t);
    out[3] = e ? uint(narrow) : x;

    uint2 both = subsat(uint2(a, b), uint2(b, a));
    out[4] = c ? both.x + both.y * 3u : y;

    uint back = subsat(b, a);
    uint r = x;
    if (c) {
        for (uint k = 0u; k < (y & 3u) + 1u; k++) r = r * 5u + back;
    }
    out[5] = r;

    uint past = 0u;
    if (b >= a) past = b - a;
    out[6] = e ? past : y;

    uint least = a < 100u ? 0u : a - 100u;
    out[7] = c ? least : x;

    uint rest = 0u, more = x;
    if (a >= b) {
        rest = a - b;
        more = given[y & 3u].z;
    }
    out[8] = rest;

    uint told = a < b ? 0u : less(a, b);
    out[9] = e ? told : more;
}
