// Owned fixture: 64-bit shifts of words widened from 32 and 16 bits and of a constant 1, by amounts
// whose bits above the low six are set and masked away. Each of 64 threads reads a word and an
// amount from slot 0 and writes seven 64-bit words to slot 1: of a word, a signed word, a 16-bit
// one, a word a function takes as a long, a constant 1, and a word's rotate and bit field. Written
// for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;
constant uint WORDS = 7;

static __attribute__((noinline)) ulong moved(ulong x, uint n) { return x << n; }

kernel void shifts(constant uint2 *given [[buffer(0)]], device ulong *all [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    device ulong *out = all + i * WORDS;
    uint x = given[i].x;
    uint k = given[i].y;
    uint n = k & 63u;
    out[0] = ulong(x) << n;
    out[1] = ulong(long(int(x)) << n);
    out[2] = ulong(ushort(x)) << k;
    out[3] = moved(ulong(x), n);
    out[4] = 1ul << k;
    out[5] = rotate(ulong(x), ulong(n));
    out[6] = insert_bits(ulong(k) * 0x100000001ul, ulong(x), n, min(9u, 64u - n));
}
