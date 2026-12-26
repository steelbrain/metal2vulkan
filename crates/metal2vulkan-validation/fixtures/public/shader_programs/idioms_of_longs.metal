// Owned fixture: the expressions compilers' pattern tables look for, over 64-bit integers:
// shifts and masks that are a bit field, a rotate or a byte, sums and products that are one instruction,
// clamps, choices, tests of a sign or a bit, divisions by a constant. Every operand is computed, and each
// expression is taken over sixteen sets of operands a thread, folded to one word. Written for this
// repository; no third-party source.
#include <metal_stdlib>
using namespace metal;
constant uint EDGES[16] = {0u, 1u, 0xffffffffu, 0x80000000u, 0x7fffffffu, 0x80000001u, 0xffu, 0x100u,
                           0xffffu, 0x10000u, 0x12345678u, 0xfedcba98u, 0x00ff00ffu, 7u, 0xfffffff8u, 0x5a5a1234u};
static uint fold(ulong x) { return uint(x) ^ uint(x >> 32) * 31u; }
#define KEEP(e) kept[at] = kept[at] * 31u + fold(e); at++;
// The operands of a round: `a` to `d` near the edges, as signed numbers too, `n` a shift, `w` a width.
#define OPERANDS \
    const uint set = turn + thread_ * 16u; \
    const uint a = EDGES[(set + *zero) & 15u] + (thread_ & 16u) * 0x01010101u, b = EDGES[(set >> 4 ^ turn * 5u) & 15u]; \
    const uint c = EDGES[(set * 7u + thread_) & 15u] ^ thread_, d = EDGES[(set * 11u + 3u) & 15u] + turn; \
    const uint n = (turn * 3u + thread_) & 31u, w = ((turn + thread_ * 5u) & 15u) + 1u; \
    const int i = int(a), j = int(b), k = int(c); \
    const ulong p = ulong(a) << 32 | b, q = (thread_ & 1u) ? p + (ulong(c) << 32 | d) * (turn & 1u) : ulong(c) << 32 | d; \
    const long s = long(p), t = long(q);
#define KERNEL(name, expressions) \
kernel void name(device const uint *zero [[buffer(0)]], device uint *out [[buffer(1)]], uint thread_ [[thread_position_in_grid]]) { \
    uint kept[48] = {}; \
    for (uint turn = 0; turn < 16u; turn++) { OPERANDS uint at = 0; expressions } \
    for (uint at = 0; at < 48u; at++) out[thread_ * 48u + at] = kept[at]; \
}
KERNEL(longs_0, \
    KEEP(p + q) \
    KEEP(p - q) \
    KEEP(p * q) \
    KEEP(p * 3ul) \
    KEEP(p * 0x100000001ul) \
    KEEP(p + 1ul) \
    KEEP(p - 1ul) \
    KEEP(0ul - p) \
    KEEP(~p) \
    KEEP(p & q) \
    KEEP(p | q) \
    KEEP(p ^ q) \
    KEEP(p & ~q) \
    KEEP(p << n) \
    KEEP(p >> n) \
    KEEP(ulong(s >> n)) \
    KEEP(p << (n + 32u)) \
    KEEP(p >> (n + 32u)) \
    KEEP(ulong(s >> (n + 32u))) \
    KEEP(p << (n * 2u)) \
    KEEP(p >> (n * 2u)) \
    KEEP(ulong(s >> (n * 2u))) \
    KEEP(p << 32) \
    KEEP(p >> 32) \
    KEEP(ulong(s >> 32)) \
    KEEP(ulong(s >> 63)) \
    KEEP(p >> 63) \
    KEEP(p << 1) \
    KEEP(p >> 1) \
    KEEP(p << 31 >> 31) \
    KEEP(p << 40 >> 40) \
    KEEP(ulong(long(p << 40) >> 40)) \
    KEEP(ulong(long(p << 32) >> 32)) \
    KEEP(p & 0xfffffffful) \
    KEEP(p & 0xffffffff00000000ul) \
    KEEP(p >> 32 | p << 32) \
    KEEP(p << w | p >> (64u - w)) \
    KEEP(p >> n & ((1ul << w) - 1ul)) \
    KEEP(1ul << n) \
    KEEP(1ul << (n * 2u)) \
    KEEP(p & (1ul << (n * 2u))) \
    KEEP(p & (p - 1ul)) \
    KEEP(p & (0ul - p)) \
    KEEP(min(p, q)) \
    KEEP(max(p, q)) \
    KEEP(ulong(min(s, t))) \
    KEEP(ulong(max(s, t))) \
    KEEP(p < q ? p : q))
KERNEL(longs_1, \
    KEEP(s < t ? p : q) \
    KEEP(p < q ? q : p) \
    KEEP(ulong(p < q)) \
    KEEP(ulong(s < t)) \
    KEEP(ulong(p == q)) \
    KEEP(ulong(p != 0ul)) \
    KEEP(ulong(s < 0l)) \
    KEEP(ulong(p <= q)) \
    KEEP(0ul - ulong(p < q)) \
    KEEP(p + q < p ? ~0ul : p + q) \
    KEEP(p > q ? p - q : 0ul) \
    KEEP(addsat(p, q)) \
    KEEP(subsat(p, q)) \
    KEEP(ulong(addsat(s, t))) \
    KEEP(ulong(subsat(s, t))) \
    KEEP(absdiff(p, q)) \
    KEEP(absdiff(s, t)) \
    KEEP(max(p, q) - min(p, q)) \
    KEEP(p + q + ulong(p + q < p)) \
    KEEP(p - q - ulong(p < q)) \
    KEEP(hadd(p, q)) \
    KEEP(rhadd(p, q)) \
    KEEP(ulong(hadd(s, t))) \
    KEEP(min(p, ~q) + q) \
    KEEP(p - min(p, q)) \
    KEEP(max(p, q) - q) \
    KEEP(clamp(p, 5ul, 0x100000000ul)) \
    KEEP(ulong(clamp(s, -5l, 0x100000000l))) \
    KEEP(min(p, 0xfffffffful)) \
    KEEP(ulong(max(s, 0l))) \
    KEEP(s < 0l ? 0ul - p : p) \
    KEEP((p ^ ulong(s >> 63)) - ulong(s >> 63)) \
    KEEP(ulong(a) * b) \
    KEEP(ulong(long(i) * j)) \
    KEEP(ulong(a) * b + c) \
    KEEP(ulong(a) * b + q) \
    KEEP(ulong(long(i) * j) + q) \
    KEEP(ulong(a) * 10ul) \
    KEEP(p * ulong(a)) \
    KEEP(ulong(a) * b >> 32) \
    KEEP(ulong(a) + b) \
    KEEP(ulong(a) + b + c) \
    KEEP(ulong(a) - b) \
    KEEP(ulong(long(i))) \
    KEEP(ulong(long(i) + j)) \
    KEEP(ulong(long(i) - j)) \
    KEEP(ulong(a) << n) \
    KEEP(ulong(a) << 32 | b))
KERNEL(longs_2, \
    KEEP(ulong(a) << 32 | p >> 32) \
    KEEP((p & 0xffffffff00000000ul) | c) \
    KEEP(ulong(a) << 2) \
    KEEP(q + (ulong(a) << 2)) \
    KEEP(q + ulong(long(i) << 2)) \
    KEEP(q + ulong(long(i)) * 12ul) \
    KEEP(q + ulong(a) * 48ul + 16ul) \
    KEEP(ulong(uint(p)) * uint(q)) \
    KEEP(ulong(uint(p >> 32)) * uint(q >> 32)) \
    KEEP(mulhi(p, q)) \
    KEEP(ulong(mulhi(s, t))) \
    KEEP(popcount(p)) \
    KEEP(clz(p)) \
    KEEP(ctz(p)) \
    KEEP(p == 0ul ? 64ul : clz(p)) \
    KEEP(63ul - clz(p | 1ul)) \
    KEEP(ctz(p | 1ul << 40)) \
    KEEP(reverse_bits(p)) \
    KEEP(rotate(p, ulong(n))) \
    KEEP(rotate(p, q)) \
    KEEP(rotate(p, 32ul)) \
    KEEP(rotate(p, 40ul)) \
    KEEP(p / 3ul) \
    KEEP(p % 3ul) \
    KEEP(p / 10ul) \
    KEEP(p % 10ul) \
    KEEP(p / (q | 1ul)) \
    KEEP(p % (q | 1ul)) \
    KEEP(p / (ulong(c) | 1ul)) \
    KEEP(ulong(s / 7l)) \
    KEEP(ulong(s / 8l)) \
    KEEP(ulong(s % 8l)) \
    KEEP(ulong(s / long(q >> 1 | 1ul))) \
    KEEP(p / 0x100000000ul) \
    KEEP(p % 0x100000000ul) \
    KEEP(p / 16ul) \
    KEEP(uint(p) + uint(p >> 32)) \
    KEEP(as_type<ulong>(uint2(b, a))) \
    KEEP(as_type<ulong>(as_type<uint2>(p).yx)) \
    KEEP(as_type<ulong>(as_type<ushort4>(p).wzyx)) \
    KEEP(p == 0ul ? q : p) \
    KEEP((p & q) == 0ul ? 1ul : 2ul) \
    KEEP((p >> (n * 2u) & 1ul) != 0ul ? p : q))
