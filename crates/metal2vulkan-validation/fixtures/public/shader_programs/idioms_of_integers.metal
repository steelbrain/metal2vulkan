// Owned fixture: the expressions compilers' pattern tables look for, over 32-bit integers:
// shifts and masks that are a bit field, a rotate or a byte, sums and products that are one instruction,
// clamps, choices, tests of a sign or a bit, divisions by a constant. Every operand is computed, and each
// expression is taken over sixteen sets of operands a thread, folded to one word. Written for this
// repository; no third-party source.
#include <metal_stdlib>
using namespace metal;
constant uint EDGES[16] = {0u, 1u, 0xffffffffu, 0x80000000u, 0x7fffffffu, 0x80000001u, 0xffu, 0x100u,
                           0xffffu, 0x10000u, 0x12345678u, 0xfedcba98u, 0x00ff00ffu, 7u, 0xfffffff8u, 0x5a5a1234u};
#define KEEP(e) kept[at] = kept[at] * 31u + uint(e); at++;
// The operands of a round: `a` to `d` near the edges, as signed numbers too, `n` a shift, `w` a width.
#define OPERANDS \
    const uint set = turn + thread_ * 16u; \
    const uint a = EDGES[(set + *zero) & 15u] + (thread_ & 16u) * 0x01010101u, b = EDGES[(set >> 4 ^ turn * 5u) & 15u]; \
    const uint c = EDGES[(set * 7u + thread_) & 15u] ^ thread_, d = EDGES[(set * 11u + 3u) & 15u] + turn; \
    const uint n = (turn * 3u + thread_) & 31u, w = ((turn + thread_ * 5u) & 15u) + 1u; \
    const int i = int(a), j = int(b), k = int(c);
#define KERNEL(name, expressions) \
kernel void name(device const uint *zero [[buffer(0)]], device uint *out [[buffer(1)]], uint thread_ [[thread_position_in_grid]]) { \
    uint kept[48] = {}; \
    for (uint turn = 0; turn < 16u; turn++) { OPERANDS uint at = 0; expressions } \
    for (uint at = 0; at < 48u; at++) out[thread_ * 48u + at] = kept[at]; \
}
KERNEL(integers_0, \
    KEEP(a >> n & ((1u << w) - 1u)) \
    KEEP(a & ((1u << n) - 1u)) \
    KEEP(a & ~(~0u << n)) \
    KEEP(a << (32u - w) >> (32u - w)) \
    KEEP(uint(int(a << (32u - w)) >> (32u - w))) \
    KEEP(a << n >> n) \
    KEEP(uint(int(a << n) >> n)) \
    KEEP(a >> n << n) \
    KEEP((a & b) | (c & ~b)) \
    KEEP((a & ~b) | (c & b)) \
    KEEP(((a ^ c) & b) ^ c) \
    KEEP(((a ^ c) & b) ^ a) \
    KEEP((a & b) ^ (~a & c)) \
    KEEP((a & b) | (b & c) | (a & c)) \
    KEEP(a & ~b) \
    KEEP(a | ~b) \
    KEEP(~(a & b)) \
    KEEP(~(a | b)) \
    KEEP(~(a ^ b)) \
    KEEP(~a & (a + 1u)) \
    KEEP(a & (0u - a)) \
    KEEP(a ^ (a - 1u)) \
    KEEP(a & (a - 1u)) \
    KEEP(a | (a + 1u)) \
    KEEP(~a + 1u) \
    KEEP(~(a - 1u)) \
    KEEP(~(~a - b)) \
    KEEP(0u - (a - b)) \
    KEEP(a << n | a >> (31u & (0u - n))) \
    KEEP(a >> n | a << (31u & (0u - n))) \
    KEEP(a << w | a >> (32u - w)) \
    KEEP(a << w | b >> (32u - w)) \
    KEEP(a >> w | b << (32u - w)) \
    KEEP(a << 8 | a >> 24) \
    KEEP(a << 16 | a >> 16) \
    KEEP(a << 5 | b >> 27) \
    KEEP(a << 1 | b >> 31) \
    KEEP((a << 7 | a >> 25) ^ (a << 18 | a >> 14) ^ a >> 3) \
    KEEP(rotate(a, n) ^ rotate(b, 32u - w)) \
    KEEP(a >> 8 & 255u) \
    KEEP(a >> 16 & 255u) \
    KEEP(a >> 24) \
    KEEP(a & 255u) \
    KEEP(a >> 16) \
    KEEP(a & 65535u) \
    KEEP(a >> 4 & 15u) \
    KEEP(a >> 5 & 1u) \
    KEEP(uint(int(a << 8) >> 24)))
KERNEL(integers_1, \
    KEEP(uint(int(a << 16) >> 24)) \
    KEEP(uint(int(a << 24) >> 24)) \
    KEEP(uint(int(a << 16) >> 16)) \
    KEEP(uint(int(a) >> 16)) \
    KEEP(uint(int(short(a)))) \
    KEEP(uint(int(char(a >> 8)))) \
    KEEP(uint(uchar(a >> 16))) \
    KEEP((a >> (n & 24u)) & 255u) \
    KEEP((a >> (n & 16u)) & 65535u) \
    KEEP(uint(as_type<uchar4>(a).y)) \
    KEEP(uint(int(as_type<char4>(a).z))) \
    KEEP(uint(as_type<uchar4>(a)[n & 3u])) \
    KEEP(uint(as_type<ushort2>(a).y)) \
    KEEP(uint(int(as_type<short2>(a)[n & 1u]))) \
    KEEP((a & 255u) | (b & 255u) << 8 | (c & 255u) << 16 | (d & 255u) << 24) \
    KEEP((a & 65535u) | b << 16) \
    KEEP((a & 0xffff0000u) | (b & 65535u)) \
    KEEP((a & 0xffff0000u) | b >> 16) \
    KEEP(a >> 16 | b << 16) \
    KEEP(as_type<uint>(as_type<uchar4>(a).wzyx)) \
    KEEP(as_type<uint>(as_type<uchar4>(a).yxwz)) \
    KEEP(as_type<uint>(as_type<ushort2>(a).yx)) \
    KEEP(as_type<uint>(uchar4(as_type<uchar4>(a).xy, as_type<uchar4>(b).zw))) \
    KEEP((a & 0xff00ff00u) >> 8 | (a & 0x00ff00ffu) << 8) \
    KEEP((a & 0xaaaaaaaau) >> 1 | (a & 0x55555555u) << 1) \
    KEEP(a << 24 | (a & 0xff00u) << 8 | (a >> 8 & 0xff00u) | a >> 24) \
    KEEP(reverse_bits(as_type<uint>(as_type<uchar4>(a).wzyx))) \
    KEEP(reverse_bits(a) >> 24) \
    KEEP(reverse_bits(a << 24)) \
    KEEP(reverse_bits(a) >> n) \
    KEEP(a + b + c) \
    KEEP(a - b - c) \
    KEEP(a - (b + c)) \
    KEEP(a + (b - c)) \
    KEEP((a << 3) + b) \
    KEEP((a << 1) + b) \
    KEEP(a + (b << 2)) \
    KEEP((a << w) + b) \
    KEEP((a + b) << 3) \
    KEEP((a + b) << w) \
    KEEP((a << 4 | b)) \
    KEEP((a << w) | b) \
    KEEP(a & b | c) \
    KEEP(a | b | c) \
    KEEP(a ^ b ^ c) \
    KEEP((a ^ b) + c) \
    KEEP((a + b) ^ c) \
    KEEP((a & b) + c))
KERNEL(integers_2, \
    KEEP(a - (b << 2)) \
    KEEP((a << 2) - b) \
    KEEP(a * b + c) \
    KEEP(a * b - c) \
    KEEP(c - a * b) \
    KEEP(a * b + c * d) \
    KEEP(a * 3u) \
    KEEP(a * 5u) \
    KEEP(a * 7u) \
    KEEP(a * 9u) \
    KEEP(a * 12u) \
    KEEP(a * 255u) \
    KEEP(a * 257u) \
    KEEP(a * 65535u) \
    KEEP(a * 65537u) \
    KEEP(a * 0xffffffffu) \
    KEEP(a * 0x80000000u) \
    KEEP(a * 0xfffffff8u) \
    KEEP(a * 3u + b) \
    KEEP(a * (b << 4)) \
    KEEP((a + 5u) * 9u) \
    KEEP((a & 0xffffffu) * (b & 0xffffffu)) \
    KEEP((a & 0xffffffu) * (b & 0xffffffu) + c) \
    KEEP((a >> 8) * (b >> 8)) \
    KEEP(uint((int(a << 8) >> 8) * (int(b << 20) >> 20))) \
    KEEP(uint((int(a << 20) >> 20) * (int(b << 20) >> 20)) + c) \
    KEEP((a & 65535u) * (b & 65535u)) \
    KEEP((a >> 16) * (b & 65535u) + c) \
    KEEP(uint(int(short(a)) * int(short(b)))) \
    KEEP(uint(int(short(a)) * int(short(b)) / 2) + c) \
    KEEP(uint(short(a >> 16) * short(b)) + c) \
    KEEP(a * (b & 65535u)) \
    KEEP(a * uint(int(short(b)))) \
    KEEP(mulhi(a, b)) \
    KEEP(mulhi(a, b) + c) \
    KEEP(mulhi(a & 0xffffffu, b & 0xffffffu)) \
    KEEP(uint(mulhi(i, j))) \
    KEEP(uint(ulong(a) * b >> 32)) \
    KEEP(uint(long(i) * j >> 32)) \
    KEEP(uint(ulong(a) * b >> n)) \
    KEEP(uint((ulong(a) << 32 | b) >> n)) \
    KEEP(uint((ulong(a) << 32 | b) << n >> 32)) \
    KEEP(a * b >> 16) \
    KEEP(min(a, b)) \
    KEEP(max(a, b)) \
    KEEP(uint(min(i, j))) \
    KEEP(uint(max(i, j))) \
    KEEP(a < b ? a : b))
KERNEL(integers_3, \
    KEEP(a < b ? b : a) \
    KEEP(a <= b ? b : a) \
    KEEP(i < j ? a : b) \
    KEEP(i < j ? b : a) \
    KEEP(min(min(a, b), c)) \
    KEEP(max(max(a, b), c)) \
    KEEP(uint(min(min(i, j), k))) \
    KEEP(uint(max(max(i, j), k))) \
    KEEP(max(min(a, b), min(max(a, b), c))) \
    KEEP(uint(max(min(i, j), min(max(i, j), k)))) \
    KEEP(min(max(a, 5u), 1000u)) \
    KEEP(max(min(a, 1000u), 5u)) \
    KEEP(uint(min(max(i, -5), 1000))) \
    KEEP(uint(max(min(i, 255), 0))) \
    KEEP(min(a, 255u)) \
    KEEP(uint(clamp(i, 0, 65535))) \
    KEEP(max(a, 1u)) \
    KEEP(min(a, 1u)) \
    KEEP(uint(max(i, 0))) \
    KEEP(uint(min(i, 0))) \
    KEEP(max(a, b) - min(a, b)) \
    KEEP(a > b ? a - b : b - a) \
    KEEP(absdiff(a, b)) \
    KEEP(absdiff(a, b) + c) \
    KEEP(absdiff(i, j)) \
    KEEP(uint(abs(i >> 1))) \
    KEEP(abs(int(a >> 1) - int(b >> 1))) \
    KEEP(uint(-abs(i >> 1))) \
    KEEP(max(min(a, b), c)) \
    KEEP(min(max(a, b), c)) \
    KEEP(~min(~a, b)) \
    KEEP(uint(~max(~i, j))) \
    KEEP(a > b ? a - b : 0u) \
    KEEP(a < b ? 0u : a - b) \
    KEEP(max(a, b) - b) \
    KEEP(a - min(a, b)) \
    KEEP(a + b < a ? ~0u : a + b) \
    KEEP(min(a, ~b) + b) \
    KEEP(subsat(a, b)) \
    KEEP(addsat(a, b)) \
    KEEP(addsat(a, b) + c) \
    KEEP(uint(addsat(i, j))) \
    KEEP(uint(subsat(i, j))) \
    KEEP(uint(a + b < a)) \
    KEEP(uint(a < b)) \
    KEEP(a - b - uint(a < c)) \
    KEEP(a + b + uint(a + b < a)) \
    KEEP(a - (a >= b ? b : 0u)))
KERNEL(integers_4, \
    KEEP(a >= b ? a - b : a) \
    KEEP(select(0u, 1u, a < b)) \
    KEEP(select(0u, ~0u, a < b)) \
    KEEP(0u - uint(a < b)) \
    KEEP(uint(a < b) & c) \
    KEEP(a < b ? c : 0u) \
    KEEP(a < b ? 0u : c) \
    KEEP(a < b ? c : c + 1u) \
    KEEP(a < b ? c : ~c) \
    KEEP(a < b ? c : 0u - c) \
    KEEP(c + uint(a < b)) \
    KEEP(c - uint(a == b)) \
    KEEP((a < b ? 1u : 0u) + (c < d ? 1u : 0u)) \
    KEEP(a & 1u ? b : c) \
    KEEP((a >> n & 1u) != 0u ? b : c) \
    KEEP((a & 1u << n) != 0u ? b : c) \
    KEEP((a & b) == 0u ? c : d) \
    KEEP((a & b) == b ? c : d) \
    KEEP((a & 4u) == 4u ? 7u : 9u) \
    KEEP(a != 0u ? ctz(a) : 32u) \
    KEEP(a == 0u ? 32u : clz(a)) \
    KEEP(31u - clz(a)) \
    KEEP(31u ^ clz(a)) \
    KEEP(32u - clz(a)) \
    KEEP(clz(a) >> 5) \
    KEEP(ctz(a & 0xff00u)) \
    KEEP(a == 0u ? ~0u : ctz(a)) \
    KEEP(a == 0u ? ~0u : 31u - clz(a)) \
    KEEP(clz(reverse_bits(a))) \
    KEEP(ctz(reverse_bits(a))) \
    KEEP(popcount(a) == 1u ? b : c) \
    KEEP((a & (a - 1u)) == 0u ? b : c) \
    KEEP(popcount(a & ((1u << n) - 1u))) \
    KEEP(popcount(a) + popcount(b)) \
    KEEP(popcount(a) + b) \
    KEEP(popcount(~a)) \
    KEEP(32u - popcount(a)) \
    KEEP(popcount(a) & 1u) \
    KEEP(popcount(a & (0u - a))) \
    KEEP(clz(~a)) \
    KEEP(clz(a >> 16)) \
    KEEP(clz(a ^ uint(i >> 31))) \
    KEEP(a == 0u ? 0u : 1u << (31u - clz(a))) \
    KEEP(uint(i >= 0 && i < j)) \
    KEEP(uint(a - 5u < 10u)) \
    KEEP(uint(i > -5 && i < 100)) \
    KEEP(uint(a < b && c < d)) \
    KEEP(uint(a < b || c < d)))
KERNEL(integers_5, \
    KEEP(uint(a < c && b < c)) \
    KEEP(uint(a < b && a < c)) \
    KEEP(uint(i < 0 && j < 0)) \
    KEEP(uint(i < 0 || j < 0)) \
    KEEP(uint(i < 0 != j < 0)) \
    KEEP(uint(a != 0u && b != 0u)) \
    KEEP(uint(a == 0u && b == 0u)) \
    KEEP(uint(a == b || a == c)) \
    KEEP(uint(!(a < b))) \
    KEEP(uint((a ^ b) == 0u)) \
    KEEP(uint(a - b == 0u)) \
    KEEP(uint((a & 0xff00u) != 0u)) \
    KEEP(uint(a >> 8 == b >> 8)) \
    KEEP(uint((a & 0x80000000u) != 0u)) \
    KEEP(uint((a << 1) == 0u)) \
    KEEP(uint(i <= -1)) \
    KEEP(uint(a + 1u == 0u)) \
    KEEP(uint(~a == b)) \
    KEEP(uint(i >> 31 | 1)) \
    KEEP((a ^ uint(i >> 31)) - uint(i >> 31)) \
    KEEP(uint((i > 0) - (i < 0))) \
    KEEP((a + uint(i >> 31)) ^ uint(i >> 31)) \
    KEEP(uint(i >> 31) & b) \
    KEEP(uint(i >> 31) & 5u) \
    KEEP(a >> 31) \
    KEEP(a >> 31 ^ 1u) \
    KEEP(i < 0 ? 5u : 0u) \
    KEEP((a & b) + ((a ^ b) >> 1)) \
    KEEP((a | b) - ((a ^ b) >> 1)) \
    KEEP(hadd(a, b)) \
    KEEP(rhadd(a, b)) \
    KEEP(uint(hadd(i, j))) \
    KEEP((a >> 1) + (b >> 1)) \
    KEEP((a >> 1) + (b >> 1) + (a & b & 1u)) \
    KEEP((a | b) + (a & b)) \
    KEEP((a ^ b) + ((a & b) << 1)) \
    KEEP((a | b) - (a & b)) \
    KEEP(a + b - (a & b)) \
    KEEP((a << 3) >> 5) \
    KEEP((a << 5) >> 3) \
    KEEP((a >> 3) << 5) \
    KEEP((a >> 5) << 3) \
    KEEP(uint(i >> 3 << 5)) \
    KEEP(a >> (n & 7u) >> 8) \
    KEEP(a >> (n & 15u) >> (w & 15u)) \
    KEEP(a << (n & 15u) << (w & 15u)) \
    KEEP((a << 8) >> 24) \
    KEEP(1u << n))
KERNEL(integers_6, \
    KEEP(~(1u << n)) \
    KEEP(a | 1u << n) \
    KEEP(a & ~(1u << n)) \
    KEEP(a ^ 1u << n) \
    KEEP(0x80000000u >> n) \
    KEEP(uint(int(0x80000000u) >> n)) \
    KEEP(~0u >> n) \
    KEEP((a >> n) + (a >> w)) \
    KEEP(a / 8u) \
    KEEP(a % 8u) \
    KEEP(a / 3u) \
    KEEP(a % 3u) \
    KEEP(a / 7u) \
    KEEP(a % 7u) \
    KEEP(a / 10u) \
    KEEP(a % 10u) \
    KEEP(a / 641u) \
    KEEP(a / 0x80000001u) \
    KEEP(a / 60000u) \
    KEEP(uint(i / 8)) \
    KEEP(uint(i % 8)) \
    KEEP(uint(i / 3)) \
    KEEP(uint(i % 3)) \
    KEEP(uint(i / 7)) \
    KEEP(uint(i / -7)) \
    KEEP(uint(i % -10)) \
    KEEP(uint(i / 10)) \
    KEEP(uint(i / 65536)) \
    KEEP(a / (b | 1u)) \
    KEEP(a % (b | 1u)) \
    KEEP(a / (b >> 16 | 1u)) \
    KEEP(uint(i / int(b >> 1 | 1u))) \
    KEEP(uint(i % int(b >> 1 | 1u))) \
    KEEP(a / (1u << n)) \
    KEEP(a % (1u << n)) \
    KEEP(a / (b | 1u) * (b | 1u)) \
    KEEP(a - a / (b | 1u) * (b | 1u)) \
    KEEP((a / 10u) * 10u) \
    KEEP(a / 10u + a % 10u) \
    KEEP((a >> 16) / (b >> 16 | 1u)) \
    KEEP((a & 255u) / (b & 255u | 1u)) \
    KEEP((a & 255u) * (b & 255u) / 255u) \
    KEEP((a & 65535u) / 255u) \
    KEEP((a & 255u) * 257u >> 8) \
    KEEP(((a & 255u) * (b & 255u) + 128u) * 257u >> 16) \
    KEEP(a < b ? a < c ? d : a : b) \
    KEEP(a < b ? a : b < c ? b : c) \
    KEEP((a < b) == (c < d) ? a : d))
KERNEL(integers_7, \
    KEEP(a == 0u ? a : b) \
    KEEP(a == b ? a : b) \
    KEEP(a != b ? a : b) \
    KEEP(a == 5u ? 5u : a) \
    KEEP(a == 0u ? 0u : a * b) \
    KEEP(a < 32u ? b << (a & 31u) : 0u) \
    KEEP(a < 32u ? b >> (a & 31u) : 0u) \
    KEEP(n == 0u ? a : a >> n) \
    KEEP(n == 0u ? 0u : a >> (32u - n)) \
    KEEP(uint(a < b) * c) \
    KEEP(uint(a < b) << 4) \
    KEEP(uint(a < b) | uint(c < d) << 1) \
    KEEP((a ^ b) & (a ^ c)) \
    KEEP(((a + b) ^ a) & ((a + b) ^ b)) \
    KEEP(uint(int(((a + b) ^ a) & ((a + b) ^ b)) < 0)) \
    KEEP((a & 0x7f7f7f7fu) + (b & 0x7f7f7f7fu) ^ ((a ^ b) & 0x80808080u)) \
    KEEP((a - 0x01010101u) & ~a & 0x80808080u))
