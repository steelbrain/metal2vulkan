// Owned fixture: the expressions compilers' pattern tables look for, over 8-bit and 16-bit integers:
// shifts and masks that are a bit field, a rotate or a byte, sums and products that are one instruction,
// clamps, choices, tests of a sign or a bit, divisions by a constant. Every operand is computed, and each
// expression is taken over sixteen sets of operands a thread, folded to one word. Written for this
// repository; no third-party source.
//
// Left out, since Metal's compiler for the M3 answers it wrongly (macOS 27.0.1): `popcount` of a 16-bit
// number narrowed from a wider one.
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
KERNEL(narrow_0, \
    KEEP(ushort(ushort(a) + ushort(b))) \
    KEEP(ushort(ushort(a) - ushort(b))) \
    KEEP(ushort(ushort(a) * ushort(b))) \
    KEEP(ushort(ushort(a) & ushort(b))) \
    KEEP(ushort(ushort(a) | ushort(b))) \
    KEEP(ushort(ushort(a) ^ ushort(b))) \
    KEEP(ushort(ushort(a) * ushort(b) + ushort(c))) \
    KEEP(ushort(ushort(a) + ushort(b) + ushort(c))) \
    KEEP(ushort(~ushort(a))) \
    KEEP(ushort(-ushort(a))) \
    KEEP(ushort(ushort(a) >> (n & 15u))) \
    KEEP(ushort(ushort(a) << (n & 15u))) \
    KEEP(ushort(short(a) >> (n & 15u))) \
    KEEP(ushort(ushort(a) >> 3 << 5)) \
    KEEP(ushort(ushort(a) << 3 >> 5)) \
    KEEP(ushort(ushort(ushort(a) << 3) >> 5)) \
    KEEP(ushort(ushort(a) << (w & 15u) | ushort(a) >> (16u - (w & 15u)))) \
    KEEP(min(ushort(a), ushort(b))) \
    KEEP(max(ushort(a), ushort(b))) \
    KEEP(addsat(ushort(a), ushort(b))) \
    KEEP(subsat(ushort(a), ushort(b))) \
    KEEP(hadd(ushort(a), ushort(b))) \
    KEEP(rhadd(ushort(a), ushort(b))) \
    KEEP(absdiff(ushort(a), ushort(b))) \
    KEEP(mulhi(ushort(a), ushort(b))) \
    KEEP(rotate(ushort(a), ushort(b))) \
    KEEP(ushort(min(short(a), short(b)))) \
    KEEP(ushort(max(short(a), short(b)))) \
    KEEP(ushort(addsat(short(a), short(b)))) \
    KEEP(ushort(subsat(short(a), short(b)))) \
    KEEP(ushort(hadd(short(a), short(b)))) \
    KEEP(ushort(rhadd(short(a), short(b)))) \
    KEEP(ushort(absdiff(short(a), short(b)))) \
    KEEP(ushort(mulhi(short(a), short(b)))) \
    KEEP(clz(ushort(a))) \
    KEEP(ctz(ushort(a))) \
    KEEP(reverse_bits(ushort(a))) \
    KEEP(ushort(clz(short(a)))) \
    KEEP(clamp(ushort(a), ushort(5), ushort(100))) \
    KEEP(ushort(clamp(short(a), short(-5), short(100)))) \
    KEEP(min(min(ushort(a), ushort(b)), ushort(c))) \
    KEEP(max(max(ushort(a), ushort(b)), ushort(c))) \
    KEEP(ushort(max(min(short(a), short(b)), short(c)))) \
    KEEP(madsat(ushort(a), ushort(b), ushort(c))) \
    KEEP(madhi(ushort(a), ushort(b), ushort(c))) \
    KEEP(uint(ushort(a)) * uint(ushort(b))) \
    KEEP(uint(int(short(a)) * int(short(b)))) \
    KEEP(uint(ushort(a)) + uint(ushort(b))))
KERNEL(narrow_1, \
    KEEP((uint(ushort(a)) + uint(ushort(b))) >> 1) \
    KEEP((uint(ushort(a)) + uint(ushort(b)) + 1u) >> 1) \
    KEEP(uint(int(short(a)) - int(short(b)))) \
    KEEP(uint(ushort(a)) << 16u | uint(ushort(b))) \
    KEEP(uint(ushort(a) < ushort(b))) \
    KEEP(uint(short(a) < short(b))) \
    KEEP(uint(ushort(ushort(a) + 1) == 0)) \
    KEEP(ushort(a) < ushort(b) ? uint(ushort(a)) : c) \
    KEEP(ushort(ushort(a) / ushort(ushort(b) | 1))) \
    KEEP(ushort(ushort(a) % ushort(ushort(b) | 1))) \
    KEEP(ushort(short(a) / short((short(b) & 32767) | 1))) \
    KEEP(ushort(ushort(a) / 3)) \
    KEEP(ushort(ushort(a) % 10)) \
    KEEP(ushort(short(a) / 7)) \
    KEEP(ushort(uint(ushort(a)) * uint(ushort(b)) >> 16)) \
    KEEP(ushort(min(uint(ushort(a)) + uint(ushort(b)), 65535u))) \
    KEEP(ushort(max(int(ushort(a)) - int(ushort(b)), 0))) \
    KEEP(uint(ushort(a >> 4))) \
    KEEP(uint(int(short(a >> 4)))) \
    KEEP(uint(float(ushort(a)))) \
    KEEP(uint(ushort(float(ushort(a))))) \
    KEEP(as_type<uint>(ushort2(as_type<ushort2>(a) + as_type<ushort2>(b)))) \
    KEEP(as_type<uint>(ushort2(as_type<ushort2>(a) - as_type<ushort2>(b)))) \
    KEEP(as_type<uint>(ushort2(as_type<ushort2>(a) * as_type<ushort2>(b)))) \
    KEEP(as_type<uint>(min(as_type<ushort2>(a), as_type<ushort2>(b)))) \
    KEEP(as_type<uint>(max(as_type<ushort2>(a), as_type<ushort2>(b)))) \
    KEEP(as_type<uint>(addsat(as_type<ushort2>(a), as_type<ushort2>(b)))) \
    KEEP(as_type<uint>(subsat(as_type<ushort2>(a), as_type<ushort2>(b)))) \
    KEEP(as_type<uint>(hadd(as_type<ushort2>(a), as_type<ushort2>(b)))) \
    KEEP(as_type<uint>(absdiff(as_type<ushort2>(a), as_type<ushort2>(b)))) \
    KEEP(as_type<uint>(min(as_type<short2>(a), as_type<short2>(b)))) \
    KEEP(as_type<uint>(max(as_type<short2>(a), as_type<short2>(b)))) \
    KEEP(as_type<uint>(addsat(as_type<short2>(a), as_type<short2>(b)))) \
    KEEP(as_type<uint>(subsat(as_type<short2>(a), as_type<short2>(b)))) \
    KEEP(as_type<uint>(hadd(as_type<short2>(a), as_type<short2>(b)))) \
    KEEP(as_type<uint>(select(as_type<ushort2>(a), as_type<ushort2>(b), as_type<ushort2>(a) < as_type<ushort2>(b)))) \
    KEEP(as_type<uint>(ushort2(as_type<ushort2>(a) >> 3))) \
    KEEP(as_type<uint>(ushort2(as_type<short2>(a) >> 3))) \
    KEEP(uchar(uchar(a) + uchar(b))) \
    KEEP(uchar(uchar(a) - uchar(b))) \
    KEEP(uchar(uchar(a) * uchar(b))) \
    KEEP(uchar(uchar(a) & uchar(b))) \
    KEEP(uchar(uchar(a) | uchar(b))) \
    KEEP(uchar(uchar(a) ^ uchar(b))) \
    KEEP(uchar(uchar(a) * uchar(b) + uchar(c))) \
    KEEP(uchar(uchar(a) + uchar(b) + uchar(c))) \
    KEEP(uchar(~uchar(a))) \
    KEEP(uchar(-uchar(a))))
KERNEL(narrow_2, \
    KEEP(uchar(uchar(a) >> (n & 7u))) \
    KEEP(uchar(uchar(a) << (n & 7u))) \
    KEEP(uchar(char(a) >> (n & 7u))) \
    KEEP(uchar(uchar(a) >> 3 << 5)) \
    KEEP(uchar(uchar(a) << 3 >> 5)) \
    KEEP(uchar(uchar(uchar(a) << 3) >> 5)) \
    KEEP(uchar(uchar(a) << (w & 7u) | uchar(a) >> (8u - (w & 7u)))) \
    KEEP(min(uchar(a), uchar(b))) \
    KEEP(max(uchar(a), uchar(b))) \
    KEEP(addsat(uchar(a), uchar(b))) \
    KEEP(subsat(uchar(a), uchar(b))) \
    KEEP(hadd(uchar(a), uchar(b))) \
    KEEP(rhadd(uchar(a), uchar(b))) \
    KEEP(absdiff(uchar(a), uchar(b))) \
    KEEP(mulhi(uchar(a), uchar(b))) \
    KEEP(rotate(uchar(a), uchar(b))) \
    KEEP(uchar(min(char(a), char(b)))) \
    KEEP(uchar(max(char(a), char(b)))) \
    KEEP(uchar(addsat(char(a), char(b)))) \
    KEEP(uchar(subsat(char(a), char(b)))) \
    KEEP(uchar(hadd(char(a), char(b)))) \
    KEEP(uchar(rhadd(char(a), char(b)))) \
    KEEP(uchar(absdiff(char(a), char(b)))) \
    KEEP(uchar(mulhi(char(a), char(b)))) \
    KEEP(popcount(uchar(a))) \
    KEEP(clz(uchar(a))) \
    KEEP(ctz(uchar(a))) \
    KEEP(reverse_bits(uchar(a))) \
    KEEP(uchar(clz(char(a)))) \
    KEEP(clamp(uchar(a), uchar(5), uchar(100))) \
    KEEP(uchar(clamp(char(a), char(-5), char(100)))) \
    KEEP(min(min(uchar(a), uchar(b)), uchar(c))) \
    KEEP(max(max(uchar(a), uchar(b)), uchar(c))) \
    KEEP(uchar(max(min(char(a), char(b)), char(c)))) \
    KEEP(madsat(uchar(a), uchar(b), uchar(c))) \
    KEEP(madhi(uchar(a), uchar(b), uchar(c))) \
    KEEP(uint(uchar(a)) * uint(uchar(b))) \
    KEEP(uint(int(char(a)) * int(char(b)))) \
    KEEP(uint(uchar(a)) + uint(uchar(b))) \
    KEEP((uint(uchar(a)) + uint(uchar(b))) >> 1) \
    KEEP((uint(uchar(a)) + uint(uchar(b)) + 1u) >> 1) \
    KEEP(uint(int(char(a)) - int(char(b)))) \
    KEEP(uint(uchar(a)) << 8u | uint(uchar(b))) \
    KEEP(uint(uchar(a) < uchar(b))) \
    KEEP(uint(char(a) < char(b))) \
    KEEP(uint(uchar(uchar(a) + 1) == 0)) \
    KEEP(uchar(a) < uchar(b) ? uint(uchar(a)) : c) \
    KEEP(uchar(uchar(a) / uchar(uchar(b) | 1))))
KERNEL(narrow_3, \
    KEEP(uchar(uchar(a) % uchar(uchar(b) | 1))) \
    KEEP(uchar(char(a) / char((char(b) & 127) | 1))) \
    KEEP(uchar(uchar(a) / 3)) \
    KEEP(uchar(uchar(a) % 10)) \
    KEEP(uchar(char(a) / 7)) \
    KEEP(uchar(uint(uchar(a)) * uint(uchar(b)) >> 8)) \
    KEEP(uchar(min(uint(uchar(a)) + uint(uchar(b)), 255u))) \
    KEEP(uchar(max(int(uchar(a)) - int(uchar(b)), 0))) \
    KEEP(uint(uchar(a >> 4))) \
    KEEP(uint(int(char(a >> 4)))) \
    KEEP(uint(float(uchar(a)))) \
    KEEP(uint(uchar(float(uchar(a))))) \
    KEEP(as_type<uint>(uchar4(as_type<uchar4>(a) + as_type<uchar4>(b)))) \
    KEEP(as_type<uint>(uchar4(as_type<uchar4>(a) - as_type<uchar4>(b)))) \
    KEEP(as_type<uint>(uchar4(as_type<uchar4>(a) * as_type<uchar4>(b)))) \
    KEEP(as_type<uint>(min(as_type<uchar4>(a), as_type<uchar4>(b)))) \
    KEEP(as_type<uint>(max(as_type<uchar4>(a), as_type<uchar4>(b)))) \
    KEEP(as_type<uint>(addsat(as_type<uchar4>(a), as_type<uchar4>(b)))) \
    KEEP(as_type<uint>(subsat(as_type<uchar4>(a), as_type<uchar4>(b)))) \
    KEEP(as_type<uint>(hadd(as_type<uchar4>(a), as_type<uchar4>(b)))) \
    KEEP(as_type<uint>(absdiff(as_type<uchar4>(a), as_type<uchar4>(b)))) \
    KEEP(as_type<uint>(min(as_type<char4>(a), as_type<char4>(b)))) \
    KEEP(as_type<uint>(max(as_type<char4>(a), as_type<char4>(b)))) \
    KEEP(as_type<uint>(addsat(as_type<char4>(a), as_type<char4>(b)))) \
    KEEP(as_type<uint>(subsat(as_type<char4>(a), as_type<char4>(b)))) \
    KEEP(as_type<uint>(hadd(as_type<char4>(a), as_type<char4>(b)))) \
    KEEP(as_type<uint>(select(as_type<uchar4>(a), as_type<uchar4>(b), as_type<uchar4>(a) < as_type<uchar4>(b)))) \
    KEEP(as_type<uint>(uchar4(as_type<uchar4>(a) >> 3))) \
    KEEP(as_type<uint>(uchar4(as_type<char4>(a) >> 3))))
