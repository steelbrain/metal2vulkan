// metal-std: metal4.0
// Owned fixture: the integer functions the compiler has under names of its own: counted, turned and
// reversed bits, bytes in the other order, sums, differences and products that tell whether they
// overflowed, and the greatest and the least of two vectors' lanes. No count is asked of a zero.
// Thread t takes four words of the input (`words`) and writes four words from 4t on.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

static uint4 words(device const uint *in, uint t) {
    return uint4(in[t & 63], in[(t * 7 + 3) & 63], in[(t * 5 + 11) & 63], in[(t * 13 + 29) & 63]);
}

static void tell(device uint *out, uint t, uint a, uint b, uint c) {
    out[4 * t] = a;
    out[4 * t + 1] = b;
    out[4 * t + 2] = c;
    out[4 * t + 3] = t;
}

#define PROGRAM(name)                                                                              \
    kernel void name(device uint *out [[buffer(0)]], device const uint *in [[buffer(1)]],          \
                     uint t [[thread_position_in_grid]])

PROGRAM(ci_counts) {
    uint4 w = words(in, t);
    uint low = w.x << (w.y & 31), high = w.x >> (w.z & 31);
    ulong wide = ulong(w.x) << 32 | w.y;
    uint counts = __builtin_ctz(low | 1u << 31) + __builtin_clz(high | 1) * 64 + __builtin_ffs(int(low)) * 4096;
    uint wides = __builtin_ctzl(wide << (w.z & 63) | 1ul << 63) + __builtin_clzl(wide >> (w.w & 63) | 1) * 128 +
                 __builtin_popcountl(wide) * 16384;
    uint signs = __builtin_clrsb(int(w.x) >> (w.w & 31)) + __builtin_popcount(w.z) * 64 + __builtin_parity(w.w) * 4096 +
                 __builtin_ffs(0) * 8192;
    tell(out, t, counts, wides, signs);
}

PROGRAM(ci_reversed) {
    uint4 w = words(in, t);
    ulong wide = ulong(w.z) << 32 | w.w;
    uint small = __builtin_bswap16(ushort(w.x)) | uint(__builtin_bitreverse16(ushort(w.y))) << 16;
    ulong turned = __builtin_bswap64(wide) ^ __builtin_bitreverse64(wide * 3);
    uint bytes = __builtin_bitreverse8(uchar(w.x)) | uint(__builtin_bitreverse8(uchar(w.y >> 8))) << 8;
    tell(out, t, small ^ bytes * 0x01000193, __builtin_bswap32(w.x) ^ __builtin_bitreverse32(w.y),
         uint(turned) ^ uint(turned >> 32) * 3);
}

PROGRAM(ci_turned) {
    uint4 w = words(in, t);
    ulong wide = ulong(w.x) << 32 | w.y;
    uint small = __builtin_rotateleft8(uchar(w.x), uchar(w.y & 7)) |
                 uint(__builtin_rotateright16(ushort(w.z), ushort(w.w & 15))) << 8;
    ulong turned = __builtin_rotateleft64(wide, w.z & 63) + __builtin_rotateright64(wide, w.w & 63);
    tell(out, t, small, __builtin_rotateleft32(w.x, w.y & 31) ^ __builtin_rotateright32(w.z, w.w & 31),
         uint(turned) ^ uint(turned >> 32) * 3);
}

PROGRAM(ci_overflows) {
    uint4 w = words(in, t);
    uint flags = 0, sum = 0;
    uint r;
    int q;
    long l;
    ushort h;
    char c;
    flags = flags * 2 + __builtin_add_overflow(w.x, w.y, &r);
    sum = sum * 31 + r;
    flags = flags * 2 + __builtin_sub_overflow(w.y, w.z, &r);
    sum = sum * 31 + r;
    flags = flags * 2 + __builtin_mul_overflow(w.x >> (w.w & 31), w.z >> 15, &r);
    sum = sum * 31 + r;
    flags = flags * 2 + __builtin_add_overflow(int(w.x), int(w.y), &q);
    sum = sum * 31 + uint(q);
    flags = flags * 2 + __builtin_sub_overflow(int(w.z), int(w.w), &q);
    sum = sum * 31 + uint(q);
    flags = flags * 2 + __builtin_mul_overflow(int(w.x) >> (w.w & 31), int(w.z) >> 15, &q);
    sum = sum * 31 + uint(q);
    flags = flags * 2 + __builtin_add_overflow(long(ulong(w.x) << 32), long(ulong(w.y) << 32), &l);
    sum = sum * 31 + uint(l >> 32);
    flags = flags * 2 + __builtin_add_overflow(ushort(w.x), ushort(w.y), &h);
    sum = sum * 31 + h;
    flags = flags * 2 + __builtin_mul_overflow(char(w.z >> 4), char(w.w & 15), &c);
    sum = sum * 31 + uint(int(c));
    tell(out, t, flags, sum, uint(sizeof(l)));
}

PROGRAM(ci_lanes) {
    uint4 w = words(in, t);
    int4 s = int4(w);
    uint4 most = __builtin_elementwise_max(w, w.yzwx), least = __builtin_elementwise_min(w, w.zwxy);
    int4 high = __builtin_elementwise_max(s, s.wxyz), low = __builtin_elementwise_min(s, s.yzwx);
    int4 size = __builtin_elementwise_abs(s >> 1);
    tell(out, t, most.x + least.y * 3 + most.z * 5 + least.w * 7, uint(high.x + low.y * 3 + high.z * 5 + low.w * 7),
         uint(size.x + size.y * 3 + size.z * 5 + size.w * 7));
}
