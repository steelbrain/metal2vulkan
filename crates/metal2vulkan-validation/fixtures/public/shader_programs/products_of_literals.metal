// Owned fixture: the high halves of 64-bit products, of two literals and of a literal and a value,
// alone and with a third number added. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;
constant uint WORDS = 128;
static void keep(device uint *&out, ulong x) { *out++ = uint(x); *out++ = uint(x >> 32); }
static void keep(device uint *&out, long x) { keep(out, ulong(x)); }
static void keep(device uint *&out, ulong2 x) { keep(out, x.x); keep(out, x.y); }
static void keep(device uint *&out, long2 x) { keep(out, ulong2(x)); }
// Two literals, then the first beside the value.
#define PAIR(T, a, b) keep(out, mulhi(T(a), T(b))); keep(out, madhi(T(a), T(b), v)); keep(out, mulhi(v, T(b)));
#define EACH(T, all, top) PAIR(T, all, all) PAIR(T, all, top) PAIR(T, top, top) PAIR(T, all, 7) PAIR(T, top, 7) \
    PAIR(T, 0x123456789ABCDEF0, 0x7EDCBA9876543210) PAIR(T, 0x1FFFFFFFF, 0x1FFFFFFFF) PAIR(T, 0xFFFFFFFF, 0x100000001) PAIR(T, 0, all) PAIR(T, 1, all)

kernel void of_unsigned(constant ulong *values [[buffer(0)]], device uint *all [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    device uint *out = all + i * WORDS;
    ulong v = values[i];
    EACH(ulong, 0xFFFFFFFFFFFFFFFF, 0x8000000000000000)
    keep(out, mulhi(ulong2(0xFFFFFFFFFFFFFFFF, 0x8000000000000000), ulong2(0xFFFFFFFFFFFFFFFF, 7)));
    keep(out, mulhi(ulong2(0xFFFFFFFFFFFFFFFF, v), ulong2(0xFFFFFFFFFFFFFFFF, v)));
}

kernel void of_signed(constant long *values [[buffer(0)]], device uint *all [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    device uint *out = all + i * WORDS;
    long v = values[i];
    EACH(long, 0xFFFFFFFFFFFFFFFF, 0x8000000000000000)
    keep(out, mulhi(long2(0xFFFFFFFFFFFFFFFF, 0x8000000000000000), long2(0x7FFFFFFFFFFFFFFF, 7)));
    keep(out, mulhi(long2(0x7FFFFFFFFFFFFFFF, v), long2(0x7FFFFFFFFFFFFFFF, v)));
}
