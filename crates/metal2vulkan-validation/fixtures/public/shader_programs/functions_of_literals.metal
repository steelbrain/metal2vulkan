// Owned fixture: each integer function and operator with one operand a literal and the others read from
// a buffer, one word an expression. A compiler folds, matches and encodes a literal apart from a value,
// so each literal is of a kind that asks for its own form: 0, 1, 7, a power of two, the least and the
// most number, and one near the most. Written for this repository; no third-party source.
//
// Left out, since Metal's compiler for the M3 answers them wrongly (macOS 27.0.1): `madsat` with a
// literal 0 factor, a 64-bit `madsat` of the least number and -1 with the least number added, an unsigned
// 32-bit literal of the last 128 divided, `insert_bits` of no bits at bit 32, `extract_bits` of no bits of
// -1, and `popcount` of a 16-bit number narrowed from a wider one. An addition that a signed type cannot
// hold is made of unsigned numbers.
#include <metal_stdlib>
using namespace metal;
constant uint WORDS = 320;
static uint word(uint x) { return x; }
static uint word(int x) { return uint(x); }
static uint word(ushort x) { return x; }
static uint word(short x) { return ushort(x); }
static uint word(uchar x) { return x; }
static uint word(char x) { return uchar(x); }
static uint word(ulong x) { return uint(x) ^ uint(x >> 32) * 31u; }
static uint word(long x) { return word(ulong(x)); }
#define KEEP(e) out[n++] = word(e);
#define EACH(M, f) M(f, 0) M(f, 1) M(f, 7) M(f, 8) M(f, most) M(f, least) M(f, near)
#define FIRST_OR_SECOND(f, v) KEEP(f(T(v), b)) KEEP(f(a, T(v)))
#define FACTOR(f, v) if (T(v) != T(0)) { KEEP(f(T(v), a, b)) KEEP(f(a, T(v), b)) }
#define ADDEND(f, v) if (T(v) != least || unsigned_) KEEP(f(a, b, T(v)))
#define WRAPPED(o, v) KEEP(T(U(T(v)) o U(b))) KEEP(T(U(a) o U(T(v))))
#define DIVIDED(o, v) if (T(v) != least && !(top == 31 && unsigned_ && T(v) > T(most - T(128)))) KEEP(T(T(v) o T(b | 1)))
#define DIVISOR(o, v) if (T(v) != T(0) && T(v) != T(-1)) KEEP(T(a o T(v)))
#define SHIFTED(o, v) KEEP(T(T(v) >> (U(b) & U(top)))) KEEP(T(U(T(v)) << (U(b) & U(top))))
#define CHOSEN(o, v) KEEP(T(a < T(v) ? a : b)) KEEP(T(T(v) <= b ? a : b)) KEEP(select(T(v), b, a > b))
template <typename T, typename U> static void functions(T a, T b, device uint *out) {
    // `least` is the least number of a signed type, and the highest bit alone of an unsigned one.
    const bool unsigned_ = T(-1) > T(0);
    const uint top = sizeof(T) * 8 - 1;
    const T least = T(U(1) << top), most = unsigned_ ? T(-1) : T(~(U(1) << top)), near = T(most - T(100));
    uint n = 0;
    EACH(FIRST_OR_SECOND, addsat) EACH(FIRST_OR_SECOND, subsat) FIRST_OR_SECOND(addsat, -1) FIRST_OR_SECOND(subsat, -1)
    EACH(FIRST_OR_SECOND, hadd)
    EACH(FIRST_OR_SECOND, rhadd) EACH(FIRST_OR_SECOND, min) EACH(FIRST_OR_SECOND, max)
    EACH(FIRST_OR_SECOND, absdiff) EACH(FIRST_OR_SECOND, mulhi)
    EACH(FACTOR, madsat) KEEP(madsat(a, b, T(1))) KEEP(madsat(a, b, most)) if (sizeof(T) != 8 || unsigned_) KEEP(madsat(a, b, least))
    EACH(FACTOR, madhi) EACH(ADDEND, madhi)
    KEEP(rotate(T(1), b)) KEEP(rotate(near, b)) KEEP(rotate(a, T(1))) KEEP(rotate(a, T(top))) KEEP(rotate(a, T(8)))
    KEEP(clamp(a, T(0), most)) KEEP(clamp(a, T(1), T(7))) KEEP(clamp(T(7), min(a, b), max(a, b)))
    EACH(WRAPPED, +) EACH(WRAPPED, -) EACH(WRAPPED, *) EACH(WRAPPED, &) EACH(WRAPPED, |) EACH(WRAPPED, ^)
    EACH(DIVIDED, /) EACH(DIVIDED, %) EACH(DIVISOR, /) EACH(DIVISOR, %)
    KEEP(T(a / T(3))) KEEP(T(a % T(10))) KEEP(T(T(100) / T(b | 1))) KEEP(T(T(100) % T(b | 1)))
    EACH(SHIFTED, >>) KEEP(T(a >> 1)) KEEP(T(a >> top)) KEEP(T(U(a) << top))
    EACH(CHOSEN, <)
    if (sizeof(T) != 2) KEEP(popcount(a)) KEEP(clz(a)) KEEP(ctz(a)) KEEP(reverse_bits(a))
}
// The bit fields, which are of 32 bits: a literal base of 16 bits and of more, of either sign.
#define FIELDS(M) M(0) M(1) M(7) M(0x1234) M(0x7fff) M(0x8000) M(0xffff) M(0x10001) M(0x7fffffff) M(-1) M(-5) M(-32768) M(-32769)
#define TAKEN(v) KEEP(extract_bits(T(v), at, 5u)) KEEP(extract_bits(T(v), at, 1u)) KEEP(extract_bits(T(v), at, of)) KEEP(extract_bits(T(v), 3u, of)) if (T(v) > T(0) || T(v) != T(-1)) KEEP(extract_bits(T(v), 0u, of))
#define BESIDE(v) { vec<T, 2> field = extract_bits(vec<T, 2>(T(v), a), at, 5u); KEEP(field.x) KEEP(field.y) }
#define NARROW(v) KEEP(extract_bits(ushort(v), at % 12u, 5u)) KEEP(extract_bits(short(v), at % 12u, 5u))
// A field written with shifts and masks, which a compiler may read as a bit-field extract.
#define MASKED(v) KEEP((uint(v) >> at) & ((1u << of) - 1u)) KEEP((uint(v) & (((1u << of) - 1u) << at)) >> at)
#define MASKED_BESIDE(v) { uint2 field = (uint2(uint(a), uint(v)) >> at) & ((1u << of) - 1u); KEEP(field.x) KEEP(field.y) }
#define PUT(v) KEEP(insert_bits(T(v), a, at, 5u)) KEEP(insert_bits(a, T(v), at, 5u)) KEEP(insert_bits(a, T(v), at, of)) KEEP(insert_bits(T(v), T(7), at, of)) KEEP(insert_bits(a, T(v), 3u, of))
#define PLACE(p, q) KEEP(extract_bits(a, p, q)) KEEP(insert_bits(a, b, p, q))
template <typename T> static void fields(T a, T b, uint n, device uint *out) {
    const uint at = uint(b) & 15u, of = uint(a) % 17u;
    FIELDS(TAKEN) FIELDS(BESIDE) FIELDS(PUT) FIELDS(NARROW) FIELDS(MASKED) FIELDS(MASKED_BESIDE)
    PLACE(0u, 0u) PLACE(0u, 32u) PLACE(0u, 1u) PLACE(5u, 7u) PLACE(31u, 1u) PLACE(16u, 16u) PLACE(8u, 8u)
    KEEP(extract_bits(a, 32u, 0u)) KEEP(extract_bits(a, at, 5u)) KEEP(extract_bits(a, at, of)) KEEP(insert_bits(a, b, at, of))
}
#define KERNEL(T, U) kernel void T##_literals(device const ulong2 *in [[buffer(0)]], device uint *out [[buffer(1)]], uint thread_ [[thread_position_in_grid]]) { functions<T, U>(T(in[thread_].x), T(in[thread_].y), out + WORDS * thread_); }
KERNEL(int, uint) KERNEL(uint, uint) KERNEL(short, ushort) KERNEL(ushort, ushort) KERNEL(char, uchar) KERNEL(uchar, uchar) KERNEL(long, ulong) KERNEL(ulong, ulong)
#define FIELD_KERNEL(T) kernel void T##_fields(device const ulong2 *in [[buffer(0)]], device uint *out [[buffer(1)]], uint thread_ [[thread_position_in_grid]]) { fields<T>(T(in[thread_].x), T(in[thread_].y), 0, out + WORDS * thread_); }
FIELD_KERNEL(int) FIELD_KERNEL(uint)
