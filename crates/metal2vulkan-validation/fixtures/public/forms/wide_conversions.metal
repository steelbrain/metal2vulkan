// Owned fixture: conversions between vectors of eight and of sixteen numbers, `vec<T, 8>` and
// `vec<T, 16>`, of every type of a number but `bool`.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// The numbers of `in` as each type, and each of those as the type of `in` again.
template <typename T, typename S, int N>
static void one(vec<S, N> in, device S *&out) {
    vec<S, N> again = vec<S, N>(vec<T, N>(in));
    for (int i = 0; i < N; i++) out[i] = again[i];
    out += N;
}

#define FROM(NAME, S, N)                                                                             \
    kernel void NAME(constant S *in [[buffer(0)]], device S *out [[buffer(1)]]) {                    \
        vec<S, N> v;                                                                                 \
        for (int i = 0; i < N; i++) v[i] = in[i];                                                    \
        one<char, S, N>(v, out); one<uchar, S, N>(v, out); one<short, S, N>(v, out);                 \
        one<ushort, S, N>(v, out); one<int, S, N>(v, out); one<uint, S, N>(v, out);                  \
        one<long, S, N>(v, out); one<ulong, S, N>(v, out); one<half, S, N>(v, out);                  \
        one<float, S, N>(v, out); NARROWER(S, N)                                                     \
    }
#define BFLOAT(S, N) one<bfloat, S, N>(v, out);
#define NONE(S, N)

#define NARROWER BFLOAT
FROM(of_char_8, char, 8)
FROM(of_char_16, char, 16)
FROM(of_uchar_8, uchar, 8)
FROM(of_uchar_16, uchar, 16)
FROM(of_short_8, short, 8)
FROM(of_short_16, short, 16)
FROM(of_ushort_8, ushort, 8)
FROM(of_ushort_16, ushort, 16)
FROM(of_int_8, int, 8)
FROM(of_int_16, int, 16)
FROM(of_uint_8, uint, 8)
FROM(of_uint_16, uint, 16)
FROM(of_half_8, half, 8)
#undef NARROWER
#define NARROWER NONE
FROM(of_half_16, half, 16)
FROM(of_float_8, float, 8)
FROM(of_float_16, float, 16)
#undef NARROWER
#define NARROWER BFLOAT
FROM(of_bfloat_8, bfloat, 8)
FROM(of_bfloat_16, bfloat, 16)
FROM(of_long_8, long, 8)
FROM(of_long_16, long, 16)
FROM(of_ulong_8, ulong, 8)
FROM(of_ulong_16, ulong, 16)

// Those left out above, as `bfloat` alone, and as `half`, `float` and `bfloat` in one kernel: there
// Metal gives the `bfloat`s the bits of the `half`s, which is another number.
#define BFLOATS(S, N)                                                                                \
    kernel void bfloats_of_##S##_##N(constant S *in [[buffer(0)]], device S *out [[buffer(1)]]) {    \
        vec<S, N> v;                                                                                 \
        for (int i = 0; i < N; i++) v[i] = in[i];                                                    \
        one<bfloat, S, N>(v, out);                                                                   \
    }                                                                                                \
    kernel void both_of_##S##_##N(constant S *in [[buffer(0)]], device S *out [[buffer(1)]]) {       \
        vec<S, N> v;                                                                                 \
        for (int i = 0; i < N; i++) v[i] = in[i];                                                    \
        one<half, S, N>(v, out);                                                                     \
        one<float, S, N>(v, out);                                                                    \
        one<bfloat, S, N>(v, out);                                                                   \
    }
BFLOATS(half, 16)
BFLOATS(float, 8)
BFLOATS(float, 16)
