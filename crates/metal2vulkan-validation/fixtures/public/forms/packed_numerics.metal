// metal-macos-min: 27.0
// Owned fixture: MSL 4.1's packed numbers of 4 and of 8 bits: unpacked to and packed from vectors
// of `float`, `half` and `bfloat`, packed by every rounding and saturation there is, and taken out
// of longer ones.
// Written for this repository; no third-party source.
#include <metal_stdlib>
#include <metal_packed_numeric>
using namespace metal;

template <typename Format, size_t N>
using Bytes = typename packed_numeric_type<Format, N>::storage_type;

// A number's bits, one word for every NaN.
static uint bits_of(float x) {
    uint bits = as_type<uint>(x);
    return (bits & 0x7fffffff) > 0x7f800000 ? 0x7fc00000 : bits;
}

template <typename Format, size_t N, typename T>
static void through(Bytes<Format, N> bytes, device Bytes<Format, N> *again, device uint *lanes) {
    vec<T, N> v = unpack<T>(packed_numeric_type<Format, N>(bytes));
    for (uint i = 0; i < N; i++) lanes[i] = bits_of(float(v[i]));
    *again = pack<Format>(v).as_storage_type();
}

// Bytes to numbers of each type, and back to bytes by the format's own rounding and saturation.
#define BYTES(NAME, FORMAT, N)                                                                       \
    kernel void NAME(constant Bytes<FORMAT, N> *in [[buffer(0)]],                                    \
                     device Bytes<FORMAT, N> *again [[buffer(1)]], device uint *lanes [[buffer(2)]], \
                     uint t [[thread_position_in_grid]]) {                                           \
        through<FORMAT, N, float>(in[t], again + 3 * t, lanes + 3 * N * t);                          \
        through<FORMAT, N, half>(in[t], again + 3 * t + 1, lanes + 3 * N * t + N);                   \
        through<FORMAT, N, bfloat>(in[t], again + 3 * t + 2, lanes + 3 * N * t + 2 * N);             \
    }
BYTES(four_e4m3, metal_fp8_e4m3_format, 4)
BYTES(eight_e4m3, metal_fp8_e4m3_format, 8)
BYTES(four_e5m2, metal_fp8_e5m2_format, 4)
BYTES(eight_e5m2, metal_fp8_e5m2_format, 8)
BYTES(eight_e2m1, metal_fp4_e2m1_format, 8)
BYTES(sixteen_e2m1, metal_fp4_e2m1_format, 16)
BYTES(eight_int4, int4b_format, 8)
BYTES(sixteen_int4, int4b_format, 16)
BYTES(eight_uint4, uint4b_format, 8)
BYTES(sixteen_uint4, uint4b_format, 16)
BYTES(four_char, char, 4)
BYTES(eight_char, char, 8)
BYTES(four_uchar, uchar, 4)
BYTES(eight_uchar, uchar, 8)

template <typename Format, rounding_mode R, saturation_mode S>
static void one(vec<float, 8> v, device uchar *out) {
    Bytes<Format, 8> bytes = pack<Format, R, S>(v).as_storage_type();
    for (uint i = 0; i < sizeof(bytes); i++) out[i] = bytes[i];
}

template <typename Format, saturation_mode S>
static void by_every_rounding(vec<float, 8> v, device uchar *out) {
    one<Format, rounding_mode::to_nearest_even, S>(v, out);
    one<Format, rounding_mode::to_nearest_away, S>(v, out + 8);
    one<Format, rounding_mode::toward_zero, S>(v, out + 16);
    one<Format, rounding_mode::toward_pos_inf, S>(v, out + 24);
    one<Format, rounding_mode::toward_neg_inf, S>(v, out + 32);
}

// Eight numbers a thread to every format.
kernel void every_rounding(constant float *in [[buffer(0)]], device uchar *out [[buffer(1)]],
                           uint t [[thread_position_in_grid]]) {
    vec<float, 8> v;
    for (uint i = 0; i < 8; i++) v[i] = in[8 * t + i];
    out += 400 * t;
    by_every_rounding<metal_fp8_e4m3_format, saturation_mode::saturate>(v, out);
    by_every_rounding<metal_fp8_e5m2_format, saturation_mode::none>(v, out + 40);
    by_every_rounding<metal_fp8_e5m2_format, saturation_mode::saturate>(v, out + 80);
    by_every_rounding<metal_fp4_e2m1_format, saturation_mode::saturate>(v, out + 120);
    by_every_rounding<int4b_format, saturation_mode::saturate>(v, out + 160);
    by_every_rounding<int4b_format, saturation_mode::symmetric_saturate>(v, out + 200);
    by_every_rounding<uint4b_format, saturation_mode::saturate>(v, out + 240);
    by_every_rounding<char, saturation_mode::saturate>(v, out + 280);
    by_every_rounding<char, saturation_mode::symmetric_saturate>(v, out + 320);
    by_every_rounding<uchar, saturation_mode::saturate>(v, out + 360);
}

template <typename Format, size_t N, size_t From, ushort First>
static void part(constant uchar *in, device uchar *&out) {
    Bytes<Format, From> all;
    for (uint i = 0; i < sizeof(all); i++) all[i] = in[i];
    Bytes<Format, N> bytes = packed_numeric_type<Format, From>(all).template extract<N>(First).as_storage_type();
    for (uint i = 0; i < sizeof(bytes); i++) out[i] = bytes[i];
    out += 8;
}

// Runs of a longer one's numbers: the first run, the second and the last. Metal takes the number a
// run starts at as a constant alone, and a whole number of runs in.
#define RUNS(NAME, FIRST)                                                                            \
    kernel void NAME(constant uchar *in [[buffer(0)]], device uchar *out [[buffer(1)]]) {            \
        part<metal_fp8_e4m3_format, 4, 16, FIRST(4, 16)>(in, out);                                   \
        part<metal_fp8_e4m3_format, 8, 16, FIRST(8, 16)>(in, out);                                   \
        part<metal_fp8_e4m3_format, 4, 32, FIRST(4, 32)>(in, out);                                   \
        part<metal_fp8_e5m2_format, 4, 16, FIRST(4, 16)>(in, out);                                   \
        part<metal_fp8_e5m2_format, 8, 16, FIRST(8, 16)>(in, out);                                   \
        part<metal_fp8_e5m2_format, 8, 32, FIRST(8, 32)>(in, out);                                   \
        part<metal_fp4_e2m1_format, 8, 16, FIRST(8, 16)>(in, out);                                   \
        part<metal_fp4_e2m1_format, 8, 32, FIRST(8, 32)>(in, out);                                   \
        part<metal_fp4_e2m1_format, 16, 32, FIRST(16, 32)>(in, out);                                 \
        part<int4b_format, 8, 16, FIRST(8, 16)>(in, out);                                            \
        part<int4b_format, 8, 32, FIRST(8, 32)>(in, out);                                            \
        part<int4b_format, 16, 32, FIRST(16, 32)>(in, out);                                          \
        part<uint4b_format, 8, 16, FIRST(8, 16)>(in, out);                                           \
        part<uint4b_format, 16, 32, FIRST(16, 32)>(in, out);                                         \
        part<char, 4, 16, FIRST(4, 16)>(in, out);                                                    \
        part<char, 8, 16, FIRST(8, 16)>(in, out);                                                    \
        part<uchar, 4, 16, FIRST(4, 16)>(in, out);                                                   \
        part<uchar, 8, 32, FIRST(8, 32)>(in, out);                                                   \
    }
#define ONE(N, K) 0
#define TWO(N, K) N
#define LAST(N, K) (K - N)
RUNS(first_runs, ONE)
RUNS(second_runs, TWO)
RUNS(last_runs, LAST)
