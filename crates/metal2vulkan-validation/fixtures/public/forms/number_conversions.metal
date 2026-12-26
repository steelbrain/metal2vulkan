// Owned fixture: every conversion between number types, on one lane and on vectors of two, three and
// four. An entry converts one type to all the others, each from a vector of its own.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// What a conversion gives on four lanes, on three and one, and on two.
template <typename D>
static void put(device uchar *out, D one, vec<D, 2> two, vec<D, 3> three, vec<D, 4> four) {
    device vec<D, 4> *lanes = (device vec<D, 4> *)out;
    lanes[0] = four;
    lanes[1] = vec<D, 4>(three, one);
    lanes[2] = vec<D, 4>(two, 0, 1);
}

template <typename D, typename S>
static void to(vec<S, 4> from, device uchar *out) {
    put<D>(out, D(from.x), vec<D, 2>(from.xy), vec<D, 3>(from.xyz), vec<D, 4>(from));
}

// A `bool` in a buffer is a byte.
template <typename S>
static void to_bool(vec<S, 4> from, device uchar *out) {
    put<uchar>(out, bool(from.x), uchar2(bool2(from.xy)), uchar3(bool3(from.xyz)), uchar4(bool4(from)));
}

constant uint types = 12, block = 96;

template <typename S>
static void to_all(constant vec<S, 4> *in, device uchar *out, uint at) {
    in += types * at;
    out += types * block * at;
    to_bool(in[0], out);
    to<char>(in[1], out + block);
    to<uchar>(in[2], out + 2 * block);
    to<short>(in[3], out + 3 * block);
    to<ushort>(in[4], out + 4 * block);
    to<int>(in[5], out + 5 * block);
    to<uint>(in[6], out + 6 * block);
    to<long>(in[7], out + 7 * block);
    to<ulong>(in[8], out + 8 * block);
    to<half>(in[9], out + 9 * block);
    to<float>(in[10], out + 10 * block);
    to<bfloat>(in[11], out + 11 * block);
}

#define FROM(S)                                                                                      \
    kernel void from_##S(constant S##4 *in [[buffer(0)]], device uchar *out [[buffer(1)]],           \
                         uint at [[thread_position_in_grid]]) {                                      \
        to_all<S>(in, out, at);                                                                      \
    }
FROM(char)
FROM(uchar)
FROM(short)
FROM(ushort)
FROM(int)
FROM(uint)
FROM(long)
FROM(ulong)
FROM(half)
FROM(float)
FROM(bfloat)

kernel void from_bool(constant uchar4 *in [[buffer(0)]], device uchar *out [[buffer(1)]],
                      uint at [[thread_position_in_grid]]) {
    bool4 from[types];
    for (uint i = 0; i < types; i++) from[i] = in[types * at + i] > 1;
    out += types * block * at;
    to_bool(from[0], out);
    to<char>(from[1], out + block);
    to<uchar>(from[2], out + 2 * block);
    to<short>(from[3], out + 3 * block);
    to<ushort>(from[4], out + 4 * block);
    to<int>(from[5], out + 5 * block);
    to<uint>(from[6], out + 6 * block);
    to<long>(from[7], out + 7 * block);
    to<ulong>(from[8], out + 8 * block);
    to<half>(from[9], out + 9 * block);
    to<float>(from[10], out + 10 * block);
    to<bfloat>(from[11], out + 11 * block);
}

// Vectors of `long` and of `ulong` with zeros among their numbers, which MSL makes false. Metal's
// answer is true for every number of the first and false for every number of the second.
#define BOOLS(S)                                                                                     \
    kernel void bools_of_##S(constant S##4 *in [[buffer(0)]], device uchar4 *out [[buffer(1)]]) {    \
        out[0] = uchar4(bool4(in[0]));                                                               \
        out[1] = uchar4(uchar3(bool3(in[0].xyz)), 2);                                                \
        out[2] = uchar4(uchar2(bool2(in[0].xy)), 2, 2);                                              \
    }
BOOLS(long)
BOOLS(ulong)
