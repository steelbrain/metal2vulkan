// Owned fixture: MSL's functions of whole numbers, each called on one lane and on vectors of two,
// three and four of every integer type, and the functions of `bool` vectors.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// What a function gives on four lanes, on three and one, and on two.
template <typename T, typename U>
static void put(thread device vec<T, 4> *&out, U one, vec<U, 2> two, vec<U, 3> three, vec<U, 4> four) {
    out[0] = vec<T, 4>(four);
    out[1] = vec<T, 4>(vec<T, 3>(three), T(one));
    out[2] = vec<T, 4>(vec<T, 2>(two), 0, 1);
    out += 3;
}

// `rotate` by a number of bits that is less than the type's.
template <typename T>
static T turn(T x, T y) {
    return rotate(x, T(y & T(sizeof(make_scalar_t<T>) * 8 - 1)));
}

#define OF_ONE(F) put(out, F(x.x), F(x.xy), F(x.xyz), F(x));
#define OF_TWO(F) put(out, F(x.x, y.x), F(x.xy, y.xy), F(x.xyz, y.xyz), F(x, y));
#define OF_THREE(F)                                                                                  \
    put(out, F(x.x, y.x, z.x), F(x.xy, y.xy, z.xy), F(x.xyz, y.xyz, z.xyz), F(x, y, z));

// `y` is never above `z`: they are the bounds of `clamp`.
#define EVERY(S)                                                                                     \
    kernel void of_##S(constant S##4 *in [[buffer(0)]], device S##4 *out [[buffer(1)]],              \
                       constant uint2 *field [[buffer(2)]], uint at [[thread_position_in_grid]]) {   \
        S##4 x = in[3 * at], y = in[3 * at + 1], z = in[3 * at + 2];                                 \
        uint offset = field[at].x, bits = field[at].y;                                               \
        out += calls * 3 * at;                                                                       \
        OF_ONE(abs) OF_ONE(clz) OF_ONE(ctz) OF_ONE(popcount) OF_ONE(reverse_bits)                    \
        OF_TWO(absdiff) OF_TWO(addsat) OF_TWO(subsat) OF_TWO(hadd) OF_TWO(rhadd)                     \
        OF_TWO(max) OF_TWO(min) OF_TWO(mulhi) OF_TWO(turn)                                           \
        OF_THREE(clamp) OF_THREE(madhi) OF_THREE(madsat)                                             \
        OF_THREE(max3) OF_THREE(min3) OF_THREE(median3)                                              \
        put(out, extract_bits(x.x, offset, bits), extract_bits(x.xy, offset, bits),                  \
            extract_bits(x.xyz, offset, bits), extract_bits(x, offset, bits));                       \
        put(out, insert_bits(x.x, y.x, offset, bits), insert_bits(x.xy, y.xy, offset, bits),         \
            insert_bits(x.xyz, y.xyz, offset, bits), insert_bits(x, y, offset, bits));               \
    }
constant uint calls = 22;
EVERY(char)
EVERY(uchar)
EVERY(short)
EVERY(ushort)
EVERY(int)
EVERY(uint)
EVERY(long)
EVERY(ulong)

#define PRODUCTS(S)                                                                                  \
    kernel void products_of_##S(constant S##4 *in [[buffer(0)]], device S##4 *out [[buffer(1)]]) {   \
        S##4 x = in[0], y = in[1], z = in[2];                                                        \
        OF_TWO(mul24) OF_THREE(mad24)                                                                \
    }
PRODUCTS(int)
PRODUCTS(uint)

// Which lanes of a vector hold: a bit for each function and width.
kernel void of_bool(constant uint4 *in [[buffer(0)]], device uint *out [[buffer(1)]],
                    uint at [[thread_position_in_grid]]) {
    bool4 x = in[at] > 1;
    out[at] = any(x.xy) | any(x.xyz) << 1 | any(x) << 2 | all(x.xy) << 3 | all(x.xyz) << 4 | all(x) << 5
              | any(x.x) << 6 | all(x.y) << 7;
}
