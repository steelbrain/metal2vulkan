// Owned fixture: MSL's SIMD-group and quad-group functions that take a value, each called on one
// lane and on vectors of two, three and four of every type they take.
// Written for this repository; no third-party source.
//
// A thread's values follow from its index in the group, and it stores a word for each function, made
// of the ten lanes its four calls gave. Where MSL gives a thread no value (a shuffle past the group's
// ends) the thread stores 0.
#include <metal_stdlib>
using namespace metal;

__attribute__((noinline)) static uint mixed(uint4 a, uint4 b, uint2 c) {
    a = a * uint4(1, 131, 17161, 2248091) + b * uint4(294499921, 3, 393, 51483);
    return a.x + a.y + a.z + a.w + 6744273 * c.x + 77 * c.y;
}

template <typename T>
static uint word(T one, vec<T, 2> two, vec<T, 3> three, vec<T, 4> four) {
    return mixed(uint4(int4(four)), uint4(uint3(int3(three)), uint(int(one))), uint2(int2(two)));
}

// Values of 1 to 4, and of 1 but for a 2 on one thread in eight, so that a product is small.
template <typename T>
struct Lanes {
    T one;
    vec<T, 2> two;
    vec<T, 3> three;
    vec<T, 4> four;
    Lanes(uint4 v) : one(v.x), two(vec<T, 2>(v.yx)), three(vec<T, 3>(v.zxy)), four(vec<T, 4>(v)) {}
};
static uint4 values(uint at) {
    return (at * uint4(1, 3, 5, 7) + uint4(0, 1, 2, 3)) / 2 % 4 + 1;
}
static uint4 factors(uint at) {
    return select(uint4(1), uint4(2), at % 8 == uint4(1, 2, 5, 7));
}

#define EACH(V, F, ...) word(F(V.one __VA_ARGS__), F(V.two __VA_ARGS__), F(V.three __VA_ARGS__), F(V.four __VA_ARGS__))
#define COMMA ,
#define FILL(F, ...)                                                                                 \
    word(F(v.one, f.one, __VA_ARGS__), F(v.two, f.two, __VA_ARGS__), F(v.three, f.three, __VA_ARGS__), \
         F(v.four, f.four, __VA_ARGS__))

#define ENTRY(NAME, INDEX)                                                                           \
    kernel void NAME(device uint *out [[buffer(0)]], constant ushort *by [[buffer(1)]], ushort at [[INDEX]])
#define SIMD(NAME) ENTRY(NAME, thread_index_in_simdgroup)
#define QUAD(NAME) ENTRY(NAME, thread_index_in_quadgroup)

#define FOLDS(GROUP, T)                                                                              \
    Lanes<T> v(values(at)), f(factors(at));                                                          \
    out += 9 * at;                                                                                   \
    out[0] = EACH(v, GROUP##_sum);                                                                   \
    out[1] = EACH(f, GROUP##_product);                                                               \
    out[2] = EACH(v, GROUP##_min);                                                                   \
    out[3] = EACH(v, GROUP##_max);                                                                   \
    out[4] = EACH(v, GROUP##_prefix_exclusive_sum);                                                  \
    out[5] = EACH(v, GROUP##_prefix_inclusive_sum);                                                  \
    out[6] = EACH(f, GROUP##_prefix_exclusive_product);                                              \
    out[7] = EACH(f, GROUP##_prefix_inclusive_product);                                              \
    out[8] = EACH(v, GROUP##_broadcast_first);

#define MOVES(GROUP, T, SIZE)                                                                        \
    Lanes<T> v(values(at)), f(factors(at));                                                          \
    ushort step = *by;                                                                               \
    out += 11 * at;                                                                                  \
    out[0] = EACH(v, GROUP##_broadcast, COMMA step);                                                 \
    out[1] = EACH(v, GROUP##_shuffle, COMMA ushort((at * 5 + step) % SIZE));                         \
    uint up = EACH(v, GROUP##_shuffle_up, COMMA step), down = EACH(v, GROUP##_shuffle_down, COMMA step); \
    out[2] = at < step ? 0 : up;                                                                     \
    out[3] = at + step >= SIZE ? 0 : down;                                                           \
    out[4] = EACH(v, GROUP##_shuffle_xor, COMMA step);                                               \
    out[5] = EACH(v, GROUP##_shuffle_rotate_up, COMMA step);                                         \
    out[6] = EACH(v, GROUP##_shuffle_rotate_down, COMMA step);                                       \
    out[7] = FILL(GROUP##_shuffle_and_fill_up, step);                                                \
    out[8] = FILL(GROUP##_shuffle_and_fill_down, step);                                              \
    out[9] = FILL(GROUP##_shuffle_and_fill_up, step, ushort(4));                                     \
    out[10] = FILL(GROUP##_shuffle_and_fill_down, step, ushort(4));

#define BITS(GROUP, T)                                                                               \
    Lanes<T> v(values(at) * 29), f(~values(at) | 32);                                                \
    out += 3 * at;                                                                                   \
    out[0] = EACH(f, GROUP##_and);                                                                   \
    out[1] = EACH(v, GROUP##_or);                                                                    \
    out[2] = EACH(v, GROUP##_xor);

#define EVERY(T)                                                                                     \
    SIMD(simd_folds_##T) { FOLDS(simd, T) }                                                          \
    SIMD(simd_moves_##T) { MOVES(simd, T, 32) }                                                      \
    QUAD(quad_folds_##T) { FOLDS(quad, T) }                                                          \
    QUAD(quad_moves_##T) { MOVES(quad, T, 4) }
#define WHOLE(T)                                                                                     \
    EVERY(T)                                                                                         \
    SIMD(simd_bits_##T) { BITS(simd, T) }                                                            \
    QUAD(quad_bits_##T) { BITS(quad, T) }
WHOLE(char)
WHOLE(uchar)
WHOLE(short)
WHOLE(ushort)
WHOLE(int)
WHOLE(uint)
EVERY(half)
EVERY(float)
