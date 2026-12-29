// Owned fixture: SIMD-group and quad-group functions over numbers on both sides of zero and of every
// size, no two threads' alike, each lane of each answer kept. Written for this repository; no
// third-party source.
#include <metal_stdlib>
using namespace metal;

// Ten lanes of a thread: one value, and vectors of two, three and four.
template <typename T>
struct Lanes {
    T one;
    vec<T, 2> two;
    vec<T, 3> three;
    vec<T, 4> four;
};
static uint mixed(uint at, uint lane) {
    uint n = (at * 10 + lane + 1) * 2654435761u;
    return (n ^ n >> 15) * 2246822519u;
}

// Whole numbers of every bit, the sign's too.
template <typename T>
static T whole(uint at, uint lane) {
    return T(mixed(at, lane) >> (32 - 8 * sizeof(T)));
}
// One bit but the lowest of one thread in four, no bit of the others.
template <typename T>
static T bit(uint at, uint lane) {
    return (at + lane) % 4 == 1 ? T(2 << mixed(at, lane) % (8 * sizeof(T) - 1)) : T(0);
}
// Quarters between -16 and 16.
template <typename T>
static T part(uint at, uint lane) {
    return T(int(mixed(at, lane) >> 25) - 64) / 4;
}
// 1 and -1, a thread in eight 2 or -2 and another a half, so that no order of a product rounds.
template <typename T>
static T factor(uint at, uint lane) {
    T size = (at + lane) % 8 == 1 ? T(2) : (at + lane) % 8 == 5 ? T(0.5) : T(1);
    return mixed(at, lane) >> 31 ? size : -size;
}
#define LANES(T, OF, FIRST)                                                                          \
    Lanes<T>{OF<T>(at, FIRST), vec<T, 2>(OF<T>(at, FIRST + 1), OF<T>(at, FIRST + 2)),                \
             vec<T, 3>(OF<T>(at, FIRST + 3), OF<T>(at, FIRST + 4), OF<T>(at, FIRST + 5)),            \
             vec<T, 4>(OF<T>(at, FIRST + 6), OF<T>(at, FIRST + 7), OF<T>(at, FIRST + 8), OF<T>(at, FIRST + 9))}

// The ten lanes of an answer, one behind another.
template <typename T>
static void keep(device T *out, T one, vec<T, 2> two, vec<T, 3> three, vec<T, 4> four) {
    out[0] = one;
    for (uint i = 0; i < 2; i++) out[1 + i] = two[i];
    for (uint i = 0; i < 3; i++) out[3 + i] = three[i];
    for (uint i = 0; i < 4; i++) out[6 + i] = four[i];
}
#define EACH(F, V) keep(out + 10 * n++, F(V.one), F(V.two), F(V.three), F(V.four));
#define FILL(F, ...)                                                                                 \
    keep(out + 10 * n++, F(v.one, f.one, __VA_ARGS__), F(v.two, f.two, __VA_ARGS__),                 \
         F(v.three, f.three, __VA_ARGS__), F(v.four, f.four, __VA_ARGS__));

// The shuffles fill from a second value; those of a part of a group go round a half of a quad-group and
// a quarter of a SIMD-group.
#define NUMBERS(GROUP, PART, STEP)                                                                   \
    uint n = 0;                                                                                      \
    EACH(GROUP##_sum, v)                                                                             \
    EACH(GROUP##_min, v)                                                                             \
    EACH(GROUP##_max, v)                                                                             \
    EACH(GROUP##_product, p)                                                                         \
    EACH(GROUP##_prefix_exclusive_product, p)                                                        \
    EACH(GROUP##_prefix_inclusive_product, p)                                                        \
    EACH(GROUP##_broadcast_first, v)                                                                 \
    FILL(GROUP##_shuffle_and_fill_up, ushort(STEP))                                                  \
    FILL(GROUP##_shuffle_and_fill_down, ushort(STEP))                                                \
    FILL(GROUP##_shuffle_and_fill_up, ushort(STEP), ushort(PART))                                    \
    FILL(GROUP##_shuffle_and_fill_down, ushort(STEP), ushort(PART))
#define BITS(GROUP)                                                                                  \
    EACH(GROUP##_and, a)                                                                             \
    EACH(GROUP##_or, o)                                                                              \
    EACH(GROUP##_xor, v)

#define KERNEL(NAME, T, INDEX) kernel void NAME(device T *out [[buffer(0)]], ushort at [[INDEX]])
#define WHOLE(T)                                                                                     \
    KERNEL(simd_numbers_##T, T, thread_index_in_simdgroup) {                                         \
        Lanes<T> v = LANES(T, whole, 0), f = LANES(T, whole, 400), p = v, o = LANES(T, bit, 0);      \
        Lanes<T> a = {T(~o.one), ~o.two, ~o.three, ~o.four};                                         \
        out += 140 * at;                                                                             \
        NUMBERS(simd, 8, 5)                                                                          \
        BITS(simd)                                                                                   \
    }                                                                                                \
    KERNEL(quad_numbers_##T, T, thread_index_in_quadgroup) {                                         \
        Lanes<T> v = LANES(T, whole, 0), f = LANES(T, whole, 400), p = v, o = LANES(T, bit, 0);      \
        Lanes<T> a = {T(~o.one), ~o.two, ~o.three, ~o.four};                                         \
        out += 140 * at;                                                                             \
        NUMBERS(quad, 2, 1)                                                                          \
        BITS(quad)                                                                                   \
    }
#define PARTS(T)                                                                                     \
    KERNEL(simd_numbers_##T, T, thread_index_in_simdgroup) {                                         \
        Lanes<T> v = LANES(T, part, 0), f = LANES(T, part, 400), p = LANES(T, factor, 0);            \
        out += 110 * at;                                                                             \
        NUMBERS(simd, 8, 5)                                                                          \
    }                                                                                                \
    KERNEL(quad_numbers_##T, T, thread_index_in_quadgroup) {                                         \
        Lanes<T> v = LANES(T, part, 0), f = LANES(T, part, 400), p = LANES(T, factor, 0);            \
        out += 110 * at;                                                                             \
        NUMBERS(quad, 2, 1)                                                                          \
    }
WHOLE(char)
WHOLE(uchar)
WHOLE(short)
WHOLE(ushort)
WHOLE(int)
WHOLE(uint)
PARTS(half)
PARTS(float)
