// Owned fixture: operands few programs move: the third of a median's kin, a width of inserted bits, the
// row length and corner of an 8 by 8 matrix in memory, and numbers past the sign bit where signed and
// unsigned part. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

static uint mixed(uint at, uint lane) {
    uint n = (at * 40 + lane + 1) * 2654435761u;
    return (n ^ n >> 15) * 2246822519u;
}
template <typename T>
static T whole(uint at, uint lane) {
    ulong n = ulong(mixed(at, lane)) << 32 | mixed(at + 77, lane);
    return T(n >> (64 - 8 * sizeof(T)));
}
// Quarters between -16 and 16, none of them alike.
template <typename T>
static T part(uint at, uint lane) {
    return T(int(mixed(at, lane) >> 25) - 64) / 4;
}

// Ten lanes: a value, and vectors of two, three and four.
template <typename T>
static void keep(device T *out, T one, vec<T, 2> two, vec<T, 3> three, vec<T, 4> four) {
    out[0] = one;
    for (uint i = 0; i < 2; i++) out[1 + i] = two[i];
    for (uint i = 0; i < 3; i++) out[3 + i] = three[i];
    for (uint i = 0; i < 4; i++) out[6 + i] = four[i];
}
#define ONE(OF, N) OF<T>(at, N)
#define TWO(OF, N) vec<T, 2>(ONE(OF, N + 1), ONE(OF, N + 2))
#define THREE(OF, N) vec<T, 3>(ONE(OF, N + 3), ONE(OF, N + 4), ONE(OF, N + 5))
#define FOUR(OF, N) vec<T, 4>(ONE(OF, N + 6), ONE(OF, N + 7), ONE(OF, N + 8), ONE(OF, N + 9))
#define OF_ONE(F, OF) keep(out + 10 * n++, T(F(ONE(OF, 0))), F(TWO(OF, 0)), F(THREE(OF, 0)), F(FOUR(OF, 0)));
#define OF_TWO(F, OF)                                                                                \
    keep(out + 10 * n++, T(F(ONE(OF, 0), ONE(OF, 10))), F(TWO(OF, 0), TWO(OF, 10)),                  \
         F(THREE(OF, 0), THREE(OF, 10)), F(FOUR(OF, 0), FOUR(OF, 10)));
#define OF_THREE(F, OF)                                                                              \
    keep(out + 10 * n++, T(F(ONE(OF, 0), ONE(OF, 10), ONE(OF, 20))),                                 \
         F(TWO(OF, 0), TWO(OF, 10), TWO(OF, 20)), F(THREE(OF, 0), THREE(OF, 10), THREE(OF, 20)),     \
         F(FOUR(OF, 0), FOUR(OF, 10), FOUR(OF, 20)));
// `clamp` between the lesser and the greater of two.
#define CLAMP(V, A, B) clamp(V, min(A, B), max(A, B))
#define KERNEL(NAME, TYPE)                                                                           \
    kernel void NAME##_##TYPE(device TYPE *out [[buffer(0)]], uint at [[thread_position_in_grid]]) { \
        typedef TYPE T;                                                                              \
        uint n = 0;

#define WHOLE(TYPE)                                                                                  \
KERNEL(orders, TYPE)                                                                                 \
    out += 70 * at;                                                                                  \
    OF_TWO(min, whole) OF_TWO(max, whole) OF_THREE(min3, whole) OF_THREE(max3, whole)                \
    OF_THREE(median3, whole) OF_THREE(CLAMP, whole) OF_ONE(abs, whole)                               \
}
WHOLE(char) WHOLE(uchar) WHOLE(short) WHOLE(ushort)
WHOLE(int) WHOLE(uint) WHOLE(long) WHOLE(ulong)
#define PARTS(TYPE)                                                                                  \
KERNEL(orders, TYPE)                                                                                 \
    out += 80 * at;                                                                                  \
    OF_TWO(min, part) OF_TWO(max, part) OF_THREE(min3, part) OF_THREE(max3, part)                    \
    OF_THREE(median3, part) OF_THREE(CLAMP, part) OF_ONE(abs, part) OF_ONE(sign, part)               \
}
PARTS(half) PARTS(float)

// Bits of a value laid into another's, at a place and of a width of the thread's own.
#define INSERTS(TYPE)                                                                                \
KERNEL(inserts, TYPE)                                                                                \
    uint bits = 8 * sizeof(T), from = at * 5 % bits, width = at * 7 % (bits - from + 1);             \
    out += 10 * at;                                                                                  \
    keep(out + 10 * n++, T(insert_bits(ONE(whole, 0), ONE(whole, 10), from, width)),                 \
         insert_bits(TWO(whole, 0), TWO(whole, 10), from, width),                                    \
         insert_bits(THREE(whole, 0), THREE(whole, 10), from, width),                                \
         insert_bits(FOUR(whole, 0), FOUR(whole, 10), from, width));                                 \
}
INSERTS(char) INSERTS(uchar) INSERTS(short) INSERTS(ushort) INSERTS(int) INSERTS(uint)

// The greatest and least of words on both sides of the sign bit, in each memory.
#define ORDERED(TYPE)                                                                                \
KERNEL(memories, TYPE)                                                                               \
    T first = whole<T>(at, 0), second = whole<T>(at, 1);                                             \
    device atomic_##TYPE *shared = (device atomic_##TYPE *)out;                                      \
    atomic_store_explicit(shared + 4 * at, first, memory_order_relaxed);                             \
    atomic_store_explicit(shared + 4 * at + 1, first, memory_order_relaxed);                         \
    atomic_fetch_min_explicit(shared + 4 * at, second, memory_order_relaxed);                        \
    atomic_fetch_max_explicit(shared + 4 * at + 1, second, memory_order_relaxed);                    \
    threadgroup atomic_##TYPE *beside = group + 2 * (at % 8);                                        \
    atomic_store_explicit(beside, first, memory_order_relaxed);                                      \
    atomic_store_explicit(beside + 1, first, memory_order_relaxed);                                  \
    atomic_fetch_min_explicit(beside, second, memory_order_relaxed);                                 \
    atomic_fetch_max_explicit(beside + 1, second, memory_order_relaxed);                             \
    out[4 * at + 2] = atomic_load_explicit(beside, memory_order_relaxed);                            \
    out[4 * at + 3] = atomic_load_explicit(beside + 1, memory_order_relaxed);                        \
    n++;                                                                                             \
}
#undef KERNEL
#define KERNEL(NAME, TYPE)                                                                           \
    kernel void NAME##_##TYPE(device TYPE *out [[buffer(0)]],                                        \
                              threadgroup atomic_##TYPE *group [[threadgroup(0)]],                   \
                              uint at [[thread_position_in_grid]]) {                                 \
        typedef TYPE T;                                                                              \
        uint n = 0;
ORDERED(int) ORDERED(uint)

// An 8 by 8 matrix of a larger square, from a corner of it and as it lies or turned, and stored into a
// square of another row length.
#define SQUARES(TYPE)                                                                                \
    kernel void squares_##TYPE(device const TYPE *in [[buffer(0)]], device TYPE *out [[buffer(1)]],  \
                               threadgroup TYPE *beside [[threadgroup(0)]],                          \
                               ushort lane [[thread_index_in_simdgroup]]) {                          \
        simdgroup_matrix<TYPE, 8, 8> plain, turned, behind;                                          \
        simdgroup_load(plain, in, 13);                                                               \
        simdgroup_load(turned, in, 13, ulong2(3, 5), true);                                          \
        simdgroup_store(plain, out, 11);                                                             \
        simdgroup_store(turned, out + 110, 11, ulong2(2, 1));                                        \
        simdgroup_store(plain, beside, 9);                                                           \
        simdgroup_barrier(mem_flags::mem_threadgroup);                                               \
        simdgroup_load(behind, beside, 9);                                                           \
        simdgroup_store(behind, out + 230, 10, ulong2(0, 0), true);                                  \
    }
SQUARES(half) SQUARES(float) SQUARES(bfloat)

// Every number of a matrix filled with one, and of a product of two added to a third.
#define SUMS(TYPE)                                                                                   \
    kernel void sums_##TYPE(device const TYPE *in [[buffer(0)]], device TYPE *out [[buffer(1)]],     \
                            ushort lane [[thread_index_in_simdgroup]]) {                             \
        simdgroup_matrix<TYPE, 8, 8> filled(TYPE(3)), plain, sum;                                    \
        simdgroup_store(filled, out);                                                                \
        simdgroup_load(plain, in, 13);                                                               \
        simdgroup_multiply_accumulate(sum, simdgroup_matrix<TYPE, 8, 8>(TYPE(1)), plain, plain);     \
        simdgroup_store(sum, out + 64);                                                              \
    }
SUMS(half) SUMS(float)
