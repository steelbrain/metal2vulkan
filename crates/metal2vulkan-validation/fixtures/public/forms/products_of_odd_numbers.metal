// Owned fixture: products over a SIMD-group and a quad-group of odd numbers, which no width of integer
// wraps to 0, and of powers of two of either sign, which no order rounds.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

static uint mixed(uint at, uint lane) {
    uint h = (at * 31u + lane + 1u) * 2654435769u;
    return h ^ (h >> 15);
}
// No factor is 1, so a product without one thread's factor, or with one twice, is another product.
template <typename T>
static T factor(uint at, uint lane) { return T(mixed(at, lane) | 3u); }
// Twos and halves in turn, as many of the one as of the other in any half of the threads, and on
// thread 3 a power of the lane's own.
template <typename T>
static T power(uint at, uint lane) {
    int by = at == 3 ? 3 * int(lane % 5) - 7 : (popcount(at ^ lane) & 1) ? 1 : -1;
    T size = ldexp(T(1), by);
    return mixed(at, lane) >> 31 ? size : -size;
}

#define PRODUCTS(T, OF, GROUP)                                                                       \
    kernel void GROUP##_products_##T(device T *out [[buffer(0)]],                                    \
                                     ushort at [[thread_index_in_##GROUP##group]]) {                 \
        out += 10 * at;                                                                              \
        out[0] = GROUP##_product(OF<T>(at, 0));                                                      \
        T##2 two = GROUP##_product(T##2(OF<T>(at, 1), OF<T>(at, 2)));                                \
        T##3 three = GROUP##_product(T##3(OF<T>(at, 3), OF<T>(at, 4), OF<T>(at, 5)));                \
        T##4 four = GROUP##_product(T##4(OF<T>(at, 6), OF<T>(at, 7), OF<T>(at, 8), OF<T>(at, 9)));   \
        for (uint i = 0; i < 2; ++i) out[1 + i] = two[i];                                            \
        for (uint i = 0; i < 3; ++i) out[3 + i] = three[i];                                          \
        for (uint i = 0; i < 4; ++i) out[6 + i] = four[i];                                           \
    }
#define BOTH(T, OF)                                                                                  \
    PRODUCTS(T, OF, simd)                                                                            \
    PRODUCTS(T, OF, quad)
BOTH(char, factor)
BOTH(uchar, factor)
BOTH(short, factor)
BOTH(ushort, factor)
BOTH(int, factor)
BOTH(uint, factor)
BOTH(half, power)
BOTH(float, power)
