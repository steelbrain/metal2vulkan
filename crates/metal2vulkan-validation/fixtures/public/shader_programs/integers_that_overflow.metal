// Owned fixture: sums, differences and products of integers with whether each overflowed, at every
// width. Eight threads by eight take each pair of a type's edges: 0, 1, all ones, the least and the
// greatest signed number, one below it, 3 and a one half way up. Slot 0 takes eight words a thread:
// the sum's low and high word, the difference's, the product's, and a bit for each that overflowed.
// - io_long_sums, io_ulong_sums: the product not asked. Metal's compiler for the GPU ends on a
//   64-bit product asked whether it overflowed, so io_long and io_ulong run in our own test alone.
// - io_tests: the same of `uint`, asked by a product's high half and by dividing it again.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

template <typename T, typename U>
static T edge(uint k) {
    constexpr uint bits = sizeof(T) * 8;
    U top = U(U(1) << (bits - 1));
    U all[8] = {0, 1, U(~U(0)), top, U(top - 1), U(top - 2), 3, U(U(1) << (bits / 2))};
    return T(all[k & 7]);
}

template <typename T, typename U, bool ASKED = true>
static void overflows(device uint *out, uint i) {
    T a = edge<T, U>(i & 7);
    T b = edge<T, U>(i >> 3);
    T sum;
    T difference;
    T product;
    uint over = __builtin_add_overflow(a, b, &sum) ? 1 : 0;
    over |= __builtin_sub_overflow(a, b, &difference) ? 2 : 0;
    if (ASKED) {
        over |= __builtin_mul_overflow(a, b, &product) ? 4 : 0;
    } else {
        product = T(U(a) * U(b));
    }
    device uint *o = out + 8 * i;
    o[0] = uint(ulong(sum));
    o[1] = uint(ulong(sum) >> 32);
    o[2] = uint(ulong(difference));
    o[3] = uint(ulong(difference) >> 32);
    o[4] = uint(ulong(product));
    o[5] = uint(ulong(product) >> 32);
    o[6] = over;
    o[7] = i;
}

#define OVERFLOWS(name, T, U)                                                                      \
    kernel void name(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {         \
        overflows<T, U>(out, i);                                                                   \
    }

OVERFLOWS(io_char, char, uchar)
OVERFLOWS(io_uchar, uchar, uchar)
OVERFLOWS(io_short, short, ushort)
OVERFLOWS(io_ushort, ushort, ushort)
OVERFLOWS(io_int, int, uint)
OVERFLOWS(io_uint, uint, uint)
OVERFLOWS(io_long, long, ulong)
OVERFLOWS(io_ulong, ulong, ulong)

kernel void io_long_sums(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    overflows<long, ulong, false>(out, i);
}

kernel void io_ulong_sums(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    overflows<ulong, ulong, false>(out, i);
}

kernel void io_tests(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    uint a = edge<uint, uint>(i & 7);
    uint b = edge<uint, uint>(i >> 3);
    device uint *o = out + 8 * i;
    o[0] = a * b;
    o[1] = (ulong(a) * ulong(b)) >> 32 != 0 ? 1 : 0;
    o[2] = b != 0 && a * b / b != a ? 1 : 0;
    o[3] = a + b;
    o[4] = a + b < a ? 1 : 0;
    o[5] = a - b;
    o[6] = a - b > a ? 1 : 0;
    o[7] = i;
}
