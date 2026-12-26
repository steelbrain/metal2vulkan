// Owned fixture: products of 8x8 matrices of a SIMD group whose operands, sum and result are of
// different types, and matrices with one number along the diagonal or in every place.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

template <typename T>
using Matrix = simdgroup_matrix<T, 8, 8>;

// Three matrices of whole numbers, of each type: `a`, `b` and `c`.
struct Numbers {
    const device float *floats;
    const device half *halves;
    const device bfloat *bfloats;
    const device float *of(float) const { return floats; }
    const device half *of(half) const { return halves; }
    const device bfloat *of(bfloat) const { return bfloats; }
};

// `a * b + c` of matrices of `T`, `U` and `V` as one of `R`.
template <typename R, typename T, typename U, typename V>
static void one(Numbers in, device R *&out) {
    Matrix<T> a;
    Matrix<U> b;
    Matrix<V> c;
    simdgroup_load(a, in.of(T()));
    simdgroup_load(b, in.of(U()) + 64);
    simdgroup_load(c, in.of(V()) + 128);
    Matrix<R> d;
    simdgroup_multiply_accumulate(d, a, b, c);
    simdgroup_store(d, out);
    out += 64;
}

#define SUMS(R, T, U) one<R, T, U, float>(in, out); one<R, T, U, half>(in, out); one<R, T, U, bfloat>(in, out);
#define PRODUCTS(R, T) SUMS(R, T, float) SUMS(R, T, half) SUMS(R, T, bfloat)
#define RESULTS(NAME, R)                                                                             \
    kernel void NAME(const device float *floats [[buffer(0)]], const device half *halves [[buffer(1)]], \
                     const device bfloat *bfloats [[buffer(2)]], device R *out [[buffer(3)]]) {      \
        Numbers in = {floats, halves, bfloats};                                                      \
        PRODUCTS(R, float) PRODUCTS(R, half) PRODUCTS(R, bfloat)                                     \
    }
RESULTS(to_float, float)
RESULTS(to_half, half)
RESULTS(to_bfloat, bfloat)

// A matrix with a number along its diagonal and one with it in every place: as they are, and added to
// a product of two others. The number is one of `T` in memory, or made of a `float`.
template <typename T>
static void stored(T number, device T *out) {
    simdgroup_store(Matrix<T>(number), out);
    simdgroup_store(make_filled_simdgroup_matrix<T, 8, 8>(number), out + 64);
}
template <typename T>
static void added(T number, device float *out) {
    Matrix<float> one = Matrix<float>(1.0f), sum;
    simdgroup_multiply_accumulate(sum, one, one, Matrix<T>(number));
    simdgroup_store(sum, out);
    simdgroup_multiply_accumulate(sum, one, one, make_filled_simdgroup_matrix<T, 8, 8>(number));
    simdgroup_store(sum, out + 64);
}
#define FILLS(T)                                                                                     \
    kernel void stored_##T(constant T &number [[buffer(0)]], device T *out [[buffer(1)]]) {          \
        stored<T>(number, out);                                                                      \
    }                                                                                                \
    kernel void stored_made_##T(constant float &number [[buffer(0)]], device T *out [[buffer(1)]]) { \
        stored<T>(T(number), out);                                                                   \
    }                                                                                                \
    kernel void added_##T(constant T &number [[buffer(0)]], device float *out [[buffer(1)]]) {       \
        added<T>(number, out);                                                                       \
    }                                                                                                \
    kernel void added_made_##T(constant float &number [[buffer(0)]], device float *out [[buffer(1)]]) { \
        added<T>(T(number), out);                                                                    \
    }
FILLS(float)
FILLS(half)
FILLS(bfloat)
