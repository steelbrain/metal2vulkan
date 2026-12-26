// Owned fixture: MSL's functions of real numbers, each called on one lane and on vectors of two,
// three and four: the fast and the precise ones of `float`, and those of `half`.
// Written for this repository; no third-party source.
//
// A `rounded` entry stores each value in 1/256 (`float`) or 1/32 (`half`), as whole numbers: the
// functions' errors are far smaller, and the inputs are chosen so that each value lies near a whole
// number. An `exact` entry stores the values themselves, of functions whose answer is one number.
#include <metal_stdlib>
using namespace metal;

// What a function gives on four lanes, on three and one, and on two.
template <typename T>
static void put(thread device vec<T, 4> *&out, T one, vec<T, 2> two, vec<T, 3> three, vec<T, 4> four) {
    out[0] = four;
    out[1] = vec<T, 4>(three, one);
    out[2] = vec<T, 4>(two, 0, 1);
    out += 3;
}

template <typename S>
constexpr constant float parts = 256;
template <>
constexpr constant float parts<half> = 32;

template <typename S>
static void round_off(thread device int4 *&out, S one, vec<S, 2> two, vec<S, 3> three, vec<S, 4> four) {
    put(out, int(rint(float(one) * parts<S>)), int2(rint(float2(two) * parts<S>)),
        int3(rint(float3(three) * parts<S>)), int4(rint(float4(four) * parts<S>)));
}

#define OF_ONE(PUT, F) x = *in++; PUT(out, F(x.x), F(x.xy), F(x.xyz), F(x));
#define OF_TWO(PUT, F) x = *in++; y = *in++; PUT(out, F(x.x, y.x), F(x.xy, y.xy), F(x.xyz, y.xyz), F(x, y));
#define OF_THREE(PUT, F)                                                                             \
    x = *in++; y = *in++; z = *in++;                                                                 \
    PUT(out, F(x.x, y.x, z.x), F(x.xy, y.xy, z.xy), F(x.xyz, y.xyz, z.xyz), F(x, y, z));

#define ROUNDED(NAME, S, SPACE)                                                                      \
    kernel void NAME(constant S##4 *in [[buffer(0)]], device int4 *out [[buffer(1)]]) {              \
        S##4 x, y;                                                                           \
        OF_ONE(round_off<S>, SPACE::acos) OF_ONE(round_off<S>, SPACE::acosh)                         \
        OF_ONE(round_off<S>, SPACE::asin) OF_ONE(round_off<S>, SPACE::asinh)                         \
        OF_ONE(round_off<S>, SPACE::atan) OF_ONE(round_off<S>, SPACE::atanh)                         \
        OF_ONE(round_off<S>, SPACE::cos) OF_ONE(round_off<S>, SPACE::cosh)                           \
        OF_ONE(round_off<S>, SPACE::cospi) OF_ONE(round_off<S>, SPACE::exp)                          \
        OF_ONE(round_off<S>, SPACE::exp10) OF_ONE(round_off<S>, SPACE::exp2)                         \
        OF_ONE(round_off<S>, SPACE::log) OF_ONE(round_off<S>, SPACE::log10)                          \
        OF_ONE(round_off<S>, SPACE::log2) OF_ONE(round_off<S>, SPACE::rsqrt)                         \
        OF_ONE(round_off<S>, SPACE::sin) OF_ONE(round_off<S>, SPACE::sinh)                           \
        OF_ONE(round_off<S>, SPACE::sinpi) OF_ONE(round_off<S>, SPACE::sqrt)                         \
        OF_ONE(round_off<S>, SPACE::tan) OF_ONE(round_off<S>, SPACE::tanh)                           \
        OF_ONE(round_off<S>, SPACE::tanpi)                                                           \
        OF_TWO(round_off<S>, SPACE::atan2) OF_TWO(round_off<S>, SPACE::divide)                       \
        OF_TWO(round_off<S>, SPACE::pow) OF_TWO(round_off<S>, SPACE::powr)                           \
    }
ROUNDED(rounded_fast, float, metal::fast)
ROUNDED(rounded_precise, float, metal::precise)
ROUNDED(rounded_half, half, metal)

#define EXACT(NAME, S, SPACE)                                                                        \
    kernel void NAME(constant S##4 *in [[buffer(0)]], device S##4 *out [[buffer(1)]]) {              \
        S##4 x, y, z;                                                                        \
        OF_ONE(put, SPACE::fabs) OF_ONE(put, SPACE::ceil) OF_ONE(put, SPACE::floor)                  \
        OF_ONE(put, SPACE::fract) OF_ONE(put, SPACE::rint) OF_ONE(put, SPACE::round)                 \
        OF_ONE(put, SPACE::trunc) OF_ONE(put, SPACE::saturate) OF_ONE(put, metal::sign)              \
        OF_TWO(put, SPACE::fmax) OF_TWO(put, SPACE::fmin) OF_TWO(put, SPACE::fmod)                   \
        OF_TWO(put, metal::step)                                                                     \
        OF_THREE(put, SPACE::fma) OF_THREE(put, SPACE::clamp) OF_THREE(put, metal::mix)              \
        OF_THREE(put, metal::smoothstep) OF_THREE(put, SPACE::fmax3)                                 \
        OF_THREE(put, SPACE::fmin3) OF_THREE(put, SPACE::fmedian3)                                   \
    }
EXACT(exact_fast, float, metal::fast)
EXACT(exact_precise, float, metal::precise)
EXACT(exact_half, half, metal)
