// Owned fixture: values of every type that a kernel states to be alike in a SIMD-group.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// What `uniform` holds comes back as it was, whatever the compiler does with the promise.
#define ALIKE(T)                                                                                    \
    {                                                                                               \
        uniform<T> one = make_uniform(T(in->x));                                                    \
        uniform<vec<T, 2>> two = make_uniform(vec<T, 2>(in->xy));                                   \
        uniform<vec<T, 3>> three = make_uniform(vec<T, 3>(in->xyz));                                \
        uniform<vec<T, 4>> four = make_uniform(vec<T, 4>(*in));                                     \
        out[0] = int4(vec<T, 4>(four));                                                             \
        out[1] = int4(int3(vec<T, 3>(three)), int(T(one)));                                         \
        out[2] = int4(int2(vec<T, 2>(two)), 0, 1);                                                  \
        out += 3;                                                                                   \
    }
kernel void alike(constant int4 *in [[buffer(0)]], device int4 *out [[buffer(1)]],
                  uint t [[thread_position_in_grid]]) {
    out += 36 * t;
    ALIKE(char) ALIKE(uchar) ALIKE(short) ALIKE(ushort) ALIKE(int) ALIKE(uint)
    ALIKE(long) ALIKE(ulong) ALIKE(half) ALIKE(float) ALIKE(bfloat) ALIKE(bool)
}
