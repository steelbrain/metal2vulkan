// Owned fixture: all four lanes of the texel an atomic of a texture hands back, which holds one number.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// A thread has eight texels of its own, one for each function.
#define LANES(NAME, SHAPE, T, AT)                                                                    \
    kernel void NAME(SHAPE<T, access::read_write> image [[texture(0)]],                              \
                     device vec<T, 4> *out [[buffer(0)]], uint t [[thread_position_in_grid]]) {      \
        out += 9 * t;                                                                                \
        uint at = 8 * t;                                                                             \
        out[0] = image.atomic_load(AT(at));                                                          \
        out[1] = image.atomic_exchange(AT(at), T(t + 3));                                            \
        out[2] = image.atomic_fetch_add(AT(at + 1), T(t + 3));                                       \
        out[3] = image.atomic_fetch_sub(AT(at + 2), T(t + 3));                                       \
        out[4] = image.atomic_fetch_and(AT(at + 3), T(t + 3));                                       \
        out[5] = image.atomic_fetch_or(AT(at + 4), T(t + 3));                                        \
        out[6] = image.atomic_fetch_xor(AT(at + 5), T(t + 3));                                       \
        out[7] = image.atomic_fetch_min(AT(at + 6), T(t + 3));                                       \
        out[8] = image.atomic_fetch_max(AT(at + 7), T(t + 3));                                       \
    }
#define PLANE(I) uint2(I % 8, I / 8)
#define LINE(I) (I)
#define SLICE(I) uint2(I % 8, I / 8 % 2), (I / 16)
LANES(plane_int, texture2d, int, PLANE)
LANES(plane_uint, texture2d, uint, PLANE)
LANES(planes_int, texture2d_array, int, SLICE)
LANES(planes_uint, texture2d_array, uint, SLICE)
LANES(row_int, texture_buffer, int, LINE)
LANES(row_uint, texture_buffer, uint, LINE)
