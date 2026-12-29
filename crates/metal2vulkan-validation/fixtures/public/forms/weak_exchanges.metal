// Owned fixture: `atomic_compare_exchange_weak` of a texture of every shape but the cubes (a feature
// of the Apple10 family), at 32-bit and at 16-bit coordinates, with both of its answers shown.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// Each thread has a texel of its own. An exchange that expects another texel than the one there fails
// for certain and hands that one back. A weak exchange may fail where the texels are equal, so the
// second is tried again, a bounded time, and only its last answer is shown.
#define EXCHANGES(NAME, SHAPE, T, W)                                                                 \
    kernel void NAME(SHAPE<T, access::read_write> image [[texture(0)]],                              \
                     device T *seen [[buffer(0)]], uint t [[thread_position_in_grid]]) {             \
        typedef W Index;                                                                             \
        const uint at = 2 * t + 1;                                                                   \
        const vec<T, 4> desired = vec<T, 4>(T(7000 + t), 1, 2, 3);                                   \
        vec<T, 4> other = vec<T, 4>(T(5), 0, 0, 0);                                                  \
        seen[5 * t] = image.atomic_compare_exchange_weak(AT_##SHAPE(at), &other, desired);           \
        seen[5 * t + 1] = other.x;                                                                   \
        bool done = false;                                                                           \
        for (uint tries = 0; tries < 16 && !done; tries++)                                           \
            done = image.atomic_compare_exchange_weak(AT_##SHAPE(at), &other, desired);              \
        seen[5 * t + 2] = done;                                                                      \
        seen[5 * t + 3] = other.x;                                                                   \
        seen[5 * t + 4] = image.atomic_load(AT_##SHAPE(at)).x;                                       \
    }
#define AT_texture1d(K) Index(K)
#define AT_texture_buffer(K) Index(K)
#define AT_texture1d_array(K) Index(K % 6), Index(K / 6)
#define AT_texture2d(K) vec<Index, 2>(K % 4, K / 4)
#define AT_texture2d_array(K) vec<Index, 2>(K % 3, K / 3 % 2), Index(K / 6)
#define AT_texture3d(K) vec<Index, 3>(K % 3, K / 3 % 2, K / 6)
#define SHAPED(NAME, SHAPE)                                                                          \
    EXCHANGES(NAME##_int_at_32_bits, SHAPE, int, uint)                                               \
    EXCHANGES(NAME##_int_at_16_bits, SHAPE, int, ushort)                                             \
    EXCHANGES(NAME##_uint_at_32_bits, SHAPE, uint, uint)                                             \
    EXCHANGES(NAME##_uint_at_16_bits, SHAPE, uint, ushort)
SHAPED(line, texture1d)
SHAPED(lines, texture1d_array)
SHAPED(row, texture_buffer)
SHAPED(plane, texture2d)
SHAPED(planes, texture2d_array)
SHAPED(block, texture3d)
