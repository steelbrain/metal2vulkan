// Owned fixture: every texture atomic of MSL on every shape of a `read_write` texture that takes
// one, for `uint` and `int`: texture1d, texture1d_array, texture2d, texture2d_array, texture3d and
// texture_buffer, each of 64 texels. Four threads. Thread t has the twelve texels 12t to 12t + 11
// to itself, one an operation, with the operand v = in[t], and keeps in out[16t + k] the texel as
// it was before operation k:
//
//   0 load; 1 store, then a load; 2 exchange; 3 compare-exchange that finds what it expects;
//   4 compare-exchange that does not; 5 add; 6 sub; 7 and; 8 or; 9 xor; 10 min; 11 max.
//
// out[16t + 12] holds which of the two compare-exchanges stored. All four threads then update the
// texels 48 to 54 with v (add, sub, and, or, xor, min, max), whose last values no order changes.
// The loop bounds a compare-exchange that fails though its texel holds what it expects.
#include <metal_stdlib>
using namespace metal;

#define AT_LINE(i) (i)
#define AT_LINES(i) (i) & 15u, (i) >> 4
#define AT_PLANE(i) uint2((i) & 7u, (i) >> 3)
#define AT_PLANES(i) uint2((i) & 3u, ((i) >> 2) & 3u), (i) >> 4
#define AT_BLOCK(i) uint3((i) & 3u, ((i) >> 2) & 3u, (i) >> 4)

#define ATOMICS(name, shape, T, AT)                                                                \
    kernel void name(shape<T, access::read_write> x [[texture(0)]],                                \
                     device const T *in [[buffer(0)]], device T *out [[buffer(1)]],                \
                     uint t [[thread_position_in_grid]]) {                                         \
        uint b = 12u * t;                                                                          \
        device T *o = out + 16u * t;                                                               \
        vec<T, 4> v = vec<T, 4>(in[t]);                                                            \
        o[0] = x.atomic_load(AT(b)).x;                                                             \
        x.atomic_store(v, AT(b + 1u));                                                             \
        o[1] = x.atomic_load(AT(b + 1u)).x;                                                        \
        o[2] = x.atomic_exchange(AT(b + 2u), v).x;                                                 \
        vec<T, 4> held = x.atomic_load(AT(b + 3u));                                                \
        vec<T, 4> found = held;                                                                    \
        bool stored = false;                                                                       \
        for (uint i = 0u; i < 64u && !stored; ++i) {                                               \
            found = held;                                                                          \
            stored = x.atomic_compare_exchange_weak(AT(b + 3u), &found, v);                        \
        }                                                                                          \
        o[3] = found.x;                                                                            \
        vec<T, 4> other = x.atomic_load(AT(b + 4u)) ^ vec<T, 4>(1);                                \
        bool wrong = x.atomic_compare_exchange_weak(AT(b + 4u), &other, v);                        \
        o[4] = other.x;                                                                            \
        o[5] = x.atomic_fetch_add(AT(b + 5u), v).x;                                                \
        o[6] = x.atomic_fetch_sub(AT(b + 6u), v).x;                                                \
        o[7] = x.atomic_fetch_and(AT(b + 7u), v).x;                                                \
        o[8] = x.atomic_fetch_or(AT(b + 8u), v).x;                                                 \
        o[9] = x.atomic_fetch_xor(AT(b + 9u), v).x;                                                \
        o[10] = x.atomic_fetch_min(AT(b + 10u), v).x;                                              \
        o[11] = x.atomic_fetch_max(AT(b + 11u), v).x;                                              \
        o[12] = T(stored) | (T(wrong) << 1);                                                       \
        x.atomic_fetch_add(AT(48u), v);                                                            \
        x.atomic_fetch_sub(AT(49u), v);                                                            \
        x.atomic_fetch_and(AT(50u), v);                                                            \
        x.atomic_fetch_or(AT(51u), v);                                                             \
        x.atomic_fetch_xor(AT(52u), v);                                                            \
        x.atomic_fetch_min(AT(53u), v);                                                            \
        x.atomic_fetch_max(AT(54u), v);                                                            \
    }

ATOMICS(mta_1d_uint, texture1d, uint, AT_LINE)
ATOMICS(mta_1d_int, texture1d, int, AT_LINE)
ATOMICS(mta_1d_array_uint, texture1d_array, uint, AT_LINES)
ATOMICS(mta_1d_array_int, texture1d_array, int, AT_LINES)
ATOMICS(mta_2d_uint, texture2d, uint, AT_PLANE)
ATOMICS(mta_2d_int, texture2d, int, AT_PLANE)
ATOMICS(mta_2d_array_uint, texture2d_array, uint, AT_PLANES)
ATOMICS(mta_2d_array_int, texture2d_array, int, AT_PLANES)
ATOMICS(mta_3d_uint, texture3d, uint, AT_BLOCK)
ATOMICS(mta_3d_int, texture3d, int, AT_BLOCK)
ATOMICS(mta_buffer_uint, texture_buffer, uint, AT_LINE)
ATOMICS(mta_buffer_int, texture_buffer, int, AT_LINE)
