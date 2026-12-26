// Owned fixture: MSL's atomic functions of device memory, of threadgroup memory and of textures of
// every shape but the cubes (a feature of the Apple10 family), at 32-bit and at 16-bit coordinates.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// A weak exchange may fail where the values are equal: it is tried again, and a bounded time.
#define EXCHANGE_WEAK(CALL, WANTED)                                                                  \
    for (uint tries = 0; tries < 16; tries++) {                                                      \
        T expected = WANTED;                                                                         \
        if (CALL) break;                                                                             \
    }

// Each function on a cell of its own; the cells and what each call answered are compared where one
// thread runs, and the last eight cells where many do.
template <typename T, typename Cells, typename Olds>
static void every(Cells cells, Olds olds, T v) {
    olds[0] = atomic_load_explicit(cells + 0, memory_order_relaxed);
    atomic_store_explicit(cells + 1, v, memory_order_relaxed);
    olds[1] = atomic_exchange_explicit(cells + 2, v, memory_order_relaxed);
    EXCHANGE_WEAK(atomic_compare_exchange_weak_explicit(cells + 3, &expected, v, memory_order_relaxed, memory_order_relaxed),
                  T(1000))
    olds[2] = atomic_fetch_add_explicit(cells + 4, v, memory_order_relaxed);
    olds[3] = atomic_fetch_sub_explicit(cells + 5, v, memory_order_relaxed);
}
template <typename T, typename Cells, typename Olds>
static void every_whole(Cells cells, Olds olds, T v) {
    every<T>(cells, olds, v);
    olds[4] = atomic_fetch_and_explicit(cells + 6, ~(v * 5), memory_order_relaxed);
    olds[5] = atomic_fetch_or_explicit(cells + 7, v * 5, memory_order_relaxed);
    olds[6] = atomic_fetch_xor_explicit(cells + 8, v * 5, memory_order_relaxed);
    olds[7] = atomic_fetch_min_explicit(cells + 9, v - 20, memory_order_relaxed);
    olds[8] = atomic_fetch_max_explicit(cells + 10, v + 2000, memory_order_relaxed);
    olds[9] = atomic_fetch_min_explicit(cells + 11, v + 20, memory_order_relaxed);
}

#define DEVICE(T)                                                                                    \
    kernel void device_##T(device atomic_##T *cells [[buffer(0)]], device T *olds [[buffer(1)]],     \
                           uint t [[thread_position_in_grid]]) {                                     \
        every_whole<T>(cells, olds + 10 * t, T(t + 7));                                              \
    }
DEVICE(int)
DEVICE(uint)
kernel void device_float(device atomic_float *cells [[buffer(0)]], device float *olds [[buffer(1)]],
                         uint t [[thread_position_in_grid]]) {
    every<float>(cells, olds + 10 * t, float(t) + 7);
}

#define THREADGROUP(T)                                                                               \
    kernel void threadgroup_##T(threadgroup atomic_##T *cells [[threadgroup(0)]],                    \
                                device T *memory [[buffer(0)]], device T *olds [[buffer(1)]],        \
                                uint t [[thread_position_in_threadgroup]]) {                         \
        if (t < 12) atomic_store_explicit(cells + t, memory[t], memory_order_relaxed);               \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                             \
        if (t >= 12) every_whole<T>(cells, olds + 10 * (t - 12), T(t - 5));                          \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                             \
        if (t < 12) memory[t] = atomic_load_explicit(cells + t, memory_order_relaxed);               \
    }
THREADGROUP(int)
THREADGROUP(uint)

// Each function on a texel of its own: `AT(k)` is the place of the k-th.
#define TEXELS(NAME, SHAPE, T, W)                                                                    \
    kernel void NAME(SHAPE<T, access::read_write> image [[texture(0)]],                              \
                     device T *olds [[buffer(0)]], uint t [[thread_position_in_grid]]) {             \
        typedef W Index;                                                                             \
        vec<T, 4> v = vec<T, 4>(T(t + 7), 0, 0, 0);                                                  \
        const auto k = [t](uint at) { return at + t; };                                              \
        olds[0] = image.atomic_load(AT_##SHAPE(k(0))).x;                                             \
        image.atomic_store(v, AT_##SHAPE(k(1)));                                                     \
        olds[1] = image.atomic_exchange(AT_##SHAPE(k(2)), v).x;                                      \
        for (uint tries = 0; tries < 16; tries++) {                                                  \
            vec<T, 4> expected = image.atomic_load(AT_##SHAPE(k(3)));                                \
            if (image.atomic_compare_exchange_weak(AT_##SHAPE(k(3)), &expected, v)) break;           \
        }                                                                                            \
        olds[2] = image.atomic_fetch_add(AT_##SHAPE(k(4)), v).x;                                     \
        olds[3] = image.atomic_fetch_sub(AT_##SHAPE(k(5)), v).x;                                     \
        olds[4] = image.atomic_fetch_and(AT_##SHAPE(k(6)), v * 5).x;                                 \
        olds[5] = image.atomic_fetch_or(AT_##SHAPE(k(7)), v * 5).x;                                  \
        olds[6] = image.atomic_fetch_xor(AT_##SHAPE(k(8)), v * 5).x;                                 \
        olds[7] = image.atomic_fetch_min(AT_##SHAPE(k(9)), v).x;                                     \
        olds[8] = image.atomic_fetch_max(AT_##SHAPE(k(10)), v * 300).x;                              \
        olds[9] = image.atomic_fetch_max(AT_##SHAPE(k(11)), v).x;                                    \
    }
#define AT_texture1d(K) Index(K)
#define AT_texture_buffer(K) Index(K)
#define AT_texture1d_array(K) Index(K % 6), Index(K / 6)
#define AT_texture2d(K) vec<Index, 2>(K % 4, K / 4)
#define AT_texture2d_array(K) vec<Index, 2>(K % 3, K / 3 % 2), Index(K / 6)
#define AT_texture3d(K) vec<Index, 3>(K % 3, K / 3 % 2, K / 6)
#define SHAPED(NAME, SHAPE)                                                                          \
    TEXELS(NAME##_int_at_32_bits, SHAPE, int, uint) TEXELS(NAME##_int_at_16_bits, SHAPE, int, ushort) \
    TEXELS(NAME##_uint_at_32_bits, SHAPE, uint, uint) TEXELS(NAME##_uint_at_16_bits, SHAPE, uint, ushort)
SHAPED(line, texture1d)
SHAPED(lines, texture1d_array)
SHAPED(row, texture_buffer)
SHAPED(plane, texture2d)
SHAPED(planes, texture2d_array)
SHAPED(block, texture3d)
