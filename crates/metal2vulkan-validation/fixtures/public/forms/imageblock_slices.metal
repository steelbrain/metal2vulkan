// Owned fixture: slices of an explicit imageblock, of one, two and four lanes of every type of 16
// and of 32 bits, written to 2D and 2D array textures at coordinates of 16 and of 32 bits.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

template <typename T>
struct Lanes {
    vec<T, 4> four;
    vec<T, 2> two;
    T one;
};

#define SLICES(NAME, T)                                                                              \
    kernel void NAME(texture2d<T, access::write> ones [[texture(0)]],                                \
                     texture2d<T, access::write> twos [[texture(1)]],                                \
                     texture2d<T, access::write> fours [[texture(2)]],                               \
                     texture2d_array<T, access::write> one_layers [[texture(3)]],                    \
                     texture2d_array<T, access::write> two_layers [[texture(4)]],                    \
                     texture2d_array<T, access::write> four_layers [[texture(5)]],                   \
                     imageblock<Lanes<T>, imageblock_layout_explicit> block,                         \
                     ushort2 at [[thread_position_in_threadgroup]],                                  \
                     uint2 wide [[thread_position_in_grid]]) {                                       \
        ushort2 narrow = ushort2(wide);                                                              \
        threadgroup_imageblock Lanes<T> *cell = block.data(at);                                      \
        T n = T(at.x + 8 * at.y);                                                                    \
        cell->one = n;                                                                               \
        cell->two = vec<T, 2>(n, n + 1);                                                             \
        cell->four = vec<T, 4>(n, n + 1, n + 2, n + 3);                                              \
        threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);                                  \
        if (all(at == ushort2(0, 0))) {                                                              \
            /* One texel no slice covers, whose write gives the texture its numbers' type. */        \
            ones.write(vec<T, 4>(5), uint2(0, 8));                                                   \
            twos.write(vec<T, 4>(5), uint2(0, 8));                                                   \
            fours.write(vec<T, 4>(5), uint2(0, 8));                                                  \
            one_layers.write(vec<T, 4>(5), uint2(0, 0), 0);                                          \
            two_layers.write(vec<T, 4>(5), uint2(0, 0), 0);                                          \
            four_layers.write(vec<T, 4>(5), uint2(0, 0), 0);                                         \
            ones.write(block.slice(cell->one), wide);                                                \
            ones.write(block.slice(cell->one), narrow + ushort2(8, 0));                              \
            twos.write(block.slice(cell->two), wide);                                                \
            twos.write(block.slice(cell->two), narrow + ushort2(8, 0));                              \
            fours.write(block.slice(cell->four), wide);                                              \
            fours.write(block.slice(cell->four), narrow + ushort2(8, 0));                            \
            one_layers.write(block.slice(cell->one), wide, uint(1));                                 \
            one_layers.write(block.slice(cell->one), narrow, ushort(2));                             \
            two_layers.write(block.slice(cell->two), wide, uint(1));                                 \
            two_layers.write(block.slice(cell->two), narrow, ushort(2));                             \
            four_layers.write(block.slice(cell->four), wide, uint(1));                               \
            four_layers.write(block.slice(cell->four), narrow, ushort(2));                           \
        }                                                                                            \
    }
SLICES(of_half, half)
SLICES(of_float, float)
SLICES(of_short, short)
SLICES(of_ushort, ushort)
SLICES(of_int, int)
SLICES(of_uint, uint)
