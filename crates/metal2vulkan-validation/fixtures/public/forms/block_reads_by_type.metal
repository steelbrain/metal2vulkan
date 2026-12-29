// metal-std: metal4.1
// metal-macos-min: 27.0
// Owned fixture: Metal 4.1's block reads of each type of texel, of each shape of texture: two
// texels beside each other in one call. Each thread stores the texels of its own block.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

template <typename T>
static void keep(device vec<T, 4> *out, uint at, vec<T, 4> texel) {
    out[at] = texel;
}
// A texel of 64 bits is one word.
static void keep(device ulong *out, uint at, ulong4 texel) { out[at] = texel.x; }

#define BLOCKS(NAME, SHAPE, T, KEPT, ...)                                                            \
    kernel void NAME(SHAPE<T, access::read> image [[texture(0)]], device KEPT *out [[buffer(0)]],    \
                     uint t [[thread_position_in_grid]]) {                                           \
        auto pair = image.template block_read<2, 1>(__VA_ARGS__);                                    \
        keep(out, 2 * t, pair.template value<0, 0>());                                               \
        keep(out, 2 * t + 1, pair.template value<1, 0>());                                           \
    }
#define SHAPES(T, KEPT)                                                                              \
    BLOCKS(T##s_of_a_line, texture1d, T, KEPT, int(2 * t))                                           \
    BLOCKS(T##s_of_lines, texture1d_array, T, KEPT, int(2 * t), t & 1)                               \
    BLOCKS(T##s_of_a_row, texture_buffer, T, KEPT, int(3 * t))                                       \
    BLOCKS(T##s_of_a_plane, texture2d, T, KEPT, int2(t % 3, 3 - t))                                  \
    BLOCKS(T##s_of_planes, texture2d_array, T, KEPT, int2(t % 3, 3 - t), t & 1)                      \
    BLOCKS(T##s_of_a_cube, texturecube, T, KEPT, int2(t % 3, 3 - t), t + 1)                          \
    BLOCKS(T##s_of_cubes, texturecube_array, T, KEPT, int2(t % 3, 3 - t), 5 - t, t & 1)
SHAPES(short, short4)
SHAPES(ushort, ushort4)
SHAPES(int, int4)
SHAPES(uint, uint4)
SHAPES(half, half4)
SHAPES(float, float4)
SHAPES(ulong, ulong)
