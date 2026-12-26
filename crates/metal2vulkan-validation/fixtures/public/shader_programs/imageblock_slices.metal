// A threadgroup's cells, filled by every thread, then written to two textures by one of them, in
// each form a kernel says which.
#include <metal_stdlib>
using namespace metal;

struct Cell {
    float4 color;
    half2 pair;
};

using Block = imageblock<Cell, imageblock_layout_explicit>;

static void filled(Block block, uint index, ushort2 at, uint2 corner) {
    threadgroup_imageblock Cell *cell = block.data(at);
    float2 place = float2(corner + uint2(at));
    cell->color = float4(place, place.x * place.y, float(index));
    cell->pair = half2(place.yx) / 4;
}

#define SLICES(NAME, FIRST)                                                                        \
    kernel void NAME(texture2d<float, access::write> color [[texture(0)]],                         \
                     texture2d<half, access::write> pair [[texture(1)]], Block block,              \
                     uint index [[thread_index_in_threadgroup]],                                   \
                     ushort2 at [[thread_position_in_threadgroup]],                                \
                     uint2 group [[threadgroup_position_in_grid]]) {                               \
        uint2 corner = group * 8;                                                                  \
        filled(block, index, at, corner);                                                          \
        threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);                                \
        if (FIRST) {                                                                               \
            threadgroup_imageblock Cell *cells = block.data(ushort2(0));                           \
            color.write(block.slice(cells->color), corner);                                        \
            pair.write(block.slice(cells->pair, ushort2(5, 7)), corner + uint2(2, 1));             \
        }                                                                                          \
    }

SLICES(is_by_index, index == 0)
SLICES(is_by_both, at.x == 0 && at.y == 0)
SLICES(is_by_all, all(at == 0))

kernel void is_zeros(texture2d<float, access::write> color [[texture(0)]],
                     texture2d<half, access::write> pair [[texture(1)]],
                     uint2 at [[thread_position_in_grid]]) {
    color.write(float4(0), at);
    pair.write(half4(0), at);
}
