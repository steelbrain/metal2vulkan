// Owned fixture: fills and reads explicit imageblock cells as words, for the fragment functions of
// other fixtures whose layouts of at most 16 bytes lie over them.
//
// `cells_fill` writes a cell's four words, word `k` of the pixel `(x, y)` as `base[k]` plus
// `step[k]` times `8 y + x`. `cells_show` reads the four, each and-ed with `mask`'s, into color 1, so
// that what a layout leaves as padding is not shown. Both keep raster order group 0, as the layouts
// between them do. `cells_vertex` draws the full viewport. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct Corner {
    float4 position [[position]];
};

vertex Corner cells_vertex(uint vid [[vertex_id]]) {
    float2 uv = float2(float((vid << 1) & 2u), float(vid & 2u));
    Corner out;
    out.position = float4(uv * 2.0f - 1.0f, 0.0f, 1.0f);
    return out;
}

struct Cell {
    uint a [[raster_order_group(0)]];
    uint b [[raster_order_group(0)]];
    uint c [[raster_order_group(0)]];
    uint d [[raster_order_group(0)]];
};

struct Filled {
    Cell cell [[imageblock_data]];
};

struct Shown {
    uint4 words [[color(1)]];
};

fragment Filled cells_fill(float4 position [[position]],
                           constant uint4 &base [[buffer(0)]],
                           constant uint4 &step [[buffer(1)]]) {
    uint at = 8u * uint(position.y) + uint(position.x);
    uint4 words = base + step * at;
    Filled out;
    out.cell.a = words.x;
    out.cell.b = words.y;
    out.cell.c = words.z;
    out.cell.d = words.w;
    return out;
}

fragment Shown cells_show(Cell cell [[imageblock_data]], constant uint4 &mask [[buffer(0)]]) {
    Shown out;
    out.words = uint4(cell.a, cell.b, cell.c, cell.d) & mask;
    return out;
}
