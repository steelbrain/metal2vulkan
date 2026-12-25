// Owned fixture: imageblock slices of integers written to the textures an argument buffer names.
// Written for this repository; no third-party source.
//
// Each threadgroup is 4 by 4 threads over a 4 by 4 imageblock. Every thread fills its own cell;
// the last row's threads write theirs as texels, which tells the textures' types, as a slice's
// element has no sign; then the first thread writes the first three rows of each slice at its
// threadgroup's origin. Loop-free, and every value is inside each format the case binds.
#include <metal_stdlib>
using namespace metal;

struct Cell {
    uint2 pair;
    short4 signs;
    ushort code;
};

struct Targets {
    texture2d<uint, access::write> pairs;
    texture2d<short, access::write> signs;
    texture2d<ushort, access::write> codes;
};

static Cell filled(ushort2 gid) {
    Cell cell;
    ushort place = gid.y * 8 + gid.x;
    cell.pair = uint2(place + 1, 200 - place);
    cell.signs = short4(short(place) - 32, short(gid.x) - 4, 60 - short(place), -1 - short(gid.y));
    cell.code = 250 - place;
    return cell;
}

kernel void as_slices(constant Targets &into [[buffer(0)]],
                      imageblock<Cell, imageblock_layout_explicit> block,
                      ushort2 lid [[thread_position_in_threadgroup]],
                      ushort2 gid [[thread_position_in_grid]]) {
    Cell cell = filled(gid);
    *block.data(lid) = cell;
    if (lid.y == 3) {
        into.pairs.write(uint4(cell.pair, 0, 0), gid);
        into.signs.write(cell.signs, gid);
        into.codes.write(ushort4(cell.code, 0, 0, 0), gid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    if (all(lid == ushort2(0))) {
        threadgroup_imageblock Cell *first = block.data(ushort2(0));
        into.pairs.write(block.slice(first->pair, ushort2(4, 3)), gid);
        into.signs.write(block.slice(first->signs, ushort2(4, 3)), gid);
        into.codes.write(block.slice(first->code, ushort2(4, 3)), gid);
    }
}

struct Listed {
    array<texture2d<uint, access::write>, 4> each;
};

// Each threadgroup writes another texture of the list.
kernel void as_listed(constant Listed &into [[buffer(0)]],
                      imageblock<Cell, imageblock_layout_explicit> block,
                      ushort2 lid [[thread_position_in_threadgroup]],
                      ushort2 group [[threadgroup_position_in_grid]],
                      ushort2 gid [[thread_position_in_grid]]) {
    Cell cell = filled(gid);
    *block.data(lid) = cell;
    uint which = group.y * 2 + group.x;
    if (lid.y == 3) {
        into.each[which].write(uint4(cell.pair, 0, 0), lid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    if (all(lid == ushort2(0))) {
        threadgroup_imageblock Cell *first = block.data(ushort2(0));
        into.each[which].write(block.slice(first->pair, ushort2(4, 3)), ushort2(0));
    }
}
