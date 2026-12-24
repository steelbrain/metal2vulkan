// Owned fixture: imageblock slices of integers past what the texture's channels hold. Read by the
// conformance suite's `shader_programs` family. Written for this repository; no third-party source.
//
// One 4 by 4 threadgroup over a 4 by 4 imageblock: every thread fills its own cell, then the first
// one writes the first three rows of both slices, the signed one to an 8-bit signed texture and the
// unsigned one to an 8-bit unsigned one. The last row's threads write their own cells as texels
// first, which is what tells the textures' types: a slice's element has no sign. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct IntegerCell {
    short4 below;
    ushort4 above;
};

kernel void ii_slices(texture2d<short, access::write> below [[texture(0)]],
                      texture2d<ushort, access::write> above [[texture(1)]],
                      imageblock<IntegerCell, imageblock_layout_explicit> block,
                      ushort2 at [[thread_position_in_threadgroup]]) {
    threadgroup_imageblock IntegerCell *cell = block.data(at);
    short place = short(at.y * 4 + at.x);
    // From 40 below the least 8-bit value, across it; across the greatest; and far past both.
    cell->below = short4(place * 5 - 168, place * 5 + 90, place * 4000 - 32000, -place);
    cell->above = ushort4(place * 5 + 220, place * 4000 + 5500, 256, place);
    if (at.y == 3) {
        below.write(cell->below, at);
        above.write(cell->above, at);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    if (all(at == ushort2(0))) {
        below.write(block.slice(block.data(ushort2(0))->below, ushort2(4, 3)), ushort2(0));
        above.write(block.slice(block.data(ushort2(0))->above, ushort2(4, 3)), ushort2(0));
    }
}
