// Owned fixture: lanes of packed vectors of 8- and 16-bit numbers that the run picks, written
// in an imageblock twice over and read by the neighbour. Metal's compiler states the whole vector's
// alignment on the access of each lane, and makes no pipeline of a function that reads such a lane
// there. Read by the conformance suite's
// `imageblock_lanes` family. Written for this repository.
// metal-std: metal3.2
#include <metal_stdlib>
using namespace metal;

// Each packed vector starts at a multiple of 4.
struct Packed {
    uint head;
    packed_uchar4 bytes;
    packed_short2 shorts;
    packed_half4 halves;
    packed_char3 three;
    uchar alone;
    packed_ushort4 whole;
};

static void put(threadgroup_imageblock Packed *p, uint i, uint value) {
    p->bytes[i & 3] = uchar(value);
    p->shorts[i & 1] = short(value * 3);
    p->halves[i & 3] = half(value);
    p->three[i % 3] = char(value + 1);
    p->whole[i & 3] = ushort(value * 5);
}

kernel void il_neighbours(imageblock<Packed, imageblock_layout_explicit> cells,
                          device uint *out [[buffer(0)]], constant uint *values [[buffer(1)]],
                          ushort2 at [[thread_position_in_threadgroup]],
                          uint i [[thread_index_in_threadgroup]]) {
    threadgroup_imageblock Packed *cell = cells.data(at);
    cell->head = i;
    cell->bytes = 0x11;
    cell->shorts = 0x1111;
    cell->halves = 1;
    cell->three = 0x11;
    cell->alone = 0x11;
    cell->whole = 0x1111;
    put(cell, values[i], values[i + 1]);
    put(cell, values[i + 2], values[i + 3]);
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    threadgroup_imageblock Packed *next = cells.data(ushort2(at.x ^ 1, at.y));
    device uint *words = out + 6 * i;
    uchar4 bytes = uchar4(next->bytes);
    ushort4 whole = ushort4(next->whole);
    words[0] = next->head + 256 * uint(bytes[values[i] & 3]);
    words[1] = as_type<uint>(bytes);
    words[2] = as_type<uint>(short2(next->shorts));
    words[3] = uint(next->halves[0]) + 256 * uint(next->halves[1]) + 65536 * uint(next->halves[2]);
    words[4] = uint(next->halves[3]) + 256 * uint(uchar(next->three[values[i] % 3])) + 65536 * uint(next->alone);
    words[5] = uint(whole.x ^ whole.z) + 65536 * uint(whole.y + whole.w);
}
