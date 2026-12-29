// Owned fixture: pointers to the cells of an explicit imageblock, compared with one another and
// with null, and chosen against null by the run. No loop. Each thread writes its own cell alone,
// behind which a barrier stands before a neighbour reads it, and its own words of `out`. Read by the
// conformance suite's `imageblock_lanes` family. Written for this repository.
#include <metal_stdlib>
using namespace metal;

struct Cell {
    uint head;
    uint tail;
    ushort2 pair;
};

/// Two cells, the thread's own and one the run names, and members of them.
kernel void ip_compared(imageblock<Cell, imageblock_layout_explicit> cells,
                        device uint *out [[buffer(0)]], constant uint *picks [[buffer(1)]],
                        ushort2 at [[thread_position_in_threadgroup]],
                        uint i [[thread_index_in_threadgroup]]) {
    threadgroup_imageblock Cell *cell = cells.data(at);
    cell->head = i;
    cell->tail = 100 + i;
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    ushort2 to = ushort2(picks[i] & 7, at.y);
    threadgroup_imageblock Cell *other = cells.data(to);
    threadgroup_imageblock uint *member = picks[i] & 8 ? &other->head : &other->tail;
    device uint *words = out + 4 * i;
    words[0] = uint(cell == other) + 2 * uint(cell != other);
    words[1] = uint(member == &cell->head) + 2 * uint(member == &cell->tail);
    words[2] = uint(member < &other->tail) + 2 * uint(member >= &other->tail);
    words[3] = *member;
}

/// The cell the run hands on, or none.
static threadgroup_imageblock Cell *chosen(threadgroup_imageblock Cell *cell, uint pick) {
    return pick & 1 ? cell : nullptr;
}

/// A cell or none.
kernel void ip_chosen(imageblock<Cell, imageblock_layout_explicit> cells,
                      device uint *out [[buffer(0)]], constant uint *picks [[buffer(1)]],
                      ushort2 at [[thread_position_in_threadgroup]],
                      uint i [[thread_index_in_threadgroup]]) {
    threadgroup_imageblock Cell *cell = cells.data(at);
    cell->head = 7 * i + 3;
    threadgroup_imageblock Cell *mine = chosen(cell, picks[i]);
    threadgroup_imageblock Cell *again = chosen(cell, picks[i] >> 1);
    if (mine) {
        mine->head = 500 + i;
    }
    device uint *words = out + 4 * i;
    words[0] = uint(mine == nullptr) + 2 * uint(again != nullptr);
    words[1] = uint(mine == again) + 2 * uint(mine == cell);
    words[2] = again ? again->head : 77;
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    words[3] = cells.data(ushort2(at.x ^ 1, at.y))->head;
}
