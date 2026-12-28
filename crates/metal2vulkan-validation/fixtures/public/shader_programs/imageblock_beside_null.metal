// Owned fixture: the cells of an explicit imageblock beside a pointer to threadgroup memory that may
// be null. No loop. Each thread writes its own cell alone, behind which a barrier stands before a
// neighbour reads it, and its own words of `out`. Read by the conformance suite's
// `imageblock_lanes` family. Written for this repository.
#include <metal_stdlib>
using namespace metal;

struct Cell {
    uint head;
    uint tail;
    ushort2 pair;
};

/// A threadgroup pointer that may be null, and cells beside it.
kernel void ib_beside_null(imageblock<Cell, imageblock_layout_explicit> cells,
                           device uint *out [[buffer(0)]], constant uint *picks [[buffer(1)]],
                           threadgroup uint *shared [[threadgroup(0)]],
                           ushort2 at [[thread_position_in_threadgroup]],
                           uint i [[thread_index_in_threadgroup]]) {
    threadgroup_imageblock Cell *cell = cells.data(at);
    cell->head = 7 * i + 3;
    cell->tail = 1000 + i;
    cell->pair = ushort2(at.y, at.x);
    threadgroup uint *mine = picks[i] & 1 ? shared + i : nullptr;
    shared[i] = 5;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (mine) {
        *mine = 2000 + i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_threadgroup_imageblock);
    threadgroup_imageblock Cell *next = cells.data(ushort2(at.x ^ 1, at.y));
    device uint *words = out + 4 * i;
    words[0] = next->head;
    words[1] = next->tail;
    words[2] = as_type<uint>(next->pair);
    words[3] = shared[i ^ 1] + (mine == nullptr ? 10000 : 0) +
               (mine == shared + (picks[i] & 15) ? 20000 : 0);
}

/// The same with threadgroup memory of the kernel's own alone.
kernel void ib_beside_null_own(imageblock<Cell, imageblock_layout_explicit> cells,
                               device uint *out [[buffer(0)]], constant uint *picks [[buffer(1)]],
                               ushort2 at [[thread_position_in_threadgroup]],
                               uint i [[thread_index_in_threadgroup]]) {
    threadgroup uint shared[128];
    threadgroup_imageblock Cell *cell = cells.data(at);
    cell->head = 7 * i + 3;
    cell->tail = 1000 + i;
    cell->pair = ushort2(at.y, at.x);
    threadgroup uint *mine = picks[i] & 1 ? shared + i : nullptr;
    shared[i] = 5;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (mine) {
        *mine = 2000 + i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_threadgroup_imageblock);
    threadgroup_imageblock Cell *next = cells.data(ushort2(at.x ^ 1, at.y));
    device uint *words = out + 4 * i;
    words[0] = next->head;
    words[1] = next->tail;
    words[2] = as_type<uint>(next->pair);
    words[3] = shared[i ^ 1] + (mine == nullptr ? 10000 : 0) +
               (mine == shared + (picks[i] & 15) ? 20000 : 0);
}
