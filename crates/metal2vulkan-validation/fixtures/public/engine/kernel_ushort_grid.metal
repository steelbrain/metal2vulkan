// Owned fixture: a kernel's grid positions and sizes read as `ushort`, on a grid longer than 65536,
// where a position or a size no longer fits the type. Each thread finds its row by the same position
// read as `uint`; the 64 threads from 65520 on write what their `ushort` parameters hold, two words a
// row, and every other thread writes nothing. Written for this repository; no third-party source.
// Loop-free.
#include <metal_stdlib>
using namespace metal;

constant uint first_row = 65520;
constant uint rows = 64;

// The thread's position and the grid's threads, as scalars, in threadgroups of 64.
kernel void ushort_positions(device uint *o [[buffer(0)]],
                             ushort position [[thread_position_in_grid]],
                             ushort threads [[threads_per_grid]],
                             uint group [[threadgroup_position_in_grid]],
                             uint thread_index [[thread_index_in_threadgroup]]) {
    uint row = group * 64 + thread_index - first_row;
    if (row < rows) {
        o[2 * row + 0] = position;
        o[2 * row + 1] = threads;
    }
}

// The threadgroup's position and the grid's threadgroups, as vectors, in threadgroups of one thread.
kernel void ushort_groups(device uint *o [[buffer(0)]],
                          ushort3 group [[threadgroup_position_in_grid]],
                          ushort3 groups [[threadgroups_per_grid]],
                          uint3 position [[thread_position_in_grid]]) {
    uint row = position.x - first_row;
    if (row < rows) {
        o[2 * row + 0] = group.x;
        o[2 * row + 1] = groups.x;
    }
}
