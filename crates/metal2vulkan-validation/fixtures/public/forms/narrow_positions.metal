// Where a kernel's thread is and how large its grid is, read in 16 bits, of one, two
// and three lanes. The attributes of one function have one number of lanes, so each number of lanes
// has a kernel of its own. A threadgroup of at most four threads is one simdgroup and one
// quadgroup on every GPU.
#include <metal_stdlib>
using namespace metal;

constant uint WORDS = 10;

kernel void narrow_line(device uint *out [[buffer(0)]],
                        ushort at [[thread_position_in_grid]],
                        ushort own [[thread_position_in_threadgroup]],
                        ushort group [[threadgroup_position_in_grid]],
                        ushort groups [[threadgroups_per_grid]],
                        ushort grid [[threads_per_grid]],
                        ushort threads [[threads_per_threadgroup]],
                        ushort asked [[dispatch_threads_per_threadgroup]],
                        ushort index [[thread_index_in_threadgroup]],
                        ushort quad [[quadgroup_index_in_threadgroup]],
                        ushort simds [[simdgroups_per_threadgroup]]) {
    const ushort said[WORDS] = {at, own, group, groups, grid, threads, asked, index, quad, simds};
    for (uint i = 0; i < WORDS; i++) {
        out[at * WORDS + i] = said[i];
    }
}

kernel void narrow_plane(device uint2 *out [[buffer(0)]],
                         ushort2 at [[thread_position_in_grid]],
                         ushort2 own [[thread_position_in_threadgroup]],
                         ushort2 group [[threadgroup_position_in_grid]],
                         ushort2 groups [[threadgroups_per_grid]],
                         ushort2 grid [[threads_per_grid]],
                         ushort2 threads [[threads_per_threadgroup]],
                         ushort2 asked [[dispatch_threads_per_threadgroup]]) {
    const uint first = (at.x + at.y * grid.x) * 7;
    out[first] = uint2(at);
    out[first + 1] = uint2(own);
    out[first + 2] = uint2(group);
    out[first + 3] = uint2(groups);
    out[first + 4] = uint2(grid);
    out[first + 5] = uint2(threads);
    out[first + 6] = uint2(asked);
}

kernel void narrow_block(device packed_uint3 *out [[buffer(0)]],
                         ushort3 at [[thread_position_in_grid]],
                         ushort3 own [[thread_position_in_threadgroup]],
                         ushort3 group [[threadgroup_position_in_grid]],
                         ushort3 groups [[threadgroups_per_grid]],
                         ushort3 grid [[threads_per_grid]],
                         ushort3 threads [[threads_per_threadgroup]],
                         ushort3 asked [[dispatch_threads_per_threadgroup]]) {
    const uint first = (at.x + (at.y + at.z * grid.y) * grid.x) * 7;
    out[first] = uint3(at);
    out[first + 1] = uint3(own);
    out[first + 2] = uint3(group);
    out[first + 3] = uint3(groups);
    out[first + 4] = uint3(grid);
    out[first + 5] = uint3(threads);
    out[first + 6] = uint3(asked);
}

// The lanes of a plane in 32 bits.
kernel void wide_plane(device uint2 *out [[buffer(0)]],
                       uint2 at [[thread_position_in_grid]],
                       uint2 grid [[threads_per_grid]],
                       uint2 asked [[dispatch_threads_per_threadgroup]]) {
    const uint first = (at.x + at.y * grid.x) * 2;
    out[first] = grid;
    out[first + 1] = asked;
}
