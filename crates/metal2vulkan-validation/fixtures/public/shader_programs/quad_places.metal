// Owned fixture: where a kernel's threads lie among the quadgroups of their threadgroup. Read by the
// conformance suite's `quiet_words` family. Written for this repository.
#include <metal_stdlib>
using namespace metal;

// Each place of each quadgroup counts the threads that hold it, eight quadgroups a threadgroup at
// most. Each thread tells how many quadgroups its threadgroup has, how many a whole one has, whether
// the threads of its quadgroup read one index, and how many they are.
kernel void qp_places(device atomic_uint *places [[buffer(0)]], device uint4 *told [[buffer(1)]],
                      uint quad [[quadgroup_index_in_threadgroup]],
                      uint at [[thread_index_in_quadgroup]],
                      uint quads [[quadgroups_per_threadgroup]],
                      uint whole [[dispatch_quadgroups_per_threadgroup]],
                      uint2 group [[threadgroup_position_in_grid]],
                      uint2 groups [[threadgroups_per_grid]],
                      uint2 from [[thread_position_in_grid]],
                      uint2 grid [[threads_per_grid]]) {
    const uint first = 32 * (group.y * groups.x + group.x);
    atomic_fetch_add_explicit(places + first + min(4 * quad + at, 31u), 1, memory_order_relaxed);
    told[from.y * grid.x + from.x] =
        uint4(quads, whole, quad_and(quad) == quad_or(quad) ? 1 : 0, quad_sum(1u));
}
