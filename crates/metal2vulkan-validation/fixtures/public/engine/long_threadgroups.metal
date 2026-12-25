// Owned MSL: what the threads of a threadgroup longer than 64 along one axis see of it.
//
// Every value is an integer one Metal defines, and every access lies in its buffer or array. A
// three-axis value packs its axes in 10 bits each. At most 1,024 threads a threadgroup. Loop-free.
#include <metal_stdlib>
using namespace metal;

static uint packed(uint3 axes) {
    return axes.x | axes.y << 10 | axes.z << 20;
}

// Four words a thread, at the thread's place in the grid: its place in its threadgroup, its
// threadgroup, the threads of that threadgroup, and the place the thread of the index before its own
// left in threadgroup memory, the last thread's for the first.
kernel void lgt_places(device uint4 *out [[buffer(0)]],
                       uint3 at [[thread_position_in_grid]],
                       uint3 grid [[threads_per_grid]],
                       uint3 group [[threadgroup_position_in_grid]],
                       uint3 place [[thread_position_in_threadgroup]],
                       uint index [[thread_index_in_threadgroup]],
                       uint3 threads [[threads_per_threadgroup]]) {
    threadgroup uint places[1024];
    uint held = threads.x * threads.y * threads.z;
    places[index & 1023u] = packed(place);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint before = places[((index + held - 1u) % held) & 1023u];
    out[(at.z * grid.y + at.y) * grid.x + at.x] = uint4(packed(place), packed(group), packed(threads), before);
}

// The thread's place in the grid alone, in a kernel that asks nothing of its threadgroup.
kernel void lgt_grid(device uint *out [[buffer(0)]],
                     uint3 at [[thread_position_in_grid]],
                     uint3 grid [[threads_per_grid]]) {
    out[(at.z * grid.y + at.y) * grid.x + at.x] = packed(at) + 1u;
}

// Four words a threadgroup: its threads and the sum of their indices, as its simdgroups add them
// up, the simdgroups that did, each by its first thread, less the number the threadgroup has, and
// the threads whose index in the simdgroup is the number of threads before them there.
kernel void lgt_simdgroups(device uint4 *out [[buffer(0)]],
                           uint3 group [[threadgroup_position_in_grid]],
                           uint3 groups [[threadgroups_per_grid]],
                           uint index [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint simdgroups [[simdgroups_per_threadgroup]]) {
    threadgroup atomic_uint sums[4];
    if (index < 4u) {
        atomic_store_explicit(&sums[index], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint threads = simd_sum(1u);
    uint indices = simd_sum(index);
    uint before = simd_prefix_exclusive_sum(1u);
    if (simd_is_first()) {
        atomic_fetch_add_explicit(&sums[0], threads, memory_order_relaxed);
        atomic_fetch_add_explicit(&sums[1], indices, memory_order_relaxed);
        atomic_fetch_add_explicit(&sums[2], 1u, memory_order_relaxed);
    }
    if (before == lane) {
        atomic_fetch_add_explicit(&sums[3], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (index == 0u) {
        out[(group.z * groups.y + group.y) * groups.x + group.x] =
            uint4(atomic_load_explicit(&sums[0], memory_order_relaxed),
                  atomic_load_explicit(&sums[1], memory_order_relaxed),
                  atomic_load_explicit(&sums[2], memory_order_relaxed) - simdgroups,
                  atomic_load_explicit(&sums[3], memory_order_relaxed));
    }
}
