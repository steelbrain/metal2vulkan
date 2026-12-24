// Owned fixture: kernels that tell what a grid's threads see, and in which order the dispatches of
// one encoder ran. Every value is an integer, every loop is bounded by a constant.
#include <metal_stdlib>
using namespace metal;

// Eight words a thread, at the thread's place in the grid: its threadgroup, its place and its
// index in the threadgroup, the threadgroup's threads as the thread sees them and as dispatched,
// the grid's threads and threadgroups, and how many threads of its threadgroup arrived at the
// barrier. A three-axis value packs its axes in 10 bits each.
static uint packed(uint3 axes) {
    return axes.x | axes.y << 10 | axes.z << 20;
}

kernel void grid_words(device uint *out [[buffer(0)]],
                       threadgroup uint *arrivals [[threadgroup(0)]],
                       uint3 at [[thread_position_in_grid]],
                       uint3 grid [[threads_per_grid]],
                       uint3 group [[threadgroup_position_in_grid]],
                       uint3 groups [[threadgroups_per_grid]],
                       uint3 place [[thread_position_in_threadgroup]],
                       uint index [[thread_index_in_threadgroup]],
                       uint3 threads [[threads_per_threadgroup]],
                       uint3 dispatched [[dispatch_threads_per_threadgroup]]) {
    uint own = (place.z * threads.y + place.y) * threads.x + place.x;
    arrivals[own & 63u] = own + 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint arrived = 0u;
    for (uint slot = 0u; slot < 64u; slot++) {
        if (slot < threads.x * threads.y * threads.z) {
            arrived += arrivals[slot] == slot + 1u ? 1u : 0u;
        }
    }
    uint row = ((at.z * grid.y + at.y) * grid.x + at.x) * 8u;
    out[row + 0u] = packed(group);
    out[row + 1u] = packed(place);
    out[row + 2u] = index;
    out[row + 3u] = packed(threads);
    out[row + 4u] = packed(dispatched);
    out[row + 5u] = packed(grid);
    out[row + 6u] = packed(groups);
    out[row + 7u] = arrived;
}

// Two words for each 4,096 threadgroups along the axis `axis[0]` names: the threadgroups that ran,
// and the sum of their positions along it.
kernel void group_census(device atomic_uint *census [[buffer(0)]],
                         constant uint &axis [[buffer(1)]],
                         uint3 group [[threadgroup_position_in_grid]]) {
    uint at = axis == 0u ? group.x : axis == 1u ? group.y : group.z;
    uint bucket = min(at >> 12, 31u) * 2u;
    atomic_fetch_add_explicit(&census[bucket], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&census[bucket + 1u], at, memory_order_relaxed);
}

// Counts the threads that ran.
kernel void count_threads(device atomic_uint *count [[buffer(0)]]) {
    atomic_fetch_add_explicit(&count[0], 1u, memory_order_relaxed);
}

// An indirect dispatch's three counts, each one more than the last dispatch left there.
kernel void raise_grid(device uint *grid [[buffer(0)]],
                       constant uint3 &by [[buffer(1)]]) {
    grid[0] += by.x;
    grid[1] += by.y;
    grid[2] += by.z;
}

struct Held {
    device uint *words [[id(0)]];
};

// Copies the words an argument buffer's pointer names.
kernel void copy_held(constant Held &held [[buffer(0)]],
                      device uint *out [[buffer(1)]],
                      uint t [[thread_position_in_grid]]) {
    out[t] = held.words[t];
}

// Copies the words of a bound buffer.
kernel void copy_words(device const uint *from [[buffer(0)]],
                       device uint *out [[buffer(1)]],
                       uint t [[thread_position_in_grid]]) {
    out[t] = from[t];
}

// Raises each word by `by` and its place.
kernel void raise_words(device uint *words [[buffer(0)]],
                        constant uint &by [[buffer(1)]],
                        uint t [[thread_position_in_grid]]) {
    words[t] += by + t;
}

// Folds 256 words a thread, in order, into one.
kernel void fold_words(constant uint *words [[buffer(0)]],
                       device uint *out [[buffer(1)]],
                       uint t [[thread_position_in_grid]]) {
    uint folded = 0u;
    for (uint word = 0u; word < 256u; word++) {
        folded = folded * 31u + words[t * 256u + word];
    }
    out[t] = folded;
}
