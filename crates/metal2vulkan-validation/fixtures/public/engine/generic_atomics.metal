// metal-std: metal4.1
// metal-macos-min: 27.0
// Owned fixture: atomics through generic pointers (MSL 4.1's, declared with no address space), whose
// AIR names the generic space (`air.atomic.generic.*`). Eight threads in one threadgroup.
//
// `mixed_atomic`, over `in[i] = i`: each thread adds t + 1 to a threadgroup counter where in[t] < 4
// and to `sums[0]` otherwise, through one pointer. After a barrier thread t writes out[2t], the
// threadgroup counter, 1 + 2 + 3 + 4 = 10, and out[2t + 1], sums[0], 5 + 6 + 7 + 8 = 26.
//
// `atomic_operations`, over `in[i] = i`: thread t's pointer p is one of three words of its own: a
// threadgroup word where in[t] < 3, a device word where in[t] < 6, and a thread word for the rest.
// It stores 100, and each function then adds to the last one's word: out[8t + j] is [0] what
// fetch_add(t) read, 100; [1] fetch_sub(1), 100 + t; [2] fetch_max(50), 99 + t; [3] fetch_or(256),
// 99 + t; [4] exchange(7), (99 + t) | 256; [5] 1 where a compare-exchange of 7 for t stored, tried 16
// times at most; [6] what it left, t; [7] the thread's float, 0.5 with t + 0.25 added through a
// generic pointer to it, times 4: 4t + 3.
#include <metal_stdlib>
using namespace metal;

__attribute__((noinline)) void add(atomic_uint *p, uint x) {
    atomic_fetch_add_explicit(p, x, memory_order_relaxed);
}

kernel void mixed_atomic(device uint *out [[buffer(0)]],
                         device const float *in [[buffer(1)]],
                         device atomic_uint *sums [[buffer(2)]],
                         uint t [[thread_position_in_grid]],
                         uint l [[thread_position_in_threadgroup]]) {
    threadgroup atomic_uint near;
    if (l == 0)
        atomic_store_explicit(&near, 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    add(in[t] < 4.0f ? (atomic_uint *)&near : (atomic_uint *)sums, t + 1);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    out[2 * t] = atomic_load_explicit(&near, memory_order_relaxed);
    out[2 * t + 1] = atomic_load_explicit(sums, memory_order_relaxed);
}

__attribute__((noinline)) void operate(atomic_uint *p, uint t, device uint *o) {
    atomic_store_explicit(p, 100, memory_order_relaxed);
    o[0] = atomic_fetch_add_explicit(p, t, memory_order_relaxed);
    o[1] = atomic_fetch_sub_explicit(p, 1, memory_order_relaxed);
    o[2] = atomic_fetch_max_explicit(p, 50, memory_order_relaxed);
    o[3] = atomic_fetch_or_explicit(p, 256, memory_order_relaxed);
    o[4] = atomic_exchange_explicit(p, 7, memory_order_relaxed);
    uint stored = 0;
    for (int i = 0; i < 16 && stored == 0; i++) {
        uint seven = 7;
        stored = atomic_compare_exchange_weak_explicit(p, &seven, t, memory_order_relaxed,
                                                       memory_order_relaxed);
    }
    o[5] = stored;
    o[6] = atomic_load_explicit(p, memory_order_relaxed);
}

__attribute__((noinline)) void add(atomic_float *p, float x) {
    atomic_fetch_add_explicit(p, x, memory_order_relaxed);
}

kernel void atomic_operations(device uint *out [[buffer(0)]],
                              device const float *in [[buffer(1)]],
                              device atomic_uint *words [[buffer(2)]],
                              uint t [[thread_position_in_grid]],
                              uint l [[thread_position_in_threadgroup]]) {
    threadgroup atomic_uint shared[8];
    switch (t >> 31) {
        atomic_uint own;
        atomic_float sum;
    default:
        atomic_uint *p = in[t] < 3.0f   ? (atomic_uint *)&shared[l]
                         : in[t] < 6.0f ? (atomic_uint *)&words[t]
                                        : (atomic_uint *)&own;
        operate(p, t, out + 8 * t);
        atomic_store_explicit(&sum, 0.5f, memory_order_relaxed);
        add((atomic_float *)&sum, float(t) + 0.25f);
        out[8 * t + 7] = uint(4.0f * atomic_load_explicit(&sum, memory_order_relaxed));
    }
}
