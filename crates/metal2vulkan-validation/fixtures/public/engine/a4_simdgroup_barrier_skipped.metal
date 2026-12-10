// metal-std: metal3.1
// Owned fixture: a simdgroup barrier that one simdgroup of the threadgroup skips. Before MSL 3.2
// Metal's `metal_compute` header writes `simdgroup_barrier(flags)` with the threadgroup's memory
// scope, which the compiler emits as `air.simdgroup.barrier(flags, 1)`: a simdgroup barrier whose
// ordering the threadgroup observes (`barrier.simdgroup`), not a threadgroup barrier.
//
// Every simdgroup but simdgroup 1 stores 3t + 1, waits at the simdgroup barrier and reads the
// word of the other thread of its aligned pair, which is in its own simdgroup at any even
// simdgroup width; simdgroup 1 branches around the barrier and takes 7t. Then every thread stores
// its value, waits at a threadgroup barrier and reads the value of the thread 32 past its own,
// modulo the threadgroup: out[t] = r(t), out[n + t] = r((t + 32) % n), where r(t) is
// 3 (t ^ 1) + 1 outside simdgroup 1 and 7t inside it. Loop-free; at most 96 threads.
#include <metal_stdlib>
using namespace metal;

kernel void a4_simdgroup_barrier_skipped(device uint *out [[buffer(0)]],
                                         uint t [[thread_index_in_threadgroup]],
                                         uint n [[threads_per_threadgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint words[96];
    threadgroup uint values[96];
    uint r;
    if (sg != 1u) {
        words[t] = t * 3u + 1u;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        r = words[t ^ 1u];
    } else {
        r = t * 7u;
    }
    values[t] = r;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[t] = r;
    out[n + t] = values[(t + 32u) % n];
}
