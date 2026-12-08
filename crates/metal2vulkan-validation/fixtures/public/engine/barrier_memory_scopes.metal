// metal-std: metal3.2
// Owned fixture: barriers of the memory scopes MSL 3.2 lets a program name, which the AIR 2.8 form
// carries as its scope operand: `thread_scope_device` (2) and `thread_scope_thread` (0), each on a
// `simdgroup_barrier` and a `threadgroup_barrier`.
//
// `barrier_scope_device`: every thread stores 3t + 1 to its own word of buffer 0, waits at a
// simdgroup barrier of device memory at device scope and reads the word of the other thread of its
// aligned pair (in its own simdgroup at any even simdgroup width), then waits at a threadgroup
// barrier of device memory at device scope and reads the word of the thread 32 past its own, modulo
// the threadgroup: out[n + t] = 3 (t ^ 1) + 1, out[2n + t] = 3 ((t + 32) % n) + 1.
//
// `barrier_scope_thread`: every thread stores 5t + 2 to its own threadgroup word, waits at a
// simdgroup and a threadgroup barrier of threadgroup memory at thread scope (pure execution
// barriers: no other thread's access is ordered) and reads its own word back each time:
// out[t] = 2 (5t + 2). Loop-free; at most 96 threads.
#include <metal_stdlib>
using namespace metal;

kernel void barrier_scope_device(device uint *out [[buffer(0)]],
                                 uint t [[thread_index_in_threadgroup]],
                                 uint n [[threads_per_threadgroup]]) {
    out[t] = t * 3u + 1u;
    simdgroup_barrier(mem_flags::mem_device, thread_scope_device);
    uint a = out[t ^ 1u];
    threadgroup_barrier(mem_flags::mem_device, thread_scope_device);
    uint b = out[(t + 32u) % n];
    out[n + t] = a;
    out[2u * n + t] = b;
}

kernel void barrier_scope_thread(device uint *out [[buffer(0)]],
                                 uint t [[thread_index_in_threadgroup]]) {
    threadgroup uint words[96];
    words[t] = t * 5u + 2u;
    simdgroup_barrier(mem_flags::mem_threadgroup, thread_scope_thread);
    uint a = words[t];
    threadgroup_barrier(mem_flags::mem_threadgroup, thread_scope_thread);
    out[t] = a + words[t];
}
