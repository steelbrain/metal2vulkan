// Owned fixture (written for this repository): a kernel's own memory, in a thread and in a
// threadgroup.
//
// `private_past_the_floor`: each thread keeps 9,216 words (36 KiB), fills word i with
// 31 t + i and folds them back read at (7 j + t) mod 9,216 as s = 3 s + a[k], so its answer depends
// on every word of its own array in an order no other thread's array reproduces. Both loops run
// 9,216 times.
//
// `static_5` and `static_257`: a threadgroup array of 5 words, and one of 256 words beside a single
// word, whose bytes (20 and 1,028) are no multiple of 16, for what the pipeline state answers of its
// static threadgroup memory. Each thread writes its own word, waits, and reads the next thread's;
// `static_257` also reads the word thread 0 wrote.
#include <metal_stdlib>
using namespace metal;

constant uint WORDS = 9216;

kernel void private_past_the_floor(device uint *out [[buffer(0)]],
                                   uint t [[thread_position_in_grid]]) {
    uint a[WORDS];
    for (uint i = 0; i < WORDS; i++)
        a[i] = 31u * t + i;
    uint s = 0;
    for (uint j = 0; j < WORDS; j++)
        s = 3u * s + a[(7u * j + t) % WORDS];
    out[t] = s;
}

kernel void static_5(device uint *out [[buffer(0)]],
                     uint l [[thread_index_in_threadgroup]]) {
    threadgroup uint a[5];
    a[l % 5u] = 100u + l;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[l] = a[(l + 1u) % 5u];
}

kernel void static_257(device uint *out [[buffer(0)]],
                       uint l [[thread_index_in_threadgroup]]) {
    threadgroup uint a[256];
    threadgroup uint b;
    a[l] = 100u + l;
    if (l == 0u)
        b = 7000u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[l] = a[(l + 1u) % 5u] + b;
}
