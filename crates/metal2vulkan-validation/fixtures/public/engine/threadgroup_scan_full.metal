// Owned fixture (written for this repository): a kernel whose own threadgroup array is the 32 KiB
// Metal allows a threadgroup, summed over the threadgroup by doubling distances with barriers in the
// loop. The loop's count rests on the threads the threadgroup holds, so in a grid that is no whole
// number of threadgroups the last one goes round fewer times. At most 6 rounds for the 64 threads a
// threadgroup may have.
#include <metal_stdlib>
using namespace metal;

constant uint WORDS = 8192;
constant uint THREADS = 64;
constant uint EACH = WORDS / THREADS;

// out[g] = the sum of 3 k + 1 over the threads k up to t of g's threadgroup, plus 65,536 times the
// threads of that threadgroup.
[[max_total_threads_per_threadgroup(64)]]
kernel void threadgroup_scan_full(device uint *out [[buffer(0)]],
                                  uint g [[thread_position_in_grid]],
                                  uint t [[thread_index_in_threadgroup]],
                                  uint n [[threads_per_threadgroup]]) {
    threadgroup uint a[WORDS];
    uint sum = 3u * t + 1u;
    for (uint apart = 1u; apart < n; apart <<= 1u) {
        a[t * EACH] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t >= apart)
            sum += a[(t - apart) * EACH];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    out[g] = (n << 16u) + sum;
}
