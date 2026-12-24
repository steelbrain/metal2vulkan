// metal-std: metal4.1
// metal-macos-min: 27.0
// Owned fixture: MSL 4.1 generic pointers (declared with no address space) that point into one of
// two or three spaces as the run decides, beyond `generic_pointers`' `generic_mixed`, which reads
// one. `space`, `weigh` and `bump` are that fixture's: `space(p)` is 1 for a device pointer, 2 for a
// thread pointer, 3 for a threadgroup pointer and 4 for none of them; `weigh(p, k) = p[k] + 100 *
// space(p)`; `bump(p, k, x)` adds x to p[k]. Eight threads in one threadgroup over `in[i] = i`.
//
// `mixed_store`: thread t's p is local (local = {10, 11}) where in[t] < 4 and out + 8t + 4 (which
// holds {20, 21} by then) otherwise. After bump(p, t & 1, 0.5): [0] weigh(p, t & 1); [1] local[t &
// 1]; [2] 1 where p equals local; [3] 1 where p is null, never; [4], [5] the two device words; [6] 1
// where p equals out + 8t + 4; [7] 0.
//
// `mixed_null`: p is local where in[t] < 2, in where in[t] is 2 to 4, and null from 5 on. [0]
// space(p); [1] 1 where p is null; [2] p[1], or -1 where p is null; [3] 1 where p equals in.
//
// `mixed_three`: p goes round a loop of three steps, from local (local = {t, t + 1}) to shared
// (shared[l] = 2 l) after step t % 3 and to in after step (t + 1) % 3, each step adding weigh(p, i &
// 1). [0] the sum; [1] space(p) after the loop.
//
// The locals are declared ahead of the switch's only label (on t >> 31, zero for every thread), as
// in generic_pointers.metal.
#include <metal_stdlib>
using namespace metal;

__attribute__((noinline)) float space(const float *p) {
    return is_device_addrspace(p)        ? 1.0f
           : is_thread_addrspace(p)      ? 2.0f
           : is_threadgroup_addrspace(p) ? 3.0f
                                         : 4.0f;
}

__attribute__((noinline)) float weigh(const float *p, uint k) {
    return p[k] + 100.0f * space(p);
}

__attribute__((noinline)) void bump(float *p, uint k, float x) {
    p[k] += x;
}

kernel void mixed_store(device float *out [[buffer(0)]],
                        device const float *in [[buffer(1)]],
                        uint t [[thread_position_in_grid]]) {
    switch (t >> 31) {
        float local[2];
    default:
        local[0] = 10.0f;
        local[1] = 11.0f;
        device float *o = out + 8 * t;
        o[4] = 20.0f;
        o[5] = 21.0f;
        float *p = in[t] < 4.0f ? (float *)local : (float *)(o + 4);
        bump(p, t & 1, 0.5f);
        o[0] = weigh(p, t & 1);
        o[1] = local[t & 1];
        o[2] = p == (float *)local ? 1.0f : 0.0f;
        o[3] = p == nullptr ? 1.0f : 0.0f;
        o[6] = p == (float *)(o + 4) ? 1.0f : 0.0f;
        o[7] = 0.0f;
    }
}

kernel void mixed_null(device float *out [[buffer(0)]],
                       device const float *in [[buffer(1)]],
                       uint t [[thread_position_in_grid]]) {
    switch (t >> 31) {
        float local[2];
    default:
        local[0] = 10.0f;
        local[1] = 11.0f;
        const float *p = in[t] < 2.0f   ? (const float *)local
                         : in[t] < 5.0f ? (const float *)in
                                        : nullptr;
        device float *o = out + 4 * t;
        o[0] = space(p);
        o[1] = p == nullptr ? 1.0f : 0.0f;
        o[2] = p == nullptr ? -1.0f : p[1];
        o[3] = p == (const float *)in ? 1.0f : 0.0f;
    }
}

kernel void mixed_three(device float *out [[buffer(0)]],
                        device const float *in [[buffer(1)]],
                        uint t [[thread_position_in_grid]],
                        uint l [[thread_position_in_threadgroup]]) {
    threadgroup float shared[8];
    switch (t >> 31) {
        float local[2];
    default:
        shared[l] = 2.0f * in[l];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        local[0] = in[t];
        local[1] = in[t] + 1.0f;
        const float *p = local;
        float sum = 0.0f;
        for (uint i = 0; i < 3; i++) {
            sum += weigh(p, i & 1);
            if (i == t % 3)
                p = shared;
            else if (i == (t + 1) % 3)
                p = in;
        }
        out[2 * t] = sum;
        out[2 * t + 1] = space(p);
    }
}
