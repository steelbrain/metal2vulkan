// Owned fixture: a pointer that marks a place in one table and is only compared, so that nothing is
// read through it. Slot 0 takes two words of a thread's and slot 1 holds a word.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

#define ARGS                                                                                       \
    device uint2 *out [[buffer(0)]], constant uint &m [[buffer(1)]],                               \
        uint tid [[thread_position_in_grid]]

constant uint table[5] = {16u, 12u, 98u, 17u, 65u};

// The table's start until a round of a loop moves the mark.
kernel void pm_moved(ARGS) {
    constant uint *mark = table;
    for (uint k = 0u; k < (tid & 3u); k++) {
        if (table[(tid + k) % 5u] > 16u) {
            mark = table + ((tid + k) % 5u);
        }
    }
    out[tid] = uint2(mark == table ? 1u : 2u, mark == table + 2 ? 3u : 4u);
}

// One of two places by a branch that does something else too.
kernel void pm_branched(ARGS) {
    constant uint *mark = table;
    if ((tid & 1u) != 0u) {
        mark = table + 2;
        out[tid].x = m;
    } else {
        out[tid].x = m + 1u;
    }
    out[tid].y = mark == table + 2 ? 3u : 4u;
}

// Null where nothing is found.
kernel void pm_found(ARGS) {
    constant uint *mark = nullptr;
    for (uint k = 0u; k < 5u; k++) {
        if ((table[k] & 7u) == (tid ^ m)) {
            mark = table + k;
            break;
        }
    }
    out[tid] = uint2(mark != nullptr ? 1u : 2u, mark == table + 4 ? 3u : 4u);
}

// The same in memory the threads share.
kernel void pm_shared(ARGS, uint lane [[thread_index_in_threadgroup]]) {
    threadgroup uint own[8];
    own[lane & 7u] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup uint *mark = own;
    if ((tid & 1u) != 0u) {
        mark = own + 2;
        out[tid].x = own[tid & 3u];
    } else {
        out[tid].x = own[tid & 3u] + 1u;
    }
    out[tid].y = mark == own + 2 ? 3u : 4u;
}
