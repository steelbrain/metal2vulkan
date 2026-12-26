// Owned fixture: buffer 1, which each kernel compares and none reads, against a pointer that may be
// it or another. Slot 0 takes the answers, slot 2 holds two pointers or is a buffer of its own.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

constant uint table[4] = {1u, 2u, 3u, 4u};

struct Held {
    device uint *p;
};

// The buffer, or a table of the program.
kernel void bc_table(device uint *out [[buffer(0)]], constant uint *a [[buffer(1)]],
                     uint tid [[thread_position_in_grid]]) {
    constant uint *p = (tid & 1u) != 0u ? a : table;
    out[tid] = p == a ? 1u : 2u;
}

// The buffer, a table of the program, or null.
kernel void bc_null(device uint *out [[buffer(0)]], constant uint *a [[buffer(1)]],
                    uint tid [[thread_position_in_grid]]) {
    constant uint *p = tid % 3u == 0u ? a : tid % 3u == 1u ? table : nullptr;
    out[tid] = (p == a ? 1u : 0u) + (p == nullptr ? 2u : 0u) + (p == table ? 4u : 0u);
}

// One of two buffers, neither read.
kernel void bc_two(device uint *out [[buffer(0)]], device uint *a [[buffer(1)]],
                   device uint *b [[buffer(2)]],
                   uint tid [[thread_position_in_grid]]) {
    device uint *p = (tid & 1u) != 0u ? a + 1 : b;
    out[tid] = (p == a + 1 ? 1u : 0u) + (p == b ? 2u : 0u) + (p == a ? 4u : 0u);
}

// A pointer a buffer holds, or the buffer never read.
kernel void bc_held(device uint *out [[buffer(0)]], device uint *a [[buffer(1)]],
                    const device Held *held [[buffer(2)]],
                    uint tid [[thread_position_in_grid]]) {
    device uint *p = (tid & 1u) != 0u ? a : held[(tid >> 1) & 1u].p;
    out[tid] = (p == a ? 1u : 0u) + (p == nullptr ? 2u : 0u);
}

// The first place of a search that the buffer never read ends.
kernel void bc_walk(device uint *out [[buffer(0)]], device uint *a [[buffer(1)]],
                    const device Held *held [[buffer(2)]],
                    uint tid [[thread_position_in_grid]]) {
    device uint *p = held[0].p;
    uint n = 0u;
    for (uint k = tid; k < 4u && p != a; k++) {
        p = (k & 1u) != 0u ? a : held[1].p;
        n++;
    }
    out[tid] = n + (p == a ? 16u : 0u);
}
