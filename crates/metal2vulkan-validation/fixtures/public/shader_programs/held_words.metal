// Owned fixture: atomics of a buffer a word chooses, structures moved between buffers, pointers
// that choose between a program-scope table and a buffer, and loops over threadgroup memory. Read by
// the conformance suite's `quiet_words` family. Written for this repository.
#include <metal_stdlib>
using namespace metal;

// Threads 0 to 7 add to one word of the chosen buffer and raise another; each takes a word of its
// own by a compare and exchange that nothing else touches, in a loop, as it may fail unasked.
kernel void hw_tallies(device atomic_uint *a [[buffer(0)]], device atomic_uint *b [[buffer(1)]],
                       device uint *out [[buffer(2)]], constant uint *pick [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
    device atomic_uint *p = pick[i] ? a : b;
    atomic_fetch_add_explicit(p, i + 1, memory_order_relaxed);
    atomic_fetch_max_explicit(p + 4, i * 7, memory_order_relaxed);
    uint seen = 0;
    bool took = false;
    for (uint turn = 0; turn < 64 && !took; ++turn) {
        seen = 0;
        took = atomic_compare_exchange_weak_explicit(p + 8 + i, &seen, i + 100, memory_order_relaxed,
                                                     memory_order_relaxed);
        if (seen != 0) break;
    }
    out[2 * i] = took;
    out[2 * i + 1] = seen;
}

struct Block {
    uint w[16];
};
struct Mixed {
    short a[6];
    packed_uchar3 b[4];
};
struct Named {
    device Block *into;
    const device Block *from;
    device Mixed *mixed;
    constant uint *read;
};

// Each structure is moved whole: between two named buffers, between a named and a bound one either
// way, and from a buffer a word chooses.
kernel void hw_moved(constant Named &n [[buffer(0)]], const device Block *from [[buffer(1)]],
                     device Block *into [[buffer(2)]], constant uint *pick [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
    n.into[i] = n.from[3 - i];
    n.into[i + 4] = from[i ^ 1];
    into[i] = n.from[i];
    const device Block *chosen = pick[i] ? n.from : from;
    into[i + 4] = chosen[(i + 1) & 3];
    n.mixed[i] = n.mixed[i + 4];
}

constant uint steps[8] = {3, 1, 4, 1, 5, 9, 2, 6};
constant ushort halves[6] = {30, 10, 40, 10, 50, 90};

kernel void hw_tables(constant Named &n [[buffer(0)]], constant uint *bound [[buffer(1)]],
                      device uint *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    constant uint *p = bound[i] & 1 ? steps + 2 : n.read;
    constant uint *q = bound[i] & 2 ? steps : bound;
    constant ushort *h = bound[i] & 4 ? halves + 1 : (constant ushort *)n.read;
    out[3 * i] = p[i & 3];
    out[3 * i + 1] = q[(i * 3) & 7];
    out[3 * i + 2] = h[i & 3];
}

// Eight threads a threadgroup; each pair of `pairs` is below 14.
kernel void hw_loops(constant uint *in [[buffer(0)]], constant ushort2 *pairs [[buffer(1)]],
                     device uint *out [[buffer(2)]], uint i [[thread_position_in_grid]],
                     ushort n [[thread_index_in_threadgroup]]) {
    threadgroup uint held[16];
    held[n] = in[i];
    held[n + 8] = in[i + 8];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device uint *o = out + 9 * i;
    int a = int(pairs[i].x), b = int(pairs[i & 3].y & 15);
    uint sum = 0;
    for (int k = 0; k < min(a, b); k++) sum += held[k];
    o[0] = sum;
    for (int k = 0; k <= int(n); k++) sum = sum * 3 + held[k + 8];
    o[1] = sum;
    for (uint k = 2; k != 14; k += 3) sum ^= held[k] << k;
    o[2] = sum;
    for (uint k = 12; k != 0; k -= 4) sum += held[k] * 5;
    o[3] = sum;
    for (int k = int(n); k >= 0; k -= 2) sum = sum * 7 + held[k];
    o[4] = sum;
    o[5] = held[(i & 1) ? min(uint(n), 5u) : (i >> 1)];
    o[6] = held[clamp(int(pairs[i].x), 3, 9)];
    o[7] = held[(n * 3) % 7];
    o[8] = held[min(int(pairs[i].y & 0xff), 13)];
}
