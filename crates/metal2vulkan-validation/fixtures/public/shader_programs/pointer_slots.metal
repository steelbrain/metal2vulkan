// Owned fixture: pointers stepped as numbers, returned in a struct from two ends, kept in volatile
// memory or behind volatile pointers, and a switch whose arms wait. Read by the conformance suite's
// `words_and_slots` family. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// An address stepped by 4 where `pick` holds 3, and the pointer by another word then.
kernel void ps_stepped(device const ulong *addresses [[buffer(0)]],
                       device const uint *pick [[buffer(1)]], device uint *out [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) {
    ulong address = addresses[i & 1];
    if (pick[i] == 3) {
        address += 4;
    }
    device const uint *at = (device const uint *)address;
    if (address & 4) {
        at += 1;
    }
    out[i] = at[i];
}

struct Two {
    device uint *a;
    device uint *b;
    uint n;
};

__attribute__((noinline)) Two swapped(Two r) {
    Two s;
    s.a = r.b;
    s.b = r.a;
    s.n = r.n + 1;
    return s;
}

// The pointers of a struct, turned round once or twice by a function.
kernel void ps_turned(device uint *x [[buffer(0)]], device uint *y [[buffer(1)]],
                      device uint *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    Two r = {x, y, i};
    Two s = swapped(r);
    if (x[i] & 1) {
        s = swapped(s);
    }
    out[i] = s.a[i] * 1000 + s.b[i] + 100000 * s.n;
}

// Words behind a volatile pointer that a table of the thread's holds.
kernel void ps_volatile(volatile device uint *a [[buffer(0)]], volatile device uint *b [[buffer(1)]],
                        constant uint *pick [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    volatile device uint *of[2] = {a, b};
    volatile device uint *at = of[pick[i] & 1];
    at[i] = at[i + 8] + 1;
    volatile device uint *volatile held = a;
    held[16 + i] += 3;
}

struct Rows {
    volatile device uint *rows[2];
};

// The same, of a table in memory.
kernel void ps_volatile_rows(constant Rows &of [[buffer(0)]], constant uint *pick [[buffer(1)]],
                             uint i [[thread_position_in_grid]]) {
    of.rows[pick[i] & 1][i] += 1;
}

// A switch every thread takes the same way, of arms that wait, ahead of a wait that every thread
// reaches by a word of its own.
kernel void ps_waits(constant uint &which [[buffer(0)]], device const uint *go [[buffer(1)]],
                     device uint *out [[buffer(2)]], threadgroup uint *held [[threadgroup(0)]],
                     uint i [[thread_index_in_threadgroup]]) {
    held[i] = i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sum = 0;
    switch (which) {
    case 0:
        held[i] += 1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sum = held[i ^ 1];
        break;
    case 1:
        held[i] *= 3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sum = held[i ^ 2] + 5;
        break;
    case 7:
        sum = 9;
        break;
    case 8:
    case 9:
        held[i] ^= 3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sum = held[i ^ 3];
        break;
    default:
        sum = held[i ^ 1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (go[i]) {
        held[i] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sum += 100 * held[i ^ 1];
    }
    out[i] = sum;
}
