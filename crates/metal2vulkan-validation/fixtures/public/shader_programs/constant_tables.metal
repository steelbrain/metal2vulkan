// Owned fixture: program-scope constant tables read through pointers, one kernel a form. Read by
// the conformance suite's `shader_programs` family. Buffer 0 holds a word a thread, buffer 1 takes a
// word a thread. Written for this repository; no third-party source.
//
// `large_table` is 18 KiB, past what a module may hold of its own; the short ones are 64 bytes.
#include <metal_stdlib>
using namespace metal;

#define E1(n) ((uint(n) * 2654435761u) ^ 0x5bd1e995u)
#define E4(n) E1(n), E1(n + 1), E1(n + 2), E1(n + 3)
#define E16(n) E4(n), E4(n + 4), E4(n + 8), E4(n + 12)
#define E64(n) E16(n), E16(n + 16), E16(n + 32), E16(n + 48)
#define E256(n) E64(n), E64(n + 64), E64(n + 128), E64(n + 192)
#define E1024(n) E256(n), E256(n + 256), E256(n + 512), E256(n + 768)

constant uint large_table[4608] = {E1024(0), E1024(1024), E1024(2048), E1024(3072), E256(4096),
                                   E256(4352)};
constant uint short_table[16] = {E16(6000)};
constant uint other_table[16] = {E16(7000)};

// The element a thread names, of the large table.
kernel void ct_large(device const uint *in [[buffer(0)]], device uint *out [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
    out[i] = large_table[in[i]];
}

// A pointer that walks the large table, `in[i]` steps.
kernel void ct_walk(device const uint *in [[buffer(0)]], device uint *out [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
    constant uint *w = large_table;
    uint sum = 0;
    for (uint n = min(in[i], 4608u); n != 0; --n) {
        sum = sum * 3 + *w++;
    }
    out[i] = sum;
}

// A pointer that steps by an amount only the run knows.
kernel void ct_stepped(device const uint *in [[buffer(0)]], device uint *out [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
    uint pitch = (in[i] & 7) + 1;
    uint sum = 0;
    uint n = 0;
    for (constant uint *p = large_table + in[i]; n < 5; p += pitch, ++n) {
        sum = sum * 5 + *p;
    }
    out[i] = sum;
}

// A switch that takes a pointer to one of three tables.
kernel void ct_pick(device const uint *in [[buffer(0)]], device uint *out [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
    constant uint *p;
    switch (i % 3) {
    case 0: p = short_table; break;
    case 1: p = other_table; break;
    default: p = large_table; break;
    }
    out[i] = p[in[i] & 15];
}

// One of two tables, chosen without a branch, one of them the large one.
kernel void ct_either(device const uint *in [[buffer(0)]], device uint *out [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    constant uint *p = (in[i] & 16) != 0 ? large_table : short_table;
    out[i] = p[in[i] & 15];
}

// Two rows of thread memory whose pointers are exchanged each turn, started from a table.
kernel void ct_exchanged_rows(device const uint *in [[buffer(0)]], device uint *out [[buffer(1)]],
                              uint i [[thread_position_in_grid]]) {
    uint a[8], b[8];
    for (uint k = 0; k < 8; ++k) {
        a[k] = short_table[(k + i) & 15];
        b[k] = 0;
    }
    thread uint *from = a;
    thread uint *to = b;
    for (uint n = 0; n < (in[i] & 7); ++n) {
        for (uint k = 0; k < 8; ++k) {
            to[k] = from[(k + 1) & 7] * 3 + k;
        }
        thread uint *held = from;
        from = to;
        to = held;
    }
    out[i] = from[in[i] & 7];
}

// A table's place or a buffer's, by the branch taken.
kernel void ct_table_or_buffer(device const uint *in [[buffer(0)]], device uint *out [[buffer(1)]],
                               constant uint *given [[buffer(2)]],
                               uint i [[thread_position_in_grid]]) {
    constant uint *p;
    if ((in[i] & 1) != 0) {
        p = short_table + (in[i] >> 1 & 7);
        out[i + 8] = 1;
    } else {
        p = given + (in[i] >> 2 & 7);
        out[i + 8] = 2;
    }
    uint sum = 0;
    for (uint k = 0; k < 4; ++k) {
        sum = sum * 7 + p[k];
    }
    out[i] = sum;
}

struct Weighted {
    constant uint *weights;
};

// A table where the argument buffer's pointer is null, and that pointer where it is not.
kernel void ct_table_or_loaded(device const uint *in [[buffer(0)]], device uint *out [[buffer(1)]],
                               constant Weighted &args [[buffer(2)]],
                               uint i [[thread_position_in_grid]]) {
    constant uint *p = args.weights != nullptr ? args.weights : short_table;
    out[i] = p[in[i] & 15];
}

// A table's address kept beside a loaded pointer in an array of the thread's own.
kernel void ct_kept_beside_loaded(device const uint *in [[buffer(0)]],
                                  device uint *out [[buffer(1)]],
                                  constant Weighted &args [[buffer(2)]],
                                  uint i [[thread_position_in_grid]]) {
    constant uint *both[2] = {short_table, args.weights};
    out[i] = both[in[i] & 1][in[i] >> 1 & 15];
}

constant bool swapped [[function_constant(0)]];

struct Features {
    constant uint *mode;
    constant uint *blend;
};

[[gnu::noinline]]
static uint applied(Features f, uint at) {
    return f.mode[at] * 2 + f.blend[at + 1];
}

// The tables' addresses in a struct passed by value, which a function constant chooses.
kernel void ct_references(device const uint *in [[buffer(0)]], device uint *out [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
    Features f = swapped ? Features{other_table, short_table} : Features{short_table, other_table};
    out[i] = applied(f, in[i] & 7);
}

// The struct of a function's result, whose tables the same constant chooses.
[[gnu::noinline]]
static Features chosen(uint n) {
    if (n > 3) {
        return swapped ? Features{other_table, short_table} : Features{short_table, other_table};
    }
    return swapped ? Features{short_table + 4, other_table} : Features{other_table + 4, short_table};
}

kernel void ct_returned(device const uint *in [[buffer(0)]], device uint *out [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
    Features f = chosen(in[i]);
    out[i] = f.mode[in[i] & 7] * 2 + f.blend[in[i] & 3];
}
