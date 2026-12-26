// Owned fixture: program-scope constants that hold the addresses of others: a table of tables, a
// table of structures that each hold a table and its length, the same inside another structure, a
// list whose nodes name the next, and addresses held as integers. None names itself, directly or
// through another.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

constant float threes[3] = {1, 2, 3};
constant float fives[5] = {4, 5, 6, 7, 8};
constant float twos[2] = {9, 10};
constant float *constant tables[3] = {threes, fives, twos};
constant float *constant *constant halves[2] = {tables, tables + 1};

struct Entry {
    constant float *data;
    uint count;
};
constant Entry entries[3] = {{threes, 3}, {fives, 5}, {twos, 2}};

struct Pair {
    Entry of[2];
    uint number;
};
constant Pair pairs[2] = {{{{threes, 3}, {fives, 5}}, 1}, {{{twos, 2}, {threes, 3}}, 2}};

struct Node {
    constant Node *next;
    float value;
};
constant Node last = {nullptr, 4};
constant Node third = {&last, 3};
constant Node second = {&third, 2};
constant Node first = {&second, 1};
constant Node *constant heads[2] = {&first, &third};

constant ulong places[3] = {(ulong)&fives[1], (ulong)&fives[4], (ulong)(fives + 2)};

static float sum(constant Entry &entry) {
    float sum = 0;
    for (uint k = 0; k < min(entry.count, 5u); k++) sum = sum * 2 + entry.data[k];
    return sum;
}

kernel void pc_tables(device float *out [[buffer(0)]], constant uint *which [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    out[i] = tables[min(which[i], 2u)][i & 1];
}

kernel void pc_halves(device float *out [[buffer(0)]], constant uint *which [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    out[i] = halves[which[i] & 1][i & 1][(i >> 1) & 1];
}

kernel void pc_entries(device float *out [[buffer(0)]], constant uint *which [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
    out[i] = sum(entries[min(which[i], 2u)]);
}

kernel void pc_pairs(device float *out [[buffer(0)]], constant uint *which [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
    constant Pair &pair = pairs[which[i] & 1];
    out[i] = sum(pair.of[i & 1]) + float(pair.number) * 1000;
}

// At most four nodes, the list's length.
kernel void pc_list(device float *out [[buffer(0)]], constant uint *which [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
    constant Node *node = heads[which[i] & 1];
    float digits = 0;
    for (uint turn = 0; turn < 4 && node != nullptr; turn++) {
        digits = digits * 10 + node->value;
        node = node->next;
    }
    out[i] = digits;
}

// How far each held address lies past the first, in bytes, and what lies there.
kernel void pc_places(device float *out [[buffer(0)]], constant uint *which [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    ulong place = places[min(which[i], 2u)];
    float there = *reinterpret_cast<constant float *>(place);
    // The first one, by an index the compiler does not know.
    ulong first = places[min(which[i] / 3, 2u)];
    out[i] = float(place - first) * 100 + there;
}
