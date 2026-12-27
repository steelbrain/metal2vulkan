// Owned fixture: functions that return structs of more than 256 numbers by value, which Metal's
// compiler leaves as calls that return them. Slot 0 takes a thread's answer and slot 1 holds two
// such structs.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

#define ARGS                                                                                       \
    device uint *out [[buffer(0)]], device const Table *given [[buffer(1)]],                       \
        uint tid [[thread_position_in_grid]]

struct Entry {
    uint4 lanes;
    ushort2 pair;
    uchar kind;
};

struct Table {
    Entry entries[36];
    uint3 rows[4];
    uint count;
};

static uint summed(thread const Table &t, uint seed) {
    uint sum = seed;
    for (uint i = 0u; i < 36u; i++) {
        thread const Entry &e = t.entries[i];
        sum = sum * 31u + e.lanes.x + (e.lanes.y ^ e.lanes.z) + e.lanes.w * i;
        sum += e.pair.x * 7u + e.pair.y + e.kind;
    }
    for (uint i = 0u; i < 4u; i++) {
        sum = sum * 17u + t.rows[i].x + t.rows[i].y * 3u + (t.rows[i].z ^ i);
    }
    return sum + t.count;
}

// One of the two given, or one made here.
static __attribute__((noinline)) Table picked(device const Table *given, uint k) {
    if (k < 2u) {
        return given[k];
    }
    Table made = {};
    for (uint i = 0u; i < 36u; i++) {
        made.entries[i].lanes = uint4(i, k, i * k, 1u);
        made.entries[i].pair = ushort2(i, k);
        made.entries[i].kind = uchar(i + k);
    }
    made.count = k;
    return made;
}

// The one it takes, an entry and a row at places the run finds replaced.
static __attribute__((noinline)) Table changed(Table t, uint at) {
    t.entries[at % 36u].lanes += uint4(1u, 2u, 3u, at);
    t.entries[(at + 7u) % 36u].kind = uchar(at);
    t.rows[at % 4u] = uint3(at);
    t.count++;
    return t;
}

kernel void rs_picked(ARGS) {
    out[tid] = summed(picked(given, tid % 4u), 1u);
}

kernel void rs_copied(ARGS) {
    Table t = picked(given, (tid + 1u) % 3u);
    Table u = picked(given, tid % 2u);
    out[tid] = summed((tid & 2u) != 0u ? t : u, t.entries[tid].lanes.y + u.rows[tid & 3u].z);
}

kernel void rs_changed(ARGS) {
    out[tid] = summed(changed(picked(given, tid % 3u), tid), tid);
}

kernel void rs_looped(ARGS) {
    Table t = picked(given, tid & 1u);
    for (uint i = 0u; i < 1u + (tid & 3u); i++) {
        t = changed(t, t.count + i);
    }
    out[tid] = summed(t, 5u);
}
