// Owned fixture: one slot of a structure that holds a pointer into thread, threadgroup, device or
// constant memory, and a tag beside it that says which. Eight threads, each over words of its own;
// a pointer is read through as what it was put there.

#include <metal_stdlib>
using namespace metal;

struct View {
    uint kind;
    union {
        thread uint *own;
        threadgroup uint *shared;
        device uint *made;
        constant uint *given;
    };
};

[[gnu::noinline]] static uint read(View v, uint i) {
    switch (v.kind) {
    case 0:
        return v.own[i];
    case 1:
        return v.shared[i];
    case 2:
        return v.made[i];
    default:
        return v.given[i];
    }
}

/// A view of the memory the thread's word names, read at a place it names.
kernel void pu_named(device uint *out [[buffer(0)]],
                     device uint *in [[buffer(1)]],
                     constant uint *table [[buffer(2)]],
                     threadgroup uint *shared [[threadgroup(0)]],
                     uint t [[thread_position_in_grid]]) {
    uint own[4] = {in[t] + 1, in[t] + 2, in[t] + 3, in[t] + 4};
    for (uint i = 0; i < 4; ++i) {
        shared[4 * t + i] = in[t] ^ (16 << i);
    }
    View v;
    v.kind = (in[t] >> 2) & 3;
    switch (v.kind) {
    case 0:
        v.own = own;
        break;
    case 1:
        v.shared = shared + 4 * t;
        break;
    case 2:
        v.made = in + 8;
        break;
    default:
        v.given = table + 4;
    }
    out[t] = read(v, in[t] & 3) * 31 + v.kind;
}

/// One of two views chosen whole.
kernel void pu_chosen(device uint *out [[buffer(0)]],
                      device uint *in [[buffer(1)]],
                      uint t [[thread_position_in_grid]]) {
    uint own[2] = {in[t] * 3, in[t] * 5};
    View a, b;
    a.kind = 0;
    a.own = own;
    b.kind = 2;
    b.made = in + 16;
    out[t] = read(in[t] & 1 ? a : b, (in[t] >> 1) & 1);
}

/// A list of views, one of each memory, read at two places the thread names.
kernel void pu_listed(device uint *out [[buffer(0)]],
                      device uint *in [[buffer(1)]],
                      constant uint *table [[buffer(2)]],
                      threadgroup uint *shared [[threadgroup(0)]],
                      uint t [[thread_position_in_grid]]) {
    uint own[2] = {in[t] + 11, in[t] + 13};
    shared[4 * t] = in[t] + 17;
    shared[4 * t + 1] = in[t] + 19;
    View list[4];
    list[0].kind = 0;
    list[0].own = own;
    list[1].kind = 1;
    list[1].shared = shared + 4 * t;
    list[2].kind = 2;
    list[2].made = in + 20;
    list[3].kind = 3;
    list[3].given = table + 8;
    out[t] = read(list[in[t] & 3], (in[t] >> 6) & 1) * 31 + read(list[(in[t] >> 4) & 3], 1);
}

struct Pair {
    uint x;
    uint y;
};

struct Item {
    union {
        thread Pair *own;
        device Pair *made;
    };
    bool far;
};

/// Structures behind either pointer, one member read and the other written, and read back through the
/// pointer it was written through.
kernel void pu_changed(device uint *out [[buffer(0)]],
                       device uint *in [[buffer(1)]],
                       uint t [[thread_position_in_grid]]) {
    Pair own = {in[t], 7};
    device Pair *made = (device Pair *)(in + 32) + t;
    made->x = in[t] + 5;
    made->y = 9;
    Item item;
    item.far = in[t] & 1;
    if (item.far) {
        item.made = made;
    } else {
        item.own = &own;
    }
    for (uint i = 0; i < 3; ++i) {
        if (item.far) {
            item.made->y = item.made->y * 3 + item.made->x;
        } else {
            item.own->y = item.own->y * 3 + item.own->x;
        }
    }
    out[t] = item.far ? item.made->y : item.own->y;
}

/// A pointer or none.
kernel void pu_absent(device uint *out [[buffer(0)]],
                      device uint *in [[buffer(1)]],
                      uint t [[thread_position_in_grid]]) {
    uint own[2] = {in[t] + 23, in[t] + 29};
    View v;
    v.kind = in[t] & 2;
    v.own = nullptr;
    if (in[t] & 1) {
        if (v.kind == 0) {
            v.own = own;
        } else {
            v.made = in + 24;
        }
    }
    bool none = v.kind == 0 ? v.own == nullptr : v.made == nullptr;
    out[t] = none ? 3 : read(v, (in[t] >> 2) & 1);
}
