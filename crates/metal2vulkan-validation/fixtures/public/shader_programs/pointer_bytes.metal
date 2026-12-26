// metal-std: metal4.1
// metal-macos-min: 27.0
// Owned fixture: structs of a pointer of no named address space kept in thread memory, two of an
// array chosen by words, and the pointers' bytes read beside them. Written for this repository; no
// third-party source.
#include <metal_stdlib>
using namespace metal;

struct Held {
    const uint *at;
    uint n;
};

static bool alike(thread const Held &a, thread const Held &b) {
    thread const uchar *x = (thread const uchar *)&a;
    thread const uchar *y = (thread const uchar *)&b;
    bool same = true;
    for (uint k = 0; k < sizeof(a.at); k++) {
        same &= x[k] == y[k];
    }
    return same;
}

// Whether the bytes of two pointers are alike, and the word the first one points at.
kernel void pb_alike(device uint *out [[buffer(0)]], device const uint *in [[buffer(1)]],
                     constant uint2 *pick [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    uint own[2] = {t, t + 7};
    Held held[5] = {{in, 0}, {own + 1, 1}, {nullptr, 2}, {in, 3}, {own + 1, 4}};
    Held a = held[pick[t].x % 5];
    Held b = held[pick[t].y % 5];
    out[2 * t] = alike(a, b);
    out[2 * t + 1] = (a.at ? *a.at : 99) + 100 * b.n;
}

// The same of a table of pointers, whose bytes are read where the table keeps them.
kernel void pb_table(device uint *out [[buffer(0)]], device const uint *in [[buffer(1)]],
                     constant uint2 *pick [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    uint own[2] = {t, t + 7};
    const uint *table[5] = {in, own + 1, nullptr, in, own + 1};
    thread const uchar *bytes = (thread const uchar *)table;
    const uint2 at = pick[t] % 5;
    bool same = true;
    for (uint k = 0; k < sizeof(table[0]); k++) {
        same &= bytes[at.x * sizeof(table[0]) + k] == bytes[at.y * sizeof(table[0]) + k];
    }
    out[2 * t] = same;
    out[2 * t + 1] = table[at.x] ? *table[at.x] : 99;
}

union Word {
    thread const uint *at;
    ulong bits;
};

// The same of unions whose bytes held an integer before.
kernel void pb_union(device uint *out [[buffer(0)]], constant uint2 *pick [[buffer(2)]],
                     uint t [[thread_position_in_grid]]) {
    uint own[4] = {t, t + 7, t + 14, t + 21};
    Word words[3];
    words[pick[t].x % 3].bits = ~0ul;
    words[0].at = own + (t & 3);
    words[1].at = own + (t & 3);
    words[2].at = own + 1;
    out[2 * t] = words[pick[t].x % 3].bits == words[pick[t].y % 3].bits;
    out[2 * t + 1] = *words[t % 3].at;
}
