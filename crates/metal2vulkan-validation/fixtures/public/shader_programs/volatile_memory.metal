// metal-std: metal4.0
// Owned fixture: volatile structures, lists, pointers and bytes, in a thread's own memory, the
// threadgroup's and a buffer, each read and written where the source says. Thread t takes four
// words of the input (`words`) and writes four words from 4t on. Written for this repository; no
// third-party source.
#include <metal_stdlib>
using namespace metal;

static uint4 words(device const uint *in, uint t) {
    return uint4(in[t & 63], in[(t * 7 + 3) & 63], in[(t * 5 + 11) & 63], in[(t * 13 + 29) & 63]);
}

static void tell(device uint *out, uint t, uint a, uint b, uint c) {
    out[4 * t] = a;
    out[4 * t + 1] = b;
    out[4 * t + 2] = c;
    out[4 * t + 3] = t;
}

struct State {
    float turn[2][2];
    uint n[3];
    bool set;
    half3 small;
};

kernel void vm_structure(device uint *out [[buffer(0)]], device const uint *in [[buffer(1)]],
                         uint t [[thread_position_in_grid]]) {
    uint4 w = words(in, t);
    volatile State s;
    for (uint i = 0; i < 3; ++i) s.n[i] = i;
    s.turn[0][0] = 1;
    s.turn[0][1] = 2;
    s.turn[1][0] = 3;
    s.turn[1][1] = 4;
    s.n[w.x % 3] = w.y & 1023;
    s.turn[w.z & 1][w.w & 1] = float(w.x & 255);
    s.set = w.y & 1;
    s.small.y = 5;
    thread volatile State *q = &s;
    q->n[w.z % 3] += 7;
    tell(out, t, q->n[0] * 10000 + q->n[1] * 100 + q->n[2], uint(q->turn[0][0] + q->turn[0][1] * 256 + q->turn[1][0] * 4096),
         uint(q->turn[1][1]) * 100 + uint(q->small.y) * 10 + q->set);
}

kernel void vm_lists(device uint *out [[buffer(0)]], device const uint *in [[buffer(1)]],
                     threadgroup uint *shared [[threadgroup(0)]], uint t [[thread_index_in_threadgroup]]) {
    uint4 w = words(in, t);
    volatile uint own[6];
    for (uint i = 0; i < 6; ++i) own[i] = i * w.x;
    volatile thread uint *p = own;
    p[w.y % 6] = 1;
    *(volatile thread uchar *)own = 3;
    volatile threadgroup uint *mine = shared + 4 * t;
    for (uint i = 0; i < 4; ++i) mine[i] = own[i + 1];
    mine[w.z & 3] = mine[w.w & 3] + 1;
    uint s = 0;
    for (uint i = 0; i < 6; ++i) s = s * 31 + p[i];
    uint r = 0;
    for (uint i = 0; i < 4; ++i) r = r * 31 + mine[i];
    tell(out, t, s, r, own[w.y % 6]);
}

struct Leads {
    device uint *volatile far;
    thread uint *volatile own;
};

kernel void vm_pointers(device uint *out [[buffer(0)]], device const uint *in [[buffer(1)]],
                        uint t [[thread_position_in_grid]]) {
    uint4 w = words(in, t);
    uint a = w.x, b = w.y;
    Leads leads;
    leads.far = out + 4 * t;
    leads.own = &a;
    volatile device uint *place = leads.far;
    place[0] = *leads.own;
    place[1] = place[0] + 1;
    if (w.z & 1) leads.own = &b;
    *leads.own += 5;
    device uint *volatile list[2] = {leads.far + 2, leads.far + 3};
    list[w.w & 1][0] = a ^ b;
    list[~w.w & 1][0] = a + b;
}
