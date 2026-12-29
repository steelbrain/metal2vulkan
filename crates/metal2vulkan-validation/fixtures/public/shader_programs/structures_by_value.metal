// metal-std: metal4.0
// Owned fixture: structures that functions take and hand back by value: lists, matrices, pointers,
// one structure in another, and one of 40 numbers. No such call stands in a loop.
// Thread t takes four words of the input (`words`) and writes four words from 4t on.
// Written for this repository; no third-party source.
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

#define PROGRAM(name)                                                                              \
    kernel void name(device uint *out [[buffer(0)]], device const uint *in [[buffer(1)]],          \
                     uint t [[thread_position_in_grid]])

struct Lists {
    uint one[4];
    uint two[3][2];
};

[[clang::noinline]] static Lists listed(uint4 w) {
    Lists lists;
    for (uint i = 0; i < 4; ++i) lists.one[i] = w[i];
    for (uint i = 0; i < 6; ++i) lists.two[i / 2][i & 1] = w[i & 3] >> i;
    return lists;
}

[[clang::noinline]] static Lists turned(Lists lists, uint by) {
    uint held = lists.one[by & 3];
    lists.one[by & 3] = lists.two[by % 3][by & 1];
    lists.two[by % 3][by & 1] = held;
    return lists;
}

static uint summed(Lists lists) {
    uint s = 0;
    for (uint one : lists.one) s = s * 31 + one;
    for (thread auto &row : lists.two) s = s * 31 + row[0] * 3 + row[1];
    return s;
}

PROGRAM(bv_lists) {
    uint4 w = words(in, t);
    Lists lists = listed(w);
    Lists other = turned(turned(lists, w.x), w.y);
    lists.one[0] += 1;
    tell(out, t, summed(lists), summed(other), other.one[w.z & 3]);
}

struct Turns {
    float3x3 turn;
    float2x4 wide;
    float3 move;
};

[[clang::noinline]] static Turns turns(uint4 w) {
    float4 f = float4(w & 15);
    return {float3x3(f.xyz, f.yzw, f.zwx), float2x4(f, f.wzyx), f.xyz + 1};
}

[[clang::noinline]] static Turns together(Turns a, Turns b) {
    a.turn = a.turn * b.turn;
    a.wide += b.wide;
    a.move = a.turn * b.move + a.move;
    return a;
}

PROGRAM(bv_matrices) {
    uint4 w = words(in, t);
    Turns a = turns(w), b = turns(w.yzwx);
    Turns c = together(a, b);
    float3 r = c.turn * float3(1, 2, 3);
    float4 q = c.wide * float2(1, 3);
    tell(out, t, uint(r.x + r.y * 3 + r.z * 5), uint(q.x + q.y * 3 + q.z * 5 + q.w * 7), uint(c.move.x + c.move.y + c.move.z));
}

struct Leads {
    device const uint *far;
    thread uint *own;
};

[[clang::noinline]] static Leads led(device const uint *in, thread uint *own, uint at) {
    return {in + (at & 31), own + (at >> 5 & 3)};
}

[[clang::noinline]] static Leads swapped(Leads a, Leads b) { return {b.far, a.own}; }

PROGRAM(bv_pointers) {
    uint4 w = words(in, t);
    uint own[4] = {w.x, w.y, w.z, w.w};
    Leads a = led(in, own, w.x), b = led(in, own, w.y);
    *a.own += 5;
    Leads c = swapped(a, b);
    *c.own ^= *c.far;
    tell(out, t, *a.own + *b.own * 3, c.far[w.z & 31], own[0] ^ own[1] * 3 ^ own[2] * 5 ^ own[3] * 7);
}

struct Deep {
    Lists lists;
    struct {
        ushort2 small;
        uchar flags[3];
        bool set;
    } inner;
    float4 lanes;
};

[[clang::noinline]] static Deep deepened(Deep deep, uint4 w) {
    deep.lists.two[w.x % 3][w.y & 1] = 77;
    deep.inner.small.y = ushort(w.z);
    deep.inner.flags[w.w % 3]++;
    deep.inner.set = !deep.inner.set;
    deep.lanes[w.x & 3] = 9;
    return deep;
}

PROGRAM(bv_deep) {
    uint4 w = words(in, t);
    Deep deep = {listed(w), {ushort2(w.xy), {1, 2, 3}, (w.x & 1) != 0}, float4(w & 255)};
    Deep next = deepened(deep, w);
    uint small = next.inner.small.x ^ uint(next.inner.small.y) << 16;
    uint flags = next.inner.flags[0] + next.inner.flags[1] * 10 + next.inner.flags[2] * 100 + next.inner.set * 1000 +
                 deep.inner.set * 2000;
    tell(out, t, summed(next.lists) ^ summed(deep.lists) * 3, small + flags,
         uint(dot(next.lanes, float4(1, 2, 3, 4)) + deep.lanes[w.x & 3]));
}

struct Forty {
    uint list[40];
};

[[clang::noinline]] static Forty forty(uint4 w) {
    Forty made;
    for (uint i = 0; i < 40; ++i) made.list[i] = w[i & 3] * (i + 1) + i;
    return made;
}

[[clang::noinline]] static Forty written(Forty made, uint at, uint word) {
    made.list[at % 40] = word;
    return made;
}

PROGRAM(bv_forty) {
    uint4 w = words(in, t);
    Forty made = forty(w);
    Forty next = written(written(made, w.x, 1), w.y, 2);
    uint s = 0, r = 0;
    for (uint i = 0; i < 40; ++i) {
        s = s * 31 + made.list[i];
        r = r * 31 + next.list[i];
    }
    tell(out, t, s, r, next.list[w.z % 40]);
}
