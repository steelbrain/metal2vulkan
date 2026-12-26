// metal-optimize: off
// Owned fixture: a struct of numbers passed by value and returned 40 times over, each time stored to
// memory whole and loaded back whole: 80 whole accesses and more, of six numbers each.
// - `sm_often`: eight threads, eight words of slot 0 each.
// Compiled without optimization, so that every move stays.
// Written for this repository; no third-party source.
// Loop-free.
#include <metal_stdlib>
using namespace metal;

struct Moved {
    uint a;
    ushort b;
    uint4 v;
    uint pair[2];
    ulong w;
};

static Moved turned(Moved m, uint k) {
    m.a = m.a * 5 + k;
    m.b = ushort(m.b + m.a);
    m.v = m.v.yzwx + uint4(m.b, m.a, k, 1);
    m.pair[k & 1] ^= m.v.x;
    m.w += (ulong(m.v.y) << 20) | m.pair[0];
    return m;
}

#define FIVE(k)                                                                                    \
    m = turned(m, k);                                                                              \
    m = turned(m, k + 1);                                                                          \
    m = turned(m, k + 2);                                                                          \
    m = turned(m, k + 3);                                                                          \
    m = turned(m, k + 4);

kernel void sm_often(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    Moved m;
    m.a = i;
    m.b = ushort(3 * i);
    m.v = uint4(i, 1, 2, 3);
    m.pair[0] = 7;
    m.pair[1] = i + 9;
    m.w = i;
    FIVE(0)
    FIVE(5)
    FIVE(10)
    FIVE(15)
    FIVE(20)
    FIVE(25)
    FIVE(30)
    FIVE(35)
    device uint *o = out + 8 * i;
    o[0] = m.a;
    o[1] = m.b;
    o[2] = m.v.x;
    o[3] = m.v.w;
    o[4] = m.pair[0];
    o[5] = m.pair[1];
    o[6] = uint(m.w);
    o[7] = uint(m.w >> 32);
}
