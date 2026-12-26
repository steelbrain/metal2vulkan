// Owned fixture: the high halves of products of short integers, and structures of packed fields at
// offsets that are no multiple of a word. Read by the conformance suite's `quiet_words` family.
// Written for this repository.
#include <metal_stdlib>
using namespace metal;

kernel void op_high(device const uint *in [[buffer(0)]], device uint *out [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
    uint a = in[i], b = in[(i + 3) & 7];
    device uint *o = out + 8 * i;
    o[0] = as_type<uint>(mulhi(as_type<short2>(a), as_type<short2>(b)));
    o[1] = as_type<uint>(mulhi(as_type<ushort2>(a), as_type<ushort2>(b)));
    o[2] = as_type<uint>(mulhi(as_type<char4>(a), as_type<char4>(b)));
    o[3] = as_type<uint>(mulhi(as_type<uchar4>(a), as_type<uchar4>(b)));
    o[4] = as_type<uint>(madhi(as_type<short2>(a), as_type<short2>(b),
                                 as_type<short2>(a & 0x00ff00ff)));
    o[5] = as_type<uint>(madhi(as_type<uchar4>(a), as_type<uchar4>(b), as_type<uchar4>(a + b)));
    o[6] = uint(mulhi(short(a), short(b)));
    o[7] = uint(madhi(char(a), char(b), char(i)));
}

struct Tight {
    packed_long3 a;
    packed_ulong2 b;
    long4 c;
};

kernel void op_longs(device const Tight *in [[buffer(0)]], device Tight *out [[buffer(1)]],
                     device long2 *two [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    Tight t = in[i];
    two[i] = two[i].yx ^ long2(t.b);
    t.a = packed_long3(long3(t.a).zxy >> 3);
    t.b = t.b ^ packed_ulong2(ulong2(i, 7));
    t.c = t.c.wzyx ^ two[i].xyxy;
    out[i] = t;
}

// 28 bytes.
struct Odd {
    uchar head;
    bool flag;
    packed_ushort3 mid;
    packed_char3 low;
    uchar tail;
    packed_short3 h;
    short end;
    packed_short4 w;
};
// 38 bytes, so every other one starts between two words.
struct Sharp {
    short a;
    packed_short4 b;
    packed_uchar3 c;
    packed_char4 d;
    packed_uchar3 e;
    packed_half4 f;
    packed_bfloat2 g;
    ushort z[3];
};

kernel void op_odds(device const Odd *in [[buffer(0)]], device Odd *out [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
    Odd t = in[i];
    t.head += 3;
    t.flag = !t.flag;
    t.mid = packed_ushort3(ushort3(t.mid).yzx * 5);
    t.low = packed_char3(char3(t.low).zxy >> 1);
    t.tail ^= 0x5a;
    t.h = packed_short3(short3(t.h).zyx >> 3);
    t.end -= 70;
    t.w = packed_short4(short4(t.w).wxyz ^ 3);
    out[i] = t;
}

kernel void op_sharp(device const Sharp *in [[buffer(0)]], device Sharp *out [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
    Sharp t = in[i];
    out[i].a = t.a + 1;
    out[i].b = packed_short4(short4(t.b).wzyx);
    out[i].c = packed_uchar3(uchar3(t.c).zyx);
    out[i].d = packed_char4(char4(t.d) >> 2);
    out[i].e = packed_uchar3(uchar3(t.e) ^ 0x33);
    out[i].f = packed_half4(half4(t.f).wzyx + 1);
    out[i].g = packed_bfloat2(bfloat2(t.g).yx);
    out[i].z[i % 3] = t.z[(i + 1) % 3];
}

// Four threads a threadgroup.
kernel void op_shared(device const long2 *in [[buffer(0)]], device long2 *out [[buffer(1)]],
                      device bool *flags [[buffer(2)]], threadgroup long2 *held [[threadgroup(0)]],
                      uint i [[thread_position_in_grid]],
                      uint n [[thread_position_in_threadgroup]]) {
    threadgroup bool4 some[4];
    held[n] = in[i] * 3;
    some[n] = bool4(in[i] > 2, in[i].yx < 9);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[i] = held[(n + 1) & 3] - 1;
    flags[i] = any(some[(n + 2) & 3]) && some[n ^ 1].z;
}
