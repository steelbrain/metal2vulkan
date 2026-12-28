// metal-std: metal4.0
//
// Structures walked by pointers to their bytes, or to the one kind of number they hold, from their
// start, from a member and backwards, at places the run picks, past the member each pointer starts
// at.
#include <metal_stdlib>
using namespace metal;

struct Chars {
    packed_char3 a[2];
    int3 b;
    ushort c[2];
    uint d;
};

struct Shorts {
    short a[3];
    ushort b;
    ushort2 c[2];
    ushort4 d;
};

struct Halves {
    half a[2];
    half2 b;
    packed_half3 c[2];
    half2 d;
};

struct Words {
    uint a[3];
    int b;
    uint2 c;
    int d[2];
};

struct Flags {
    bool a[3];
    uchar b[5];
    uint c;
};

struct Inner {
    packed_uchar4 a[2];
    uint b;
};

struct Outer {
    Inner a[3];
    float b;
};

struct Late {
    uint a;
    uchar b[2][3];
    ushort c;
    uint2 d;
};

// Each element of `of`, from place `at` on and round, by a pointer to `E`.
template <typename E, typename S>
static void put(thread S &of, uint at, uint by) {
    const uint count = sizeof(S) / sizeof(E);
    thread E *p = (thread E *)&of;
    for (uint k = 0; k < count; k++) {
        p[(at + k) % count] = E(k * by + 1);
    }
}

template <typename E, typename S>
static uint sum(thread const S &of, uint at) {
    const uint count = sizeof(S) / sizeof(E);
    thread const E *p = (thread const E *)&of;
    uint all = 7;
    for (uint k = 0; k < count; k++) {
        all = all * 31 + uint(p[(at + k) % count]);
    }
    return all;
}

kernel void chars(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
    Chars s;
    put<uchar>(s, in[i], 5 + i);
    device uint *o = out + i * 16;
    for (uint k = 0; k < 6; k++) {
        o[k] = uint(int(s.a[k / 3][k % 3]));
    }
    o[6] = s.b.x, o[7] = s.b.y, o[8] = s.b.z;
    o[9] = s.c[0], o[10] = s.c[1], o[11] = s.d;
    s = Chars{{packed_char3(1, 2, 3), packed_char3(4, 5, 6)}, int3(7, 8, 9), {10, 11}, 12 + i};
    thread uchar *p = (thread uchar *)&s;
    // Bytes of `a`, `b`, `c` and `d` that the run picks, one written and four read.
    p[in[8] + i] = 77;
    o[12] = p[in[9]], o[13] = p[in[10]], o[14] = p[in[11]];
    o[15] = as_type<uint>(s.b.x + s.b.y + s.b.z);
}

kernel void shorts(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
    Shorts s;
    put<ushort>(s, in[i], 300 + i);
    device uint *o = out + i * 11;
    o[0] = uint(int(s.a[0])), o[1] = uint(int(s.a[1])), o[2] = uint(int(s.a[2])), o[3] = s.b;
    o[4] = as_type<uint>(s.c[0]), o[5] = as_type<uint>(s.c[1]);
    o[6] = s.d.x, o[7] = s.d.y, o[8] = s.d.z, o[9] = s.d.w;
    o[10] = sum<ushort>(s, in[i + 1]);
}

kernel void halves(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
    Halves s;
    put<half>(s, in[i], 3 + i);
    device uint *o = out + i * 7;
    o[0] = uint(s.a[0]), o[1] = uint(s.a[1]), o[2] = as_type<uint>(s.b);
    o[3] = uint(s.c[0].x + s.c[0].z * 64), o[4] = uint(s.c[1].y);
    o[5] = as_type<uint>(s.d), o[6] = sum<half>(s, in[i + 1]);
}

kernel void words(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
    Words s;
    put<uint>(s, in[i], 100000007 + i);
    device uint *o = out + i * 9;
    o[0] = s.a[0], o[1] = s.a[1], o[2] = s.a[2], o[3] = uint(s.b);
    o[4] = s.c.x, o[5] = s.c.y, o[6] = s.d[0], o[7] = s.d[1];
    o[8] = sum<uint>(s, in[i + 1]);
}

kernel void flags(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
    Flags s = {{true, false, true}, {1, 2, 3, 4, 5}, 0x01020304 + i};
    thread uchar *p = (thread uchar *)&s;
    p[3 + in[i] % 9] = uchar(200 + i);
    device uint *o = out + i * 8;
    for (uint k = 0; k < 5; k++) {
        o[k] = s.b[k];
    }
    o[5] = s.c, o[6] = s.a[in[i] % 3], o[7] = p[in[8] + i % 8];
}

kernel void inner(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
    Outer s;
    put<uchar>(s, 0, 1);
    // One of the inner structures, by its bytes and past its end.
    thread uchar *p = (thread uchar *)&s.a[in[i] % 3];
    p[in[8] + i] = 250;
    p[in[9]] = uchar(240 + i);
    device uint *o = out + i * 11;
    for (uint k = 0; k < 3; k++) {
        o[k * 3] = as_type<uint>(uchar4(s.a[k].a[0]));
        o[k * 3 + 1] = as_type<uint>(uchar4(s.a[k].a[1]));
        o[k * 3 + 2] = s.a[k].b;
    }
    o[9] = as_type<uint>(s.b), o[10] = p[in[10]];
}

kernel void member(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
    Late s;
    put<uchar>(s, 0, 1);
    // From a row of `b` forwards, and from `d` backwards.
    thread uchar *row = &s.b[in[i] % 2][0];
    row[in[9] + i] = uchar(100 + i);
    thread uchar *back = (thread uchar *)&s.d;
    back[-int(in[8] + i)] = uchar(180 + i);
    device uint *o = out + i * 12;
    o[0] = s.a;
    for (uint k = 0; k < 6; k++) {
        o[k + 1] = s.b[k / 3][k % 3];
    }
    o[7] = s.c, o[8] = s.d.x, o[9] = s.d.y;
    o[10] = row[in[10] + i % 4], o[11] = back[-int(in[8] + i % 4)];
}

constant Chars TABLE[2] = {
    {{packed_char3(1, 2, 3), packed_char3(4, 5, 6)}, int3(0x0708090a, 11, 12), {0x0d0e, 15}, 16},
    {{packed_char3(-1, -2, -3), packed_char3(-4, -5, -6)}, int3(-7, -8, -9), {10, 11}, 0x0c0d0e0f},
};

kernel void table(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
    // Every byte that a member holds, of either structure.
    constant uchar *p = (constant uchar *)&TABLE[in[i] % 2];
    device uint *o = out + i * 6;
    for (uint k = 0; k < 3; k++) {
        o[k] = p[in[8 + k] % 6];
        o[k + 3] = p[16 + in[8 + k] % 12];
    }
}

kernel void shared(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
                   threadgroup Chars *all [[threadgroup(0)]], uint i [[thread_position_in_grid]]) {
    threadgroup uchar *p = (threadgroup uchar *)&all[i];
    for (uint k = 0; k < sizeof(Chars); k++) {
        p[(in[i] + k) % sizeof(Chars)] = uchar(k * 3 + i);
    }
    device uint *o = out + i * 9;
    o[0] = uint(int(all[i].a[in[i] % 2][in[i] % 3]));
    o[1] = all[i].b.x, o[2] = all[i].b.y, o[3] = all[i].b.z;
    o[4] = all[i].c[0], o[5] = all[i].c[1], o[6] = all[i].d;
    o[7] = p[in[9]], o[8] = p[in[10]];
}
