// metal-std: metal4.0
//
// A structure of numbers, a pointer and a texture, its bytes written and read by a pointer to them
// at places the run picks, and its members read after; and members written again, each time read by
// their bytes.
#include <metal_stdlib>
using namespace metal;

struct Pointed {
    uchar tag[5];
    ushort n;
    device uint *p;
    uint2 v;
    texture2d<float> t;
};

struct Picture {
    texture2d<float> t [[id(0)]];
};

kernel void beside(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
                   constant Picture &picture [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    device uint *o = out + i * 8;
    Pointed s = {{1, 2, 3, 4, 5}, ushort(600 + i), o, uint2(0x01020304, 0x05060708), picture.t};
    // Bytes of `tag` and `v` that the run picks, never one of the pointer or of the texture.
    thread uchar *p = (thread uchar *)&s;
    p[in[8] + i % 4] = uchar(100 + i);
    p[in[9] + i % 8] = uchar(200 + i);
    s.p[0] = s.v.x, s.p[1] = s.v.y, s.p[2] = s.n;
    s.p[3] = s.tag[in[i] % 5], s.p[4] = p[in[10] + i % 8];
    s.p[5] = uint(s.t.read(uint2(i % 4, 0)).x);
}

kernel void written_again(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],
                          constant Picture &picture [[buffer(2)]],
                          uint i [[thread_position_in_grid]]) {
    device uint *o = out + i * 8;
    Pointed s = {{1, 2, 3, 4, 5}, ushort(600 + i), o, uint2(0x01020304, 0x05060708), picture.t};
    thread const uchar *p = (thread const uchar *)&s;
    o[0] = p[in[9] + i % 8], o[1] = p[in[8] + 5 + i % 2];
    s.v.x = 0x11121314 + i, s.n = ushort(0x2122 + i);
    o[2] = p[in[9] + i % 4], o[3] = p[in[8] + 5 + i % 2];
    s.v = uint2(0x31323334, 0x41424344 + i), s.n = ushort(0x5152 + i);
    o[4] = p[in[9] + i % 8], o[5] = p[in[8] + 5 + i % 2];
    o[6] = s.v.x + s.v.y, o[7] = s.n + uint(s.t.read(uint2(i % 4, 0)).x);
}
