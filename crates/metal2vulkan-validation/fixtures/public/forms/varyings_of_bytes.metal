// What a vertex function and a mesh function hand a fragment function in 8 bits and as `bool`s, one
// to four lanes of each, flat, and `half`s that are read at the centroid and at each sample. Every
// number is its own, a vertex's by its index too, so that a flat one names its vertex. Texel
// `x + 4 * y` of a 4 by 4 block holds the lanes of one type.
#include <metal_stdlib>
using namespace metal;

#define LANES(T, NAME)                                                                  \
    T NAME##1 [[flat]];                                                                 \
    T##2 NAME##2 [[flat]];                                                              \
    T##3 NAME##3 [[flat]];                                                              \
    T##4 NAME##4 [[flat]];

// Ten numbers of a type, `FIRST` and up.
#define NUMBERS(T, OUT, NAME, FIRST)                                                    \
    OUT.NAME##1 = T(FIRST);                                                             \
    OUT.NAME##2 = T##2(int2(1, 2) + FIRST);                                             \
    OUT.NAME##3 = T##3(int3(3, 4, 5) + FIRST);                                          \
    OUT.NAME##4 = T##4(int4(6, 7, 8, 9) + FIRST);

// Ten truths, the low bits of `BITS`.
#define TRUTHS(OUT, NAME, BITS)                                                         \
    OUT.NAME##1 = BITS & 1;                                                             \
    OUT.NAME##2 = (BITS & uint2(2, 4)) != 0;                                            \
    OUT.NAME##3 = (BITS & uint3(8, 16, 32)) != 0;                                       \
    OUT.NAME##4 = (BITS & uint4(64, 128, 256, 512)) != 0;

struct Bytes {
    float4 position [[position]];
    LANES(char, small)
    LANES(uchar, large)
    LANES(bool, truth)
    half2 centroid2 [[centroid_perspective]];
    half4 centroid4 [[centroid_perspective]];
    half2 plain2 [[centroid_no_perspective]];
    half3 sample3 [[sample_no_perspective]];
};

// `in` holds the first `char`, the first `uchar` and the bits of the truths.
Bytes bytes_of(constant int *in, uint index) {
    Bytes out;
    out.position = float4(index == 1 ? 3 : -1, index == 2 ? 3 : -1, 0.5, 1);
    const int own = int(index) * 10;
    NUMBERS(char, out, small, in[0] + own)
    NUMBERS(uchar, out, large, in[1] + own)
    TRUTHS(out, truth, (uint(in[2]) ^ (index * 1023)))
    out.centroid2 = half2(0.5, 1.5);
    out.centroid4 = half4(2.5, 3.5, 4.5, 5.5);
    out.plain2 = half2(6.5, 7.5);
    out.sample3 = half3(8.5, 9.5, 10.5);
    return out;
}

vertex Bytes hands_bytes(constant int *in [[buffer(0)]], uint index [[vertex_id]]) {
    return bytes_of(in, index);
}

struct Primitive {
    LANES(char, below)
    LANES(uchar, above)
    LANES(bool, held)
};

using Meshed = metal::mesh<Bytes, Primitive, 3, 1, topology::triangle>;

[[mesh]] void meshes_bytes(Meshed out,
                           constant int *in [[buffer(0)]],
                           uint index [[thread_index_in_threadgroup]]) {
    out.set_vertex(index, bytes_of(in, index));
    out.set_index(index, index);
    if (index == 0) {
        Primitive own;
        NUMBERS(char, own, below, in[3])
        NUMBERS(uchar, own, above, in[4])
        TRUTHS(own, held, uint(in[5]))
        out.set_primitive(0, own);
        out.set_primitive_count(1);
    }
}

// The lanes of one type at texel x: a word a lane, the sign of a `char` kept.
#define TEXELS(NAME)                                                                    \
    {                                                                                   \
        if (x == 0) return uint4(int4(in.NAME##1, 0, 0, 1));                            \
        if (x == 1) return uint4(int4(int2(in.NAME##2), 0, 2));                         \
        if (x == 2) return uint4(int4(int3(in.NAME##3), 3));                            \
        return uint4(int4(in.NAME##4));                                                 \
    }

uint4 texel_of(Bytes in, uint x, uint y) {
    if (y == 0) TEXELS(small)
    if (y == 1) TEXELS(large)
    if (y == 2) TEXELS(truth)
    if (x == 0) return uint4(uint2(in.centroid2 * 2), uint2(in.plain2 * 2));
    if (x == 1) return uint4(in.centroid4 * 2);
    if (x == 2) return uint4(uint3(in.sample3 * 2), 3);
    return 0;
}

fragment uint4 shows_bytes(Bytes in [[stage_in]]) {
    const uint2 at = uint2(in.position.xy);
    return texel_of(in, at.x % 4, at.y);
}

fragment uint4 shows_primitive(Primitive in [[stage_in]], float4 position [[position]]) {
    const uint x = uint(position.x) % 4;
    const uint y = uint(position.y) % 4;
    if (y == 0) TEXELS(below)
    if (y == 1) TEXELS(above)
    if (y == 2) TEXELS(held)
    return 0;
}
