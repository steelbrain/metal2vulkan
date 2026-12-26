// Owned fixture: program-scope constants that functions, tables and conversions make of function
// constants, one of which has no value. Read by the conformance suite's `quiet_words` family.
// Written for this repository.
#include <metal_stdlib>
using namespace metal;

constant int kind [[function_constant(0)]];
constant float scale [[function_constant(1)]];
constant bool on [[function_constant(2)]];
constant int left [[function_constant(3)]];
constant int3 along [[function_constant(4)]];

struct Pair {
    float2 a;
    int b;
};
struct Many {
    Pair p[2];
    float t[3];
    short s;
    uchar c[4];
};
struct Flags {
    uint a : 3;
    uint b : 13;
    uint c : 16;
};
struct Small {
    short a;
    short b;
    uchar c[4];
};

static int chosen(int k) {
    switch (k) {
        case 0: return 11;
        case 1: return 22;
        case 2: return 33;
        default: return 44;
    }
}
[[clang::noinline]] static float helped(int k, float s) {
    float r = float(k);
    if (s < 2.0f) r = r + s;
    return r * 2;
}
[[clang::noinline]] static Pair pair_of(int k, float s) {
    Pair p;
    p.a = float2(k, s);
    p.b = chosen(k);
    return p;
}
[[clang::noinline]] static int sum_of(Pair p) { return p.b + int(p.a.x); }
static Flags flags_of(int k) {
    Flags f;
    f.a = k;
    f.b = k * 100;
    f.c = 0xffff - k;
    return f;
}
static Small small_of(int k) {
    Small t;
    t.a = short(-k);
    t.b = 7;
    t.c[0] = uchar(k);
    t.c[1] = 2;
    t.c[2] = 3;
    t.c[3] = 4;
    return t;
}

constant int number = chosen(kind);
constant float help = helped(kind, scale);
constant Pair one = pair_of(kind, scale);
constant int sum = on ? sum_of(one) : kind;
constant bool less = scale < 3.5f;
constant int part = on ? int(scale) : kind;
constant uint bits = as_type<uint>(scale) ^ uint(kind);
constant uchar4 lanes = as_type<uchar4>(uint(kind) * 0x01020304u);
constant float table[4] = {scale, scale * 2, float(kind), 7};
constant int unset = is_function_constant_defined(left) ? left : 5;
constant bool has = is_function_constant_defined(left);
constant int3 turned = along.zyx * 3 + kind;
constant int last = along[kind & 1];
constant Many many = {{pair_of(kind, scale), {float2(1, scale), kind}},
                      {scale, 2, 3},
                      short(kind * 7),
                      {uchar(kind), 2, 3, uchar(kind + 4)}};
constant float2x2 grid = float2x2(float2(scale, 1), float2(2, float(kind)));
constant Flags flags = flags_of(kind);
constant Small small = small_of(kind);
constant float4 whole = float4(scale, kind, 2, 3);
constant float3 backwards = whole.zyx * 2;
constant packed_float3 tight = packed_float3(scale, kind, 9);

kernel void gc_gathered(device int *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    device int *o = out + 24 * i;
    o[0] = number;
    o[1] = as_type<int>(help);
    o[2] = as_type<int>(one.a[i & 1]);
    o[3] = one.b;
    o[4] = sum;
    o[5] = less ? 1 : 2;
    o[6] = part;
    o[7] = int(bits);
    o[8] = lanes[i & 3];
    o[9] = as_type<int>(table[i & 3]);
    o[10] = unset;
    o[11] = has;
    o[12] = turned[i % 3];
    o[13] = last;
    o[14] = as_type<int>(many.p[i & 1].a.y);
    o[15] = many.p[i & 1].b * 100 + many.s;
    o[16] = many.c[i & 3];
    o[17] = as_type<int>(many.t[i % 3]);
    o[18] = as_type<int>(grid[i & 1][(i >> 1) & 1]);
    o[19] = int(flags.a + flags.b * i + flags.c);
    o[20] = small.c[i & 3] * 1000 + small.a;
    o[21] = small.b;
    o[22] = as_type<int>(backwards[i % 3]);
    o[23] = as_type<int>(tight[i % 3]);
}
