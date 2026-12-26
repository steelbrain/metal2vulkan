// Owned fixture: program-scope constants worked out from function constants and read as other types
// than they were written as, bit counts of a function constant, and wide lanes read as narrow ones.
// Read by the conformance suite's `words_and_slots` family. Written for this repository; no
// third-party source.
#include <metal_stdlib>
using namespace metal;

constant float x [[function_constant(0)]];
constant uint n [[function_constant(1)]];

struct Record {
    float a;
    uint b;
    half c;
    ushort d;
    uchar e[4];
    float2 f;
};

static Record recorded(float x, uint n) {
    Record r;
    r.a = x;
    r.b = n * 3u;
    r.c = 2.0h;
    r.d = ushort(n);
    r.e[0] = uchar(n);
    r.e[1] = 7;
    r.e[2] = uchar(n >> 8);
    r.e[3] = 9;
    r.f = float2(1.5f, 4.0f);
    return r;
}

constant Record record = recorded(x, n);
constant uint word_of_a = *(constant uint *)&record.a;
constant uint2 floats_as_words = *(constant uint2 *)&record.f;
constant ushort half_s_bits = *(constant ushort *)&record.c;
constant uchar one_byte = ((constant uchar *)&record)[5];
constant float b_as_float = *(constant float *)&record.b;

struct Pair {
    uint2 v;
    uint w[2];
};

static Pair paired(uint n) {
    Pair p;
    p.v = uint2(n, n + 1);
    p.w[0] = n > 3 ? 5 : 6;
    p.w[1] = n > 9 ? 1 : 2;
    return p;
}

constant Pair pair = paired(n);
constant ulong lanes_as_one = *(constant ulong *)&pair.v;

kernel void sb_read(device uint *out [[buffer(0)]], constant uint &i [[buffer(1)]]) {
    out[0] = word_of_a;
    out[1] = uint(lanes_as_one);
    out[2] = uint(lanes_as_one >> 32);
    out[3] = uint(lanes_as_one >> n % 64);
    out[4] = half_s_bits;
    out[5] = one_byte;
    out[6] = as_type<uint>(b_as_float);
    out[7] = record.e[i];
    out[8] = as_type<uint>(record.f[i & 1]);
    out[9] = pair.w[i & 1];
    out[10] = floats_as_words[i & 1];
    out[11] = pair.v[i & 1];
}

// The bits that are set, by a loop that clears the lowest, and the bytes in the other order.
kernel void sb_counted(device uint *out [[buffer(0)]]) {
    uint left = n;
    uint count = 0;
    while (left) {
        left &= left - 1;
        ++count;
    }
    out[0] = count;
    out[1] = popcount(n) + 256 * popcount(ushort(n));
    out[2] = reverse_bits(n);
    out[3] = ((n & 0xff) << 24) | ((n & 0xff00) << 8) | ((n >> 8) & 0xff00) | (n >> 24);
}

// Products and shifts of 64-bit lanes, each read as its halves and its quarters.
kernel void sb_lanes(device const ulong2 *from [[buffer(0)]], device uint4 *halves [[buffer(1)]],
                     device ushort4 *quarters [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    ulong2 product = from[i] * from[i + 1] + 7ul;
    halves[2 * i] = as_type<uint4>(product) + 1u;
    halves[2 * i + 1] = as_type<uint4>(long2(product) >> 3).wzyx * 3u;
    quarters[i] = as_type<ushort4>(product.x * 5) * ushort4(3);
}
