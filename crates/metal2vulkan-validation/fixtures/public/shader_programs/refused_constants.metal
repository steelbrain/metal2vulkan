// Owned fixture: program-scope constants worked out from function constants in ways Metal refuses at
// the making of each function that reads one ("cannot have global constructors"). Read by the
// conformance suite's `refused_constants` family. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

constant float x [[function_constant(0)]];
constant uint n [[function_constant(1)]];
constant bool on [[function_constant(2)]];

// A constant and a kernel that reads it at an index of the shader's.
#define READ(NAME, VALUE)                                                                          \
    kernel void rc_##NAME(device uint *out [[buffer(0)]], constant uint &i [[buffer(1)]]) {        \
        out[0] = VALUE;                                                                            \
    }

struct Held {
    uint words[4];
    float2 at;
};

constant Held first = {{n, 2, 3, 4}, {0.5, 1.5}};
constant Held second = {{5, 6, n + 7, 8}, {2.5, 3.5}};

constant Held copied = first;
READ(copied, copied.words[i & 3])

constant Held chosen = on ? first : second;
READ(chosen, chosen.words[i & 3])

constant uint one_worked_out[2] = {clamp(n, 1u, 8u), 1};
READ(one_worked_out, one_worked_out[i & 1])

constant float sine = sin(x);
READ(sine, as_type<uint>(sine))

struct Table {
    uint words[8];
};

static Table made(uint x) {
    Table table;
    for (uint i = 0; i < 8; i++) {
        x = x * 1664525 + 1013904223;
        table.words[i] = x;
    }
    return table;
}

constant Table by_a_loop = made(n);
READ(by_a_loop, by_a_loop.words[i & 7])

// Reads of more than one member at once.
struct Record {
    float a;
    uint b;
    half c;
    ushort d;
    uchar e[4];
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
    return r;
}

constant Record record = recorded(x, n);

constant ulong two_words = *(constant ulong *)&record;
READ(two_words, uint(two_words >> 32))

constant uint four_bytes = *(constant uint *)&record.e;
READ(four_bytes, four_bytes)

constant uint a_half_and_a_short = *(constant uint *)&record.c;
READ(a_half_and_a_short, a_half_and_a_short)

struct Bytes {
    uchar of[4];
};

constant Bytes bytes_of_a_word = *(constant Bytes *)&record.b;
READ(bytes_of_a_word, bytes_of_a_word.of[i & 3])

// A call on one way alone: made where the constants take the other.
constant float by_a_way = x < 0.25f ? sin(x) : 2.0f;
READ(by_a_way, as_type<uint>(by_a_way))

// None of them, and one of the source's that Metal works out: these are made.
constant uint twice = n * 2;
READ(twice, i + twice)
READ(none, i + n)
