// Owned fixture: a kernel whose functions are called from the arms of switches, of which a thread
// takes one each, with unions of the arm's own that both sides read and write. A union has the type
// of one member, so the other member's bytes can lie where that type has none: three behind a
// `char`, and the last word of a `uint4` held as a `uint3`. With every call's function copied into
// it, the body is hundreds of times what a thread runs of it. Read by the conformance suite's
// `shader_programs` family. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

#define KEPT static __attribute__((noinline))

struct Pair {
    char a;
    int b;
};

union Bytes {
    Pair pair;
    char raw[8];
};

union Words {
    uint3 three;
    uint4 four;
};

// One step of a walk over a table's words.
#define STEP(n)                                                                                    \
    x = (x ^ table[(x >> 7) & 511u]) * 0x9e3779b1u + n;                                            \
    x ^= x >> 15;

// Reads what its caller wrote and writes what its caller reads: every byte and every word.
KEPT uint xu_leaf(device const uint *table, thread Bytes &bytes, thread Words &words, uint x) {
    x += uint(uchar(bytes.raw[1])) + (uint(uchar(bytes.raw[2])) << 8) + (uint(uchar(bytes.raw[3])) << 16);
    x ^= words.four.w * 5u + words.four.x;
    STEP(1u) STEP(2u) STEP(3u) STEP(5u)
    if (x & 4u) {
        STEP(7u) STEP(11u)
        bytes.raw[2] = char(x >> 3);
    }
    bytes.raw[1] = char(x);
    bytes.raw[3] ^= char(x >> 9);
    bytes.raw[6] += char(x >> 5);
    words.four.w = x ^ words.four.y;
    words.four.y += x;
    return x;
}

// Two arms of a switch: each fills unions of its own, passes them on, and folds what comes back into
// its caller's.
#define FOLD(n)                                                                                    \
    x ^= uint(uchar(b.raw[1])) * 3u + uint(uchar(b.raw[2])) * 257u + uint(uchar(b.raw[3])) * 65537u; \
    bytes.raw[3] = char(x >> 11) ^ b.raw[6];                                                       \
    bytes.raw[2] += b.raw[1];                                                                      \
    words.four.w += w.four.w ^ n;                                                                  \
    words.four.x ^= w.four.y;                                                                      \
    return x;
#define ARMS(next, n)                                                                              \
    case n: {                                                                                      \
        Bytes b;                                                                                   \
        Words w;                                                                                   \
        b.pair.a = char(x);                                                                        \
        b.pair.b = int(x * 3u);                                                                    \
        b.raw[1] = char(x >> 8);                                                                   \
        b.raw[2] = bytes.raw[2];                                                                   \
        b.raw[3] = char(n);                                                                        \
        w.four = uint4(x, n, words.four.x, words.four.w);                                          \
        x = next(table, b, w, x + n);                                                              \
        FOLD(n)                                                                                    \
    }                                                                                              \
    case n + 1u: {                                                                                 \
        Bytes b;                                                                                   \
        Words w;                                                                                   \
        for (uint i = 0; i < 8u; i++) {                                                            \
            b.raw[i] = char(x >> (i * 3u));                                                        \
        }                                                                                          \
        w.four = words.four.wzyx;                                                                  \
        x ^= next(table, b, w, x);                                                                 \
        x = next(table, b, w, x ^ n);                                                              \
        FOLD(n)                                                                                    \
    }

#define LEVEL(name, next)                                                                          \
    KEPT uint name(device const uint *table, thread Bytes &bytes, thread Words &words, uint x) {   \
        switch ((x >> 4) & 15u) {                                                                  \
            ARMS(next, 0u)                                                                         \
            ARMS(next, 2u)                                                                         \
            ARMS(next, 4u)                                                                         \
            ARMS(next, 6u)                                                                         \
            ARMS(next, 8u)                                                                         \
            ARMS(next, 10u)                                                                        \
            ARMS(next, 12u)                                                                        \
        default:                                                                                   \
            bytes.raw[1] ^= char(x >> 2);                                                          \
            words.four.w ^= x;                                                                     \
            return x * 5u + 1u;                                                                    \
        }                                                                                          \
    }

LEVEL(xu_low, xu_leaf)
LEVEL(xu_high, xu_low)

kernel void xu_unions(device const uint *table [[buffer(0)]], device uint4 *out [[buffer(1)]],
                      uint id [[thread_position_in_grid]]) {
    Bytes bytes;
    Words words;
    for (uint i = 0; i < 8u; i++) {
        bytes.raw[i] = char(table[(id + i) & 511u]);
    }
    words.four = uint4(id, id * 7u, id ^ 0x55u, id * 0x10001u);
    uint x = xu_high(table, bytes, words, id * 0x9e3779b1u);
    x += xu_high(table, bytes, words, x);
    const uint low = uint(uchar(bytes.raw[0])) | uint(uchar(bytes.raw[1])) << 8 |
                     uint(uchar(bytes.raw[2])) << 16 | uint(uchar(bytes.raw[3])) << 24;
    out[id] = uint4(x, low, words.four.w, words.four.x ^ uint(uchar(bytes.raw[6])));
}
