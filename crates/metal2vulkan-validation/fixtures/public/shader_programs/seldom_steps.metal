// Owned fixture: a `switch` over a 64-bit word whose cases fit 32 bits, and a dozen steps of the same
// long code, each behind a gate that was read before the first of them.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

kernel void ss_switched(constant ulong *which [[buffer(0)]], device uint *out [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
    uint x = i + 3;
    switch (which[i]) {
    case 0ul:
        x = x * 5;
        out[8 + i] = x;
        break;
    case 7ul:
        x = popcount(x);
        out[8 + i] = x + 1;
        break;
    case 9ul:
        x = x ^ 0x55;
        out[8 + i] = x * 3;
        break;
    case 0xfffffffful:
        x = clz(x);
        out[8 + i] = x - 1;
        break;
    default:
        x = 9;
        break;
    }
    out[i] = x;
}

#define FOUR(M, N) M(N##0) M(N##1) M(N##2) M(N##3)
#define TWELVE(M) FOUR(M, 1) FOUR(M, 2) FOUR(M, 3)
#define GATE(N) bool open##N = gates[N] > i;
#define ROUND(A)                                                                                   \
    y = (y ^ (y << 13)) + of + A;                                                                  \
    z = (z ^ (z >> 7)) * (y | 1u);                                                                 \
    x += popcount(y) * z;
#define SIXTEEN(A)                                                                                 \
    FOUR(ROUND, A##0) FOUR(ROUND, A##1) FOUR(ROUND, A##2) FOUR(ROUND, A##3)
#define STEP(N)                                                                                    \
    if (open##N) {                                                                                 \
        rounds(x, y, z, 3);                                                                        \
        rounds(x, y, z, 100);                                                                      \
        rounds(x, y, z, 200);                                                                      \
        rounds(x, y, z, 300);                                                                      \
        out[i] = x;                                                                                \
    }

[[clang::noinline]] static void rounds(thread uint &x, thread uint &y, thread uint &z, uint of) {
    SIXTEEN(1) SIXTEEN(2) SIXTEEN(3) SIXTEEN(4)
}

// `gates` holds 34 words, of which step `N` reads its own.
kernel void ss_gated(constant uint *gates [[buffer(0)]], device uint *out [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
    TWELVE(GATE)
    uint x = i, y = i + 77, z = i * 5 + 1;
    TWELVE(STEP)
    out[i + 8] = x + y + z;
}
