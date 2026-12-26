// Owned fixture: a kernel whose thread may leave two dozen nested loops from the innermost one, to
// any of two hundred ends. Read by the suite's `counted_limits` family. Written for this
// repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// Eight ends of different work.
#define EIGHT(N)                                                                                   \
    case N + 0: out[own] = x * (N + 3u) + 1u; return;                                           \
    case N + 1: out[own] = popcount(x) + (N + 5u); return;                                      \
    case N + 2: out[own] = rotate(x, N + 7u) ^ (N + 7u); return;                                \
    case N + 3: out[own] = reverse_bits(x) - (N + 9u); return;                                  \
    case N + 4: out[own] = mulhi(x, N * 0x10001u + 11u); return;                                \
    case N + 5: out[own] = clz(x) * (N + 13u); return;                                          \
    case N + 6: out[own] = x / (N + 15u); return;                                               \
    case N + 7: out[own] = min(x, N * 0x20001u + 17u) | 1u; return;
#define FORTY(N) EIGHT(N) EIGHT(N + 8) EIGHT(N + 16) EIGHT(N + 24) EIGHT(N + 32)

// A loop of the rounds that the buffer states for its depth, each of which has another end, and six
// inside one another.
#define LOOP(D) for (uint at##D = 0; at##D < rounds[D]; at##D++, x = x * 5u + D, end = end * 3u + 1u)
#define SIX(A, B, C, D, E, F) LOOP(A) LOOP(B) LOOP(C) LOOP(D) LOOP(E) LOOP(F)

kernel void ll_left(device uint *out [[buffer(0)]], device const uint *ends [[buffer(1)]],
                    device const uint *rounds [[buffer(2)]],
                    uint own [[thread_position_in_grid]]) {
    uint x = own + 0x9e3779b9u;
    uint end = ends[own];
    SIX(0, 1, 2, 3, 4, 5)
    SIX(6, 7, 8, 9, 10, 11)
    SIX(12, 13, 14, 15, 16, 17)
    SIX(18, 19, 20, 21, 22, 23) {
        switch (end) {
            FORTY(0u) FORTY(40u) FORTY(80u) FORTY(120u) FORTY(160u)
        }
    }
    out[own] = x;
}
