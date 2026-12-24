// Owned fixture: kernels whose few functions are called from many places, so that a body with every
// call's function copied into it is hundreds to thousands of times the program's length, though a
// thread runs few of the calls. Read by the conformance suite's `shader_programs` family.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

#define KEPT static __attribute__((noinline))
#define MIX(a, b) x = (x ^ (a)) * 0x01000193u; x ^= (x >> 15) + (b);
#define MIX4(a, b) MIX(a, b) MIX((a) + 1u, x) MIX((a) ^ 5u, (b) + 7u) MIX((a) * 3u, (b) ^ x)
#define MIX16(a, b) MIX4(a, b) MIX4((a) + 9u, b) MIX4(a, (b) + 11u) MIX4((a) ^ 13u, (b) ^ 17u)

// The function every other ends at. It answers early for one value in eight, loops up to three
// times over the words it was given, and changes them.
KEPT uint sf_leaf(uint x, thread uint *words, uint n) {
    if ((x & 7u) == 3u) {
        words[n & 3u] += 1u;
        return x ^ 0x5bd1e995u;
    }
    for (uint i = 0; i < (n & 3u); i++) {
        words[i] = (words[i] ^ x) * 31u;
        x += words[(i + 1u) & 3u];
    }
    MIX16(n, words[0])
    MIX16(n + 1u, words[1])
    words[n & 3u] += x;
    MIX16(n + 2u, words[2])
    MIX16(n + 3u, words[3])
    return x;
}

// A function that calls the one below it from ten places, one or two of which a call runs: with its
// caller's words or its own, in a loop with a value kept over each call, with one call's answer
// given to another, and with an early return.
#define LEVEL(name, below)                                                                         \
    KEPT uint name(uint x, thread uint *words, uint n) {                                           \
        uint own[4] = {x, n, x ^ n, x + n};                                                        \
        uint live = x * 3u + n;                                                                    \
        switch ((x >> 3) & 7u) {                                                                   \
        case 0:                                                                                    \
            x = below(x + 1u, words, n) * 5u;                                                      \
            break;                                                                                 \
        case 1:                                                                                    \
            x = below(x, own, n + 1u);                                                             \
            x ^= own[n & 3u];                                                                      \
            break;                                                                                 \
        case 2:                                                                                    \
            for (uint i = 0; i < (n & 1u) + 1u; i++) {                                             \
                x += below(x + i, own, n + i) ^ live;                                              \
                live = (live << 5) + x;                                                            \
            }                                                                                      \
            break;                                                                                 \
        case 3:                                                                                    \
            return below(x ^ live, words, n) + live;                                               \
        case 4:                                                                                    \
            x = below(x, own, n);                                                                  \
            x = below(x | 1u, words, live & 3u) - own[1];                                          \
            break;                                                                                 \
        case 5:                                                                                    \
            if (live & 4u) {                                                                       \
                x = below(live, words, 2u);                                                        \
                words[2] ^= x;                                                                     \
            } else {                                                                               \
                x = below(live + 2u, own, 3u);                                                     \
                own[3] -= x;                                                                       \
            }                                                                                      \
            break;                                                                                 \
        case 6:                                                                                    \
            x = below(x * 9u, own, x & 3u) + (live >> 3);                                          \
            break;                                                                                 \
        default:                                                                                   \
            live ^= below(live * 7u, words, n ^ 1u) >> 1;                                          \
            break;                                                                                 \
        }                                                                                          \
        words[(n + 1u) & 3u] ^= own[0] + own[3];                                                   \
        return x ^ live;                                                                           \
    }

LEVEL(sf_first, sf_leaf)
LEVEL(sf_second, sf_first)
LEVEL(sf_third, sf_second)
LEVEL(sf_fourth, sf_third)

// A kernel that calls `top` from a loop and from both ways of a branch, and stores its answer and
// the words the calls changed.
#define RUN(name, top)                                                                             \
    kernel void name(device const uint *in [[buffer(0)]], device uint *out [[buffer(1)]],          \
                     uint id [[thread_position_in_grid]]) {                                        \
        uint words[4] = {id, 1u, 2u, 3u};                                                          \
        uint x = in[id], sum = x;                                                                  \
        for (uint i = 0; i < 6u; i++) {                                                            \
            x = top(x + i, words, i);                                                              \
            sum += x ^ words[i & 3u];                                                              \
        }                                                                                          \
        if (sum & 1u) {                                                                            \
            sum ^= top(sum, words, 1u);                                                            \
        } else {                                                                                   \
            x = top(sum >> 1, words, 2u);                                                          \
            words[0] += x;                                                                         \
        }                                                                                          \
        out[id * 8u] = x;                                                                          \
        out[id * 8u + 1u] = sum;                                                                   \
        for (uint i = 0; i < 4u; i++) {                                                            \
            out[id * 8u + 2u + i] = words[i];                                                      \
        }                                                                                          \
    }

RUN(sf_one_level, sf_first)
RUN(sf_two_levels, sf_second)
RUN(sf_three_levels, sf_third)
RUN(sf_four_levels, sf_fourth)
