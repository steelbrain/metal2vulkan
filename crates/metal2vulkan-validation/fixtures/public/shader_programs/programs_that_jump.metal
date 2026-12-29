// metal-std: metal4.0
// Owned fixture: functions whose control flow is not nested: a `switch` into a loop, past its first
// test and into the loop inside it, a loop taken four steps a round, and the plain forms beside
// them, states, falls, early returns. (Metal has no `goto`.) Thread t takes four words of the input
// (`words`) and writes one word at 4t and what it counted at 4t + 1. Every way round a loop is
// counted, and no loop goes past 40.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

#define PROGRAM(name)                                                                              \
    kernel void name(device uint *out [[buffer(0)]], device const uint *in [[buffer(1)]],          \
                     uint t [[thread_position_in_grid]])

static uint4 words(device const uint *in, uint t) {
    return uint4(in[t & 63], in[(t * 7 + 3) & 63], in[(t * 5 + 11) & 63], in[(t * 13 + 29) & 63]);
}

static void tell(device uint *out, uint t, uint word, uint count) {
    out[4 * t] = word;
    out[4 * t + 1] = count;
    out[4 * t + 2] = word ^ count;
    out[4 * t + 3] = t;
}

PROGRAM(pj_into_a_loop) {
    uint4 w = words(in, t);
    uint n = w.x & 3, s = w.y, c = 0;
    switch (w.z & 1) {
    case 0:
        while (n < 12) {
            s = s * 3 + n;
            c += 1;
        case 1:
            s ^= s >> 5;
            n += 1 + (s & 1);
            c += 16;
        }
    }
    tell(out, t, s, c);
}

PROGRAM(pj_into_two_loops) {
    uint4 w = words(in, t);
    uint n = 0, s = w.w, seen = 0;
    switch (w.x % 5) {
    case 0:
        do {
            seen = seen * 4 + 1;
            s = s * 7 + 5;
            ++n;
        case 1:
            do {
                seen = seen * 4 + 2;
                s ^= s >> 7;
                ++n;
            case 2:
                s += w.y;
                if (s & 8) break;
            } while (n < 16 && (s & 3));
        case 3:
            seen = seen * 4 + 3;
            s = s * 5 + 1;
            ++n;
            if (s % 11 == 3) continue;
            s ^= n;
        } while (n < 20);
        break;
    default: s = ~s;
    }
    tell(out, t, s, seen);
}

PROGRAM(pj_out_of_loops) {
    uint4 w = words(in, t);
    uint s = w.x, n = 0;
    bool all = true;
    for (uint a = 0; a < 3 && all; ++a) {
        bool two = true;
        for (uint b = 0; b < 3 && two && all; ++b) {
            for (uint c = 0; c < 3; ++c) {
                s = s * 9 + a + 3 * b + 5 * c;
                ++n;
                if ((s >> 20 & 15) == (w.y & 15)) {
                    two = false;
                    break;
                }
                if ((s >> 24 & 31) == (w.z & 31)) {
                    all = false;
                    break;
                }
            }
            s ^= n;
        }
        s += 1000;
    }
    tell(out, t, s, n);
}

PROGRAM(pj_switch_into_a_loop) {
    uint4 w = words(in, t);
    uint n = w.x % 23, i = 0, s = w.y;
    if (n) {
        uint rounds = (n + 3) / 4;
        switch (n & 3) {
        case 0:
            do {
                s = s * 3 + w[i++ & 3];
            case 3:
                s = s * 5 + w[i++ & 3];
            case 2:
                s = s * 7 + w[i++ & 3];
            case 1:
                s = s * 11 + w[i++ & 3];
            } while (--rounds > 0);
        }
    }
    tell(out, t, s, i);
}

PROGRAM(pj_states) {
    uint4 w = words(in, t);
    uint state = w.x & 3, s = w.y & 255, n = 0;
    for (; n < 40; ++n) {
        switch (state) {
        case 0:
            state = 2;
            s += 1;
            continue;
        case 1:
            if (s % 11 == 5) {
                tell(out, t, s, n);
                return;
            }
            state = 3;
            break;
        case 2: state = w[n & 3] >> (n & 7) & 3; break;
        case 3:
            state = s & 1;
            s = s * 3 + 1;
            break;
        }
        s ^= n;
        if (s > 50000) break;
    }
    tell(out, t, s, 100 + n);
}

PROGRAM(pj_falls) {
    uint4 w = words(in, t);
    uint s = 0;
    for (uint i = 0; i < 4; ++i) {
        switch (w[i] % 7) {
        case 0: s += 1;
        case 1: s = s * 3 + 2; break;
        default: s ^= 0x10; // Falls into 5 from the middle.
        case 5: s = s * 5 + 3;
        case 2:
            if (s & 1) break;
            s += 7;
        case 6: s <<= 1;
        }
    }
    tell(out, t, s, 4);
}

[[clang::noinline]] static uint leaves(uint4 w, thread uint &n) {
    for (uint i = 0; i < 6; ++i) {
        uint k = w[i & 3] >> i;
        bool cut = false;
        switch (k & 7) {
        case 1: return 10 + i;
        case 2:
            for (uint j = 0; j < 5; ++j) {
                ++n;
                if ((k >> j & 3) == 3) return 100 + j;
                if ((cut = (k >> j & 7) == 4)) break;
            }
            break;
        case 3:
            do {
                ++n;
                if (n > 30) return 200;
                k >>= 1;
                if (k & 1) continue;
                n += 2;
            } while (k > 8);
            return 300 + n;
        default: n += 1;
        }
        n += cut ? 5 : 8;
    }
    return 400;
}

PROGRAM(pj_leaves) {
    uint n = 0;
    uint s = leaves(words(in, t), n);
    s = s * 1000 + leaves(words(in, t + 32), n);
    tell(out, t, s, n);
}

static bool counted(bool answer, thread uint &n, uint by) {
    n += by;
    return answer;
}

PROGRAM(pj_asked_in_turn) {
    uint4 w = words(in, t);
    uint n = 0, s = 0;
    if (counted(w.x & 1, n, 1) && (counted(w.y & 1, n, 2) || counted(w.z & 1, n, 4)))
        s = 1;
    else if (counted(w.w & 1, n, 8) || (counted(w.y & 2, n, 16) && !counted(w.z & 2, n, 32)))
        s = 2;
    else if (!(counted(w.x & 2, n, 64) || counted(w.w & 2, n, 128)))
        s = 3;
    s = counted(w.x & 4, n, 256) ? counted(w.y & 4, n, 512) ? s + 10 : s + 20
                                 : counted(w.z & 4, n, 1024) ? s + 30
                                                             : s + 40;
    tell(out, t, s, n);
}

PROGRAM(pj_two_counts) {
    uint4 w = words(in, t);
    uint s = 0, n = 0;
    for (uint i = w.x & 7, j = 20 - (w.y & 7); i < j; i += 1 + (s & 1), j -= (w.z >> i & 1)) {
        s = s * 3 + i * j;
        ++n;
    }
    for (int i = int(w.w & 7); i >= -3; i -= 2) s += uint(i * i);
    tell(out, t, s, n);
}
