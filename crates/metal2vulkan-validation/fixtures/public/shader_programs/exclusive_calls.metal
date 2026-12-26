// Owned fixture: kernels whose functions are called from the arms of a few switches, of which a
// thread takes one each, so that a body with every call's function copied into it is hundreds of
// times what a thread runs of it. Read by the conformance suite's `shader_programs` family.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

#define KEPT static __attribute__((noinline))

// One word of a table's image `image` of 8 by 8, mixed from the four around (u, v).
KEPT uint xc_texel(device const uint *table, uint image, uint u, uint v) {
    const uint x = u >> 5, y = v >> 5, fx = u & 31u, fy = v & 31u;
    const uint at = (image & 7u) * 64u;
    const uint a = table[at + (y & 7u) * 8u + (x & 7u)];
    const uint b = table[at + (y & 7u) * 8u + ((x + 1u) & 7u)];
    const uint c = table[at + ((y + 1u) & 7u) * 8u + (x & 7u)];
    const uint d = table[at + ((y + 1u) & 7u) * 8u + ((x + 1u) & 7u)];
    return ((a >> 10) * (32u - fx) + (b >> 10) * fx) * (32u - fy) +
           ((c >> 10) * (32u - fx) + (d >> 10) * fx) * fy;
}

// Three words between the steps of a table's band, the first step past `k`.
KEPT uint3 xc_band(device const uint *table, uint band, uint k) {
    uint3 low = uint3(band, k, band ^ k);
    for (uint i = 0; i < 4u; i++) {
        const uint3 high = uint3(table[i * 3u], table[i * 3u + 1u], table[i * 3u + band % 5u]);
        if ((k & 255u) < (high.x & 255u)) {
            return low * (k & 15u) + high;
        }
        low = high ^ low.yzx;
    }
    return low;
}

// A colour turned by `turn`, by which of its words is the largest.
KEPT uint3 xc_turn(uint3 c, uint turn) {
    const uint most = max(c.x, max(c.y, c.z)), least = min(c.x, min(c.y, c.z));
    const uint range = most - least;
    if (range == 0u) {
        return c;
    }
    const uint side = most == c.x ? c.y - c.z : most == c.y ? 2u * range + c.z - c.x : c.x - c.y;
    const uint to = (side + turn) % 6u, rise = least + (side ^ turn) % range;
    switch (to) {
    case 0: return uint3(most, rise, least);
    case 1: return uint3(rise, most, least);
    case 2: return uint3(least, most, rise);
    case 3: return uint3(least, rise, most);
    case 4: return uint3(rise, least, most);
    default: return uint3(most, least, rise);
    }
}

#define TEXEL3(n) uint3(xc_texel(table, n, u, v), xc_texel(table, n + 1u, u, v), xc_texel(table, n + 2u, v, u))

// A switch whose arms call the functions above: one after another, one's answer given to the next,
// behind a test, and with an early return.
#define PATTERNS(n)                                                                                \
    case n: return xc_turn(TEXEL3(n), n * 7u);                                                     \
    case n + 1u: return xc_band(table, n, xc_texel(table, n, u, v));                               \
    case n + 2u: {                                                                                 \
        const uint3 a = TEXEL3(n);                                                                 \
        return a * 3u + (((a.x & 1u) != 0u) ? xc_turn(a, v) : xc_band(table, n, a.y));             \
    }                                                                                              \
    case n + 3u: {                                                                                 \
        if (xc_texel(table, n, v, u) & 4u) {                                                       \
            *seen += n;                                                                            \
            return uint3(u, v, n);                                                                 \
        }                                                                                          \
        return xc_turn(xc_band(table, n + 1u, u), n) ^ TEXEL3(n + 1u);                             \
    }

KEPT uint3 xc_pattern(device const uint *table, uint kind, uint u, uint v, thread uint *seen) {
    switch (kind & 15u) {
        PATTERNS(0u)
        PATTERNS(4u)
        PATTERNS(8u)
        PATTERNS(12u)
    }
    return uint3(0u);
}

#define PATTERN(k) xc_pattern(table, table[512u + ((kind * 5u + (k)) & 63u)], u, v, seen)

// In a loop, with a value kept over each call.
#define LOOP(n)                                                                                    \
    {                                                                                              \
        uint3 sum = uint3(u, v, n);                                                                \
        for (uint i = 0; i < (v & 3u); i++) {                                                      \
            sum = sum.zxy * 5u + (PATTERN(i) ^ sum);                                               \
        }                                                                                          \
        return uint4(sum, *seen);                                                                  \
    }
// In a row, the last call behind a test.
#define ROW(n)                                                                                     \
    {                                                                                              \
        uint3 sum = PATTERN(9u) + uint3(u, v, n);                                                  \
        sum = sum.zxy * 5u + (PATTERN(sum.x & 7u) ^ sum);                                          \
        if (v & 1u) {                                                                              \
            sum += PATTERN(sum.y & 3u).yzx;                                                        \
        }                                                                                          \
        return uint4(sum, *seen);                                                                  \
    }

// A switch over the one above: with five of its answers live at once, in a loop or in a row, behind
// tests of unequal depth, and into a word of its own.
#define SURFACES(n, SECOND)                                                                        \
    case n: {                                                                                      \
        const uint3 a = PATTERN(0u), b = PATTERN(1u), c = PATTERN(2u), d = PATTERN(3u);            \
        const uint3 e = PATTERN(8u);                                                               \
        return uint4(a * b.yzx + c, d.x ^ e.y) + u * n;                                            \
    }                                                                                              \
    case n + 1u: SECOND(n)                                                                         \
    case n + 2u: {                                                                                 \
        const uint3 a = PATTERN(4u);                                                               \
        if (a.x & 1u) {                                                                            \
            if (a.y & 1u) {                                                                        \
                const uint3 b = PATTERN(5u);                                                       \
                return uint4(b - a, b.x);                                                          \
            }                                                                                      \
            *seen ^= a.z;                                                                          \
            return uint4(a, PATTERN(6u).y);                                                        \
        }                                                                                          \
        return uint4(a.zyx, u ^ v);                                                                \
    }                                                                                              \
    case n + 3u: {                                                                                 \
        uint own = kind;                                                                           \
        const uint3 a = xc_pattern(table, kind + n, v, u, &own), b = PATTERN(7u);                  \
        return uint4(a ^ b, own);                                                                  \
    }

#define SURFACE(name, SECOND)                                                                      \
    KEPT uint4 name(device const uint *table, uint kind, uint u, uint v, thread uint *seen) {      \
        switch (kind & 15u) {                                                                      \
            SURFACES(0u, LOOP)                                                                     \
            SURFACES(4u, SECOND)                                                                   \
            SURFACES(8u, SECOND)                                                                   \
            SURFACES(12u, SECOND)                                                                  \
        }                                                                                          \
        return uint4(kind);                                                                        \
    }
SURFACE(xc_surface, ROW)
SURFACE(xc_looped, LOOP)

// Each thread's own surface, and the one its answer names.
kernel void xc_one_after_another(device const uint *table [[buffer(0)]],
                                 device uint4 *out [[buffer(1)]],
                                 uint id [[thread_position_in_grid]]) {
    uint seen = id;
    const uint4 a = xc_surface(table, id, id * 37u, id * 101u + 9u, &seen);
    const uint4 b = xc_surface(table, a.x ^ id, a.y & 1023u, a.z & 1023u, &seen);
    out[id] = a * 3u + b + seen;
}

// A walk over surfaces until one's answer ends it, each step from the last one's.
#define WALK(name, surface)                                                                        \
    kernel void name(device const uint *table [[buffer(0)]], device uint4 *out [[buffer(1)]],      \
                     uint id [[thread_position_in_grid]]) {                                        \
        uint seen = 0u;                                                                            \
        uint4 at = uint4(id, id * 77u, id * 13u + 5u, 1u), sum = uint4(0u);                        \
        for (uint step = 0; step < 5u; step++) {                                                   \
            const uint4 next = surface(table, at.x, at.y & 2047u, at.z & 2047u, &seen);            \
            sum += next ^ (at + step);                                                             \
            if ((next.w & 7u) == 5u) {                                                             \
                break;                                                                             \
            }                                                                                      \
            at = next + uint4(step, 1u, at.x, 0u);                                                 \
        }                                                                                          \
        out[id] = sum + seen;                                                                      \
    }
WALK(xc_in_a_loop, xc_surface)
// Its surfaces call from four loops, each of which keeps a body of what it calls.
WALK(xc_in_four_loops, xc_looped)
