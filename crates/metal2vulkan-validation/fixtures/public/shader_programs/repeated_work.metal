// One long function applied several times in a row by each entry: over the size past which the
// translator writes the applications once, as a loop. What differs between them is the entry's name.
#include <metal_stdlib>
using namespace metal;

#define KEPT static __attribute__((noinline))

// The tag makes no two of a third's stretches the same code.
template <uint tag>
KEPT uint mixed(uint x, uint c) {
    x = (x ^ (tag * 0x9e3779b9u)) * 0x01000193u + c;
    x = (x ^ (x >> 15)) * (0x85ebca6bu + 2 * tag);
    x = (x ^ (x >> 13)) * 0xc2b2ae35u + tag;
    x = rotate(x, 7u) + (c ^ tag);
    x = (x ^ (x >> 16)) * 0x27d4eb2fu;
    x = rotate(x, 13u) * 5u + 0xe6546b64u + tag;
    x = (x ^ (x << 5)) - (c >> 3);
    x = (x ^ (x >> 9)) * 0x165667b1u;
    return x;
}

template <uint tag>
KEPT uint stretch(uint x, uint c) {
    x = mixed<4 * tag>(x, c);
    x = mixed<4 * tag + 1>(x, c);
    x = mixed<4 * tag + 2>(x, c);
    return mixed<4 * tag + 3>(x, c);
}

template <uint tag>
KEPT uint quarter(uint x, uint c) {
    x = stretch<4 * tag>(x, c);
    x = stretch<4 * tag + 1>(x, c);
    x = stretch<4 * tag + 2>(x, c);
    return stretch<4 * tag + 3>(x, c);
}

KEPT uint third(uint x, uint c) {
    x = quarter<0>(x, c);
    x = quarter<1>(x, c);
    x = quarter<2>(x, c);
    return quarter<3>(x, c);
}

// The work, and a word that hardly any thread stores: a branch no compiler removes.
KEPT uint body(uint x, uint c, device uint *seldom) {
    x = third(x, c);
    x = third(x ^ 0x5bd1e995u, c + 1);
    x = third(rotate(x, 3u), c * 3);
    if (x == 0x9e3779b9u) {
        *seldom = x;
    }
    return x;
}

// Constants in no progression, and each result read behind the last application.
kernel void rw_constants(device uint *out [[buffer(0)]], device uint *seldom [[buffer(2)]],
                         constant uint &seed [[buffer(1)]],
                         uint t [[thread_position_in_grid]]) {
    const uint x = seed + t;
    const uint a = body(x, 103, seldom), b = body(x, 214, seldom),
               c = body(x, 315, seldom), d = body(x, 192, seldom), e = body(x, 165, seldom);
    device uint *mine = out + 5 * t;
    mine[0] = a;
    mine[1] = b;
    mine[2] = c;
    mine[3] = d;
    mine[4] = e;
}

// Each application reads the one before's result.
kernel void rw_chained(device uint *out [[buffer(0)]], device uint *seldom [[buffer(2)]],
                         constant uint &seed [[buffer(1)]],
                       uint t [[thread_position_in_grid]]) {
    uint x = seed + t;
    x = body(x, 110, seldom);
    x = body(x, 120, seldom);
    x = body(x, 130, seldom);
    x = body(x, 140, seldom);
    x = body(x, 150, seldom);
    out[t] = x;
}

// The last one's result chooses the way behind them.
kernel void rw_switched(device uint *out [[buffer(0)]], device uint *seldom [[buffer(2)]],
                        constant uint &seed [[buffer(1)]], uint t [[thread_position_in_grid]]) {
    uint x = seed + t;
    x = body(x, 211, seldom);
    x = body(x, 107, seldom);
    x = body(x, 163, seldom);
    x = body(x, 149, seldom);
    x = body(x, 185, seldom);
    switch (x) {
    case 3: seldom[0] = 7; break;
    case 19: out[t] = 11; break;
    case 41: seldom[1] = x + t; break;
    case 77: out[t] = seldom[2]; break;
    default: out[t] = x + 1; break;
    }
}

// One lane of a vector each, stored as it is made.
kernel void rw_lanes(device uint *out [[buffer(0)]], device uint *seldom [[buffer(2)]],
                     constant uint4 *seeds [[buffer(1)]],
                     uint t [[thread_position_in_grid]]) {
    const uint4 x = seeds[0] + t, y = seeds[1] + t;
    device uint *mine = out + 5 * t;
    mine[0] = body(x.w, 101, seldom);
    mine[1] = body(x.y, 101, seldom);
    mine[2] = body(x.x, 101, seldom);
    mine[3] = body(x.z, 101, seldom);
    mine[4] = body(y.z, 101, seldom);
}

KEPT uint through_an_array(uint x, uint c, device uint *seldom) {
    uint held[8] = {x, c, 2, 3, 4, 5, 6, 7};
    held[x & 7] += body(x, c, seldom);
    held[(x >> 3) & 7] ^= x;
    uint sum = 0;
    for (uint i = 0; i < 8; i++) { sum = sum * 31 + held[i]; }
    return sum;
}

// A variable of its own in each, given its initial value again each time.
kernel void rw_arrays(device uint *out [[buffer(0)]], device uint *seldom [[buffer(2)]],
                         constant uint &seed [[buffer(1)]],
                      uint t [[thread_position_in_grid]]) {
    const uint x = seed + t;
    device uint *mine = out + 5 * t;
    mine[0] = through_an_array(x, 122, seldom);
    mine[1] = through_an_array(x, 107, seldom);
    mine[2] = through_an_array(x, 161, seldom);
    mine[3] = through_an_array(x, 148, seldom);
    mine[4] = through_an_array(x, 185, seldom);
}

KEPT void of_a_texel(texture2d<uint, access::read> from, uint2 at, device uint *into,
                     device uint *seldom) {
    const uint x = from.read(at).x;
    const uint y = body(x, 101, seldom);
    if (y & 1) { *into = y; } else { *into = ~y; }
}

// A texel and a word of its own each, at a stride, behind a branch.
kernel void rw_texels(device uint *out [[buffer(0)]], device uint *seldom [[buffer(2)]],
                      texture2d<uint, access::read> from [[texture(0)]],
                      uint t [[thread_position_in_grid]]) {
    device uint *mine = out + 5 * t;
    of_a_texel(from, uint2(t, 0), mine, seldom);
    of_a_texel(from, uint2(t, 1), mine + 1, seldom);
    of_a_texel(from, uint2(t, 2), mine + 2, seldom);
    of_a_texel(from, uint2(t, 3), mine + 3, seldom);
    of_a_texel(from, uint2(t, 4), mine + 4, seldom);
}

struct Placed {
    float4 at [[position]];
};

vertex Placed rw_vertex(uint v [[vertex_id]]) {
    return {float4(v == 1 ? 3.0 : -1.0, v == 2 ? 3.0 : -1.0, 0, 1)};
}

struct Four {
    uint4 a [[color(0)]];
    uint4 b [[color(1)]];
};

KEPT uint near_by(texture2d<uint> from, float2 at, int2 offset, device uint *seldom) {
    constexpr sampler nearest(filter::nearest, address::clamp_to_edge);
    return body(from.sample(nearest, at / 16.0f, offset).x, 105, seldom);
}

// A fragment function that reads a texel at an offset of its own each.
fragment Four rw_offsets(Placed in [[stage_in]], texture2d<uint> from [[texture(0)]],
                        device uint *seldom [[buffer(0)]]) {
    const float2 at = in.at.xy;
    const uint a = near_by(from, at, int2(2, 1), seldom), b = near_by(from, at, int2(1, 0), seldom);
    const uint c = near_by(from, at, int2(0, 2), seldom), d = near_by(from, at, int2(-1, 1), seldom);
    const uint e = near_by(from, at, int2(3, -2), seldom);
    return {uint4(a, b, c, d), uint4(e, a ^ b, c + d, a - e)};
}
