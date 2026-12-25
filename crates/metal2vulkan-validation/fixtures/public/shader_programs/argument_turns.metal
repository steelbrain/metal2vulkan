// Owned fixture: a buffer and a texture that functions of every stage write, then read, through an
// argument buffer, through an argument buffer another one names, and at slots. Read by the
// conformance suite's `argument_turns` family. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

constant uint SIDE = 256;
constant uint ROUNDS = 64;

struct Held {
    device uint *words;
    texture2d<uint, access::write> into;
    texture2d<uint, access::sample> from;
};

struct Outer {
    constant Held *held;
};

// What a turn of number `turn` leaves in element `i`. The rounds make a writer late: a reader that
// did not wait for it meets the turn before.
static uint left_by(uint turn, uint i) {
    uint x = turn * 0x9e3779b1u ^ i;
    for (uint n = 0; n < ROUNDS; n++) {
        x = x * 1664525u + 1013904223u;
        x ^= x >> 13;
    }
    return x;
}

// The element a reader takes first is the one a writer writes last.
static uint reversed(uint2 at) {
    return SIDE * SIDE - 1 - (at.y * SIDE + at.x);
}

static uint2 place(uint i) {
    return uint2(i % SIDE, i / SIDE);
}

// The words and the texels a reader found as `turn` left them, and as the turn before did.
static void tell(device atomic_uint *counts, uint turn, uint i, uint word, uint texel) {
    uint now = left_by(turn, i), before = left_by(turn - 1, i);
    if (word == now) atomic_fetch_add_explicit(&counts[0], 1, memory_order_relaxed);
    if (word == before) atomic_fetch_add_explicit(&counts[1], 1, memory_order_relaxed);
    if (texel == now) atomic_fetch_add_explicit(&counts[2], 1, memory_order_relaxed);
    if (texel == before) atomic_fetch_add_explicit(&counts[3], 1, memory_order_relaxed);
}

kernel void at_write(constant Held &held [[buffer(0)]], constant uint &turn [[buffer(1)]],
                     uint2 at [[thread_position_in_grid]]) {
    uint i = at.y * SIDE + at.x, x = left_by(turn, i);
    held.words[i] = x;
    held.into.write(uint4(x), at);
}

kernel void at_write_nested(constant Outer &outer [[buffer(0)]], constant uint &turn [[buffer(1)]],
                            uint2 at [[thread_position_in_grid]]) {
    uint i = at.y * SIDE + at.x, x = left_by(turn, i);
    outer.held->words[i] = x;
    outer.held->into.write(uint4(x), at);
}

kernel void at_write_slots(device uint *words [[buffer(0)]], constant uint &turn [[buffer(1)]],
                           texture2d<uint, access::write> into [[texture(0)]],
                           uint2 at [[thread_position_in_grid]]) {
    uint i = at.y * SIDE + at.x, x = left_by(turn, i);
    words[i] = x;
    into.write(uint4(x), at);
}

kernel void at_read(constant Held &held [[buffer(0)]], constant uint &turn [[buffer(1)]],
                    device atomic_uint *counts [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
    uint i = reversed(at);
    tell(counts, turn, i, held.words[i], held.from.read(place(i)).x);
}

kernel void at_read_nested(constant Outer &outer [[buffer(0)]], constant uint &turn [[buffer(1)]],
                           device atomic_uint *counts [[buffer(2)]],
                           uint2 at [[thread_position_in_grid]]) {
    uint i = reversed(at);
    tell(counts, turn, i, outer.held->words[i], outer.held->from.read(place(i)).x);
}

kernel void at_read_slots(device const uint *words [[buffer(0)]], constant uint &turn [[buffer(1)]],
                          device atomic_uint *counts [[buffer(2)]],
                          texture2d<uint, access::sample> from [[texture(0)]],
                          uint2 at [[thread_position_in_grid]]) {
    uint i = reversed(at);
    tell(counts, turn, i, words[i], from.read(place(i)).x);
}

struct Covering {
    float4 position [[position]];
};

// A corner of the triangle over the whole target.
static float4 corner(uint id) {
    return float4(id == 1 ? 3.0f : -1.0f, id == 2 ? 3.0f : -1.0f, 0.0f, 1.0f);
}

vertex Covering at_cover(uint id [[vertex_id]]) {
    return {corner(id)};
}

// The triangle lies over the target where eight elements are as `turn` left them, else behind it.
vertex Covering at_cover_fresh(constant Held &held [[buffer(0)]], constant uint &turn [[buffer(1)]],
                               uint id [[vertex_id]]) {
    bool fresh = true;
    for (uint n = 0; n < 8; n++) {
        uint i = SIDE * SIDE - 1 - n * 8191 - id;
        uint x = left_by(turn, i);
        fresh = fresh && held.words[i] == x && held.from.read(place(i)).x == x;
    }
    float4 position = corner(id);
    return {fresh ? position : float4(position.xy, 2.0f, 1.0f)};
}

// The words and the texels, both through the argument buffer.
fragment void at_store(constant Held &held [[buffer(0)]], constant uint &turn [[buffer(1)]],
                       float4 position [[position]]) {
    uint2 at = uint2(position.xy);
    uint i = at.y * SIDE + at.x, x = left_by(turn, i);
    held.words[i] = x;
    held.into.write(uint4(x), at);
}

// The words through the argument buffer, and the texture as the pass's target.
fragment uint at_return(constant Held &held [[buffer(0)]], constant uint &turn [[buffer(1)]],
                        float4 position [[position]]) {
    uint2 at = uint2(position.xy);
    uint i = at.y * SIDE + at.x, x = left_by(turn, i);
    held.words[i] = x;
    return x;
}

fragment void at_tell(constant Held &held [[buffer(0)]], constant uint &turn [[buffer(1)]],
                      device atomic_uint *counts [[buffer(2)]], float4 position [[position]]) {
    uint i = reversed(uint2(position.xy));
    tell(counts, turn, i, held.words[i], held.from.read(place(i)).x);
}
