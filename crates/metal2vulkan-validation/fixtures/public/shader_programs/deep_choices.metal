// Owned fixture: choices and types deeper than most programs have them. A kernel moves the address
// of a texture in an argument buffer on 70 times, each time or not as a word says, and reads the
// texture it comes to; a fragment function indexes an array of two interpolants that lies in ten
// structs, one within the other.
// Written for this repository; no third-party source. No loop.
#include <metal_stdlib>
using namespace metal;

struct Slot {
    texture2d<uint, access::read> texture;
};

#define STEP(k) \
    if (moves[k] != 0u) { \
        atomic_fetch_add_explicit(&out[1], k + 1u, memory_order_relaxed); \
        slot += 1; \
    }
#define STEPS10(k) \
    STEP(k) STEP(k + 1u) STEP(k + 2u) STEP(k + 3u) STEP(k + 4u) STEP(k + 5u) STEP(k + 6u) \
        STEP(k + 7u) STEP(k + 8u) STEP(k + 9u)
#define STEPS70 \
    STEPS10(0u) STEPS10(10u) STEPS10(20u) STEPS10(30u) STEPS10(40u) STEPS10(50u) STEPS10(60u)

// `moves` holds 70 words, at most three of them not 0.
kernel void dc_moved_on(constant Slot *slots [[buffer(0)]], constant uint *moves [[buffer(1)]],
                        device atomic_uint *out [[buffer(2)]]) {
    constant Slot *slot = slots;
    STEPS70
    atomic_store_explicit(&out[0], slot->texture.read(uint2(1, 0)).x, memory_order_relaxed);
}

// The same, and the texture is kept beside the first in thread memory before the read: `moves[70]`,
// 0 or 1, says which of the two is read.
kernel void dc_kept(constant Slot *slots [[buffer(0)]], constant uint *moves [[buffer(1)]],
                    device atomic_uint *out [[buffer(2)]]) {
    constant Slot *slot = slots;
    STEPS70
    Slot kept[2] = {slots[0], *slot};
    uint word = kept[moves[70] & 1u].texture.read(uint2(1, 0)).x;
    atomic_store_explicit(&out[0], word, memory_order_relaxed);
}

struct Varying {
    float4 position [[position]];
    float2 a;
    float2 b;
};

struct In {
    interpolant<float2, interpolation::perspective> a;
    interpolant<float2, interpolation::perspective> b;
};

// A triangle over a target of 4 by 4 pixels, its varyings each pixel's place in it.
vertex Varying dc_place(uint vid [[vertex_id]]) {
    float2 at = float2(vid == 1u ? 8.0f : 0.0f, vid == 2u ? 8.0f : 0.0f);
    Varying out;
    out.position = float4(at.x / 2.0f - 1.0f, 1.0f - at.y / 2.0f, 0.0f, 1.0f);
    out.a = at;
    out.b = at.yx + float2(32.0f, 64.0f);
    return out;
}

template <int N>
struct Held {
    Held<N - 1> inside;
    uint beside;
};

template <>
struct Held<0> {
    interpolant<float2, interpolation::perspective> of[2];
};

template <int N>
static thread Held<0> &innermost(thread Held<N> &held) {
    return innermost(held.inside);
}

template <>
thread Held<0> &innermost<0>(thread Held<0> &held) {
    return held;
}

// words[x mod 4] says which of the two is read.
fragment float4 dc_nested(In in [[stage_in]], float4 position [[position]],
                          constant uint *words [[buffer(0)]]) {
    Held<9> held = {{{{{{{{{{{in.a, in.b}}, 1u}, 2u}, 3u}, 4u}, 5u}, 6u}, 7u}, 8u}, 9u};
    uint word = words[uint(position.x) & 3u] & 1u;
    float2 read = innermost(held).of[word].interpolate_at_center();
    return float4(rint(read * 16.0f) / 16.0f, 0.0f, 1.0f);
}
