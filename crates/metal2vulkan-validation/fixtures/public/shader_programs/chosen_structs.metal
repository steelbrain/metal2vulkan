// Owned fixture: functions that return one of several structures of textures, samplers and pointers,
// which the compiler makes a choice between whole structures: by a switch, a test and a texture's size,
// nested in an array, and beside an array of textures. Written for this repository; no third-party
// source.
#include <metal_stdlib>
using namespace metal;

struct Sampled {
    texture2d<float> from;
    sampler by;
};

struct Deep {
    depth2d<float> from;
    sampler by;
    float bias;
};

struct Pair {
    Sampled of[2];
    uint weight;
};

struct Listed {
    array<texture2d<float>, 3> from;
    sampler by;
};

struct Into {
    texture2d<float, access::write> to;
    float value;
};

struct Pointers {
    device float *to;
    constant uint *from;
    uint count;
};

template <typename T> static T picked(T a, T b, bool first) {
    if (first) return a;
    return b;
}

static Sampled by_place(Sampled a, Sampled b, Sampled c, uint at) {
    switch (at % 3) {
        case 0: return a;
        case 1: return b;
        default: return c;
    }
}

static Sampled wider(Sampled a, Sampled b) { return a.from.get_width() > b.from.get_width() ? a : b; }

// The second channel, past the right edge, where the samplers differ.
static float taken(Sampled s) { return s.from.sample(s.by, float2(1.125f, 0.375f), level(0)).y; }

#define BOUND texture2d<float> a [[texture(0)]], texture2d<float> b [[texture(1)]], sampler clamped [[sampler(0)]], sampler repeated [[sampler(1)]], device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]

kernel void chosen_by_a_switch(BOUND) {
    out[i] = taken(by_place({a, clamped}, {b, repeated}, {a, repeated}, i));
}

kernel void chosen_by_their_width(BOUND) {
    Sampled first = i & 1 ? Sampled{a, repeated} : Sampled{b, clamped};
    out[i] = taken(wider(first, {b, repeated})) + taken(wider({b, clamped}, {a, clamped})) * 100.0f;
}

kernel void chosen_with_an_array_of_structures(BOUND) {
    Pair pair = picked<Pair>({{{a, clamped}, {b, repeated}}, 1000}, {{{b, clamped}, {a, repeated}}, 2000}, i & 1);
    out[i] = taken(pair.of[0]) + taken(pair.of[(i >> 1) & 1]) * 100.0f + pair.weight * 10.0f;
}

kernel void chosen_with_an_array_of_textures(BOUND) {
    Listed listed = picked<Listed>({{a, b, a}, clamped}, {{b, a, b}, repeated}, i & 1);
    out[i] = taken({listed.from[1], listed.by}) + taken({listed.from[i % 3], listed.by}) * 100.0f;
}

kernel void chosen_depths(depth2d<float> near [[texture(0)]], sampler clamped [[sampler(0)]], sampler repeated [[sampler(1)]],
                          device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    Deep deep = picked<Deep>({near, clamped, 1.0f}, {near, repeated, 2.0f}, i & 1);
    out[i] = deep.from.sample(deep.by, float2(1.25f, 0.5f), level(0)) + deep.bias;
}

// Each thread writes its own texel of one of the two textures.
kernel void chosen_textures_written(texture2d<float, access::write> even [[texture(0)]],
                                    texture2d<float, access::write> odd [[texture(1)]], uint i [[thread_position_in_grid]]) {
    Into into = picked<Into>({odd, 3.0f}, {even, 5.0f}, i & 1);
    into.to.write(float4(into.value + i), uint2(i % 4, i / 4));
}

kernel void chosen_pointers(device float *out [[buffer(0)]], device float *other [[buffer(1)]], constant uint *in [[buffer(2)]],
                            uint i [[thread_position_in_grid]]) {
    Pointers pointers = picked<Pointers>({out, in, 1}, {other, in + 8, 2}, i & 1);
    pointers.to[i] = pointers.from[i] * 10 + pointers.count;
}

// The bound structure, or a member of the table.
kernel void chosen_or_a_table_s(BOUND, constant Sampled *table [[buffer(1)]]) {
    out[i] = taken(picked<Sampled>({a, clamped}, table[i >> 2], i & 1)) +
             taken(picked<Sampled>(table[i >> 2], {b, repeated}, i & 2)) * 100.0f;
}
