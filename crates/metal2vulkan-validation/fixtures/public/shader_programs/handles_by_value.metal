// metal-std: metal4.1
// metal-optimize: off
// Owned fixture: textures, samplers and pointers in structures that a library compiled without
// optimization passes by value, which MSL 4.1 does through a copy in the generic address space: made
// and returned by a function, copied, nested, chosen, taken from an argument buffer and from a table of
// the source; and a texture, a sampler and a buffer bound at program scope.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct Pack {
    texture2d<float> from;
    device float *to;
    uint count;
};

static Pack packed(texture2d<float> from, device float *to, uint count) {
    Pack pack;
    pack.from = from;
    pack.to = to;
    pack.count = count;
    return pack;
}

// Texel `at` of the 4 by 4 texture, or -1 past the count.
static float taken(Pack pack, uint at) {
    return at < pack.count ? pack.from.read(uint2(at % 4, at / 4)).x : -1.0f;
}

static void put(thread const Pack &pack, uint at, float value) { pack.to[at] = value; }

kernel void handles_returned_and_passed(texture2d<float> from [[texture(0)]], device float *out [[buffer(0)]],
                                        uint i [[thread_position_in_grid]]) {
    Pack made = packed(from, out, 6);
    Pack copy = made;
    put(copy, i, taken(copy, i));
}

struct Halves {
    device float *first;
    constant uint *second;
};

struct Both {
    Halves halves;
    ushort2 lanes;
};

static float weighed(Both both) { return both.halves.second[both.lanes.x] * 10.0f + both.halves.second[both.lanes.y]; }

// A structure of pointers in a structure, and that member kept and passed on its own.
kernel void pointers_nested_and_passed(device float *out [[buffer(0)]], constant uint *in [[buffer(1)]],
                                       uint i [[thread_position_in_grid]]) {
    Both held = {{out, in}, ushort2(i, i + 1)};
    Halves halves = held.halves;
    halves.first[held.lanes.x] = weighed(held);
}

struct Sampled {
    texture2d<float> from;
    sampler by;
    float2 at;
};

static float sampled(Sampled s) { return s.from.sample(s.by, s.at, level(0)).y; }

static Sampled picked(Sampled a, Sampled b, bool first) {
    if (first) return a;
    return b;
}

// One of two structures of a texture and a sampler, by the thread's place: past the edge, where the
// samplers differ.
kernel void handles_chosen_and_passed(texture2d<float> square [[texture(0)]], texture2d<float> pair [[texture(1)]],
                                      sampler clamped [[sampler(0)]], sampler repeated [[sampler(1)]],
                                      device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    Sampled a = {square, clamped, float2(1.125f + 0.25f * (i / 2), 0.375f)};
    Sampled b = {pair, repeated, float2(1.25f + 0.5f * (i / 2), 0.5f)};
    out[i] = sampled(picked(a, b, i % 2 == 0));
}

struct Material {
    texture2d<float> of[2];
    sampler by;
};

struct Drawn {
    texture2d<float> from;
    sampler by;
    uint place;
};

static float drawn(Drawn d) { return d.from.sample(d.by, float2(d.place % 2 ? 0.75f : 0.25f, 0.5f)).z; }

// The handles of an argument buffer in a structure of the kernel's own.
kernel void handles_of_a_buffer_passed(constant Material &material [[buffer(1)]], device float *out [[buffer(0)]],
                                       uint i [[thread_position_in_grid]]) {
    Drawn d;
    d.from = i & 2 ? material.of[1] : material.of[0];
    d.by = material.by;
    d.place = i;
    out[i] = drawn(d);
}

struct Weighed {
    sampler by;
    float weight;
};

constant Weighed table[3] = {
    {sampler(address::clamp_to_edge), 1.0f},
    {sampler(address::repeat), 2.0f},
    {sampler(address::clamp_to_zero), 4.0f},
};

static float through(Weighed w, texture2d<float> from) { return from.sample(w.by, float2(1.125f, 0.625f), level(0)).x * w.weight; }

// An element of a table of samplers in the source, by the thread's place.
kernel void a_table_s_sampler_passed(texture2d<float> from [[texture(0)]], device float *out [[buffer(0)]],
                                     uint i [[thread_position_in_grid]]) {
    out[i] = through(table[i % 3], from);
}

constant texture2d<float> scoped_texture [[texture(0)]];
constant sampler scoped_sampler [[sampler(0)]];
device float *constant scoped_out [[buffer(0)]];

static float centre(uint i) { return scoped_texture.sample(scoped_sampler, float2(i % 4, i / 4) * 0.25f + 0.125f, level(0)).x; }

// Bindings of program scope, which no parameter names.
kernel void bindings_of_program_scope(uint i [[thread_position_in_grid]]) {
    scoped_out[i] = centre(i) + scoped_texture.get_width();
}
