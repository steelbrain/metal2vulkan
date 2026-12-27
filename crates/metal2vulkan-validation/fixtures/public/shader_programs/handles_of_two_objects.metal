// Owned fixture: textures and samplers chosen between objects of two kinds (a program-scope sampler,
// an element of an argument's array, a member of an argument buffer), and copied between arrays at
// places only the run knows. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

constexpr sampler repeated(address::repeat, filter::nearest);
constexpr sampler clamped(address::clamp_to_edge, filter::nearest);
constant sampler three[3] = {
    sampler(address::repeat, filter::nearest),
    sampler(address::clamp_to_edge, filter::nearest),
    sampler(address::mirrored_repeat, filter::nearest),
};

struct Material {
    texture2d<float> from;
    sampler by;
};

struct Weighted {
    texture2d<float> from;
    float by;
};

struct Table {
    array<texture2d<float>, 4> textures;
    array<sampler, 2> samplers;
};

// The second channel, past the right edge, where the samplers differ.
static float taken(texture2d<float> t, sampler s) { return t.sample(s, float2(1.3f, 0.375f), level(0)).y; }

#define BOUND array<texture2d<float>, 4> t [[texture(0)]], array<sampler, 2> s [[sampler(0)]], device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]

// Metal makes no pipeline of these two kernels without optimization, nor of one where `s[1]` is an
// element only the run names: "Undefined symbols", the program-scope sampler's.
kernel void a_constant_or_an_element(BOUND) {
    out[i] = taken(t[0], i & 1 ? repeated : s[0]) + taken(t[0], i & 2 ? s[1] : clamped) * 64;
}

kernel void constants_chosen_in_a_loop(BOUND) {
    sampler by[4], beside[4];
    for (uint k = 0; k < 4; k++) {
        by[k] = (i >> k) & 1 ? repeated : clamped;
        beside[k] = k & 1 ? repeated : s[k >> 1];
    }
    out[i] = taken(t[0], by[1]) + taken(t[0], by[2]) * 64 + taken(t[0], beside[i & 3]) * 4096;
}

kernel void elements_copied_backwards(BOUND) {
    array<texture2d<float>, 4> u;
    sampler by[4];
    for (uint k = 0; k < 4; k++) {
        u[k] = t[3 - k];
        by[k] = s[(k >> 1) ^ (k & 1)];
    }
    out[i] = taken(u[i & 3], by[i >> 1]);
}

kernel void elements_chosen_in_a_loop(BOUND) {
    texture2d<float> u[4];
    sampler by[4];
    for (uint k = 0; k < 4; k++) {
        u[k] = (i >> k) & 1 ? t[k] : t[3 - k];
        by[k] = (i >> k) & 1 ? s[1] : s[0];
    }
    out[i] = taken(u[0], by[1]) + taken(u[1], by[2]) * 64;
}

kernel void constants_of_a_table(BOUND) {
    sampler by[4];
    for (uint k = 0; k < 4; k++) by[k] = three[(k + i) % 3];
    out[i] = taken(t[0], by[i & 3]) + taken(t[0], by[0]) * 64;
}

kernel void a_member_or_a_constant(BOUND, constant Material *table [[buffer(1)]]) {
    sampler by[4];
    for (uint k = 0; k < 4; k++) by[k] = (i >> k) & 1 ? table[k & 1].by : clamped;
    out[i] = taken(t[0], by[0]) + taken(t[0], by[1]) * 64;
}

kernel void a_member_or_an_element(BOUND, constant Material *table [[buffer(1)]]) {
    texture2d<float> u = i & 1 ? table[i >> 2].from : t[i & 3];
    sampler by = i & 2 ? table[i >> 2].by : s[i >> 2];
    out[i] = taken(u, by);
}

template <typename T> static T wider(T a, T b) { return a.from.get_width() > b.from.get_width() ? a : b; }

kernel void the_wider_of_two(BOUND) {
    Weighted one = wider<Weighted>({t[i & 3], 1}, {t[i >> 1], 2});
    Material other = wider<Material>({t[i >> 1], s[0]}, {t[i & 3], s[1]});
    out[i] = taken(one.from, s[0]) * one.by + taken(other.from, other.by) * 128;
}

// The run names the element, of the arguments' arrays or of a copy.
kernel void an_element_of_either(BOUND, constant Table &from [[buffer(1)]]) {
    Table own = from;
    texture2d<float> one = i & 4 ? t[i & 3] : own.textures[i & 3];
    sampler by[3] = {own.samplers[1], s[1], s[0]};
    const thread texture2d<float> &other = i & 2 ? t[i >> 1] : own.textures[i >> 1];
    float two = taken(other, s[0]) * 128 + other.get_width() * 8192;
    out[i] = taken(one, i & 1 ? s[i >> 2] : by[i % 3]) + two;
}

// A whole array, the arguments' or a copy's, by reference.
kernel void an_element_through_a_reference(BOUND, constant Table &from [[buffer(1)]]) {
    Table own = from;
    const thread array<texture2d<float>, 4> &layers = i & 1 ? t : own.textures;
    const thread array<sampler, 2> &by = i & 2 ? own.samplers : s;
    out[i] = taken(layers[i & 3], by[i >> 2]) + layers[i >> 1].get_width() * 8;
}

// The first thread fills the table: textures from the arguments or from the table read, samplers
// straight from that table, as the Metal Shading Language asks (2.13.1).
kernel void a_table_filled(BOUND, constant Table &from [[buffer(1)]], device Table &to [[buffer(2)]]) {
    if (i != 0) return;
    for (uint k = 0; k < 4; k++) to.textures[k] = k & 1 ? from.textures[3 - k] : t[k];
    to.samplers[0] = from.samplers[1];
    to.samplers[1] = from.samplers[0];
}

kernel void a_table_read(constant Table &table [[buffer(2)]], device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    out[i] = taken(table.textures[i & 3], table.samplers[i >> 2]);
}
