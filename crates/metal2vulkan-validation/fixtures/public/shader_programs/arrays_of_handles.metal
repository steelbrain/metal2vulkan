// Owned fixture: arrays of structures of textures and samplers in thread memory, whose elements the
// compiler makes null before the kernel sets them, then set, pushed, sorted, copied and read at
// places only the run knows. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct Sampled {
    texture2d<float> from;
    sampler by;
};

struct Weighed {
    texture2d<float> from;
    float weight;
};

struct Pair {
    texture2d<float> from;
    texture2d<float, access::write> to;
    float weight;
};

struct List {
    Weighed of[4];
    uint count;
    void push(Weighed w) { of[count++] = w; }
    Weighed pop() { return of[--count]; }
};

// The second channel, past the right edge, where the samplers differ.
static float taken(Sampled s) { return s.from.sample(s.by, float2(1.125f, 0.375f), level(0)).y; }

static float read(Weighed w) { return w.from.read(uint2(1, 0)).x * w.weight; }

#define BOUND texture2d<float> a [[texture(0)]], texture2d<float> b [[texture(1)]], sampler clamped [[sampler(0)]], sampler repeated [[sampler(1)]], device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]

kernel void made_then_set(BOUND) {
    Sampled s[4];
    s[0] = {a, clamped};
    s[1] = {b, repeated};
    s[2] = {b, clamped};
    s[3] = {a, repeated};
    out[i] = taken(s[i & 3]);
}

kernel void set_in_a_loop(BOUND, constant Weighed *table [[buffer(1)]]) {
    Weighed s[4];
    for (uint k = 0; k < 4; k++) s[k] = table[(k + i) & 1];
    s[i & 1].weight = 100;
    out[i] = read(s[0]) + read(s[(i >> 1) & 3]);
}

kernel void pushed_and_popped(BOUND) {
    List list;
    list.count = 0;
    list.push({a, 1});
    if (i & 1) list.push({b, 10});
    if (i & 2) list.push({a, 100});
    if (i & 4) list.push({b, 1000});
    float sum = 0;
    while (list.count > 0) sum = sum * 2 + read(list.pop());
    out[i] = sum;
}

// The four by falling weight, which depends on the thread.
kernel void sorted(BOUND) {
    Weighed s[4] = {{a, 1}, {b, 2}, {a, 3}, {b, 4}};
    for (uint k = 0; k < 4; k++) s[k].weight = float((uint(s[k].weight) * (2 * i + 1)) & 7);
    for (uint k = 0; k < 3; k++)
        for (uint j = 0; j < 3 - k; j++)
            if (s[j].weight < s[j + 1].weight) {
                Weighed held = s[j];
                s[j] = s[j + 1];
                s[j + 1] = held;
            }
    out[i] = read(s[0]) * 64 + read(s[1]);
}

kernel void copied_backwards(BOUND) {
    Weighed s[4] = {{a, 1}, {b, 2}, {a, 3}, {b, 4}};
    Weighed t[4];
    for (uint k = 0; k < 4; k++) t[k] = s[3 - k];
    Weighed u[4];
    for (uint k = 0; k < 4; k++) u[k] = (i >> k) & 1 ? s[k] : t[k];
    out[i] = read(u[0]) + read(u[1]) * 64;
}

// How many of the elements are null, by place.
kernel void left_null(BOUND) {
    Weighed s[4];
    if (i < 6) s[i & 3] = {a, 1};
    if (i & 1) s[(i >> 1) & 3] = {b, 2};
    uint nulls = 0;
    for (uint k = 0; k < 4; k++) nulls |= uint(is_null_texture(s[k].from)) << k;
    out[i] = nulls;
}

// Each thread writes its own texel.
kernel void read_and_written(texture2d<float> a [[texture(0)]], texture2d<float> b [[texture(1)]],
                             texture2d<float, access::write> to [[texture(2)]], uint i [[thread_position_in_grid]]) {
    Pair s[2] = {{a, to, 1}, {b, to, 2}};
    s[i & 1].to.write(s[i & 1].from.read(uint2(1, 0)) * s[i & 1].weight, uint2(i % 4, i / 4));
}

// A table's texture used and kept in the array too.
kernel void used_and_kept(BOUND, constant Weighed *table [[buffer(1)]]) {
    Weighed s[4] = {{a, 1}, {b, 2}, {a, 3}, {b, 4}};
    Weighed w = table[i & 1];
    if (w.from.get_width() > 1) s[i & 3] = {w.from, w.weight + 4};
    Weighed other = s[(i + 1) & 3];
    if (i & 2) other.from = table[1].from;
    s[(i >> 1) & 3] = other;
    out[i] = read(s[i & 3]) + read(other) * 64;
}
