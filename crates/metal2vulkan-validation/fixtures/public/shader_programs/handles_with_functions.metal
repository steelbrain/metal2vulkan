// Owned fixture: structures of a texture and a sampler with functions of their own, as programs keep
// a layer of a material: swapped, kept on a stack, pointed at, walked, captured by a lambda and
// copied out of an argument buffer. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct Layer {
    texture2d<float> from;
    sampler by;
    float scale;

    // The second channel, past the right edge, where the samplers differ.
    float taken(float y) const thread { return from.sample(by, float2(1.3f, y), level(0)).y * scale; }
    void swap(thread Layer &other) thread {
        Layer kept = *this;
        *this = other;
        other = kept;
    }
};

struct Material {
    Layer base, over;
    float weight;
    float shade(float y) const thread { return base.taken(y) + over.taken(y) * weight; }
};

template <int N> struct Stack {
    Layer held[N];
    int count = 0;
    void push(Layer layer) thread { held[count++] = layer; }
    thread Layer &top() thread { return held[count - 1]; }
};

struct Scene {
    array<texture2d<float>, 8> textures;
    sampler by;
    device float *weights;
};

struct Shared {
    threadgroup float *cells;
    texture2d<float> from;
    device float *out;
};

#define BOUND array<texture2d<float>, 4> t [[texture(0)]], array<sampler, 2> s [[sampler(0)]], device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]

static float seen(thread const Layer &layer) { return layer.taken(0.375f); }

static void choose(thread const Layer *&to, thread const Layer *a, thread const Layer *b, bool first) {
    to = first ? a : b;
}

kernel void layers_nested(BOUND) {
    Material m = {{t[i & 3], s[0], 1}, {t[3 - (i & 3)], s[1], 2}, float(i >> 2) + 1};
    out[i] = m.shade(0.375f);
}

kernel void layers_swapped(BOUND) {
    Layer a = {t[0], s[0], 1}, b = {t[1], s[1], 2};
    for (uint k = 0; k < (i & 3); k++) a.swap(b);
    if (i >> 2) a.swap(b);
    out[i] = seen(a) + seen(b) * 128;
}

kernel void layers_on_a_stack(BOUND) {
    Stack<4> stack;
    for (uint k = 0; k < 4; k++)
        if (i >> k & 1 || k == 0) stack.push({t[k], s[k & 1], float(k + 1)});
    float sum = 0;
    while (stack.count > 0) {
        sum = sum * 4 + seen(stack.top());
        stack.count--;
    }
    out[i] = sum;
}

kernel void a_layer_pointed_at(BOUND) {
    Layer a = {t[0], s[0], 1}, b = {t[1], s[1], 2};
    thread const Layer *one;
    choose(one, &a, &b, i & 1);
    out[i] = one->taken(0.375f) + seen(*one) * i;
}

kernel void layers_walked(BOUND) {
    Layer layers[4] = {{t[0], s[0], 1}, {t[1], s[1], 2}, {t[2], s[0], 3}, {t[3], s[1], 4}};
    float sum = 0;
    thread const Layer *end = layers + 1 + (i & 3);
    for (thread const Layer *one = layers; one != end; ++one) sum = sum * 2 + one->taken(0.375f);
    out[i] = sum;
}

kernel void a_layer_captured(BOUND) {
    Layer a = {t[i & 3], s[i >> 2], 1};
    auto copied = [=](float scale) {
        Layer mine = a;
        mine.scale = scale;
        return seen(mine);
    };
    auto shared = [&](float scale) { return seen(a) + copied(scale) * 128; };
    a.from = t[3 - (i & 3)];
    out[i] = shared(2);
}

kernel void the_first_that_fits(BOUND) {
    Layer found = {t[1], s[1], 1};
    bool any = false;
    for (uint k = 0; k < 4 && !any; k++) {
        if (t[(k + i) & 3].get_width() <= 2) continue;
        found.from = t[(k + i) & 3];
        found.by = s[k & 1];
        any = i < 6;
    }
    out[i] = seen(found) * (any ? 1 : 3);
}

kernel void a_scene_copied(BOUND, constant Scene *scenes [[buffer(1)]]) {
    Scene scene = scenes[i & 1];
    for (uint k = 0; k < 4; k++) scene.textures[k] = scene.textures[7 - k];
    float sum = 0;
    for (uint k = 0; k < 8; k++) sum += Layer{scene.textures[k], s[1], float(k)}.taken(0.375f);
    out[i] = sum + scene.weights[i];
}

kernel void a_scene_s_or_a_bound_one(BOUND, constant Scene *scenes [[buffer(1)]]) {
    Scene scene = *scenes;
    texture2d<float> from = i & 1 ? t[i >> 1] : scene.textures[i];
    Layer one = {from, i & 4 ? scene.by : s[0], scene.weights[i]};
    out[i] = one.taken(0.375f);
}

// The threads are one threadgroup of eight.
kernel void a_group_s_cells(BOUND, threadgroup float *cells [[threadgroup(0)]]) {
    Shared of = {cells, t[i & 3], out};
    auto run = [](Shared of, uint i) {
        of.cells[i] = of.from.read(uint2(i >> 2, 0)).x;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        of.out[i] = of.cells[(i + 1) & 7] * 2;
    };
    run(of, i);
}

kernel void a_texture_a_switch_returns(BOUND) {
    auto one = [&](uint k) -> texture2d<float> {
        switch (k) {
        case 0: return t[1];
        case 1: return t[3];
        default: return t[0];
        }
    };
    out[i] = one(i & 3).read(uint2(1, 0)).x + one(i >> 2).get_height() * 64;
}
