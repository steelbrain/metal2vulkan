// Owned fixture: textures read through a reference to one of two argument buffers, one of them
// reached through a pointer, and along a list of argument buffers. Written for this repository; no
// third-party source.
#include <metal_stdlib>
using namespace metal;

struct Material {
    texture2d<float> from;
    float weight;
};

struct Scene {
    constant Material *near;
    constant Material *far;
    uint count;
};

struct Node {
    constant Node *next;
    texture2d<float> from;
    float weight;
};

static float read(constant Material &m) { return m.from.read(uint2(1, 0)).x * m.weight; }

kernel void nested_or_bound(constant Scene &scene [[buffer(1)]], constant Material *table [[buffer(2)]],
                            device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    constant Material &m = i & 1 ? scene.near[(i >> 1) & 1] : table[1];
    out[i] = read(m);
}

kernel void either_nested(constant Scene &scene [[buffer(1)]], device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    constant Material *of = i & 1 ? scene.near : scene.far;
    out[i] = read(of[(i >> 1) & 1]) + read(of[0]) * 64;
}

kernel void stepped_along(constant Scene &scene [[buffer(1)]], constant Material *table [[buffer(2)]],
                          device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    constant Material *of = i & 1 ? scene.near : table;
    float sum = 0;
    for (constant Material *m = of; m != of + scene.count; m++) sum = sum * 64 + read(*m);
    out[i] = sum;
}

kernel void walked_along(constant Node *first [[buffer(1)]], device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    float sum = 0;
    uint steps = 0;
    for (constant Node *n = first; n != nullptr && steps <= (i & 3); n = n->next, steps++)
        sum = sum * 16 + n->from.read(uint2(1, 0)).x * n->weight;
    out[i] = sum + steps * 0.5f;
}
