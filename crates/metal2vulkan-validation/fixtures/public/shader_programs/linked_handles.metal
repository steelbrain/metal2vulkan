// metal-std: metal3.1
// Owned fixture: visible functions that take, return and hand back textures, samplers and structures of
// them, read out of an argument buffer, called by reference and through a pointer the run chooses. Two of
// the structures hold the same members under two names. Every index stays inside what it indexes and
// every texture is one the program set. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct Item {
    texture2d<float> map;
    sampler edge;
    uint tag;
};

struct Twin {
    texture2d<float> map;
    sampler edge;
    uint tag;
};

struct Scene {
    Item one;
    Item some[3];
    Twin twins[2];
    array<texture2d<float>, 4> maps;
};

#define BOUND constant Scene &scene [[buffer(1)]], constant uint *keys [[buffer(2)]], device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]

// A texture's number.
static uint seen(texture2d<float> from) { return uint(from.read(uint2(0)).y) >> 3; }

// The texel past the last that the sampler's address mode picks: the texture's last or its first.
static uint edge_of(texture2d<float> from, sampler edge) {
    return uint(from.sample(edge, float2(1.25f, 0.5f), level(0)).x);
}

[[visible]] uint lh_item(Item item, uint k) {
    return 1000 * edge_of(item.map, item.edge) + 10 * item.tag + k;
}

[[visible]] uint lh_twin(Twin twin, uint k) {
    return 1000 * edge_of(twin.map, twin.edge) + 20 * twin.tag + k;
}

[[visible]] uint lh_twin_of(Twin twin, uint k) {
    twin.tag += k;
    return lh_twin(twin, 3) + 5;
}

[[visible]] Item lh_picked(constant Scene &scene, uint k) { return scene.some[k % 3]; }

[[visible]] Twin lh_picked_twin(constant Scene &scene, uint k) { return scene.twins[k & 1]; }

[[visible]] uint lh_handed(constant Scene &scene, uint k, thread Item &to) {
    to = k & 1 ? scene.one : scene.some[k % 3];
    return k + 1;
}

[[visible]] texture2d<float> lh_first(texture2d<float> a, texture2d<float> b, uint k) { return k & 1 ? a : b; }

[[visible]] texture2d<float> lh_second(texture2d<float> a, texture2d<float> b, uint k) { return k & 2 ? b : a; }

[[visible]] uint lh_maps(array<texture2d<float>, 4> maps, uint k) {
    return 100 * seen(maps[k & 3]) + seen(maps[(k + 1) & 3]);
}

// The structures of both names, each returned by one function and passed to another.
kernel void linked_handles(BOUND) {
    Item item = lh_picked(scene, keys[i]);
    Twin twin = lh_picked_twin(scene, keys[i]);
    out[i] = lh_item(item, i) + 7 * lh_twin(twin, i) + 13 * lh_twin_of(twin, i);
}

// The function the run chooses takes the second structure of the two.
kernel void a_twin_to_a_chosen_function(BOUND) {
    uint (*call)(Twin, uint) = keys[i] & 1 ? lh_twin : lh_twin_of;
    out[i] = call(scene.twins[(keys[i] >> 1) & 1], i);
}

// A structure written through a reference of the caller's.
kernel void an_item_handed_back(BOUND) {
    Item item = scene.one;
    uint k = lh_handed(scene, keys[i], item);
    out[i] = lh_item(item, k);
}

// One texture through three calls of functions the run chooses.
kernel void a_texture_through_chosen_functions(BOUND) {
    texture2d<float> held = scene.maps[i & 3];
    for (uint n = 0; n < 3; n++) {
        texture2d<float> (*call)(texture2d<float>, texture2d<float>, uint) = (keys[i] >> n) & 1 ? lh_first : lh_second;
        held = call(held, scene.maps[(i + n + 1) & 3], keys[i] + n);
    }
    out[i] = seen(held);
}

// Four textures by value.
kernel void textures_to_a_linked_function(BOUND) {
    array<texture2d<float>, 4> maps = scene.maps;
    maps[keys[i] & 3] = scene.one.map;
    out[i] = lh_maps(maps, i);
}
