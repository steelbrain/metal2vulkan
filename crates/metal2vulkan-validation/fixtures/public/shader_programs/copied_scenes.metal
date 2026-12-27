// Owned fixture: thread memory that keeps the addresses of argument buffers, as a copy of one that
// points to others or as an array of them, read back at places the run decides. Every index stays inside what it indexes and
// every texture is one the program set. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct Layer {
    texture2d<float> map;
    uint tag;
    array<texture2d<float>, 2> more;
};

struct Scene {
    constant Layer *layers[3];
    texture2d<float> first;
    constant Scene *other;
    uint tag;
};

#define BOUND constant Scene &scene [[buffer(1)]], constant uint *keys [[buffer(2)]], device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]

// A texture's number.
static uint seen(texture2d<float> from) { return uint(from.read(uint2(0)).y) >> 3; }

kernel void a_layer_of_a_copied_scene(BOUND) {
    Scene own = scene;
    out[i] = 32 * seen(own.layers[keys[i] % 3]->map) + seen(own.first);
}

__attribute__((noinline)) static uint second(Scene own, uint k) { return seen(own.layers[k]->more[1]); }

// Copied again where a function takes it by value.
kernel void a_scene_passed_by_value(BOUND) {
    out[i] = second(scene, keys[i] % 3);
}

// Another scene each round.
kernel void scenes_copied_in_rounds(BOUND) {
    uint sum = 0;
    for (uint k = 0; k < 2; k++) {
        Scene own = i & 1 ? *scene.other : scene;
        sum = sum * 32 + seen(own.layers[(i + k) % 3]->map);
    }
    out[i] = sum;
}

// A layer copied through a pointer of the copy.
kernel void a_layer_copied_from_a_copy(BOUND) {
    Scene own = scene;
    Layer layer = *own.layers[keys[i] % 3];
    out[i] = 1024 * layer.tag + 32 * seen(layer.map) + seen(layer.more[i & 1]);
}

// The kernel puts another scene's layer into its copy.
kernel void a_layer_put_into_a_copy(BOUND) {
    Scene own = scene;
    own.layers[keys[i] % 3] = scene.other->layers[i % 3];
    out[i] = 1024 * seen(own.layers[0]->map) + 32 * seen(own.layers[(i + 1) % 3]->map) + seen(scene.layers[keys[i] % 3]->map);
}

// Copied out of device memory, which the kernel then writes: each thread has a scene of its own.
kernel void a_copied_scene_of_device_memory(BOUND, device Scene *scenes [[buffer(3)]]) {
    Scene own = scenes[i];
    scenes[i].layers[0] = scene.other->layers[2];
    scenes[i].layers[1] = scene.other->layers[1];
    scenes[i].layers[2] = scene.other->layers[0];
    uint k = keys[i] % 3;
    out[i] = 32 * seen(own.layers[k]->map) + seen(scenes[i].layers[k]->map);
}

// No copy, but an array of the addresses, of scenes and of their layers.
kernel void a_scene_of_an_array(BOUND) {
    constant Scene *scenes[2] = {&scene, scene.other};
    constant Layer *layers[3] = {scene.layers[2], scene.other->layers[keys[i] % 3], scene.layers[0]};
    uint k = keys[i];
    out[i] = 1024 * seen(scenes[k & 1]->first) + 32 * seen(scenes[k & 1]->layers[(k + i) % 3]->map) + seen(layers[(k + 1) % 3]->more[k & 1]);
}
