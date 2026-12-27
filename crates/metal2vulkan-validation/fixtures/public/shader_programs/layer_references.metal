// Owned fixture: arrays of one address of an argument buffer in device memory, copied out of another
// argument buffer. Metal's compiler reads such a copy as an integer. Every index stays inside what it
// indexes and every texture is one the program set. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct Layer {
    texture2d<float> map;
    uint tag;
};

using Reference = array<const device Layer *, 1>;

struct Scene {
    Reference one;
    Reference some[3];
    texture2d<float> first;
};

#define BOUND const device Scene &scene [[buffer(1)]], constant uint *keys [[buffer(2)]], device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]

// A texture's number.
static uint seen(texture2d<float> from) { return uint(from.read(uint2(0)).y) >> 3; }

static uint layer_of(Reference from) { return 32 * seen(from[0]->map) + from[0]->tag; }

kernel void a_reference_copied(BOUND) {
    Reference own = scene.one;
    out[i] = 32 * seen(own[0]->map) + own[0]->tag + i;
}

kernel void a_reference_the_run_chooses(BOUND) {
    Reference own = scene.some[keys[i] % 3];
    out[i] = 32 * seen(own[0]->map) + own[0]->tag;
}

kernel void one_reference_or_another(BOUND) {
    Reference own = keys[i] & 1 ? scene.one : scene.some[i % 3];
    out[i] = layer_of(own) + 1024 * seen(scene.first);
}
