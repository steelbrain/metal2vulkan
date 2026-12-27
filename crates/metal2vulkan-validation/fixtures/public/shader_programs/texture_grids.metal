// Owned fixture: members of an argument buffer that are arrays of `array<texture2d, N>` or
// `array<sampler, N>`, read at constant places and at places the run decides, chosen, copied, returned
// and written. Every index stays inside what it indexes and every texture is one the program set.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

typedef array<texture2d<float>, 3> Row;

struct Walls {
    uint tag;
    Row one;
    Row two[2];
    array<sampler, 2> by[3];
    array<Row, 2> deep;
    array<texture2d<float, access::write>, 2> to[2];
};

struct Rooms {
    uint tag;
    constant Walls *walls;
};

#define BOUND constant Walls &walls [[buffer(1)]], constant uint *keys [[buffer(2)]], constant Rooms &rooms [[buffer(3)]], device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]

// A texture's number.
static uint seen(texture2d<float> from) { return uint(from.read(uint2(0)).y) >> 3; }
// Twice its number, and one more where the sampler clamps.
static uint taken(texture2d<float> from, sampler by) {
    return uint(from.sample(by, float2(1.125f, 0.5f), level(0)).y) >> 2;
}

// At constant places, at places of the run, and of an array of arrays.
kernel void a_texture_of_each(BOUND) {
    out[i] = seen(walls.two[1][2]) + 32 * seen(walls.two[keys[i] & 1][keys[i] % 3]) + 1024 * seen(walls.deep[i & 1][i % 3]);
}

kernel void a_sampler_of_each(BOUND) {
    out[i] = 32 * taken(walls.one[1], walls.by[keys[i] % 3][i & 1]) + taken(walls.one[2], walls.by[1][1]);
}

kernel void one_array_or_another(BOUND) {
    constant Row &from = keys[i] & 1 ? walls.one : walls.two[1];
    out[i] = 32 * seen(from[i % 3]) + seen(from[1]);
}

kernel void arrays_copied(BOUND) {
    Row held[2] = {walls.two[keys[i] & 1], walls.one};
    out[i] = seen(held[i & 1][keys[i] % 3]);
}

__attribute__((noinline)) static Row picked(constant Walls &walls, uint key) {
    return key & 1 ? walls.one : walls.two[1];
}

kernel void an_array_returned(BOUND) {
    Row held = picked(walls, keys[i]);
    out[i] = seen(held[i % 3]);
}

kernel void arrays_written(BOUND) {
    walls.to[i & 1][keys[i] & 1].write(float4(seen(walls.one[i % 3]), i, 1, 2), uint2(i & 3, i >> 2));
    out[i] = walls.to[1][0].get_width();
}

// The same of an argument buffer that another one points to.
kernel void arrays_of_another(BOUND) {
    constant Walls &far = *rooms.walls;
    constant Row &from = keys[i] & 2 ? far.two[0] : far.deep[1];
    out[i] = 32 * seen(far.two[i & 1][keys[i] % 3]) + seen(from[i % 3]);
}
