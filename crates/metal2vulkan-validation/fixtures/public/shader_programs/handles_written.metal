// Owned fixture: argument buffers one kernel writes, of the textures and samplers of another argument
// buffer, and another kernel reads. A sampler goes into an argument buffer straight from another alone
// (Metal Shading Language, 2.13.1); a texture of the arguments is left out, which an M3 Max stores with a
// wrong resource ID. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct Material {
    texture2d<float> from;
    sampler by;
    float weight;
};

struct Draw {
    constant float *of;
    texture2d<float> from;
    uint count;
};

// The second channel, past the right edge, where the samplers differ.
static float taken(texture2d<float> from, sampler by) { return from.sample(by, float2(1.125f, 0.375f), level(0)).y; }

#define TABLE constant Material *table [[buffer(2)]], uint i [[thread_position_in_grid]]

kernel void materials_written(device Material *to [[buffer(1)]], TABLE) {
    to[i].from = table[i & 1].from;
    to[i].by = table[i >> 1 & 1].by;
    to[i].weight = i;
}

kernel void materials_written_whole(device Material *to [[buffer(1)]], TABLE) {
    to[i] = table[i & 1];
    if (i & 2) to[i].from = table[1 - (i & 1)].from;
}

// The textures of the other argument buffer, which the kernel reads too.
kernel void materials_moved(device Material *to [[buffer(1)]], TABLE) {
    Material m = table[i & 1];
    float width = m.from.get_width();
    if (i & 4) m.from = table[2].from;
    to[i].from = m.from;
    to[i].by = table[i >> 1 & 1].by;
    to[i].weight = m.weight + width;
}

kernel void materials_read(constant Material *from [[buffer(1)]], device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    constant Material &m = from[7 - i];
    out[i] = taken(m.from, m.by) * 64 + m.weight;
}

kernel void draws_written(device Draw *to [[buffer(1)]], constant float *values [[buffer(3)]], TABLE) {
    Draw d;
    d.of = values + 2 * i;
    d.count = i & 1 ? 2 : 1;
    d.from = i & 2 ? table[i >> 2].from : table[2].from;
    to[i] = d;
}

kernel void draws_read(constant Draw *from [[buffer(1)]], device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    constant Draw &d = from[i];
    float sum = d.from.read(uint2(1, 0)).x;
    for (uint k = 0; k < d.count; k++) sum += d.of[k] * 64;
    out[i] = sum;
}
