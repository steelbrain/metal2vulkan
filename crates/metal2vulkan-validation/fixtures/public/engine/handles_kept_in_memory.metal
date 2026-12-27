// Owned fixture: a sampler and textures read back from the thread's own memory, and a texture of the
// arguments stored into device memory. Written for this repository; no third-party source.
// - `hkm_layers`: a copy of an element of an argument buffer, its textures moved among themselves at
//   places a loop names, then sampled with its sampler, past the right edge.
// - `hkm_stored`: two textures of the arguments, each stored as it is, and one of them or an argument
//   buffer's, as the thread's place says.
#include <metal_stdlib>
using namespace metal;

struct Layers {
    array<texture2d<float>, 4> textures;
    sampler by;
};

struct Kept {
    texture2d<float> from;
    ulong beside;
};

kernel void hkm_layers(constant Layers *table [[buffer(0)]], device float4 *out [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    Layers mine = table[gid & 1];
    for (uint k = 0; k < 2; k++) mine.textures[k] = mine.textures[3 - k];
    float4 sum = 0;
    for (uint k = 0; k < 4; k++) sum += mine.textures[k].sample(mine.by, float2(1.25f, 0.5f), level(0));
    out[gid] = sum;
}

kernel void hkm_stored(texture2d<float> first [[texture(0)]], texture2d<float> second [[texture(1)]], constant Layers &table [[buffer(0)]], device Kept *out [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    if (gid == 0) out[0].from = first;
    if (gid == 1) out[1].from = second;
    if (gid > 1) out[gid].from = gid & 1 ? table.textures[3] : first;
}
