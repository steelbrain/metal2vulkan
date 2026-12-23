// Owned fixture: a texture array inside argument buffers of an array, picked by two run-time
// indices, one for the argument buffer and one for the element of its array.
// - `abi_two_indices`: the array of argument buffers is a buffer argument's.
// - `abi_nested_two_indices`: another argument buffer points to it, and the picked argument
//   buffer's own sampler samples.
// - `abi_second_picked`: a constant argument buffer past the first, its array at a run-time index.
// - `abi_other_picked`: the second of two arrays, beside a constant element of the first.
// Written for this repository; no third-party source.
// Loop-free.
#include <metal_stdlib>
using namespace metal;

struct Material {
    array<texture2d<float>, 4> maps;
    array<texture2d<float>, 2> masks;
    sampler own;
    float4 tint;
};

struct Scene {
    constant Material *materials;
};

kernel void abi_two_indices(constant Material *materials [[buffer(0)]],
                            constant uint2 *picks [[buffer(1)]],
                            device float4 *out [[buffer(2)]],
                            uint gid [[thread_position_in_grid]]) {
    constant Material &m = materials[picks[gid].x];
    out[gid] = m.maps[picks[gid].y].read(uint2(gid & 1, 0)) * m.tint;
}

kernel void abi_nested_two_indices(constant Scene &scene [[buffer(0)]],
                                   constant uint2 *picks [[buffer(1)]],
                                   device float4 *out [[buffer(2)]],
                                   uint gid [[thread_position_in_grid]]) {
    constant Material &m = scene.materials[picks[gid].x];
    out[gid] = m.maps[picks[gid].y].sample(m.own, float2(0.25f), level(0.0f)) * m.tint;
}

kernel void abi_second_picked(constant Material *materials [[buffer(0)]],
                              constant uint2 *picks [[buffer(1)]],
                              device float4 *out [[buffer(2)]],
                              uint gid [[thread_position_in_grid]]) {
    out[gid] = materials[1].maps[picks[gid].y].read(uint2(gid & 1, 0));
}

kernel void abi_other_picked(constant Material *materials [[buffer(0)]],
                             constant uint2 *picks [[buffer(1)]],
                             device float4 *out [[buffer(2)]],
                             uint gid [[thread_position_in_grid]]) {
    constant Material &m = materials[picks[gid].x];
    out[gid] = m.masks[picks[gid].y].read(uint2(gid & 1, 0)) + m.maps[1].read(uint2(0));
}
