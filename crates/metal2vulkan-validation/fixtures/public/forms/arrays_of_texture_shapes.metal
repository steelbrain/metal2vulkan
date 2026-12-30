// Arrays of textures of every shape, whose element a buffer names: thread i takes texture
// `which[i]`. The cubes are sampled along the axes, at the middle of a face, and the depth textures
// are read and compared as a shadow map is.
#include <metal_stdlib>
using namespace metal;

constexpr sampler nearest(filter::nearest, address::clamp_to_edge);
constexpr sampler shadow(filter::nearest, address::clamp_to_edge, compare_func::less_equal);

// The direction of the middle of a face.
float3 axis(uint face) {
    const float side = face % 2 == 0 ? 1.0 : -1.0;
    return float3(face / 2 == 0, face / 2 == 1, face / 2 == 2) * side;
}

kernel void picks_cubes(array<texturecube<float>, 3> cubes [[texture(0)]],
                        constant uint *which [[buffer(0)]],
                        device float *out [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
    out[i] = cubes[which[i]].sample(nearest, axis(i % 6), level(0)).x;
}

kernel void picks_cube_arrays(array<texturecube_array<float>, 2> cubes [[texture(0)]],
                              constant uint *which [[buffer(0)]],
                              device float *out [[buffer(2)]],
                              uint i [[thread_position_in_grid]]) {
    out[i] = cubes[which[i]].sample(nearest, axis(i % 6), i / 6 % 2, level(0)).x;
}

kernel void picks_depth_cubes(array<depthcube<float>, 3> cubes [[texture(0)]],
                              constant float *near [[buffer(1)]],
                              constant uint *which [[buffer(0)]],
                              device float *out [[buffer(2)]],
                              uint i [[thread_position_in_grid]]) {
    const uint at = which[i];
    out[i * 2] = cubes[at].sample(nearest, axis(i % 6), level(0));
    out[i * 2 + 1] = cubes[at].sample_compare(shadow, axis(i % 6), near[i], level(0));
}

kernel void picks_depth_arrays(array<depth2d_array<float>, 3> maps [[texture(0)]],
                               constant float *near [[buffer(1)]],
                               constant uint *which [[buffer(0)]],
                               device float *out [[buffer(2)]],
                               uint i [[thread_position_in_grid]]) {
    const uint at = which[i];
    const float2 place = float2(i % 2, i / 2 % 2) * 0.5 + 0.25;
    out[i * 2] = maps[at].read(uint2(i % 2, i / 2 % 2), i / 4 % 2);
    out[i * 2 + 1] = maps[at].sample_compare(shadow, place, i / 4 % 2, near[i], level(0));
}

kernel void picks_depth_maps(array<depth2d<float>, 4> maps [[texture(0)]],
                             constant float *near [[buffer(1)]],
                             constant uint *which [[buffer(0)]],
                             device float *out [[buffer(2)]],
                             uint i [[thread_position_in_grid]]) {
    const uint at = which[i];
    const float2 place = float2(i % 2, i / 2 % 2) * 0.5 + 0.25;
    out[i * 2] = maps[at].read(uint2(i % 2, i / 2 % 2));
    out[i * 2 + 1] = maps[at].sample_compare(shadow, place, near[i], level(0));
}

kernel void picks_lines(array<texture1d<float>, 3> lines [[texture(0)]],
                        constant uint *which [[buffer(0)]],
                        device float *out [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
    out[i] = lines[which[i]].read(i % 4).x;
}

kernel void picks_layers(array<texture2d_array<half>, 2> sheets [[texture(0)]],
                         constant uint *which [[buffer(0)]],
                         device float *out [[buffer(2)]],
                         uint i [[thread_position_in_grid]]) {
    out[i] = sheets[which[i]].read(ushort2(i % 2, i / 2 % 2), i / 4 % 2).x;
}

kernel void picks_volumes(array<texture3d<uint>, 2> volumes [[texture(0)]],
                          constant uint *which [[buffer(0)]],
                          device float *out [[buffer(2)]],
                          uint i [[thread_position_in_grid]]) {
    out[i] = volumes[which[i]].read(uint3(i % 2, i / 2 % 2, i / 4 % 2)).x;
}

kernel void writes_lines(array<texture1d<uint, access::write>, 2> lines [[texture(0)]],
                         constant uint *which [[buffer(0)]],
                         device float *out [[buffer(2)]],
                         uint i [[thread_position_in_grid]]) {
    lines[which[i]].write(uint4(100 + i, i, 0, 1), i);
    out[i] = which[i];
}

kernel void writes_layers(array<texture2d_array<int, access::read_write>, 2> sheets [[texture(0)]],
                          constant uint *which [[buffer(0)]],
                          device float *out [[buffer(2)]],
                          uint i [[thread_position_in_grid]]) {
    const uint2 place = uint2(i % 2, i / 2 % 2);
    const int4 was = sheets[which[i]].read(place, i / 4 % 2);
    sheets[which[i]].write(was - int(i), place, i / 4 % 2);
    out[i] = was.x;
}
