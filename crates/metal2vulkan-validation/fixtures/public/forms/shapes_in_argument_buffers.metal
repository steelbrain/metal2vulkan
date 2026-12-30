// Arrays of textures of every shape in one argument buffer, whose element a buffer names: thread i
// takes texture `which[i]`, as the kernels of `forms/arrays_of_texture_shapes` do of arrays they
// take as arguments. Each kernel reads one or two members and leaves the others unset.
#include <metal_stdlib>
using namespace metal;

constexpr sampler nearest(filter::nearest, address::clamp_to_edge);
constexpr sampler shadow(filter::nearest, address::clamp_to_edge, compare_func::less_equal);

struct Shapes {
    array<texturecube<float>, 2> cubes;
    array<texturecube_array<float>, 2> cube_arrays;
    array<depthcube<float>, 2> depth_cubes;
    array<depth2d_array<float>, 2> depth_arrays;
    array<depth2d<float>, 2> depth_maps;
    array<texture1d<float>, 2> lines;
    array<texture2d_array<half>, 2> layers;
    array<texture3d<uint>, 2> volumes;
    array<texture1d<uint, access::write>, 2> drawn_lines;
    array<texture2d_array<int, access::read_write>, 2> kept_layers;
    uint own;
};

// The direction of the middle of a face.
float3 axis(uint face) {
    const float side = face % 2 == 0 ? 1.0 : -1.0;
    return float3(face / 2 == 0, face / 2 == 1, face / 2 == 2) * side;
}

kernel void held_cubes(constant Shapes &held [[buffer(0)]],
                       constant uint *which [[buffer(1)]],
                       device float *out [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
    const uint at = which[i];
    out[i * 2] = held.cubes[at].sample(nearest, axis(i % 6), level(0)).x;
    out[i * 2 + 1] = held.cube_arrays[at].sample(nearest, axis(i % 6), i / 6 % 2, level(0)).x;
}

kernel void held_depth_cubes(constant Shapes &held [[buffer(0)]],
                             constant uint *which [[buffer(1)]],
                             constant float *near [[buffer(2)]],
                             device float *out [[buffer(3)]],
                             uint i [[thread_position_in_grid]]) {
    const uint at = which[i];
    out[i * 2] = held.depth_cubes[at].sample(nearest, axis(i % 6), level(0));
    out[i * 2 + 1] = held.depth_cubes[at].sample_compare(shadow, axis(i % 6), near[i], level(0));
}

kernel void held_depth_maps(constant Shapes &held [[buffer(0)]],
                            constant uint *which [[buffer(1)]],
                            constant float *near [[buffer(2)]],
                            device float *out [[buffer(3)]],
                            uint i [[thread_position_in_grid]]) {
    const uint at = which[i];
    const float2 place = float2(i % 2, i / 2 % 2) * 0.5 + 0.25;
    out[i * 3] = held.depth_arrays[at].read(uint2(i % 2, i / 2 % 2), i / 4 % 2);
    const uint layer = i / 4 % 2;
    out[i * 3 + 1] = held.depth_arrays[at].sample_compare(shadow, place, layer, near[i], level(0));
    out[i * 3 + 2] = held.depth_maps[at].read(uint2(i % 2, i / 2 % 2));
}

kernel void held_lines(constant Shapes &held [[buffer(0)]],
                       constant uint *which [[buffer(1)]],
                       device float *out [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
    const uint at = which[i];
    const uint2 place = uint2(i % 2, i / 2 % 2);
    out[i * 3] = held.lines[at].read(i % 4).x;
    out[i * 3 + 1] = held.layers[at].read(place, i / 4 % 2).x;
    out[i * 3 + 2] = held.volumes[at].read(uint3(place, i / 4 % 2)).x;
}

kernel void held_writes(constant Shapes &held [[buffer(0)]],
                        constant uint *which [[buffer(1)]],
                        device float *out [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    const uint at = which[i];
    const uint2 place = uint2(i % 2, i / 2 % 2);
    held.drawn_lines[at].write(uint4(100 + i, i, 0, 1), i);
    const int4 was = held.kept_layers[at].read(place, i / 4 % 2);
    held.kept_layers[at].write(was - int(i), place, i / 4 % 2);
    out[i] = was.x + held.own;
}
