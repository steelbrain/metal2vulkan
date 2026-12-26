// Owned fixture: what MSL lets a function ask of a bound texture, for every texture type: its
// width, height and depth at a level, its array size, its levels and its samples, and whether it is
// null. A type's answers take eight words of `out`; the sizes of its levels follow the first three
// words in threes. One thread, loop-free.
#include <metal_stdlib>
using namespace metal;

kernel void mts_flat(texture1d<float, access::read> line [[texture(0)]],
                     texture1d_array<float, access::read> lines [[texture(1)]],
                     texture_buffer<float, access::read> buffer [[texture(2)]],
                     texture2d_ms<float, access::read> samples [[texture(3)]],
                     texture2d_ms_array<float, access::read> sample_layers [[texture(4)]],
                     device uint *out [[buffer(0)]]) {
    out[0] = line.get_width();
    out[1] = line.get_num_mip_levels();
    out[2] = is_null_texture(line);
    out[8] = lines.get_width();
    out[9] = lines.get_array_size();
    out[10] = lines.get_num_mip_levels();
    out[11] = is_null_texture(lines);
    out[16] = buffer.get_width();
    out[17] = is_null_texture(buffer);
    out[24] = samples.get_width();
    out[25] = samples.get_height();
    out[26] = samples.get_num_samples();
    out[27] = is_null_texture(samples);
    out[32] = sample_layers.get_width();
    out[33] = sample_layers.get_height();
    out[34] = sample_layers.get_num_samples();
    out[35] = sample_layers.get_array_size();
    out[36] = is_null_texture(sample_layers);
}

#define PLANE_LEVEL(o, x, l)                                                                       \
    (o)[3u * (l)] = x.get_width(l);                                                                \
    (o)[3u * (l) + 1u] = x.get_height(l);

kernel void mts_levels(texture2d<float> plane [[texture(0)]],
                       texture2d_array<float> planes [[texture(1)]],
                       texture3d<float> block [[texture(2)]],
                       texturecube<float> cube [[texture(3)]],
                       texturecube_array<float> cubes [[texture(4)]],
                       device uint *out [[buffer(0)]]) {
    PLANE_LEVEL(out, plane, 0u)
    PLANE_LEVEL(out, plane, 1u)
    PLANE_LEVEL(out, plane, 2u)
    out[9] = plane.get_num_mip_levels();
    out[10] = is_null_texture(plane);
    PLANE_LEVEL(out + 16, planes, 0u)
    PLANE_LEVEL(out + 16, planes, 1u)
    PLANE_LEVEL(out + 16, planes, 2u)
    out[25] = planes.get_num_mip_levels();
    out[26] = planes.get_array_size();
    out[27] = is_null_texture(planes);
    PLANE_LEVEL(out + 32, block, 0u)
    PLANE_LEVEL(out + 32, block, 1u)
    PLANE_LEVEL(out + 32, block, 2u)
    out[34] = block.get_depth(0);
    out[37] = block.get_depth(1);
    out[40] = block.get_depth(2);
    out[41] = block.get_num_mip_levels();
    out[42] = is_null_texture(block);
    PLANE_LEVEL(out + 48, cube, 0u)
    PLANE_LEVEL(out + 48, cube, 1u)
    PLANE_LEVEL(out + 48, cube, 2u)
    out[57] = cube.get_num_mip_levels();
    out[58] = is_null_texture(cube);
    PLANE_LEVEL(out + 64, cubes, 0u)
    PLANE_LEVEL(out + 64, cubes, 1u)
    PLANE_LEVEL(out + 64, cubes, 2u)
    out[73] = cubes.get_num_mip_levels();
    out[74] = cubes.get_array_size();
    out[75] = is_null_texture(cubes);
}

kernel void mts_depth(depth2d<float> plane [[texture(0)]],
                      depth2d_array<float> planes [[texture(1)]],
                      depthcube<float> cube [[texture(2)]],
                      depthcube_array<float> cubes [[texture(3)]],
                      depth2d_ms<float, access::read> samples [[texture(4)]],
                      depth2d_ms_array<float, access::read> sample_layers [[texture(5)]],
                      device uint *out [[buffer(0)]]) {
    PLANE_LEVEL(out, plane, 0u)
    PLANE_LEVEL(out, plane, 1u)
    PLANE_LEVEL(out, plane, 2u)
    out[9] = plane.get_num_mip_levels();
    out[10] = is_null_texture(plane);
    PLANE_LEVEL(out + 16, planes, 0u)
    PLANE_LEVEL(out + 16, planes, 1u)
    PLANE_LEVEL(out + 16, planes, 2u)
    out[25] = planes.get_num_mip_levels();
    out[26] = planes.get_array_size();
    out[27] = is_null_texture(planes);
    PLANE_LEVEL(out + 32, cube, 0u)
    PLANE_LEVEL(out + 32, cube, 1u)
    PLANE_LEVEL(out + 32, cube, 2u)
    out[41] = cube.get_num_mip_levels();
    out[42] = is_null_texture(cube);
    PLANE_LEVEL(out + 48, cubes, 0u)
    PLANE_LEVEL(out + 48, cubes, 1u)
    PLANE_LEVEL(out + 48, cubes, 2u)
    out[57] = cubes.get_num_mip_levels();
    out[58] = cubes.get_array_size();
    out[59] = is_null_texture(cubes);
    out[64] = samples.get_width();
    out[65] = samples.get_height();
    out[66] = samples.get_num_samples();
    out[67] = is_null_texture(samples);
    out[72] = sample_layers.get_width();
    out[73] = sample_layers.get_height();
    out[74] = sample_layers.get_num_samples();
    out[75] = sample_layers.get_array_size();
    out[76] = is_null_texture(sample_layers);
}

// Whether a null texture of each type is null: thread t compares the types whose bit pick[t] sets
// with the null handle in place of the bound one.
#define EITHER(k, type, x) out[16u * t + (k)] = is_null_texture((p >> (k)) & 1u ? type() : x);

kernel void mts_null(texture1d<float, access::read> line [[texture(0)]],
                     texture1d_array<float, access::read> lines [[texture(1)]],
                     texture2d<float> plane [[texture(2)]],
                     texture2d_array<float> planes [[texture(3)]],
                     texture3d<float> block [[texture(4)]],
                     texturecube<float> cube [[texture(5)]],
                     texturecube_array<float> cubes [[texture(6)]],
                     texture_buffer<float, access::read> buffer [[texture(7)]],
                     device const uint *pick [[buffer(0)]], device uint *out [[buffer(1)]],
                     uint t [[thread_position_in_grid]]) {
    uint p = pick[t];
    using Line = texture1d<float, access::read>;
    using Lines = texture1d_array<float, access::read>;
    using Buffer = texture_buffer<float, access::read>;
    EITHER(0u, Line, line)
    EITHER(1u, Lines, lines)
    EITHER(2u, texture2d<float>, plane)
    EITHER(3u, texture2d_array<float>, planes)
    EITHER(4u, texture3d<float>, block)
    EITHER(5u, texturecube<float>, cube)
    EITHER(6u, texturecube_array<float>, cubes)
    EITHER(7u, Buffer, buffer)
}

kernel void mts_null_depth(depth2d<float> plane [[texture(0)]],
                           depth2d_array<float> planes [[texture(1)]],
                           depthcube<float> cube [[texture(2)]],
                           depthcube_array<float> cubes [[texture(3)]],
                           device const uint *pick [[buffer(0)]], device uint *out [[buffer(1)]],
                           uint t [[thread_position_in_grid]]) {
    uint p = pick[t];
    EITHER(0u, depth2d<float>, plane)
    EITHER(1u, depth2d_array<float>, planes)
    EITHER(2u, depthcube<float>, cube)
    EITHER(3u, depthcube_array<float>, cubes)
}

kernel void mts_null_samples(texture2d_ms<float, access::read> samples [[texture(0)]],
                             texture2d_ms_array<float, access::read> layers [[texture(1)]],
                             depth2d_ms<float, access::read> depths [[texture(2)]],
                             depth2d_ms_array<float, access::read> depth_layers [[texture(3)]],
                             device const uint *pick [[buffer(0)]], device uint *out [[buffer(1)]],
                             uint t [[thread_position_in_grid]]) {
    uint p = pick[t];
    using Samples = texture2d_ms<float, access::read>;
    using Layers = texture2d_ms_array<float, access::read>;
    using Depths = depth2d_ms<float, access::read>;
    using DepthLayers = depth2d_ms_array<float, access::read>;
    EITHER(0u, Samples, samples)
    EITHER(1u, Layers, layers)
    EITHER(2u, Depths, depths)
    EITHER(3u, DepthLayers, depth_layers)
}
