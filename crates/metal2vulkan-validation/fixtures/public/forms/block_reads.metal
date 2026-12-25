// metal-std: metal4.1
// metal-macos-min: 27.0
// Owned fixture: Metal 4.1's block reads of every shape of texture but the 2D ones
// (engine/kernel_block_read holds those): two texels beside each other, or one below the other, in
// one call. Each thread stores the texels of its own block.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

kernel void block_of_a_line(texture1d<float, access::read> image [[texture(0)]],
                            device float4 *out [[buffer(0)]],
                            uint t [[thread_position_in_grid]]) {
    auto pair = image.block_read<2, 1>(int(2 * t + 1));
    out[2 * t] = pair.value<0, 0>();
    out[2 * t + 1] = pair.value<1, 0>();
}

kernel void block_of_a_line_of_an_array(texture1d_array<uint, access::read> image [[texture(0)]],
                                        device uint4 *out [[buffer(0)]],
                                        uint t [[thread_position_in_grid]]) {
    auto pair = image.block_read<2, 1>(int(t), t & 1);
    out[2 * t] = pair.value<0, 0>();
    out[2 * t + 1] = pair.value<1, 0>();
}

kernel void block_of_a_texture_buffer(texture_buffer<float, access::read> image [[texture(0)]],
                                      device float4 *out [[buffer(0)]],
                                      uint t [[thread_position_in_grid]]) {
    auto pair = image.block_read<2, 1>(int(3 * t));
    out[2 * t] = pair.value<0, 0>();
    out[2 * t + 1] = pair.value<1, 0>();
}

kernel void block_of_a_cube_face(texturecube<float, access::read> image [[texture(0)]],
                                 device float4 *out [[buffer(0)]],
                                 uint t [[thread_position_in_grid]]) {
    auto pair = image.block_read<2, 1>(int2(t, 1), t + 1);
    auto column = image.block_read<1, 2>(int2(1, t & 1), t + 1, t & 1);
    out[4 * t] = pair.value<0, 0>();
    out[4 * t + 1] = pair.value<1, 0>();
    out[4 * t + 2] = column.value<0, 0>();
    out[4 * t + 3] = column.value<0, 1>();
}

kernel void block_of_a_cube_array_face(texturecube_array<float, access::read> image [[texture(0)]],
                                       device float4 *out [[buffer(0)]],
                                       uint t [[thread_position_in_grid]]) {
    auto pair = image.block_read<2, 1>(int2(t, 1), 5 - t, t & 1);
    out[2 * t] = pair.value<0, 0>();
    out[2 * t + 1] = pair.value<1, 0>();
}

kernel void block_of_a_depth_layer(depth2d_array<float, access::read> image [[texture(0)]],
                                   device float *out [[buffer(0)]],
                                   uint t [[thread_position_in_grid]]) {
    auto pair = image.block_read<2, 1>(int2(t, 2), t & 1, int2(1, -1));
    auto column = image.block_read<1, 2>(int2(t, 1), t & 1);
    out[4 * t] = pair.value<0, 0>();
    out[4 * t + 1] = pair.value<1, 0>();
    out[4 * t + 2] = column.value<0, 0>();
    out[4 * t + 3] = column.value<0, 1>();
}

kernel void block_of_a_depth_cube_face(depthcube<float, access::read> image [[texture(0)]],
                                       device float *out [[buffer(0)]],
                                       uint t [[thread_position_in_grid]]) {
    auto pair = image.block_read<2, 1>(int2(t, 1), t + 2);
    out[2 * t] = pair.value<0, 0>();
    out[2 * t + 1] = pair.value<1, 0>();
}

kernel void block_of_a_depth_cube_array_face(depthcube_array<float, access::read> image [[texture(0)]],
                                             device float *out [[buffer(0)]],
                                             uint t [[thread_position_in_grid]]) {
    auto pair = image.block_read<2, 1>(int2(t, 0), t, t & 1);
    out[2 * t] = pair.value<0, 0>();
    out[2 * t + 1] = pair.value<1, 0>();
}
