// Textures of extended range with a third coordinate: an array sampled at a slice, and a volume
// written, read, sampled and asked its size.
#include <metal_stdlib>
using namespace metal;

kernel void ed_array(texture2d_array<float> from [[texture(0)]], constant float4 *at [[buffer(0)]],
                     device float4 *out [[buffer(1)]], uint i [[thread_position_in_grid]],
                     uint count [[threads_per_grid]]) {
    constexpr sampler clamped(filter::linear);
    constexpr sampler repeated(filter::linear, address::repeat);
    constexpr sampler nearest(filter::nearest);
    out[i] = from.sample(clamped, at[i].xy, uint(at[i].z), level(0));
    out[count + i] = from.sample(repeated, at[i].xy, uint(at[i].z), level(0));
    out[2 * count + i] = from.sample(nearest, at[i].xy, uint(at[i].z), level(0));
}

kernel void ed_write(texture3d<float, access::write> to [[texture(0)]],
                     constant uint &slice [[buffer(0)]], uint2 at [[thread_position_in_grid]]) {
    to.write(float4(at.x, at.y, 1.5, 4) / 4 - 0.25, uint3(at, slice));
}

kernel void ed_read(texture3d<float> from [[texture(0)]], device float4 *out [[buffer(0)]],
                    device uint4 *size [[buffer(1)]], uint3 at [[thread_position_in_grid]],
                    uint3 grid [[threads_per_grid]]) {
    constexpr sampler nearest(filter::nearest);
    uint i = 2 * ((at.z * grid.y + at.y) * grid.x + at.x);
    out[i] = from.read(at);
    out[i + 1] = from.sample(nearest, (float3(at) + 0.5) / float3(grid), level(0));
    if (i == 0) {
        *size = uint4(from.get_width(), from.get_height(), from.get_depth(),
                      from.get_num_mip_levels());
    }
}
