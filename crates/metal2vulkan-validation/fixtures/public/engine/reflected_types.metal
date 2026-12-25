// Owned fixture: arguments whose reflection says a kind the other reflected fixtures leave out: the
// texture types of layers, faces and samples together, depth ones among them, the integer and
// `half` texels of each access, arguments a fragment function orders by group, and a structure five
// pointers below its argument buffer. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

kernel void rty_layers(texture1d_array<float> lines [[texture(0)]],
                       texture2d_ms_array<float, access::read> samples [[texture(1)]],
                       texturecube_array<float> cubes [[texture(2)]],
                       depthcube<float> depth_cube [[texture(3)]],
                       depthcube_array<float> depth_cubes [[texture(4)]],
                       depth2d_ms<float> depth_samples [[texture(5)]],
                       depth2d_ms_array<float> depth_sample_layers [[texture(6)]],
                       depth2d<float, access::read> depth_read [[texture(7)]],
                       sampler with [[sampler(3)]], device float *out [[buffer(0)]],
                       uint2 at [[thread_position_in_grid]]) {
    out[at.x] = lines.sample(with, 0.5, 1).x + samples.read(at, 1, 0).x +
                cubes.sample(with, float3(1), 1, level(0)).x +
                depth_cube.sample(with, float3(1), level(0)) +
                depth_cubes.sample(with, float3(1), 1, level(0)) + depth_samples.read(at, 0) +
                depth_sample_layers.read(at, 1, 0) + depth_read.read(at);
}

kernel void rty_texels(texture1d<int, access::write> line [[texture(0)]],
                       texture2d<short, access::read> shorts [[texture(1)]],
                       texture2d<ushort, access::write> ushorts [[texture(2)]],
                       texture2d_array<half, access::write> layers [[texture(3)]],
                       texture3d<uint, access::read> volume [[texture(4)]],
                       texture3d<half, access::write> volume_written [[texture(5)]],
                       texturecube<uint, access::read> cube [[texture(6)]],
                       texturecube_array<float, access::write> cubes [[texture(7)]],
                       texture_buffer<int, access::read_write> words [[texture(8)]],
                       texture_buffer<half, access::write> texels [[texture(9)]],
                       uint2 at [[thread_position_in_grid]]) {
    uint seen = volume.read(uint3(at, 0)).x + cube.read(at, 2).x + uint(shorts.read(at).x);
    line.write(int4(seen), at.x);
    ushorts.write(ushort4(seen), at);
    layers.write(half4(seen), at, 1);
    volume_written.write(half4(seen), uint3(at, 1));
    cubes.write(float4(seen), at, 3, 1);
    words.write(words.read(at.x) + 1, at.x);
    texels.write(half4(seen), at.x);
}

struct Level5 {
    texture2d<float> image;
    float scale;
};
struct Level4 {
    constant Level5 *next;
    device uint *words;
};
struct Level3 {
    constant Level4 *next;
    float2 offsets[3];
};
struct Level2 {
    constant Level3 *next;
    sampler with;
};
struct Level1 {
    constant Level2 *next;
    packed_half3 packed;
    bool flag;
};

kernel void rty_deep(constant Level1 &top [[buffer(1)]], device float4 *out [[buffer(0)]],
                     uint at [[thread_position_in_grid]]) {
    constant Level2 &second = *top.next;
    constant Level3 &third = *second.next;
    constant Level4 &fourth = *third.next;
    constant Level5 &fifth = *fourth.next;
    float4 seen = fifth.image.sample(second.with, third.offsets[at % 3], level(0));
    out[at] = top.flag ? seen * fifth.scale : float4(fourth.words[at]) + float(top.packed[1]);
}

struct Placed {
    float4 at [[position]];
};

vertex Placed rty_vertex(uint v [[vertex_id]]) {
    return {float4(v == 1 ? 3.0 : -1.0, v == 2 ? 3.0 : -1.0, 0.0, 1.0)};
}

fragment float4 rty_ordered(Placed in [[stage_in]],
                            texture2d<uint, access::read_write> counts
                            [[texture(2), raster_order_group(1)]],
                            device uint *words [[buffer(4), raster_order_group(0)]]) {
    uint2 at = uint2(in.at.xy);
    uint seen = counts.read(at).x;
    counts.write(uint4(seen + 1), at);
    words[at.x] += seen;
    return float4(seen);
}
