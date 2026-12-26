// Owned fixture: the functions of the conformance cases that make one copy for each two options a
// program sets together (`option_pairs`): what writes the texels or the bytes a copy reads, and what
// reads the ones it wrote. A texel's code is the top bits of its place's hash (`pick_bits`). Every
// channel is 0 or 1, so no conversion rounds.
#include <metal_stdlib>
using namespace metal;

// Whether the texture is a volume, and the plane of it.
constant bool of_volume [[function_constant(8)]];
constant uint volume_plane [[function_constant(9)]];
constant bool of_flat = !of_volume;
// The texels along each side of a square that share a code.
constant uint grain [[function_constant(10)]];

static uint pick_bits(uint2 at, uint sample, uint word) {
    at /= grain;
    return (at.x + at.y * 8 + sample * 64 + word) * 2654435761u;
}

static float4 pick_color(uint bits) {
    return float4((uint4(bits) >> uint4(31, 30, 29, 28)) & 1u);
}

struct PickWhole {
    float4 position [[position]];
};

// A triangle over the whole target, at the depth 1.
vertex PickWhole pick_whole(uint corner [[vertex_id]]) {
    PickWhole out;
    out.position = float4(corner == 1 ? 3.0 : -1.0, corner == 2 ? 3.0 : -1.0, 1.0, 1.0);
    return out;
}

// What a pass writes: colours, whole numbers, or for a depth or a stencil the fragments whose top bit
// is set; `_each` a code of its own for each sample.
fragment float4 pick_float(PickWhole in [[stage_in]], constant uint& word [[buffer(0)]]) {
    return pick_color(pick_bits(uint2(in.position.xy), 0, word));
}

fragment uint4 pick_uint(PickWhole in [[stage_in]], constant uint& word [[buffer(0)]]) {
    return uint4(pick_bits(uint2(in.position.xy), 0, word));
}

fragment void pick_kept(PickWhole in [[stage_in]], constant uint& word [[buffer(0)]]) {
    if (pick_bits(uint2(in.position.xy), 0, word) >> 31 == 0) {
        discard_fragment();
    }
}

fragment float4 pick_float_each(PickWhole in [[stage_in]], uint sample [[sample_id]],
                                constant uint& word [[buffer(0)]]) {
    return pick_color(pick_bits(uint2(in.position.xy), sample, word));
}

fragment uint4 pick_uint_each(PickWhole in [[stage_in]], uint sample [[sample_id]],
                              constant uint& word [[buffer(0)]]) {
    return uint4(pick_bits(uint2(in.position.xy), sample, word));
}

fragment void pick_kept_each(PickWhole in [[stage_in]], uint sample [[sample_id]],
                             constant uint& word [[buffer(0)]]) {
    if (pick_bits(uint2(in.position.xy), sample, word) >> 31 == 0) {
        discard_fragment();
    }
}

// What a kernel writes.
kernel void pick_fill(texture2d<float, access::write> into
                          [[texture(0), function_constant(of_flat)]],
                      texture3d<float, access::write> volume
                          [[texture(0), function_constant(of_volume)]],
                      constant uint& word [[buffer(0)]], uint2 at [[thread_position_in_grid]]) {
    float4 color = pick_color(pick_bits(at, 0, word));
    if (of_volume) {
        volume.write(color, uint3(at, volume_plane));
    } else {
        into.write(color, at);
    }
}

kernel void pick_fill_uint(texture2d<uint, access::write> into
                               [[texture(0), function_constant(of_flat)]],
                           texture3d<uint, access::write> volume
                               [[texture(0), function_constant(of_volume)]],
                           constant uint& word [[buffer(0)]],
                           uint2 at [[thread_position_in_grid]]) {
    uint4 color = uint4(pick_bits(at, 0, word));
    if (of_volume) {
        volume.write(color, uint3(at, volume_plane));
    } else {
        into.write(color, at);
    }
}

// What a kernel reads, a word a texel: eight bits a channel, exact for channels of 0 and 1.
static uint pick_packed(float4 color) {
    uint4 bits = uint4(rint(color * 255.0));
    return bits.r | bits.g << 8 | bits.b << 16 | bits.a << 24;
}

kernel void pick_read(texture2d<float> from [[texture(0), function_constant(of_flat)]],
                      texture3d<float> volume [[texture(0), function_constant(of_volume)]],
                      device uint* into [[buffer(0)]], uint2 at [[thread_position_in_grid]]) {
    into[at.y * 8 + at.x] =
        pick_packed(of_volume ? volume.read(uint3(at, volume_plane)) : from.read(at));
}

kernel void pick_read_uint(texture2d<uint> from [[texture(0), function_constant(of_flat)]],
                           texture3d<uint> volume [[texture(0), function_constant(of_volume)]],
                           device uint* into [[buffer(0)]], uint2 at [[thread_position_in_grid]]) {
    into[at.y * 8 + at.x] = (of_volume ? volume.read(uint3(at, volume_plane)) : from.read(at)).x;
}

kernel void pick_read_depth(depth2d<float> from [[texture(0)]], device uint* into [[buffer(0)]],
                            uint2 at [[thread_position_in_grid]]) {
    into[at.y * 8 + at.x] = uint(rint(from.read(at) * 255.0));
}

// Each of four samples, 64 words behind the one before.
kernel void pick_read_each(texture2d_ms<float> from [[texture(0)]], device uint* into [[buffer(0)]],
                           uint2 at [[thread_position_in_grid]]) {
    for (uint sample = 0; sample < 4; sample++) {
        into[sample * 64 + at.y * 8 + at.x] = pick_packed(from.read(at, sample));
    }
}

kernel void pick_read_uint_each(texture2d_ms<uint> from [[texture(0)]],
                                device uint* into [[buffer(0)]],
                                uint2 at [[thread_position_in_grid]]) {
    for (uint sample = 0; sample < 4; sample++) {
        into[sample * 64 + at.y * 8 + at.x] = from.read(at, sample).x;
    }
}

kernel void pick_read_depth_each(depth2d_ms<float> from [[texture(0)]],
                                 device uint* into [[buffer(0)]],
                                 uint2 at [[thread_position_in_grid]]) {
    for (uint sample = 0; sample < 4; sample++) {
        into[sample * 64 + at.y * 8 + at.x] = uint(rint(from.read(at, sample) * 255.0));
    }
}

// What a draw samples, at the middles of the texels of an 8x8 texture, and in the middle of one plane
// of four.
constexpr sampler pick_nearest(coord::normalized, filter::nearest, address::clamp_to_edge);

static float3 pick_middle(float4 position) {
    return float3(position.xy / 8.0, (float(volume_plane) + 0.5) / 4.0);
}

fragment float4 pick_sampled(PickWhole in [[stage_in]],
                             texture2d<float> from [[texture(0), function_constant(of_flat)]],
                             texture3d<float> volume
                                 [[texture(0), function_constant(of_volume)]]) {
    float4 color = of_volume ? volume.sample(pick_nearest, pick_middle(in.position))
                             : from.sample(pick_nearest, in.position.xy / 8.0);
    return unpack_unorm4x8_to_float(pick_packed(color));
}

fragment float4 pick_sampled_uint(PickWhole in [[stage_in]],
                                  texture2d<uint> from [[texture(0), function_constant(of_flat)]],
                                  texture3d<uint> volume
                                      [[texture(0), function_constant(of_volume)]]) {
    uint4 color = of_volume ? volume.sample(pick_nearest, pick_middle(in.position))
                            : from.sample(pick_nearest, in.position.xy / 8.0);
    return unpack_unorm4x8_to_float(color.x);
}

fragment float4 pick_sampled_depth(PickWhole in [[stage_in]], depth2d<float> from [[texture(0)]]) {
    return float4(from.sample(pick_nearest, in.position.xy / 8.0));
}

// The copy of `count` words, by a kernel, a thread each, and by the 64 fragments of a pass, at most
// eight each.
kernel void pick_moved(device const uint* from [[buffer(0)]], device uint* into [[buffer(1)]],
                       uint at [[thread_position_in_grid]]) {
    into[at] = from[at];
}

fragment float4 pick_stored(PickWhole in [[stage_in]], device const uint* from [[buffer(0)]],
                            device uint* into [[buffer(1)]], constant uint& count [[buffer(2)]]) {
    uint2 pixel = uint2(in.position.xy);
    uint first = pixel.y * 8 + pixel.x;
    for (uint at = first; at < min(count, 512u); at += 64) {
        into[at] = from[at];
    }
    return float4(1.0);
}
