// Owned MSL for the frames the runtime's device tests draw over and over and compare with the first
// (crates/metal2vulkan-runtime/src/tests/repeated_frames.rs). Every value follows from a vertex id,
// a pixel's or a thread's place and a seed alone, so a frame's texels are the same every time it is
// drawn. One loop, of a fixed count.
#include <metal_stdlib>
using namespace metal;

// Four values in [0, 1], a hash of `n`.
static float4 rf_random(uint n) {
    uint a = n * 0x9E3779B9u + 0x7F4A7C15u;
    a = (a ^ (a >> 15)) * 0x85EBCA6Bu;
    a ^= a >> 13;
    uint b = (a ^ (a >> 16)) * 0xC2B2AE35u;
    b ^= b >> 14;
    return float4(float(a & 0xFFFFu), float(a >> 16), float(b & 0xFFFFu), float(b >> 16)) / 65535.0;
}

// Corner `id % 3` of triangle `id / 3` around a random centre, in clip space: its place, its depth
// (each corner's its own, so triangles cross), and its size from `sizes.x` to `sizes.x + sizes.y`.
static float4 rf_corner(uint id, uint seed, float2 sizes) {
    uint triangle = id / 3u;
    float4 r = rf_random(triangle * 2u + seed);
    float4 q = rf_random(triangle * 2u + 1u + seed);
    float angle = q.x * 6.2831853 + float(id % 3u) * 2.0943951;
    float size = sizes.x + sizes.y * q.y * q.y;
    float2 place = r.xy * 2.0 - 1.0 + size * float2(cos(angle), sin(angle));
    float depth = clamp(r.z + 0.3 * (rf_random(id * 7u + seed).x - 0.5), 0.0, 1.0);
    return float4(place, depth, 1.0);
}

struct RfVaried {
    float4 position [[position]];
    float4 color;
    float2 at;
};

// The scene: triangles of the seed in buffer 0, from 1/40 to 3/20 of the target across.
vertex RfVaried rf_scene_vertex(uint id [[vertex_id]], constant uint &seed [[buffer(0)]]) {
    return RfVaried { rf_corner(id, seed, float2(0.05, 0.25)), rf_random(id * 13u + seed),
        rf_random(id * 5u + seed).xy * 8.0 };
}

fragment float4 rf_scene_fragment(RfVaried in [[stage_in]]) {
    return float4(in.color.rgb * (0.5 + 0.5 * fract(in.at.x)), 0.25 + 0.5 * in.color.a);
}

// The fullscreen triangle, (-1, -1), (3, -1), (-1, 3).
vertex float4 rf_full_vertex(uint id [[vertex_id]]) {
    float2 a = float2(float(id & 1u), float(id >> 1));
    return float4(4.0 * a - 1.0, 0.0, 1.0);
}

// Red, green and blue of the resolved colour at the pixel and 17 right and 9 down of it, and as
// alpha the mean of the pixel's four depth samples, the last read again where the target has fewer.
fragment float4 rf_depth_and_color(float4 position [[position]],
        texture2d<float> color [[texture(0)]], depth2d_ms<float> depth [[texture(1)]]) {
    uint2 at = uint2(position.xy);
    uint2 size = uint2(color.get_width(), color.get_height());
    uint last = depth.get_num_samples() - 1u;
    float mean = 0.25 * (depth.read(at, 0) + depth.read(at, min(1u, last))
        + depth.read(at, min(2u, last)) + depth.read(at, min(3u, last)));
    return float4(0.75 * color.read(at).rgb + 0.25 * color.read((at + uint2(17, 9)) % size).rgb, mean);
}

// A texture's texel at the pixel, half covering what the target holds.
fragment float4 rf_over(float4 position [[position]], texture2d<float> from [[texture(0)]]) {
    return float4(from.read(uint2(position.xy)).rgb, 0.5);
}

// Each texel of texture 0, its channels turned, into texture 1 at the place mirrored in its 8 by 8
// block.
kernel void rf_stir(texture2d<float> from [[texture(0)]],
        texture2d<float, access::write> into [[texture(1)]], uint2 at [[thread_position_in_grid]]) {
    into.write(from.read(at).gbra, at ^ uint2(7));
}

// A vertex a thread: the corner of a triangle an eighth the scene's size, its seed the last of
// 2,048 steps, so that a draw that does not wait for the kernel overtakes it; and the last thread
// the draw's indirect arguments, the vertices of buffer 2.
kernel void rf_make_vertices(device float4 *vertices [[buffer(0)]], device uint *arguments [[buffer(1)]],
        constant uint &count [[buffer(2)]], uint id [[thread_position_in_grid]]) {
    uint seed = id / 3u;
    for (uint step = 0u; step < 2048u; step++) {
        seed = (seed ^ (seed >> 7)) * 1664525u + 1013904223u;
    }
    vertices[id] = rf_corner(id, seed >> 16, float2(0.01, 0.03));
    if (id + 1u == count) {
        arguments[0] = count;
        arguments[1] = 1u;
        arguments[2] = 0u;
        arguments[3] = 0u;
    }
}

// A word a thread: an RGBA8 texel of rows `width` long.
kernel void rf_make_texels(device uint *texels [[buffer(0)]], constant uint &width [[buffer(1)]],
        uint2 at [[thread_position_in_grid]]) {
    uint2 tile = at / 32u;
    texels[at.y * width + at.x] = pack_float_to_unorm4x8(rf_random(tile.y * 64u + tile.x + 9u));
}

// The vertices a kernel wrote.
vertex RfVaried rf_made_vertex(uint id [[vertex_id]], const device float4 *vertices [[buffer(0)]]) {
    return RfVaried { vertices[id], rf_random(id * 13u), rf_random(id * 5u).xy * 4.0 };
}

fragment float4 rf_made_fragment(RfVaried in [[stage_in]], texture2d<float> texels [[texture(0)]],
        sampler filtered [[sampler(0)]]) {
    return texels.sample(filtered, in.at) * in.color;
}

// Texture 0 against texture 1, bit for bit: the texels that differ, counted in the frame's word of
// buffer 0, and one of them in the frame's nine words of buffer 1: its place, x | y << 16, and its
// four channels in each texture.
kernel void rf_compare(texture2d<float> now [[texture(0)]], texture2d<float> first [[texture(1)]],
        device atomic_uint *seen [[buffer(0)]], device uint *texel [[buffer(1)]],
        constant uint &frame [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
    uint4 a = as_type<uint4>(now.read(at));
    uint4 b = as_type<uint4>(first.read(at));
    if (any(a != b) && atomic_fetch_add_explicit(&seen[frame], 1u, memory_order_relaxed) == 0u) {
        device uint *into = texel + frame * 9u;
        into[0] = at.x | at.y << 16;
        into[1] = a.x;
        into[2] = a.y;
        into[3] = a.z;
        into[4] = a.w;
        into[5] = b.x;
        into[6] = b.y;
        into[7] = b.z;
        into[8] = b.w;
    }
}
