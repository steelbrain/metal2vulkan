// Owned fixture: reads, writes, samples and gathers of textures of every shape and every type of
// texel, at 32-bit and at 16-bit coordinates, and what a texture's size is.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// A thread copies one texel of each of six textures to another place of six others, so that a
// coordinate taken for another moves a texel.
#define SIX(SHAPE, ACCESS, NAME, FIRST)                                                              \
    SHAPE<half, access::ACCESS> NAME##0 [[texture(FIRST)]],                                          \
    SHAPE<float, access::ACCESS> NAME##1 [[texture(FIRST + 1)]],                                     \
    SHAPE<short, access::ACCESS> NAME##2 [[texture(FIRST + 2)]],                                     \
    SHAPE<ushort, access::ACCESS> NAME##3 [[texture(FIRST + 3)]],                                    \
    SHAPE<int, access::ACCESS> NAME##4 [[texture(FIRST + 4)]],                                       \
    SHAPE<uint, access::ACCESS> NAME##5 [[texture(FIRST + 5)]]
#define BARE(...) __VA_ARGS__
#define MOVE(I, FROM, TO) to##I.write(from##I.read FROM, BARE TO);
#define COPY(NAME, SHAPE, W, FROM, TO)                                                               \
    kernel void NAME(SIX(SHAPE, read, from, 0), SIX(SHAPE, write, to, 6),                            \
                     uint3 t [[thread_position_in_grid]]) {                                          \
        typedef W Index;                                                                             \
        vec<W, 3> at = vec<W, 3>(t);                                                                 \
        MOVE(0, FROM, TO) MOVE(1, FROM, TO) MOVE(2, FROM, TO)                                        \
        MOVE(3, FROM, TO) MOVE(4, FROM, TO) MOVE(5, FROM, TO)                                        \
    }
#define BOTH(NAME, SHAPE, FROM, ...)                                                                 \
    COPY(NAME##_at_32_bits, SHAPE, uint, FROM, (__VA_ARGS__))                                        \
    COPY(NAME##_at_16_bits, SHAPE, ushort, FROM, (__VA_ARGS__))
// Textures of 4 texels a line, 4 lines, and 3 layers or 4 slices; a cube's faces go round by one.
BOTH(line, texture1d, (at.x), Index(3 - at.x))
BOTH(lines, texture1d_array, (at.x, at.z), Index(3 - at.x), Index(2 - at.z))
BOTH(row, texture_buffer, (at.x), Index(3 - at.x))
BOTH(plane, texture2d, (at.xy), 3 - at.xy)
BOTH(planes, texture2d_array, (at.xy, at.z), 3 - at.xy, Index(2 - at.z))
BOTH(block, texture3d, (at), 3 - at)
BOTH(cube, texturecube, (at.xy, at.z), 3 - at.xy, Index((at.z + 1) % 6))
BOTH(cubes, texturecube_array, (at.xy, Index(at.z % 6), Index(at.z / 6)), 3 - at.xy, Index((at.z + 1) % 6), Index(1 - at.z / 6))

// A thread samples each of six textures at the middle of a texel, at level 0 and at the level its
// gradients name, and gathers four texels around a corner. The sampler is nearest.
#define TAKE(CALL)                                                                                   \
    *out++ = float4(image0.CALL); *out++ = float4(image1.CALL); *out++ = float4(image2.CALL);        \
    *out++ = float4(image3.CALL); *out++ = float4(image4.CALL); *out++ = float4(image5.CALL);
#define SAMPLED(NAME, SHAPE, CALLS, ...)                                                             \
    kernel void NAME(SIX(SHAPE, sample, image, 0), sampler s [[sampler(0)]],                         \
                     device float4 *out [[buffer(0)]], uint t [[thread_position_in_grid]]) {         \
        __VA_ARGS__;                                                                                 \
        out += 6 * CALLS * t;
// The middle of a texel of a level 4 wide, and the corner of the four in the middle of a face.
static float middle(uint i) {
    return (float(i % 4) + 0.5f) / 4;
}
// Two texels of level 0 a pixel: level 1.
constant float pace = 0.5f;

SAMPLED(sampled_line, texture1d, 1, float x = middle(t))
    TAKE(sample(s, x))
}
SAMPLED(sampled_lines, texture1d_array, 1, float x = middle(t))
    TAKE(sample(s, x, t % 3))
}
SAMPLED(sampled_plane, texture2d, 3, float2 at = float2(middle(t), middle(3 * t + 1)))
    TAKE(sample(s, at, level(0)))
    TAKE(sample(s, at, gradient2d(float2(pace, 0), float2(0, pace))))
    TAKE(gather(s, float2(0.5f, 0.25f), int2(0), component::y))
}
SAMPLED(sampled_planes, texture2d_array, 3, float2 at = float2(middle(t), middle(3 * t + 1)); uint layer = t % 3)
    TAKE(sample(s, at, layer, level(0)))
    TAKE(sample(s, at, layer, gradient2d(float2(pace, 0), float2(0, pace))))
    TAKE(gather(s, float2(0.5f, 0.25f), layer, int2(0), component::y))
}
SAMPLED(sampled_block, texture3d, 2, float3 at = float3(middle(t), middle(3 * t + 1), middle(t + 2)))
    TAKE(sample(s, at, level(0)))
    TAKE(sample(s, at, gradient3d(float3(pace, 0, 0), float3(0, pace, 0))))
}

// The direction to a place of a cube's face, and the steps across the face there.
struct Toward {
    float3 to, across, down;
};
static Toward face(uint f, float2 at) {
    at = 2 * at - 1;
    switch (f % 6) {
    case 0: return {float3(1, -at.y, -at.x), float3(0, 0, -1), float3(0, -1, 0)};
    case 1: return {float3(-1, -at.y, at.x), float3(0, 0, 1), float3(0, -1, 0)};
    case 2: return {float3(at.x, 1, at.y), float3(1, 0, 0), float3(0, 0, 1)};
    case 3: return {float3(at.x, -1, -at.y), float3(1, 0, 0), float3(0, 0, -1)};
    case 4: return {float3(at.x, -at.y, 1), float3(1, 0, 0), float3(0, -1, 0)};
    default: return {float3(-at.x, -at.y, -1), float3(-1, 0, 0), float3(0, -1, 0)};
    }
}
SAMPLED(sampled_cube, texturecube, 3, Toward at = face(t, float2(middle(t), middle(3 * t + 1))))
    TAKE(sample(s, at.to, level(0)))
    TAKE(sample(s, at.to, gradientcube(2 * pace * at.across, 2 * pace * at.down)))
    TAKE(gather(s, face(t, float2(0.5f, 0.25f)).to, component::y))
}
SAMPLED(sampled_cubes, texturecube_array, 3, Toward at = face(t, float2(middle(t), middle(3 * t + 1))); uint cube = t / 6)
    TAKE(sample(s, at.to, cube, level(0)))
    TAKE(sample(s, at.to, cube, gradientcube(2 * pace * at.across, 2 * pace * at.down)))
    TAKE(gather(s, face(t, float2(0.5f, 0.25f)).to, cube, component::y))
}

// Every size a texture of each shape has, of level 1 where it has levels.
kernel void sizes(texture1d<float> a [[texture(0)]], texture1d_array<float> b [[texture(1)]],
                  texture_buffer<float> c [[texture(2)]], texture2d<float> d [[texture(3)]],
                  texture2d_array<float> e [[texture(4)]], texture3d<float> f [[texture(5)]],
                  texturecube<float> g [[texture(6)]], texturecube_array<float> h [[texture(7)]],
                  depth2d<float> i [[texture(8)]], depth2d_array<float> j [[texture(9)]],
                  depthcube<float> k [[texture(10)]], depthcube_array<float> l [[texture(11)]],
                  device uint4 *out [[buffer(0)]]) {
    out[0] = uint4(a.get_width(), 0, 0, 0);
    out[1] = uint4(b.get_width(), 0, b.get_array_size(), 0);
    out[2] = uint4(c.get_width(), 0, 0, 0);
    out[3] = uint4(d.get_width(1), d.get_num_mip_levels(), d.get_height(1), 0);
    out[4] = uint4(e.get_width(1), e.get_num_mip_levels(), e.get_height(1), e.get_array_size());
    out[5] = uint4(f.get_width(1), f.get_num_mip_levels(), f.get_height(1), f.get_depth(1));
    out[6] = uint4(g.get_width(1), g.get_num_mip_levels(), g.get_height(1), 0);
    out[7] = uint4(h.get_width(1), h.get_num_mip_levels(), h.get_height(1), h.get_array_size());
    out[8] = uint4(i.get_width(1), i.get_num_mip_levels(), i.get_height(1), 0);
    out[9] = uint4(j.get_width(1), j.get_num_mip_levels(), j.get_height(1), j.get_array_size());
    out[10] = uint4(k.get_width(1), k.get_num_mip_levels(), k.get_height(1), 0);
    out[11] = uint4(l.get_width(1), l.get_num_mip_levels(), l.get_height(1), l.get_array_size());
}

// The level counts of 1D textures, which MSL says are always 0. Metal's are 1.
kernel void levels_of_lines(texture1d<float> a [[texture(0)]], texture1d_array<float> b [[texture(1)]],
                            device uint2 &out [[buffer(0)]]) {
    out = uint2(a.get_num_mip_levels(), b.get_num_mip_levels());
}

// A depth texture's texels, at coordinates of both widths.
kernel void depth_texels(depth2d<float, access::read> image [[texture(0)]], device float2 *out [[buffer(0)]],
                         uint t [[thread_position_in_grid]]) {
    uint2 at = uint2(t % 4, t / 4);
    out[t] = float2(image.read(at), image.read(ushort2(3 - at)));
}
