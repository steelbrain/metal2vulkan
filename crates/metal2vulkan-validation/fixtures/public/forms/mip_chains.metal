// Owned fixture: samples, comparisons, gathers and reads of textures of several levels, whose levels
// and texels each hold their own numbers, at levels, biases, least levels, gradients and offsets that
// each move the answer. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

#define SIX(SHAPE)                                                                                   \
    SHAPE<half> image0 [[texture(0)]], SHAPE<float> image1 [[texture(1)]],                           \
    SHAPE<short> image2 [[texture(2)]], SHAPE<ushort> image3 [[texture(3)]],                         \
    SHAPE<int> image4 [[texture(4)]], SHAPE<uint> image5 [[texture(5)]],                             \
    sampler s [[sampler(0)]], sampler blend [[sampler(1)]]

// Each answer has a run of sixteen places. `s` is nearest between texels and between levels, `blend`
// linear between both.
#define KEEP(VALUE) { float4 value = float4(VALUE); if (mine) out[16 * n + t] = value; n++; }
#define TAKE(CALL)                                                                                   \
    KEEP(image0.CALL) KEEP(image1.CALL) KEEP(image2.CALL)                                            \
    KEEP(image3.CALL) KEEP(image4.CALL) KEEP(image5.CALL)
#define MIX(CALL) KEEP(image0.CALL) KEEP(image1.CALL)

// Sixteen places of a square of sixteen texels, each the middle of one.
static float2 place(uint t) {
    return float2(4 * (t % 4) + 1.5f, 4 * (t / 4) + 2.5f) / 16;
}
// Sixteen places that are the middle of a texel of level 2, and a corner of level 1's.
static float2 apart(uint t) {
    return float2(t % 4 + 0.5f, t / 4 + 0.5f) / 4;
}
// The corner between four texels of level 0.
static float2 corner(uint t) {
    return float2(4 * (t % 4) + 1, 4 * (t / 4) + 2) / 16;
}

#define THREADS(NAME, IMAGES)                                                                        \
    kernel void NAME(IMAGES, device float4 *out [[buffer(0)]], uint t [[thread_position_in_grid]]) { \
        bool mine = true;                                                                            \
        uint n = 0;

// A pixel of a target of sixteen by sixteen, one level 0 texel each: sixteen of the pixels answer.
struct Covered {
    float4 at [[position]];
};
vertex Covered cover(uint i [[vertex_id]]) {
    return {float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0, 1)};
}
#define PIXELS(NAME, IMAGES)                                                                         \
    fragment void NAME(IMAGES, device float4 *out [[buffer(0)]], Covered in [[stage_in]]) {          \
        uint2 pixel = uint2(in.at.xy);                                                               \
        bool mine = all(pixel % 4 == uint2(1, 2));                                                   \
        uint t = pixel.x / 4 + 4 * (pixel.y / 4);                                                    \
        float2 at = in.at.xy / 16;                                                                   \
        uint n = 0;

// Texels of level 0 a step, and eight of them: level 3.
constant float pace = 1.0f / 16;
constant float leap = 8.0f / 16;
#define ACROSS(BY) float2(BY, 0), float2(0, BY)

THREADS(plane_threads, SIX(texture2d))
    float2 at = place(t);
    TAKE(sample(s, at, level(0)))
    TAKE(sample(s, at, level(3)))
    TAKE(sample(s, at, level(1), int2(1, -2)))
    TAKE(sample(s, at, gradient2d(ACROSS(pace))))
    TAKE(sample(s, at, gradient2d(ACROSS(leap))))
    TAKE(sample(s, at, gradient2d(float2(pace, 0), float2(0, leap)), int2(-1, 1)))
    TAKE(sample(s, at, gradient2d(ACROSS(pace)), min_lod_clamp(3)))
    TAKE(sample(s, at, gradient2d(ACROSS(pace)), min_lod_clamp(0), int2(3, 1)))
    MIX(sample(blend, apart(t), level(1.25f)))
    MIX(sample(blend, apart(t), level(2)))
    TAKE(gather(s, corner(t), int2(0), component::x))
    TAKE(gather(s, corner(t), int2(1, -2), component::y))
    TAKE(gather(s, corner(t), int2(-3, 2), component::z))
    TAKE(gather(s, corner(t), int2(0, 1), component::w))
    TAKE(read(uint2(t % 4, t / 4), 1))
    TAKE(read(ushort2(t % 4, t / 4), 2))
}
PIXELS(plane_pixels, SIX(texture2d))
    TAKE(sample(s, at))
    TAKE(sample(s, at, bias(3)))
    TAKE(sample(s, at, bias(1), int2(1, -2)))
    TAKE(sample(s, at, min_lod_clamp(3)))
    TAKE(sample(s, 8 * at, bias(-3)))
    TAKE(sample(s, at, bias(0), min_lod_clamp(3), int2(1, 0)))
    MIX(sample(blend, at, bias(2.25f)))
}

THREADS(planes_threads, SIX(texture2d_array))
    float2 at = place(t);
    uint layer = t % 3;
    TAKE(sample(s, at, layer, level(0)))
    TAKE(sample(s, at, layer, level(3)))
    TAKE(sample(s, at, layer, level(1), int2(1, -2)))
    TAKE(sample(s, at, layer, gradient2d(ACROSS(pace))))
    TAKE(sample(s, at, layer, gradient2d(ACROSS(leap))))
    TAKE(sample(s, at, layer, gradient2d(float2(pace, 0), float2(0, leap)), int2(-1, 1)))
    TAKE(sample(s, at, layer, gradient2d(ACROSS(pace)), min_lod_clamp(3)))
    TAKE(sample(s, at, layer, gradient2d(ACROSS(pace)), min_lod_clamp(0), int2(3, 1)))
    MIX(sample(blend, apart(t), layer, level(1.25f)))
    MIX(sample(blend, apart(t), layer, level(2)))
    TAKE(gather(s, corner(t), layer, int2(0), component::x))
    TAKE(gather(s, corner(t), layer, int2(1, -2), component::y))
    TAKE(gather(s, corner(t), layer, int2(-3, 2), component::z))
    TAKE(gather(s, corner(t), layer, int2(0, 1), component::w))
    TAKE(read(uint2(t % 4, t / 4), layer, 1))
    TAKE(read(ushort2(t % 4, t / 4), ushort(layer), 2))
}
PIXELS(planes_pixels, SIX(texture2d_array))
    uint layer = t % 3;
    TAKE(sample(s, at, layer))
    TAKE(sample(s, at, layer, bias(3)))
    TAKE(sample(s, at, layer, bias(1), int2(1, -2)))
    TAKE(sample(s, at, layer, min_lod_clamp(3)))
    TAKE(sample(s, 8 * at, layer, bias(-3)))
    TAKE(sample(s, at, layer, bias(0), min_lod_clamp(3), int2(1, 0)))
    MIX(sample(blend, at, layer, bias(2.25f)))
}

// A third coordinate that differs from the other two at every level.
static float depth_of(uint t) {
    return (5 * t % 16 + 0.5f) / 16;
}
#define THROUGH(BY) float3(BY, 0, 0), float3(0, 0, BY)
THREADS(block_threads, SIX(texture3d))
    float3 at = float3(place(t), depth_of(t));
    TAKE(sample(s, at, level(0)))
    TAKE(sample(s, at, level(3)))
    TAKE(sample(s, at, level(1), int3(1, -2, 3)))
    TAKE(sample(s, at, gradient3d(THROUGH(pace))))
    TAKE(sample(s, at, gradient3d(THROUGH(leap))))
    TAKE(sample(s, at, gradient3d(float3(0, pace, 0), float3(0, 0, leap)), int3(-1, 1, 2)))
    TAKE(sample(s, at, gradient3d(THROUGH(pace)), min_lod_clamp(3)))
    TAKE(sample(s, at, gradient3d(THROUGH(pace)), min_lod_clamp(0), int3(3, 1, -1)))
    MIX(sample(blend, float3(apart(t), 0.375f), level(1.25f)))
    MIX(sample(blend, float3(apart(t), 0.375f), level(2)))
    TAKE(read(uint3(t % 4, t / 4, 5 * t % 4), 1))
    TAKE(read(ushort3(t % 4, t / 4, 7 * t % 4), 2))
}
PIXELS(block_pixels, SIX(texture3d))
    float3 to = float3(at, depth_of(t));
    TAKE(sample(s, to))
    TAKE(sample(s, to, bias(3)))
    TAKE(sample(s, to, bias(1), int3(1, -2, 3)))
    TAKE(sample(s, to, min_lod_clamp(3)))
    TAKE(sample(s, float3(8 * at, to.z), bias(-3)))
    TAKE(sample(s, to, bias(0), min_lod_clamp(3), int3(1, 0, 1)))
    MIX(sample(blend, float3(at, 0.375f), bias(2.25f)))
}

// The direction to a place of a cube's face, and a face's width across it and down it there.
struct Toward {
    float3 to, across, down;
};
static Toward face(uint f, float2 at) {
    at = 2 * at - 1;
    switch (f % 6) {
    case 0: return {float3(1, -at.y, -at.x), float3(0, 0, -2), float3(0, -2, 0)};
    case 1: return {float3(-1, -at.y, at.x), float3(0, 0, 2), float3(0, -2, 0)};
    case 2: return {float3(at.x, 1, at.y), float3(2, 0, 0), float3(0, 0, 2)};
    case 3: return {float3(at.x, -1, -at.y), float3(2, 0, 0), float3(0, 0, -2)};
    case 4: return {float3(at.x, -at.y, 1), float3(2, 0, 0), float3(0, -2, 0)};
    default: return {float3(-at.x, -at.y, -1), float3(-2, 0, 0), float3(0, -2, 0)};
    }
}
#define OVER(BY) at.across * BY, at.down * BY
THREADS(cube_threads, SIX(texturecube))
    Toward at = face(t, place(t));
    float3 edge = face(t, corner(t)).to;
    TAKE(sample(s, at.to, level(0)))
    TAKE(sample(s, at.to, level(3)))
    TAKE(sample(s, at.to, gradientcube(OVER(pace))))
    TAKE(sample(s, at.to, gradientcube(OVER(leap))))
    TAKE(sample(s, at.to, gradientcube(OVER(pace)), min_lod_clamp(3)))
    TAKE(gather(s, edge, component::x))
    TAKE(gather(s, edge, component::y))
    TAKE(gather(s, edge, component::z))
    TAKE(gather(s, edge, component::w))
    TAKE(read(uint2(t % 4, t / 4), t % 6, 1))
    TAKE(read(ushort2(t % 4, t / 4), ushort(t % 6), 2))
}
PIXELS(cube_pixels, SIX(texturecube))
    float3 to = face(t, at).to;
    TAKE(sample(s, to))
    TAKE(sample(s, to, bias(3)))
    TAKE(sample(s, to, min_lod_clamp(3)))
    TAKE(sample(s, to, bias(1), min_lod_clamp(0)))
}
THREADS(cubes_threads, SIX(texturecube_array))
    Toward at = face(t, place(t));
    float3 edge = face(t, corner(t)).to;
    uint cube = t / 6 % 2;
    TAKE(sample(s, at.to, cube, level(0)))
    TAKE(sample(s, at.to, cube, level(3)))
    TAKE(sample(s, at.to, cube, gradientcube(OVER(pace))))
    TAKE(sample(s, at.to, cube, gradientcube(OVER(leap))))
    TAKE(sample(s, at.to, cube, gradientcube(OVER(pace)), min_lod_clamp(3)))
    TAKE(gather(s, edge, cube, component::x))
    TAKE(gather(s, edge, cube, component::y))
    TAKE(gather(s, edge, cube, component::z))
    TAKE(gather(s, edge, cube, component::w))
    TAKE(read(uint2(t % 4, t / 4), t % 6, cube, 1))
    TAKE(read(ushort2(t % 4, t / 4), ushort(t % 6), ushort(cube), 2))
}
PIXELS(cubes_pixels, SIX(texturecube_array))
    float3 to = face(t, at).to;
    uint cube = t / 6 % 2;
    TAKE(sample(s, to, cube))
    TAKE(sample(s, to, cube, bias(3)))
    TAKE(sample(s, to, cube, min_lod_clamp(3)))
    TAKE(sample(s, to, cube, bias(1), min_lod_clamp(0)))
}

// Depths: a texel of slice `slice` of a level is this many steps of 1/16384.
static float held(uint level, uint slice, uint2 texel) {
    return float(1 + texel.x + 16 * texel.y + 256 * (slice + 12 * level)) / 16384;
}
// The texel of `level` a coordinate lies in, moved by an offset, a coordinate past the edge wrapped.
static float seen(uint level, uint slice, float2 at, int2 by = int2(0)) {
    int side = 16 >> level;
    return held(level, slice, uint2(int2(at * side) + by + side) % side);
}
#define DEEP(SHAPE) SHAPE<float> image [[texture(0)]], sampler s [[sampler(0)]], sampler same [[sampler(1)]]
#define ONE(CALL) KEEP(image.CALL)

// `same` passes a reference that is the texel's own depth.
#define DEEP_THREADS(NAME, SHAPE, SLICE, ...)                                                        \
THREADS(NAME, DEEP(SHAPE))                                                                           \
    float2 at = place(t), edge = corner(t);                                                          \
    uint slice = SLICE;                                                                              \
    ONE(sample(s, at __VA_ARGS__, level(0)))                                                         \
    ONE(sample(s, at __VA_ARGS__, level(3)))                                                         \
    ONE(sample(s, at __VA_ARGS__, level(1), int2(1, -2)))                                            \
    ONE(sample(s, at __VA_ARGS__, gradient2d(ACROSS(pace))))                                         \
    ONE(sample(s, at __VA_ARGS__, gradient2d(ACROSS(leap)), int2(1, 0)))                             \
    ONE(sample(s, at __VA_ARGS__, gradient2d(ACROSS(pace)), min_lod_clamp(3)))                       \
    ONE(sample_compare(same, at __VA_ARGS__, seen(0, slice, at), level(0)))                          \
    ONE(sample_compare(same, at __VA_ARGS__, seen(3, slice, at), level(3)))                          \
    ONE(sample_compare(same, at __VA_ARGS__, seen(1, slice, at, int2(1, -2)), level(1), int2(1, -2)))\
    ONE(sample_compare(same, at __VA_ARGS__, seen(0, slice, at), gradient2d(ACROSS(pace))))          \
    ONE(sample_compare(same, at __VA_ARGS__, seen(3, slice, at, int2(1, 0)), gradient2d(ACROSS(leap)), int2(1, 0)))\
    ONE(sample_compare(same, at __VA_ARGS__, seen(3, slice, at), gradient2d(ACROSS(pace)), min_lod_clamp(3)))\
    ONE(gather(s, edge __VA_ARGS__))                                                                 \
    ONE(gather(s, edge __VA_ARGS__, int2(1, -2)))                                                    \
    ONE(gather_compare(same, edge __VA_ARGS__, seen(0, slice, edge)))                                \
    ONE(gather_compare(same, edge __VA_ARGS__, seen(0, slice, edge, int2(1, -3)), int2(1, -2)))      \
    ONE(read(uint2(t % 4, t / 4) __VA_ARGS__, 1))                                                    \
    ONE(read(ushort2(t % 4, t / 4) __VA_ARGS__, 2))                                                  \
}
#define DEEP_PIXELS(NAME, SHAPE, SLICE, ...)                                                         \
PIXELS(NAME, DEEP(SHAPE))                                                                            \
    uint slice = SLICE;                                                                              \
    ONE(sample(s, at __VA_ARGS__))                                                                   \
    ONE(sample(s, at __VA_ARGS__, bias(3)))                                                          \
    ONE(sample(s, at __VA_ARGS__, bias(1), int2(1, -2)))                                             \
    ONE(sample(s, at __VA_ARGS__, min_lod_clamp(3)))                                                 \
    ONE(sample_compare(same, at __VA_ARGS__, seen(0, slice, at)))                                    \
    ONE(sample_compare(same, at __VA_ARGS__, seen(3, slice, at), bias(3)))                           \
    ONE(sample_compare(same, at __VA_ARGS__, seen(1, slice, at, int2(1, -2)), bias(1), int2(1, -2))) \
    ONE(sample_compare(same, at __VA_ARGS__, seen(3, slice, at), min_lod_clamp(3)))                  \
}
DEEP_THREADS(deep_plane_threads, depth2d, 0)
DEEP_PIXELS(deep_plane_pixels, depth2d, 0)
DEEP_THREADS(deep_planes_threads, depth2d_array, t % 3, , slice)
DEEP_PIXELS(deep_planes_pixels, depth2d_array, t % 3, , slice)

#define DEEP_CUBE_THREADS(NAME, SHAPE, CUBE, ...)                                                    \
THREADS(NAME, DEEP(SHAPE))                                                                           \
    Toward at = face(t, place(t));                                                                   \
    float3 edge = face(t, corner(t)).to;                                                             \
    uint cube = CUBE, slice = 6 * cube + t % 6;                                                      \
    ONE(sample(s, at.to __VA_ARGS__, level(0)))                                                      \
    ONE(sample(s, at.to __VA_ARGS__, level(3)))                                                      \
    ONE(sample(s, at.to __VA_ARGS__, gradientcube(OVER(pace))))                                      \
    ONE(sample(s, at.to __VA_ARGS__, gradientcube(OVER(leap))))                                      \
    ONE(sample(s, at.to __VA_ARGS__, gradientcube(OVER(pace)), min_lod_clamp(3)))                    \
    ONE(sample_compare(same, at.to __VA_ARGS__, seen(0, slice, place(t)), level(0)))                 \
    ONE(sample_compare(same, at.to __VA_ARGS__, seen(3, slice, place(t)), level(3)))                 \
    ONE(sample_compare(same, at.to __VA_ARGS__, seen(0, slice, place(t)), gradientcube(OVER(pace)))) \
    ONE(sample_compare(same, at.to __VA_ARGS__, seen(3, slice, place(t)), gradientcube(OVER(leap)))) \
    ONE(sample_compare(same, at.to __VA_ARGS__, seen(3, slice, place(t)), gradientcube(OVER(pace)), min_lod_clamp(3)))\
    ONE(gather(s, edge __VA_ARGS__))                                                                 \
    ONE(gather_compare(same, edge __VA_ARGS__, seen(0, slice, corner(t))))                           \
    ONE(read(uint2(t % 4, t / 4), t % 6 __VA_ARGS__, 1))                                             \
    ONE(read(ushort2(t % 4, t / 4), ushort(t % 6) __VA_ARGS__, 2))                                   \
}
#define DEEP_CUBE_PIXELS(NAME, SHAPE, CUBE, ...)                                                     \
PIXELS(NAME, DEEP(SHAPE))                                                                            \
    float3 to = face(t, at).to;                                                                      \
    uint cube = CUBE, slice = 6 * cube + t % 6;                                                      \
    ONE(sample(s, to __VA_ARGS__))                                                                   \
    ONE(sample(s, to __VA_ARGS__, bias(3)))                                                          \
    ONE(sample(s, to __VA_ARGS__, min_lod_clamp(3)))                                                 \
    ONE(sample_compare(same, to __VA_ARGS__, seen(0, slice, at)))                                    \
    ONE(sample_compare(same, to __VA_ARGS__, seen(3, slice, at), bias(3)))                           \
    ONE(sample_compare(same, to __VA_ARGS__, seen(3, slice, at), min_lod_clamp(3)))                  \
}
DEEP_CUBE_THREADS(deep_cube_threads, depthcube, 0)
DEEP_CUBE_PIXELS(deep_cube_pixels, depthcube, 0)
DEEP_CUBE_THREADS(deep_cubes_threads, depthcube_array, t / 6 % 2, , cube)
DEEP_CUBE_PIXELS(deep_cubes_pixels, depthcube_array, t / 6 % 2, , cube)

// The level a sample's gradients name, in its texture's range and past it.
#define SHAPES                                                                                       \
    texture2d<float> plane [[texture(0)]], texture2d_array<float> planes [[texture(1)]],             \
    texture3d<float> block [[texture(2)]], texturecube<float> cube [[texture(3)]],                   \
    texturecube_array<float> cubes [[texture(4)]], depth2d<float> deep [[texture(5)]],               \
    depth2d_array<float> deeps [[texture(6)]], depthcube<float> deep_cube [[texture(7)]],            \
    depthcube_array<float> deep_cubes [[texture(8)]], sampler s [[sampler(0)]]
PIXELS(levels_of_steps, SHAPES)
    float3 to = face(t, at).to, in_block = float3(4 * at, depth_of(t));
#define LEVELS(IMAGE, COORD)                                                                         \
    KEEP(rint(float4(IMAGE.calculate_clamped_lod(s, COORD),                                          \
                     IMAGE.calculate_unclamped_lod(s, COORD), 0, 0)))
    LEVELS(plane, 4 * at) LEVELS(plane, 64 * at)
    LEVELS(planes, 4 * at) LEVELS(planes, 64 * at)
    LEVELS(block, in_block) LEVELS(block, 16 * in_block)
    LEVELS(cube, to) LEVELS(cubes, to)
    LEVELS(deep, 4 * at) LEVELS(deep, 64 * at)
    LEVELS(deeps, 4 * at) LEVELS(deeps, 64 * at)
    LEVELS(deep_cube, to) LEVELS(deep_cubes, to)
}
