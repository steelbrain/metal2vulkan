// Texels written into and read out of a view of each shape and element, one of each texel's own
// words: the writers take a texel's value from a buffer, and the readers store what a read, a
// sample and gathers of the view answer.
#include <metal_stdlib>
using namespace metal;

// A level of a view: its first texel among the view's, its number, its size, and what a float
// is scaled and rounded by before it is stored (0: stored as it is; below 0: as the sRGB code).
struct Level {
    uint first;
    uint level;
    uint2 size;
    float scale;
    // How a texel is packed into a word: 0 its first component, 1 and 2 four codes of 8 bits, blue
    // first, linear and sRGB.
    uint packed;
};

static uint placed(constant Level &of, uint3 at) {
    return of.first + (at.z * of.size.y + at.y) * of.size.x + at.x;
}

static float3 toward(uint face, float2 at) {
    float2 p = at * 2 - 1;
    switch (face) {
    case 0: return float3(1, -p.y, -p.x);
    case 1: return float3(-1, -p.y, p.x);
    case 2: return float3(p.x, 1, p.y);
    case 3: return float3(p.x, -1, -p.y);
    case 4: return float3(p.x, -p.y, 1);
    default: return float3(-p.x, -p.y, -1);
    }
}

constexpr sampler nearest(filter::nearest);

static float2 inside(constant Level &of, uint2 at, float past) {
    return (float2(at) + past) / float2(of.size);
}

// The code each linear value is held as, the last one's own where it is an alpha.
static float4 codes(float4 value, bool alpha) {
    float4 low = value * 12.92f;
    float4 high = 1.055f * pow(max(value, 0.001f), 1 / 2.4f) - 0.055f;
    float4 held = select(high, low, value <= 0.0031308f);
    return rint(255 * float4(held.xyz, alpha ? value.w : held.w));
}
static float4 rounded(float4 value, float scale, bool alpha) {
    return scale < 0 ? codes(value, alpha) : scale > 0 ? rint(value * scale) : value;
}
static uint4 rounded(uint4 value, float, bool) { return value; }

static uint word(float4 value, uint packed) {
    return packed == 2 ? pack_float_to_srgb_unorm4x8(value.bgra) : pack_float_to_unorm4x8(value.bgra);
}
static uint word(uint4 value, uint) { return value.x; }
static uint word_of_four(float4 value, uint packed) {
    return pack_float_to_unorm4x8(packed == 2 ? codes(value, false) / 255 : value);
}
static uint word_of_four(uint4 value, uint) {
    return value.x ^ value.y * 3 ^ value.z * 5 ^ value.w * 7;
}

// Each writer and reader, of a view of type TYPE whose texel is TEXEL: AT and SLICE spell a texel's
// place as the type's functions take it, and TO and ARRAY a sample's.
#define VIEW(NAME, TYPE, TEXEL, SLICE, TO, MIDDLE, ARRAY)                                          \
    kernel void vp_write_##NAME(TYPE<TEXEL, access::write> to [[texture(0)]],                      \
                                constant TEXEL##4 *values [[buffer(0)]],                           \
                                constant Level &of [[buffer(1)]],                                  \
                                uint3 at [[thread_position_in_grid]]) {                            \
        to.write(values[placed(of, at)], at.xy SLICE, of.level);                                   \
    }                                                                                              \
    kernel void vp_words_##NAME(TYPE<TEXEL> from [[texture(0)]], device uint *out [[buffer(0)]],   \
                                constant Level &of [[buffer(1)]],                                  \
                                uint3 at [[thread_position_in_grid]]) {                            \
        device uint *own = out + 3 * placed(of, at);                                               \
        own[0] = word(from.read(at.xy SLICE, of.level), of.packed);                                \
        own[1] = word(from.sample(nearest, TO ARRAY, level(of.level)), of.packed);                 \
        own[2] = of.level == 0 ? word_of_four(from.gather(nearest, MIDDLE ARRAY), of.packed) : 0;  \
    }

#define FLAT inside(of, at.xy, 0.5)
#define FLAT_MIDDLE inside(of, at.xy, 1)
#define FACE toward(at.z, inside(of, at.xy, 0.5))
#define FACE_MIDDLE toward(at.z, float2(0.5))
#define NONE
#define LAYER , at.z

VIEW(flat_float, texture2d, float, NONE, FLAT, FLAT_MIDDLE, NONE)
VIEW(flat_uint, texture2d, uint, NONE, FLAT, FLAT_MIDDLE, NONE)
VIEW(array_float, texture2d_array, float, LAYER, FLAT, FLAT_MIDDLE, LAYER)
VIEW(array_uint, texture2d_array, uint, LAYER, FLAT, FLAT_MIDDLE, LAYER)
VIEW(cube_float, texturecube, float, LAYER, FACE, FACE_MIDDLE, NONE)
VIEW(cube_uint, texturecube, uint, LAYER, FACE, FACE_MIDDLE, NONE)

#define READ(TEXEL)                                                                                \
    kernel void vp_read_##TEXEL(texture2d<TEXEL> from [[texture(0)]],                              \
                                device TEXEL##4 *out [[buffer(0)]],                                \
                                constant Level &of [[buffer(1)]],                                  \
                                uint3 at [[thread_position_in_grid]]) {                            \
        device TEXEL##4 *own = out + 4 * placed(of, at);                                           \
        float2 corner = inside(of, at.xy, 1);                                                      \
        own[0] = rounded(from.read(at.xy), of.scale, true);                                        \
        own[1] = rounded(from.sample(nearest, inside(of, at.xy, 0.5)), of.scale, true);            \
        own[2] = rounded(from.gather(nearest, corner), of.scale, false);                           \
        own[3] = rounded(from.gather(nearest, corner, int2(0), component::z), of.scale, false);    \
    }

READ(float)
READ(uint)

struct Corner {
    float4 at [[position]];
};

vertex Corner vp_vertex(uint v [[vertex_id]]) {
    return {float4(v == 1 ? 3 : -1, v == 2 ? 3 : -1, 0, 1)};
}

fragment float4 vp_draw_float(Corner in [[stage_in]], constant float4 *values [[buffer(0)]],
                              constant Level &of [[buffer(1)]]) {
    return values[placed(of, uint3(uint2(in.at.xy), 0))];
}

fragment uint4 vp_draw_uint(Corner in [[stage_in]], constant uint4 *values [[buffer(0)]],
                            constant Level &of [[buffer(1)]]) {
    return values[placed(of, uint3(uint2(in.at.xy), 0))];
}
