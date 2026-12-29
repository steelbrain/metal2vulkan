// Owned fixture: level queries whose answers all pixels use, and level queries whose answers only a
// branch uses. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct Covered {
    float4 at [[position]];
};
vertex Covered lq_cover(uint i [[vertex_id]]) {
    return {float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0, 1)};
}
// The direction to a place of the face of the greatest x.
static float3 face(float2 at) {
    return float3(1, 1 - 2 * at.y, 1 - 2 * at.x);
}

// `out` holds a place for each of sixteen by sixteen pixels. Of four by four pixels, one is `mine`.
#define ASK(NAME, FORM, SHAPE)                                                                       \
    fragment void lq_##NAME##_##FORM(SHAPE image [[texture(0)]], sampler s [[sampler(0)]],           \
                                     device float2 *out [[buffer(0)]], Covered in [[stage_in]]) {    \
        uint2 pixel = uint2(in.at.xy);                                                               \
        bool mine = all(pixel % 4 == uint2(1, 2)); (void)mine;                                                   \
        device float2 &place = out[pixel.x + 16 * pixel.y];                                          \
        float2 at = in.at.xy / 16;
#define CLAMPED image.calculate_clamped_lod(s, to)
#define UNCLAMPED image.calculate_unclamped_lod(s, to)

#define FORMS(NAME, SHAPE, TO)                                                                       \
    ASK(NAME, kept, SHAPE) auto to = TO;                                                             \
        place = rint(float2(CLAMPED, UNCLAMPED));                                                    \
    }                                                                                                \
    ASK(NAME, branched, SHAPE) auto to = TO;                                                         \
        float2 levels = rint(float2(CLAMPED, UNCLAMPED));                                            \
        if (mine) place = levels;                                                                    \
    }                                                                                                \
    ASK(NAME, one, SHAPE) auto to = TO;                                                              \
        float level = rint(CLAMPED);                                                                 \
        if (mine) place = float2(level, 1);                                                          \
    }                                                                                                \
    ASK(NAME, twice, SHAPE) auto to = TO;                                                            \
        float level = rint(CLAMPED);                                                                 \
        if (mine) place = float2(level, 1);                                                          \
        if (pixel.x == 4) place = float2(level, 2);                                                  \
    }                                                                                                \
    ASK(NAME, again, SHAPE) auto to = TO;                                                            \
        float2 levels = rint(float2(CLAMPED, UNCLAMPED));                                            \
        if (mine) place = levels;                                                                    \
        if (to.x > 4096) place = to.xy;                                                              \
    }                                                                                                \
    ASK(NAME, quad, SHAPE) auto to = TO;                                                             \
        float2 levels = rint(quad_max(float2(CLAMPED, UNCLAMPED)));                                  \
        if (mine) place = levels;                                                                    \
    }                                                                                                \
    ASK(NAME, steps, SHAPE) auto to = TO;                                                            \
        float2 across = float2(dfdx(to).z == 0 ? 0 : 1, fwidth(to.y));                               \
        if (mine) place = across;                                                                    \
    }

#define FLAT(NAME, SHAPE, TO)                                                                        \
    FORMS(NAME, SHAPE, float3(TO, 0))

#undef CLAMPED
#undef UNCLAMPED
#define CLAMPED image.calculate_clamped_lod(s, to.xy)
#define UNCLAMPED image.calculate_unclamped_lod(s, to.xy)
FLAT(plane, texture2d<float>, 64 * at)
FLAT(planes, texture2d_array<float>, 64 * at)
FLAT(near_planes, texture2d_array<float>, 4 * at)
#undef CLAMPED
#undef UNCLAMPED
#define CLAMPED image.calculate_clamped_lod(s, to)
#define UNCLAMPED image.calculate_unclamped_lod(s, to)
FORMS(cube, texturecube<float>, face(at))

// A level under the branch, whose direction every pixel uses once more.
fragment void lq_cube_live(texturecube<float> image [[texture(0)]], sampler s [[sampler(0)]],
                           device float2 *out [[buffer(0)]], Covered in [[stage_in]]) {
    uint2 pixel = uint2(in.at.xy);
    bool mine = all(pixel % 4 == uint2(1, 2));
    float3 to = face(in.at.xy / 16);
    float2 levels = rint(float2(image.calculate_clamped_lod(s, to), image.calculate_unclamped_lod(s, to)));
    if (mine) out[pixel.x + 16 * pixel.y] = levels;
    if (to.y > 4096) out[pixel.x] = to.yz;
}
// The levels of several textures at one direction, each used under the branch.
#define OF(N, IMAGE)                                                                                 \
    {                                                                                                \
        float2 levels = rint(float2(IMAGE.calculate_clamped_lod(s, to), IMAGE.calculate_unclamped_lod(s, to))); \
        if (mine) out[pixel.x + N + 16 * pixel.y] = levels;                                          \
    }
fragment void lq_cube_pair(texturecube<float> first [[texture(0)]], texturecube<float> second [[texture(1)]],
                           sampler s [[sampler(0)]], device float2 *out [[buffer(0)]], Covered in [[stage_in]]) {
    uint2 pixel = uint2(in.at.xy);
    bool mine = all(pixel % 4 == uint2(1, 2));
    float3 to = face(in.at.xy / 16);
    OF(0, first) OF(1, second)
}
fragment void lq_cube_four(texturecube<float> first [[texture(0)]], texturecube<float> second [[texture(1)]],
                           texturecube<float> third [[texture(2)]], texturecube<float> fourth [[texture(3)]],
                           sampler s [[sampler(0)]], device float2 *out [[buffer(0)]], Covered in [[stage_in]]) {
    uint2 pixel = uint2(in.at.xy);
    bool mine = all(pixel % 4 == uint2(1, 2));
    float3 to = face(in.at.xy / 16);
    OF(0, first) OF(1, second) OF(2, third) OF(3, fourth)
}

// What a program does with a level: a sample at it, in a branch.
ASK(plane, sampled, texture2d<float>)
    float level = image.calculate_clamped_lod(s, 64 * at);
    if (mine) place = image.sample(s, at, metal::level(level)).xy;
}
ASK(planes, sampled, texture2d_array<float>)
    float level = image.calculate_clamped_lod(s, 64 * at);
    if (mine) place = image.sample(s, at, 1, metal::level(level)).xy;
}
// A sample at the coordinate of a level a branch uses.
ASK(plane, seen, texture2d<float>)
    float2 levels = rint(float2(image.calculate_clamped_lod(s, 64 * at), image.calculate_unclamped_lod(s, 64 * at)));
    if (mine) place = levels;
    float2 seen = image.sample(s, 64 * at).xy;
    if (pixel.x == 4) place = seen;
}
// A sample whose level is the pixels' own, and whose answer only the branch uses.
ASK(planes, drawn, texture2d_array<float>)
    float2 seen = image.sample(s, 64 * at, 1).xy;
    if (mine) place = seen;
}
