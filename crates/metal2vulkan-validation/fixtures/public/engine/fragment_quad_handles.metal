// Owned fixture: the four pixels of a quad sample textures each pixel chooses for itself, at the
// level the pixels' coordinates imply.
//
// - fqh_held: the textures of an argument buffer, sampled with an implicit level.
// - fqh_held_level: the levels the same samples would take, as `calculate_clamped_lod` and
//   `calculate_unclamped_lod` tell them.
// - fqh_bound, fqh_bound_level: the same of an array of bound textures.
// - fqh_held_discard: as fqh_held, once the pixel in the place `gone` names has discarded itself.
// - fqh_held_sampler: one texture of an argument buffer through the sampler each pixel chooses
//   there, and fqh_held_both: a texture and a sampler of its own for each.
// - fqh_held_bias: as fqh_held, twice, with a bias of one and with the bias `more` names;
//   fqh_held_least: with no level below the first; fqh_held_long: through an anisotropic sampler,
//   the coordinate four times as fast along x; fqh_held_cube: cubes; fqh_held_compared: depth
//   textures, compared with four references, whose results tell the texture and the level.
// - fqh_bound_past: one bound texture, 15 levels further on by a coordinate 32768 times as fast,
//   with a constant bias of -17.5, past what most devices' samplers add.
//
// fqh_vertex covers the target, and fqh_edge_vertex the pixels on one side of a slanted line, which
// leaves quads of one pixel and of three.
//
// `choice` names a texture for each place of a 2 by 2 square of pixels, which a quad is, and
// `step` is what the coordinate gains from a pixel to the next, both ways. A texture holds its own
// number and its level's in each texel, so a sample tells which level of which texture it read.
#include <metal_stdlib>
using namespace metal;

struct FqhVaryings {
    float4 position [[position]];
};

struct FqhHeld {
    array<texture2d<float>, 4> maps [[id(0)]];
};

struct FqhHeldWays {
    array<texture2d<float>, 4> maps [[id(0)]];
    array<sampler, 4> ways [[id(4)]];
};

struct FqhHeldCubes {
    array<texturecube<float>, 4> maps [[id(0)]];
};

struct FqhHeldDepths {
    array<depth2d<float>, 4> maps [[id(0)]];
};

constexpr sampler fqh_long(coord::normalized, filter::linear, mip_filter::nearest,
                           address::clamp_to_edge, max_anisotropy(16));

constexpr sampler fqh_deeper(coord::normalized, filter::nearest, mip_filter::nearest,
                             address::clamp_to_edge, compare_func::less);

constexpr sampler fqh_nearest(coord::normalized, filter::nearest, mip_filter::nearest,
                              address::clamp_to_edge);

vertex FqhVaryings fqh_vertex(uint vid [[vertex_id]]) {
    float2 p = float2(float((vid << 1) & 2u), float(vid & 2u));
    FqhVaryings out;
    out.position = float4(p * 2.0f - 1.0f, 0.5f, 1.0f);
    return out;
}

vertex FqhVaryings fqh_edge_vertex(uint vid [[vertex_id]]) {
    FqhVaryings out;
    out.position = float4(vid == 1u ? 0.0f : -1.0f, vid == 2u ? -1.0f : 1.0f, 0.5f, 1.0f);
    return out;
}

static uint fqh_place(float4 position) {
    uint2 pixel = uint2(position.xy);
    return (pixel.x & 1u) + 2u * (pixel.y & 1u);
}

fragment float4 fqh_held(FqhVaryings in [[stage_in]], constant FqhHeld &held [[buffer(0)]],
                         constant uint *choice [[buffer(1)]], constant float &step [[buffer(2)]]) {
    uint chosen = choice[fqh_place(in.position)];
    return held.maps[chosen].sample(fqh_nearest, in.position.xy * step);
}

fragment float4 fqh_held_level(FqhVaryings in [[stage_in]],
                               constant FqhHeld &held [[buffer(0)]],
                               constant uint *choice [[buffer(1)]],
                               constant float &step [[buffer(2)]]) {
    uint chosen = choice[fqh_place(in.position)];
    float2 at = in.position.xy * step;
    texture2d<float> map = held.maps[chosen];
    return float4(map.calculate_clamped_lod(fqh_nearest, at),
                  map.calculate_unclamped_lod(fqh_nearest, at), float(chosen), 1.0f);
}

fragment float4 fqh_bound(FqhVaryings in [[stage_in]],
                          array<texture2d<float>, 4> maps [[texture(0)]],
                          constant uint *choice [[buffer(1)]],
                          constant float &step [[buffer(2)]]) {
    uint chosen = choice[fqh_place(in.position)];
    return maps[chosen].sample(fqh_nearest, in.position.xy * step);
}

fragment float4 fqh_bound_level(FqhVaryings in [[stage_in]],
                                array<texture2d<float>, 4> maps [[texture(0)]],
                                constant uint *choice [[buffer(1)]],
                                constant float &step [[buffer(2)]]) {
    uint chosen = choice[fqh_place(in.position)];
    float2 at = in.position.xy * step;
    texture2d<float> map = maps[chosen];
    return float4(map.calculate_clamped_lod(fqh_nearest, at),
                  map.calculate_unclamped_lod(fqh_nearest, at), float(chosen), 1.0f);
}

fragment float4 fqh_held_discard(FqhVaryings in [[stage_in]],
                                 constant FqhHeld &held [[buffer(0)]],
                                 constant uint *choice [[buffer(1)]],
                                 constant float &step [[buffer(2)]],
                                 constant uint &gone [[buffer(3)]]) {
    uint place = fqh_place(in.position);
    if (place == gone) {
        discard_fragment();
    }
    return held.maps[choice[place]].sample(fqh_nearest, in.position.xy * step);
}

fragment float4 fqh_held_sampler(FqhVaryings in [[stage_in]],
                                 constant FqhHeldWays &held [[buffer(0)]],
                                 constant uint *choice [[buffer(1)]],
                                 constant float &step [[buffer(2)]]) {
    uint chosen = choice[fqh_place(in.position)];
    return held.maps[0].sample(held.ways[chosen], in.position.xy * step);
}

fragment float4 fqh_held_both(FqhVaryings in [[stage_in]],
                              constant FqhHeldWays &held [[buffer(0)]],
                              constant uint *choice [[buffer(1)]],
                              constant float &step [[buffer(2)]]) {
    uint chosen = choice[fqh_place(in.position)];
    return held.maps[chosen].sample(held.ways[3u - chosen], in.position.xy * step);
}

fragment float4 fqh_held_bias(FqhVaryings in [[stage_in]],
                              constant FqhHeld &held [[buffer(0)]],
                              constant uint *choice [[buffer(1)]],
                              constant float &step [[buffer(2)]],
                              constant float &more [[buffer(3)]]) {
    uint chosen = choice[fqh_place(in.position)];
    float2 at = in.position.xy * step;
    float4 one = held.maps[chosen].sample(fqh_nearest, at, bias(1.0f));
    float4 given = held.maps[chosen].sample(fqh_nearest, at, bias(more));
    return float4(one.xy, given.xy);
}

fragment float4 fqh_held_least(FqhVaryings in [[stage_in]],
                               constant FqhHeld &held [[buffer(0)]],
                               constant uint *choice [[buffer(1)]],
                               constant float &step [[buffer(2)]]) {
    uint chosen = choice[fqh_place(in.position)];
    return held.maps[chosen].sample(fqh_nearest, in.position.xy * step, min_lod_clamp(1.0f));
}

fragment float4 fqh_held_long(FqhVaryings in [[stage_in]],
                              constant FqhHeld &held [[buffer(0)]],
                              constant uint *choice [[buffer(1)]],
                              constant float &step [[buffer(2)]]) {
    uint chosen = choice[fqh_place(in.position)];
    float2 at = in.position.xy * step * float2(4.0f, 1.0f);
    return held.maps[chosen].sample(fqh_long, at);
}

// The face of +X: a direction whose x is one moves over the face as its other two do, whose whole
// width is two.
fragment float4 fqh_held_cube(FqhVaryings in [[stage_in]],
                              constant FqhHeldCubes &held [[buffer(0)]],
                              constant uint *choice [[buffer(1)]],
                              constant float &step [[buffer(2)]]) {
    uint chosen = choice[fqh_place(in.position)];
    float2 at = 1.0f - 2.0f * (in.position.xy * step);
    return held.maps[chosen].sample(fqh_nearest, float3(1.0f, at.y, at.x));
}

// A texel of texture n at level l is (8n + l + 1) / 64. Its reference is less than the texel: x
// tells a texture numbered n or more, y a level of one or more, z one of two or more, and w a
// texture numbered more than n.
fragment float4 fqh_held_compared(FqhVaryings in [[stage_in]],
                                  constant FqhHeldDepths &held [[buffer(0)]],
                                  constant uint *choice [[buffer(1)]],
                                  constant float &step [[buffer(2)]]) {
    uint chosen = choice[fqh_place(in.position)];
    float2 at = in.position.xy * step;
    float4 against = (8.0f * float(chosen) + float4(0.5f, 1.5f, 2.5f, 8.5f)) / 64.0f;
    depth2d<float> map = held.maps[chosen];
    return float4(map.sample_compare(fqh_deeper, at, against.x),
                  map.sample_compare(fqh_deeper, at, against.y),
                  map.sample_compare(fqh_deeper, at, against.z),
                  map.sample_compare(fqh_deeper, at, against.w));
}

fragment float4 fqh_bound_past(FqhVaryings in [[stage_in]],
                               array<texture2d<float>, 4> maps [[texture(0)]],
                               constant float &step [[buffer(2)]]) {
    float2 at = in.position.xy * step * 32768.0f;
    return maps[0].sample(fqh_nearest, at, bias(-17.5f));
}
