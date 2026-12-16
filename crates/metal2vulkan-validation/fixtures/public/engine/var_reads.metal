// Owned fixture: vertex functions that read, at a texel and level a buffer names, the texture their
// own render pass renders, and hand what they read to the fragment stage; fragment functions that
// write a solid colour to colour 0 and what the vertex function read to colour 1, two of them also
// reading texture 0 themselves into colour 2 (at the vertex function's texel, or at the
// fragment's own pixel); and a solid rectangle. Written for this repository; no third-party
// source. Loop-free.
#include <metal_stdlib>
using namespace metal;

// One probe: the rectangle instance i draws, in clip space from corner rect.xy to corner rect.zw,
// and the texel and level of texture 0 each of its vertices reads.
struct VarProbe {
    float4 rect;
    uint2 texel;
    uint level;
    uint pad;
};

struct VarOut {
    float4 position [[position]];
    float4 seen [[flat]];
    uint2 texel [[flat]];
    uint level [[flat]];
};

struct VarPosition {
    float4 position [[position]];
};

struct VarTwo {
    float4 target [[color(0)]];
    float4 seen [[color(1)]];
};

struct VarThree {
    float4 target [[color(0)]];
    float4 seen [[color(1)]];
    float4 own [[color(2)]];
};

// A rectangle, two triangles of six vertices, from corner r.xy to corner r.zw.
static float4 var_corner(uint vid, float4 r) {
    bool right = vid == 1u || vid == 3u || vid == 4u;
    bool up = vid == 2u || vid == 4u || vid == 5u;
    return float4(mix(r.xy, r.zw, float2(right ? 1.0 : 0.0, up ? 1.0 : 0.0)), 0.0, 1.0);
}

// Instance i draws probe i's rectangle; each of its vertices reads texture 0 at probe i's texel
// and level.
vertex VarOut var_probe_read(uint vid [[vertex_id]], uint iid [[instance_id]],
                             constant VarProbe *probes [[buffer(0)]],
                             texture2d<float, access::read> t [[texture(0)]]) {
    VarProbe p = probes[iid];
    VarOut out;
    out.position = var_corner(vid, p.rect);
    out.seen = t.read(p.texel, p.level);
    out.texel = p.texel;
    out.level = p.level;
    return out;
}

// The same through a nearest pixel-coordinate sampler at the texel's centre, at level 0.
vertex VarOut var_probe_sample(uint vid [[vertex_id]], uint iid [[instance_id]],
                               constant VarProbe *probes [[buffer(0)]],
                               texture2d<float> t [[texture(0)]]) {
    constexpr sampler s(coord::pixel, filter::nearest);
    VarProbe p = probes[iid];
    VarOut out;
    out.position = var_corner(vid, p.rect);
    out.seen = t.sample(s, float2(p.texel) + 0.5, level(0.0));
    out.texel = p.texel;
    out.level = 0u;
    return out;
}

// Colour 0: the solid colour c; colour 1: what the vertex function read.
fragment VarTwo var_seen(VarOut in [[stage_in]], constant float4 &c [[buffer(0)]]) {
    VarTwo out;
    out.target = c;
    out.seen = in.seen;
    return out;
}

// As var_seen, and colour 2: the fragment function's own read of texture 0 at the vertex
// function's texel and level.
fragment VarThree var_seen_both(VarOut in [[stage_in]], constant float4 &c [[buffer(0)]],
                                texture2d<float, access::read> t [[texture(0)]]) {
    VarThree out;
    out.target = c;
    out.seen = in.seen;
    out.own = t.read(in.texel, in.level);
    return out;
}

// As var_seen, and colour 2: the fragment function's read of texture 0 at its own pixel.
fragment VarThree var_seen_own(VarOut in [[stage_in]], constant float4 &c [[buffer(0)]],
                               texture2d<float, access::read> t [[texture(0)]]) {
    VarThree out;
    out.target = c;
    out.seen = in.seen;
    out.own = t.read(uint2(in.position.xy));
    return out;
}

// A rectangle from a buffer's two clip-space corners: the draws that write the target.
vertex VarPosition var_rect(uint vid [[vertex_id]], constant float4 &r [[buffer(0)]]) {
    VarPosition out;
    out.position = var_corner(vid, r);
    return out;
}

// The solid colour c.
fragment float4 var_solid(constant float4 &c [[buffer(0)]]) {
    return c;
}
