// Owned fixture: a vertex function that reads, through texture slot 4, at a texel and level a
// buffer names, the texture its own render pass renders, and hands what it read to the fragment
// stage; a fragment function that writes a solid colour to colour 0, what the vertex function read
// to colour 1, and its own read of texture slot 0 at the vertex function's texel and level to
// colour 2; and a solid rectangle. var_reads' functions with the vertex read at another slot than
// the fragment read. Written for this repository; no third-party source. Loop-free.
#include <metal_stdlib>
using namespace metal;

// One probe: the rectangle instance i draws, in clip space from corner rect.xy to corner rect.zw,
// and the texel and level of the read texture each of its vertices reads.
struct VsrProbe {
    float4 rect;
    uint2 texel;
    uint level;
    uint pad;
};

struct VsrOut {
    float4 position [[position]];
    float4 seen [[flat]];
    uint2 texel [[flat]];
    uint level [[flat]];
};

struct VsrPosition {
    float4 position [[position]];
};

struct VsrThree {
    float4 target [[color(0)]];
    float4 seen [[color(1)]];
    float4 own [[color(2)]];
};

// A rectangle, two triangles of six vertices, from corner r.xy to corner r.zw.
static float4 vsr_corner(uint vid, float4 r) {
    bool right = vid == 1u || vid == 3u || vid == 4u;
    bool up = vid == 2u || vid == 4u || vid == 5u;
    return float4(mix(r.xy, r.zw, float2(right ? 1.0 : 0.0, up ? 1.0 : 0.0)), 0.0, 1.0);
}

// Instance i draws probe i's rectangle; each of its vertices reads texture 4 at probe i's texel
// and level.
vertex VsrOut vsr_probe_read(uint vid [[vertex_id]], uint iid [[instance_id]],
                             constant VsrProbe *probes [[buffer(0)]],
                             texture2d<float, access::read> t [[texture(4)]]) {
    VsrProbe p = probes[iid];
    VsrOut out;
    out.position = vsr_corner(vid, p.rect);
    out.seen = t.read(p.texel, p.level);
    out.texel = p.texel;
    out.level = p.level;
    return out;
}

// Colour 0: the solid colour c; colour 1: what the vertex function read; colour 2: the fragment
// function's own read of texture 0 at the vertex function's texel and level.
fragment VsrThree vsr_seen_both(VsrOut in [[stage_in]], constant float4 &c [[buffer(0)]],
                                texture2d<float, access::read> t [[texture(0)]]) {
    VsrThree out;
    out.target = c;
    out.seen = in.seen;
    out.own = t.read(in.texel, in.level);
    return out;
}

// A rectangle from a buffer's two clip-space corners: the draws that write the target.
vertex VsrPosition vsr_rect(uint vid [[vertex_id]], constant float4 &r [[buffer(0)]]) {
    VsrPosition out;
    out.position = vsr_corner(vid, r);
    return out;
}

// The solid colour c.
fragment float4 vsr_solid(constant float4 &c [[buffer(0)]]) {
    return c;
}
