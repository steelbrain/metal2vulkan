// Owned fixture: what a render pipeline's functions declare and their function constant 0 (`on`)
// takes away. Every value is an integer a flat varying or a buffer carries, so every answer is
// exact.
//
// - sps_attribute_vertex, sps_attribute_fragment: attribute 1 reaches only a varying `on` gates.
//   With it false nothing reads the attribute; with it true a vertex descriptor must name it.
// - sps_flag_vertex, sps_flag_fragment: `bool` varyings, one alone and three in a vector, each a
//   bit of `bits` at the vertex.
// - sps_fetch, sps_ordered_fetch: color 0 as a `[[color(0)]]` input, the second in a raster order
//   group, added to the color only where `on`.
// - sps_ordered_buffer: a buffer in a raster order group, read and written only where `on`.
// - sps_unattached_fetch: color 1 as a `[[color(1)]]` input, read only where `on`, for a pipeline
//   that attaches color 0 alone.
//
// Loop-free.
#include <metal_stdlib>
using namespace metal;

constant bool on [[function_constant(0)]];

struct SpsAttributes {
    float4 position [[attribute(0)]];
    uint4 color [[attribute(1)]];
};

struct SpsColored {
    float4 position [[position]];
    uint4 shade [[flat]];
    uint4 color [[flat, function_constant(on)]];
};

vertex SpsColored sps_attribute_vertex(SpsAttributes in [[stage_in]]) {
    SpsColored out;
    out.position = in.position;
    out.shade = uint4(11u, 22u, 33u, 44u);
    out.color = in.color * 2u + 5u;
    return out;
}

fragment uint4 sps_attribute_fragment(SpsColored in [[stage_in]]) {
    return on ? in.color : in.shade;
}

struct SpsFlagged {
    float4 position [[position]];
    bool lit;
    bool3 mask;
};

static float4 sps_corner(uint vid) {
    float2 p = float2(float((vid << 1) & 2u), float(vid & 2u));
    return float4(p * 2.0f - 1.0f, 0.5f, 1.0f);
}

vertex SpsFlagged sps_flag_vertex(uint vid [[vertex_id]], constant uint &bits [[buffer(0)]]) {
    uint mine = bits >> (4u * vid);
    SpsFlagged out;
    out.position = sps_corner(vid);
    out.lit = (mine & 1u) != 0u;
    out.mask = bool3((mine & 2u) != 0u, (mine & 4u) != 0u, (mine & 8u) != 0u);
    return out;
}

fragment uint4 sps_flag_fragment(SpsFlagged in [[stage_in]]) {
    uint3 mask = select(uint3(20u), uint3(30u), in.mask);
    return uint4(in.lit ? 1u : 2u, mask);
}

struct SpsPlain {
    float4 position [[position]];
};

vertex SpsPlain sps_vertex(uint vid [[vertex_id]]) {
    SpsPlain out;
    out.position = sps_corner(vid);
    return out;
}

static uint4 sps_source(SpsPlain in, constant uint4 *source) {
    uint2 p = uint2(in.position.xy) & 3u;
    return source[p.y * 4u + p.x];
}

fragment uint4 sps_fetch(SpsPlain in [[stage_in]], uint4 held [[color(0)]],
                         constant uint4 *source [[buffer(0)]]) {
    uint4 c = sps_source(in, source);
    if (on) {
        c += held;
    }
    return c;
}

fragment uint4 sps_ordered_fetch(SpsPlain in [[stage_in]],
                                 uint4 held [[color(0), raster_order_group(0)]],
                                 constant uint4 *source [[buffer(0)]]) {
    uint4 c = sps_source(in, source);
    if (on) {
        c += held;
    }
    return c;
}

fragment uint4 sps_ordered_buffer(SpsPlain in [[stage_in]],
                                  constant uint4 *source [[buffer(0)]],
                                  device uint *words [[buffer(1), raster_order_group(0)]]) {
    uint4 c = sps_source(in, source);
    if (on) {
        uint2 p = uint2(in.position.xy);
        uint at = p.y * 16u + p.x;
        words[at] = words[at] * 3u + c.x;
        c.y = words[at];
    }
    return c;
}

fragment uint4 sps_unattached_fetch(SpsPlain in [[stage_in]], uint4 held [[color(1)]],
                                    constant uint4 *source [[buffer(0)]]) {
    uint4 c = sps_source(in, source);
    if (on) {
        c += held;
    }
    return c;
}
