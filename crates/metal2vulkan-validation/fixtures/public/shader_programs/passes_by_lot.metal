// Owned fixture: render passes drawn by lot, for the conformance suite's case of that name. A vertex
// function places a vertex by an offset and a depth each instance holds; its twin sends the instance
// to one of two viewports as well. A fragment function writes three targets from the vertex's and
// the instance's own numbers: quarters into a float target, thirds into one of codes, and into a
// third target the draw's number, the primitive's, the vertex's and the face, which say what drew
// the texel. Its twins write a depth of their own, state which samples they cover, or let half the
// primitives go. No function reads a target, stores into a buffer or loops.
#include <metal_stdlib>
using namespace metal;

struct Placed {
    float4 position [[attribute(0)]];
    uint number [[attribute(1)]];
    float4 place [[attribute(2)]];
    uint instance [[attribute(3)]];
};

struct Sent {
    float4 position [[position]];
    uint number [[flat]];
    uint instance [[flat]];
};

struct SentToOne {
    float4 position [[position]];
    uint number [[flat]];
    uint instance [[flat]];
    uint viewport [[viewport_array_index]];
};

struct Lit {
    float4 quarters [[color(0)]];
    uint4 names [[color(1)]];
    float4 thirds [[color(2)]];
};

struct LitDeep {
    float4 quarters [[color(0)]];
    uint4 names [[color(1)]];
    float4 thirds [[color(2)]];
    float depth [[depth(any)]];
};

struct LitInSome {
    float4 quarters [[color(0)]];
    uint4 names [[color(1)]];
    float4 thirds [[color(2)]];
    uint samples [[sample_mask]];
};

vertex Sent placed_by_lot(Placed in [[stage_in]]) {
    return {float4(in.position.xy + in.place.xy, in.place.z, 1.0), in.number, in.instance};
}

vertex SentToOne placed_in_one_of_two(Placed in [[stage_in]]) {
    return {float4(in.position.xy + in.place.xy, in.place.z, 1.0), in.number, in.instance,
            in.instance & 1};
}

static Lit lit(uint number, uint instance, uint draw, uint primitive, bool front) {
    uint k = number + 11 * instance + 5 * draw;
    uint4 digits = uint4(k, k >> 2, k >> 4, 0) & 3;
    float opaque = float(k >> 1 & 1);
    return {float4(float3(digits.xyz) * 0.25, opaque), uint4(draw, primitive, k, uint(front)),
            float4(float3(digits.zxy) / 3.0, opaque)};
}

fragment Lit lit_by_lot(Sent in [[stage_in]], constant uint &draw [[buffer(0)]],
                        uint primitive [[primitive_id]], bool front [[front_facing]]) {
    return lit(in.number, in.instance, draw, primitive, front);
}

fragment Lit lit_every_other(Sent in [[stage_in]], constant uint &draw [[buffer(0)]],
                             uint primitive [[primitive_id]], bool front [[front_facing]]) {
    if (primitive & 1) {
        discard_fragment();
    }
    return lit(in.number, in.instance, draw, primitive, front);
}

fragment LitDeep lit_at_a_depth(Sent in [[stage_in]], constant uint &draw [[buffer(0)]],
                                uint primitive [[primitive_id]], bool front [[front_facing]]) {
    Lit out = lit(in.number, in.instance, draw, primitive, front);
    return {out.quarters, out.names, out.thirds, float(1 + (out.names.z & 7)) * 0.125};
}

fragment LitInSome lit_in_some_samples(Sent in [[stage_in]], constant uint &draw [[buffer(0)]],
                                       uint primitive [[primitive_id]],
                                       bool front [[front_facing]]) {
    Lit out = lit(in.number, in.instance, draw, primitive, front);
    return {out.quarters, out.names, out.thirds, out.names.z & 15};
}
