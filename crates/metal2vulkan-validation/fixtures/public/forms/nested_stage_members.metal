// Stage inputs and outputs whose members lie in structs inside the declared one: a vertex function's
// attributes and outputs, and a fragment function's inputs and colours. The compiler gives each
// innermost member a node of its own.
#include <metal_stdlib>
using namespace metal;

struct Shade {
    float4 tint;
    uint tag [[flat]];
};

struct Corner {
    float2 at [[attribute(0)]];
    uint tag [[attribute(1)]];
};

struct Fetched {
    Corner corner;
    float4 tint [[attribute(2)]];
};

struct Placed {
    float4 position [[position]];
    Shade shade;
    float2 across [[user(across)]];
};

struct Pair {
    float4 first [[color(0)]];
    uint4 second [[color(1)]];
};

struct Shown {
    Pair pair;
    float depth [[depth(any)]];
};

vertex Placed places_nested(Fetched in [[stage_in]], uint v [[vertex_id]]) {
    Placed out;
    out.position = float4(in.corner.at, 0, 1);
    out.shade.tint = in.tint;
    out.shade.tag = in.corner.tag + v;
    out.across = in.corner.at * 2 + 2;
    return out;
}

fragment Shown shows_nested(Placed in [[stage_in]]) {
    Shown out;
    out.pair.first = in.shade.tint + float4(in.across, 0, 0);
    out.pair.second = uint4(in.shade.tag, uint2(in.position.xy), 7);
    out.depth = 0.25;
    return out;
}
