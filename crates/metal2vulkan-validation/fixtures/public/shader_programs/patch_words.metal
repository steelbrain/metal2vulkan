// Owned fixture: what a post-tessellation vertex function reads of its patch, its instance and its
// attributes, written by the fragment function. Read by the conformance suite's `drawn_words`
// family. Written for this repository; no third-party source. Loop-free.
//
// Patch `pid` of instance `iid` (triangle patches of three control points) covers part of its own
// tile of an 8 by 8 target, two pixels wide at column pid % 4 and four high at row iid % 2.
#include <metal_stdlib>
using namespace metal;

struct PatchPoint {
    float4 one [[attribute(0)]];
    float2 own [[attribute(1)]];
};

struct PatchInput {
    patch_control_point<PatchPoint> points;
    float4 code [[attribute(2)]];
};

struct PatchWords {
    float4 position [[position]];
    uint3 ids [[flat]];
    float4 first [[flat]];
    float4 last [[flat]];
    float4 own [[flat]];
    float4 code [[flat]];
};

// The three control points' attributes: one every control point reads of the same element, and one
// of each control point's own.
[[patch(triangle, 3)]]
vertex PatchWords pw_patch(PatchInput in [[stage_in]], uint pid [[patch_id]],
                           uint iid [[instance_id]], uint base [[base_instance]],
                           float3 at [[position_in_patch]]) {
    float x = float(pid % 4) * 2.0f + 2.0f * at.y;
    float y = float(iid % 2) * 4.0f + 4.0f * at.z;
    PatchWords o;
    o.position = float4(x / 4.0f - 1.0f, 1.0f - y / 4.0f, 0.0f, 1.0f);
    o.ids = uint3(pid, iid, base);
    o.first = in.points[0].one;
    o.last = in.points[2].one;
    o.own = float4(in.points[0].own, in.points[2].own);
    o.code = in.code;
    return o;
}

struct PatchTexels {
    uint4 ids [[color(0)]];
    float4 sums [[color(1)]];
    float4 own [[color(2)]];
    float4 code [[color(3)]];
};

fragment PatchTexels pw_fragment(PatchWords in [[stage_in]], uint primitive [[primitive_id]]) {
    return PatchTexels{uint4(primitive, in.ids), in.first * 1000.0f + in.last, in.own, in.code};
}
