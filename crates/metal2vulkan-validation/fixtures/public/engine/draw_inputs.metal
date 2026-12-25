// Owned fixture: a vertex function that writes two clip distances and one that writes a point size,
// with fragment functions that return which vertex a fragment's flat values are from and where it
// lies in its point, for the conformance suite's `draw-facts-clip-distances` and
// `draw-facts-point-coordinates`. Each vertex is four floats of buffer 0: its place in pixels, then
// its two clip distances, or its point's size and nothing. `frame` holds the target's width and
// height. `di_point_coordinate` returns the point's coordinate in half pixels, which is an odd
// number at each pixel's centre where the point's edges lie on pixels' edges.
// Written for this repository; no third-party source.
// Loop-free.
#include <metal_stdlib>
using namespace metal;

static float4 di_place(float2 at, float4 frame) {
    return float4(2.0 * at.x / frame.x - 1.0, 1.0 - 2.0 * at.y / frame.y, 0.0, 1.0);
}

struct DiClipped {
    float4 position [[position]];
    uint vertex_id [[flat]];
    float clip [[clip_distance]] [2];
};

vertex DiClipped di_clipped(uint vid [[vertex_id]], const device float4 *vertices [[buffer(0)]],
                            constant float4 &frame [[buffer(1)]]) {
    float4 at = vertices[vid];
    DiClipped out;
    out.position = di_place(at.xy, frame);
    out.vertex_id = vid;
    out.clip[0] = at.z;
    out.clip[1] = at.w;
    return out;
}

struct DiShown {
    uint vertex_id [[flat]];
};

fragment uint4 di_vertex(DiShown in [[stage_in]]) {
    return uint4(in.vertex_id + 1u, 0u, 0u, 1u);
}

struct DiPoint {
    float4 position [[position]];
    uint vertex_id [[flat]];
    float across [[flat]];
    float size [[point_size]];
};

vertex DiPoint di_point(uint vid [[vertex_id]], const device float4 *vertices [[buffer(0)]],
                        constant float4 &frame [[buffer(1)]]) {
    float4 at = vertices[vid];
    return DiPoint { di_place(at.xy, frame), vid, at.z, at.z };
}

struct DiPixel {
    float4 position [[position]];
    uint vertex_id [[flat]];
    float across [[flat]];
};

vertex DiPixel di_pixel(uint vid [[vertex_id]], const device float4 *vertices [[buffer(0)]],
                        constant float4 &frame [[buffer(1)]]) {
    return DiPixel { di_place(vertices[vid].xy, frame), vid, 1.0 };
}

struct DiInPoint {
    uint vertex_id [[flat]];
    float across [[flat]];
};

fragment uint4 di_point_coordinate(DiInPoint in [[stage_in]], float2 at [[point_coord]]) {
    uint2 halves = uint2(rint(at * in.across * 2.0));
    return uint4(halves, in.vertex_id + 1u, 1u);
}
