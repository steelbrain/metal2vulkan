// Owned fixture: varyings read without perspective at a sample, at the pixel's centre and at the
// centroid, in a triangle of three unequal `w`s that covers some pixels in part. The varyings are
// the vertex's own place in the target, in pixels, so an interpolation without perspective gives
// the place it was made at; each is written in sixteenths of a pixel, past its pixel's corner.
// Written for this repository; no third-party source. Loop-free.
#include <metal_stdlib>
using namespace metal;

constant float2 kCorners[3] = {float2(0.6875, 1.4375), float2(7.6875, 1.4375), float2(2.25, 6.875)};
constant float kSide = 8.0;

struct SipVertex {
    float4 position [[position]];
    float2 at_sample;
    float2 at_center;
    float2 at_centroid;
};

vertex SipVertex sip_triangle(uint vid [[vertex_id]]) {
    float2 at = kCorners[vid];
    float w = float(1u << vid);
    float2 ndc = float2(at.x / kSide * 2.0 - 1.0, 1.0 - at.y / kSide * 2.0);
    return {float4(ndc * w, 0.5 * w, w), at, at, at};
}

struct SipSample {
    float4 position [[position]];
    float2 at_sample [[sample_no_perspective]];
    float2 at_center [[center_no_perspective]];
};

// Runs once a sample: its own place, and the pixel's centre.
fragment float4 sip_samples(SipSample in [[stage_in]], uint sample [[sample_id]]) {
    float2 corner = floor(in.position.xy);
    return float4(rint((in.at_sample - corner) * 16.0), rint((in.at_center - corner) * 16.0));
}

struct SipCentroid {
    float4 position [[position]];
    float2 at_center [[center_no_perspective]];
    float2 at_centroid [[centroid_no_perspective]];
};

// Runs once a pixel. Where in a partly covered pixel the centroid lies is the device's choice; that
// it lies in the pixel and in the triangle, to 1/16, is not.
fragment float4 sip_centroids(SipCentroid in [[stage_in]]) {
    float2 corner = floor(in.position.xy);
    float2 at = in.at_centroid;
    float2 a = kCorners[0], b = kCorners[1], c = kCorners[2];
    float3 past = float3((at.x - a.x) * (b.y - a.y) - (at.y - a.y) * (b.x - a.x),
                         (at.x - b.x) * (c.y - b.y) - (at.y - b.y) * (c.x - b.x),
                         (at.x - c.x) * (a.y - c.y) - (at.y - c.y) * (a.x - c.x));
    float3 lengths = float3(distance(a, b), distance(b, c), distance(c, a));
    bool inside = all(past / lengths < 0.0625) &&
                  all(at > corner - 0.0625) && all(at < corner + 1.0625);
    return float4(rint((in.at_center - corner) * 16.0), inside ? 1.0 : 0.0, 1.0);
}
