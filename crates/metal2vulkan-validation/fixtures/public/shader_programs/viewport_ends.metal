// Owned fixture: depths on either side of a viewport's near and far planes, for the conformance
// suite's case `depths-past-both-ends-of-a-viewport`. The vertex function covers the viewport with one
// triangle whose clip-space z runs from one value at its left edge to another at its right. A fragment
// function writes the `[[position]].z` it reads, with an alpha of 1. Its twins return a depth of their
// own as well, or a sample mask, or discard where the draw's word is negative, which none is.
// Written for this repository; no third-party source. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct Cover {
    float4 position [[position]];
};

vertex Cover cover_from_to(uint vid [[vertex_id]], constant float2 &z [[buffer(0)]]) {
    float2 at = float2(vid == 1 ? 3.0 : -1.0, vid == 2 ? 3.0 : -1.0);
    return {float4(at, vid == 1 ? z.x + 2.0 * (z.y - z.x) : z.x, 1.0)};
}

fragment float4 reads_its_depth(Cover in [[stage_in]]) {
    return float4(in.position.z, 0.0, 0.0, 1.0);
}

struct Own {
    float4 color [[color(0)]];
    float depth [[depth(any)]];
};

fragment Own writes_its_depth(Cover in [[stage_in]], constant float &depth [[buffer(0)]]) {
    return {float4(in.position.z, 0.0, 0.0, 1.0), depth};
}

fragment float4 may_discard(Cover in [[stage_in]], constant float &depth [[buffer(0)]]) {
    if (depth < 0.0) {
        discard_fragment();
    }
    return float4(in.position.z, 0.0, 0.0, 1.0);
}

struct Masked {
    float4 color [[color(0)]];
    uint mask [[sample_mask]];
};

fragment Masked writes_a_mask(Cover in [[stage_in]]) {
    return {float4(in.position.z, 0.0, 0.0, 1.0), 1};
}
