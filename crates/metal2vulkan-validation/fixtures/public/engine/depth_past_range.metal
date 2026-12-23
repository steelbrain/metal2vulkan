// Owned fixture: a depth past the viewport's range. `dpr_cover` covers the target with one triangle at
// the clip-space z buffer 0 holds; `dpr_position` writes the `[[position]].z` it reads; `dpr_output`
// writes it too, and returns the `[[depth(any)]]` buffer 0 holds.
// Written for this repository; no third-party source. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct DprVertex {
    float4 position [[position]];
};

vertex DprVertex dpr_cover(uint vid [[vertex_id]], constant float &z [[buffer(0)]]) {
    float2 at = float2(vid == 1 ? 3.0 : -1.0, vid == 2 ? 3.0 : -1.0);
    return {float4(at, z, 1.0)};
}

fragment float dpr_position(DprVertex in [[stage_in]]) {
    return in.position.z;
}

struct DprOutput {
    float color [[color(0)]];
    float depth [[depth(any)]];
};

fragment DprOutput dpr_output(DprVertex in [[stage_in]], constant float &depth [[buffer(0)]]) {
    return {in.position.z, depth};
}
