// Owned fixture: a colour drawn over the whole target, and a fragment function that reads the colour
// lying there, `[[color(0)]]`, and adds twice its own. Drawn into targets of several formats. Written
// for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

vertex float4 added_whole(uint vid [[vertex_id]]) {
    return float4(vid == 1u ? 3.0 : -1.0, vid == 2u ? 3.0 : -1.0, 0.0, 1.0);
}

fragment float4 added_first(constant float4 &color [[buffer(0)]]) {
    return color;
}

fragment float4 added_twice(float4 under [[color(0)]], constant float4 &color [[buffer(0)]]) {
    return under + 2.0 * color;
}
