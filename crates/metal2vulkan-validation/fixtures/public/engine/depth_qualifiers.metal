// Owned fixture: a depth output the shading language bounds by the primitive's own, and a triangle
// whose edges lie inside its target. `dql_triangle` draws that triangle at the clip-space z buffer 0
// holds; `dql_less` and `dql_greater` return buffer 0's value as `[[depth(less)]]` and
// `[[depth(greater)]]`, `dql_plain` returns no depth.
// Written for this repository; no third-party source. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct DqlVertex {
    float4 position [[position]];
};

vertex DqlVertex dql_triangle(uint vid [[vertex_id]], constant float &z [[buffer(0)]]) {
    float2 at = float2(vid == 1 ? 0.75 : -0.75, vid == 2 ? 0.75 : -0.75);
    return {float4(at, z, 1.0)};
}

struct DqlLess {
    float color [[color(0)]];
    float depth [[depth(less)]];
};

struct DqlGreater {
    float color [[color(0)]];
    float depth [[depth(greater)]];
};

fragment DqlLess dql_less(DqlVertex in [[stage_in]], constant float &depth [[buffer(0)]]) {
    return {1.0, depth};
}

fragment DqlGreater dql_greater(DqlVertex in [[stage_in]], constant float &depth [[buffer(0)]]) {
    return {1.0, depth};
}

fragment float dql_plain(DqlVertex in [[stage_in]]) {
    return 1.0;
}
