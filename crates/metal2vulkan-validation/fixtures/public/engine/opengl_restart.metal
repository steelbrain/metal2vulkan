// Owned fixture: strips and lists by numbered places, one band to an instance, for the conformance
// suite's `private-render-state-opengl-pass-draws`. Vertex `i`, the low four bits of its index,
// lies on column `4 * (i / 2)` of a 32 by 16 viewport, at the top of its instance's half where `i`
// is even and at the bottom of it where it is odd. No index reads memory, the all-ones ones
// included. The fragment function writes the place its primitive takes flat values from and that
// primitive's instance, each plus 1. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct OrVertex {
    float4 position [[position]];
    uint place [[flat]];
    uint instance [[flat]];
};

vertex OrVertex or_place(uint index [[vertex_id]], uint instance [[instance_id]]) {
    uint place = index & 15u;
    uint half_below = (instance & 1u) + place % 2u;
    OrVertex placed;
    placed.position = float4(float(4u * (place / 2u)) / 16.0 - 1.0, 1.0 - float(half_below), 0.0, 1.0);
    placed.place = place;
    placed.instance = instance;
    return placed;
}

fragment uint4 or_shade(OrVertex in [[stage_in]]) {
    return uint4(in.place + 1u, in.instance + 1u, 0u, 1u);
}
