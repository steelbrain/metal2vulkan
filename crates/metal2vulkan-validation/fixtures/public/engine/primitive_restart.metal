// Owned fixture: strips by numbered places, for the conformance suite's
// `private-render-state-primitive-restart` and the runtime's restart tests. Vertex `i`, the low four
// bits of its index, lies on column `4 * (i / 2)` of a 32 by 8 target, at the top where `i` is even
// and at the bottom where it is odd, so each two neighbours of a strip bound a block of four
// columns. No index reads memory, the all-ones ones included. The fragment function writes the
// place its triangle takes flat values from, plus 1, and 1 in the last channel. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct PlacedVertex {
    float4 position [[position]];
    uint place [[flat]];
};

vertex PlacedVertex primitive_restart_place(uint index [[vertex_id]]) {
    uint place = index & 15u;
    PlacedVertex placed;
    float x = float(4u * (place / 2u)) / 16.0 - 1.0;
    placed.position = float4(x, place % 2u == 0u ? 1.0 : -1.0, 0.0, 1.0);
    placed.place = place;
    return placed;
}

fragment uint4 primitive_restart_shade(PlacedVertex in [[stage_in]]) {
    return uint4(in.place + 1u, 0u, 0u, 1u);
}
