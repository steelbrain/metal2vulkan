// Rectangles drawn as the instances of one draw, each at a depth of its own, whose fragments write a
// stencil alone or beside colours, and count in a buffer how many of them ran.
// metal-fast-math: off
#include <metal_stdlib>
using namespace metal;

struct Box {
    float4 corners;
    float depth;
    uint word;
    uint slice;
    uint unused;
};

struct Placed {
    float4 at [[position]];
    uint word [[flat]];
};

struct Sliced {
    float4 at [[position]];
    uint word [[flat]];
    uint slice [[render_target_array_index]];
};

static float4 corner(uint v, constant Box &box) {
    bool right = v == 1u || v == 3u || v == 4u;
    bool up = v == 2u || v == 4u || v == 5u;
    return float4(right ? box.corners.z : box.corners.x, up ? box.corners.w : box.corners.y,
                  box.depth, 1.0);
}

vertex Placed sb_box(uint v [[vertex_id]], uint i [[instance_id]],
                     constant Box *boxes [[buffer(0)]]) {
    return {corner(v, boxes[i]), boxes[i].word};
}

vertex Sliced sb_sliced(uint v [[vertex_id]], uint i [[instance_id]],
                        constant Box *boxes [[buffer(0)]]) {
    return {corner(v, boxes[i]), boxes[i].word, boxes[i].slice};
}

static float4 codes(uint w) {
    return float4((w + uint4(0u, 85u, 170u, 255u)) & 255u) / 255.0;
}

// Its word, and the pixel's column.
static uint stencil_of(Placed in) {
    return in.word + uint(in.at.x);
}

struct Alone {
    uint stencil [[stencil]];
};

struct Beside {
    float4 color [[color(0)]];
    uint stencil [[stencil]];
};

struct Apart {
    float4 color [[color(0)]];
    uint4 third [[color(2)]];
    uint stencil [[stencil]];
};

struct Deep {
    float4 color [[color(0)]];
    float depth [[depth(any)]];
    uint stencil [[stencil]];
};

fragment Alone sb_alone(Placed in [[stage_in]]) {
    return {stencil_of(in)};
}

fragment Beside sb_beside(Placed in [[stage_in]]) {
    return {codes(in.word), stencil_of(in)};
}

fragment float4 sb_plain(Placed in [[stage_in]]) {
    return codes(in.word);
}

// Counts itself, by its column's low two bits, and drops every fifth fragment.
fragment Beside sb_counts(Placed in [[stage_in]], device atomic_uint *ran [[buffer(0)]]) {
    uint2 at = uint2(in.at.xy);
    atomic_fetch_add_explicit(&ran[at.x & 3u], 1u, memory_order_relaxed);
    if ((at.x + at.y) % 5u == 4u) {
        discard_fragment();
    }
    return {codes(in.word), stencil_of(in)};
}

fragment Apart sb_apart(Placed in [[stage_in]]) {
    uint4 third = uint4(in.word, uint(in.at.y), 7u, 9u);
    return {codes(in.word), third, stencil_of(in)};
}

// At the rectangle's depth, or a quarter behind it in every other column.
fragment Deep sb_deep(Placed in [[stage_in]]) {
    float behind = (uint(in.at.x) & 1u) == 0u ? 0.0 : 0.25;
    return {codes(in.word), in.at.z + behind, stencil_of(in)};
}

// Covers every sample or none, by turns.
fragment Beside sb_covers(Placed in [[stage_in]]) {
    float4 color = codes(in.word);
    color.a = ((uint(in.at.x) + uint(in.at.y)) & 1u) == 0u ? 1.0 : 0.0;
    return {color, stencil_of(in)};
}
