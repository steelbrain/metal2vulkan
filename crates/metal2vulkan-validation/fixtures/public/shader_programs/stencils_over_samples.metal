// Rectangles whose fragments run once for each sample they cover, know which sample theirs is and
// what the pixel's coverage is, and write a stencil of their own, alone or beside a colour.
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

vertex Placed ss_box(uint v [[vertex_id]], uint i [[instance_id]],
                     constant Box *boxes [[buffer(0)]]) {
    constant Box &box = boxes[i];
    bool right = v == 1u || v == 3u || v == 4u;
    bool up = v == 2u || v == 4u || v == 5u;
    return {float4(right ? box.corners.z : box.corners.x, up ? box.corners.w : box.corners.y,
                   box.depth, 1.0), box.word};
}

struct Alone {
    uint stencil [[stencil]];
};

struct Beside {
    float4 color [[color(0)]];
    uint stencil [[stencil]];
};

// Its word, and its sample.
fragment Alone ss_sample(Placed in [[stage_in]], uint sample [[sample_id]]) {
    return {in.word + 16u * sample};
}

// Its word, its sample, and the samples of its pixel.
fragment Alone ss_covered(Placed in [[stage_in]], uint sample [[sample_id]],
                          uint covered [[sample_mask]]) {
    return {in.word + 16u * sample + (covered & 15u)};
}

// The same, beside a colour that says as much, every second column's odd samples dropped.
fragment Beside ss_dropped(Placed in [[stage_in]], uint sample [[sample_id]],
                           uint covered [[sample_mask]]) {
    if ((sample & uint(in.at.x) & 1u) != 0u) {
        discard_fragment();
    }
    float4 color = float4(uint4(in.word, 16u * sample, covered & 15u, 255u)) / 255.0;
    return {color, in.word + 16u * sample + (covered & 15u)};
}
