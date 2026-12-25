// Owned fixture: boxes drawn as quad patches, for the conformance cases `patch_frames`. A kernel
// writes each patch's tessellation factors for a frame, none where the window does not meet the box
// or where its mark is not asked for; the vertex function lays the patch's points over the box, whose
// place, sides, colour and depth are attributes of the patch. Whatever the factors, a patch covers its
// box's pixels once. Every number is an integer or a code of an 8-bit channel. Written for this
// repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct PfdBox {
    int2 at;
    int2 size;
    uint color;
    float depth;
    uint mark;
    uint pad;
};

struct PfdView {
    int2 move;    // of every box
    int2 screen;  // its sides
    uint marks;   // the marks asked for
    uint turn;    // added to a patch's index for its factors
};

struct PfdPatch {
    int2 at [[attribute(0)]];
    int2 size [[attribute(1)]];
    float4 color [[attribute(2)]];
    float depth [[attribute(3)]];
};

struct PfdVertex {
    float4 position [[position]];
    float4 color [[flat]];
};

kernel void pfd_factors(const device PfdBox *boxes [[buffer(0)]],
                        constant PfdView &view [[buffer(1)]],
                        device MTLQuadTessellationFactorsHalf *factors [[buffer(2)]],
                        uint id [[thread_position_in_grid]]) {
    PfdBox box = boxes[id];
    int2 at = box.at + view.move;
    bool shown = all(at < view.screen) && all(at + box.size > 0) && (box.mark & view.marks) != 0u;
    uint turned = id + view.turn;
    MTLQuadTessellationFactorsHalf each;
    for (uint edge = 0u; edge < 4u; edge++) {
        each.edgeTessellationFactor[edge] = shown ? half(1u + (turned + edge) % 5u) : 0.0h;
    }
    each.insideTessellationFactor[0] = half(1u + turned % 4u);
    each.insideTessellationFactor[1] = half(1u + turned % 3u);
    factors[id] = each;
}

[[patch(quad, 1)]] vertex PfdVertex pfd_patch(PfdPatch box [[stage_in]],
                                              float2 uv [[position_in_patch]],
                                              constant PfdView &view [[buffer(1)]]) {
    float2 at = float2(box.at + view.move) + float2(box.size) * uv;
    PfdVertex out;
    out.position = float4(at.x * 2.0 / float(view.screen.x) - 1.0,
                          1.0 - at.y * 2.0 / float(view.screen.y), box.depth, 1.0);
    out.color = box.color;
    return out;
}

fragment float4 pfd_color(PfdVertex in [[stage_in]]) {
    return in.color;
}

// The same box as six vertices.
vertex PfdVertex pfd_box(uint vid [[vertex_id]], uint iid [[instance_id]],
                         const device PfdBox *boxes [[buffer(0)]],
                         constant PfdView &view [[buffer(1)]]) {
    PfdBox box = boxes[iid];
    int2 past = int2(vid == 1u || vid == 3u || vid == 4u ? 1 : 0,
                     vid == 2u || vid == 4u || vid == 5u ? 1 : 0);
    float2 at = float2(box.at + view.move + box.size * past);
    PfdVertex out;
    out.position = float4(at.x * 2.0 / float(view.screen.x) - 1.0,
                          1.0 - at.y * 2.0 / float(view.screen.y), box.depth, 1.0);
    out.color = unpack_unorm4x8_to_float(box.color).yzxw;
    return out;
}
