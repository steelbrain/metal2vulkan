// Rectangles at a depth of each instance's own, whose fragments write a stencil of each pixel's
// own or a colour, and the readers of a texture: a kernel and a fragment function.
#include <metal_stdlib>
using namespace metal;

struct Box {
    float4 corners;
    float4 depth;
};

struct Placed {
    float4 at [[position]];
};

vertex Placed sr_box(uint v [[vertex_id]], uint i [[instance_id]],
                     constant Box *boxes [[buffer(0)]]) {
    constant Box &box = boxes[i];
    return {float4(v & 1 ? box.corners.z : box.corners.x, v & 2 ? box.corners.w : box.corners.y,
                   box.depth.x, 1)};
}

struct Written {
    uint stencil [[stencil]];
};

fragment Written sr_stencil(Placed in [[stage_in]]) {
    uint2 at = uint2(in.at.xy);
    return {0x40 + at.x + 8 * at.y};
}

fragment float4 sr_plain(Placed in [[stage_in]]) {
    return float4(1, 0, 0, 0);
}

fragment float4 sr_copy(Placed in [[stage_in]], texture2d<float> from [[texture(0)]]) {
    return from.read(uint2(in.at.xy)).yzwx;
}

kernel void sr_read(texture2d<float> from [[texture(0)]], device float4 *out [[buffer(0)]],
                    constant float &scale [[buffer(1)]], uint2 at [[thread_position_in_grid]]) {
    out[at.y * from.get_width() + at.x] = from.read(at) * scale;
}
