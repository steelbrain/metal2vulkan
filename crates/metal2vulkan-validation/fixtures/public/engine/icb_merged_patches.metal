// Owned fixture: quad patches that a kernel encodes into an indirect command buffer and a render
// pass executes. Kernel `icb_merged_patches` encodes command `tid`: vertex buffer 0 its own word of
// `marks`, vertex buffer 1 the frame, vertex buffer 2 the patches' pixel rectangles, and the patch
// draw `draws[tid]` (patch start, patch count, instance count, base instance) of quad patches of one
// control point, with no patch index buffer, their factors from `factors` (one record a patch, read
// at the patch's position), no factor instance stride and a factor scale of 1. Patch `p` of
// instance `iid` covers the rectangle from `xy[2p]` to `xy[2p + 1]` moved down `iid` rows of
// `frame.z` pixels (`frame` is the target's width, height and row stride in pixels), and each of
// its points carries its command's mark, `p`, `iid` and the draw's base instance flat to the
// fragment function, which returns them. The post-tessellation vertex function writes no memory,
// and the fragment function reads no buffer.
// Written for this repository; no third-party source.
// Loop-free.
#include <metal_stdlib>
using namespace metal;

struct MergedCommands {
    command_buffer commands;
};

struct MergedDraw {
    uint start;
    uint count;
    uint instances;
    uint base;
};

struct MergedOut {
    float4 position [[position]];
    uint4 ids [[flat]];
};

kernel void icb_merged_patches(device const MergedCommands &encoder [[buffer(0)]],
                               device const MergedDraw *draws [[buffer(1)]],
                               constant uint *marks [[buffer(2)]],
                               constant float4 *frame [[buffer(3)]],
                               device const float2 *xy [[buffer(4)]],
                               device const MTLQuadTessellationFactorsHalf *factors [[buffer(5)]],
                               uint tid [[thread_position_in_grid]]) {
    render_command command(encoder.commands, tid);
    command.set_vertex_buffer(marks + tid, 0);
    command.set_vertex_buffer(frame, 1);
    command.set_vertex_buffer(xy, 2);
    MergedDraw d = draws[tid];
    command.draw_patches(1, d.start, d.count, (const device uint *)nullptr, d.instances, d.base,
                         factors, 0, 1.0f);
}

[[patch(quad, 1)]]
vertex MergedOut icb_merged_patch_vertex(uint patch [[patch_id]], uint iid [[instance_id]],
                                         uint base [[base_instance]],
                                         float2 uv [[position_in_patch]],
                                         constant uint &mark [[buffer(0)]],
                                         constant float4 &frame [[buffer(1)]],
                                         device const float2 *xy [[buffer(2)]]) {
    float2 at = mix(xy[2 * patch], xy[2 * patch + 1], uv) + float2(0.0, float(iid) * frame.z);
    MergedOut out;
    out.position = float4(2.0 * at.x / frame.x - 1.0, 1.0 - 2.0 * at.y / frame.y, 0.0, 1.0);
    out.ids = uint4(mark, patch, iid, base);
    return out;
}

fragment uint4 icb_merged_patch_fragment(MergedOut in [[stage_in]]) {
    return in.ids;
}
