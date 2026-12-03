// Owned fixture: quad patches of four control points that a kernel encodes into an indirect command
// buffer as indexed patch draws and a render pass executes. Kernel `icb_merged_ipatches` encodes
// command `tid`: vertex buffer 0 its own word of `marks`, vertex buffer 1 the frame, vertex buffer
// 2 the control points (a `float2` each, read through the pipeline's `PerPatchControlPoint` layout
// at that buffer), and the indexed patch draw `draws[tid]` (patch start, patch count, instance
// count, base instance) with no patch index buffer, the control-point indices `points` (`ushort`s,
// the pipeline's `UInt16` type), their factors from `factors` (one record a patch, read at the
// patch's position), no factor instance stride and a factor scale of 1. Control point `j` of patch
// `p` is the point the index at `4p + j` names: its top left, top right, bottom left and bottom
// right corners in pixels. Instance `iid` moves the patch down `iid` rows of `frame.z` pixels
// (`frame` is the target's width, height and row stride in pixels), and each of its points
// carries its command's mark, `p`, `iid` and the draw's base instance flat to the fragment
// function, which returns them. The post-tessellation vertex function writes no memory, and the
// fragment function reads no buffer.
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

struct MergedCorner {
    float2 xy [[attribute(0)]];
};

struct MergedOut {
    float4 position [[position]];
    uint4 ids [[flat]];
};

kernel void icb_merged_ipatches(device const MergedCommands &encoder [[buffer(0)]],
                                device const MergedDraw *draws [[buffer(1)]],
                                constant uint *marks [[buffer(2)]],
                                constant float4 *frame [[buffer(3)]],
                                device const float2 *corners [[buffer(4)]],
                                device const ushort *points [[buffer(5)]],
                                device const MTLQuadTessellationFactorsHalf *factors [[buffer(6)]],
                                uint tid [[thread_position_in_grid]]) {
    render_command command(encoder.commands, tid);
    command.set_vertex_buffer(marks + tid, 0);
    command.set_vertex_buffer(frame, 1);
    command.set_vertex_buffer(corners, 2);
    MergedDraw d = draws[tid];
    command.draw_indexed_patches(4, d.start, d.count, (const device uint *)nullptr, points,
                                 d.instances, d.base, factors, 0, 1.0f);
}

[[patch(quad, 4)]]
vertex MergedOut icb_merged_ipatch_vertex(patch_control_point<MergedCorner> corner [[stage_in]],
                                          uint patch [[patch_id]], uint iid [[instance_id]],
                                          uint base [[base_instance]],
                                          float2 uv [[position_in_patch]],
                                          constant uint &mark [[buffer(0)]],
                                          constant float4 &frame [[buffer(1)]]) {
    float2 top = mix(corner[0].xy, corner[1].xy, uv.x);
    float2 bottom = mix(corner[2].xy, corner[3].xy, uv.x);
    float2 at = mix(top, bottom, uv.y) + float2(0.0, float(iid) * frame.z);
    MergedOut out;
    out.position = float4(2.0 * at.x / frame.x - 1.0, 1.0 - 2.0 * at.y / frame.y, 0.0, 1.0);
    out.ids = uint4(mark, patch, iid, base);
    return out;
}

fragment uint4 icb_merged_ipatch_fragment(MergedOut in [[stage_in]]) {
    return in.ids;
}
