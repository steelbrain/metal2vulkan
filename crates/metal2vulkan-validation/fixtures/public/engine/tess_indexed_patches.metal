// Owned fixture (written for this repository): a patch's control points under a control-point
// index buffer and its patch index under a patch index buffer. A rasterization-disabled
// post-tessellation vertex function (triangle patches of three control points, one `float`
// attribute each through a `PerPatchControlPoint` layout): patch `pid` of instance `iid` writes
// its three control points' values and `iid` to the four floats of out[(iid % 2) * 8 + pid % 8].
// Metal's control point `j` of patch `pid` is element `pid * 3 + j` of the layout, or, under a
// control-point index type, the index at that place in the draw's control-point index buffer
// (past its offset); `pid` is the patch's position, or the patch index buffer's word there.
// Loop-free.
#include <metal_stdlib>
using namespace metal;

struct IndexedPoint {
    float value [[attribute(0)]];
};

[[patch(triangle, 3)]]
vertex void tess_indexed_patches(patch_control_point<IndexedPoint> points [[stage_in]],
                                 uint pid [[patch_id]], uint iid [[instance_id]],
                                 device float4 *out [[buffer(0)]])
{
    out[(iid % 2) * 8 + pid % 8] =
        float4(points[0].value, points[1].value, points[2].value, float(iid));
}
