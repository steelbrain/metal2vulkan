// Owned fixture (written for this repository): a fragment function's `[[primitive_id]]` behind a
// post-tessellation vertex function. Patch `pid` of instance `iid` (triangle patches of three
// control points, no stage-in) covers part of its own tile of an 8x8 target, two pixels wide at
// column pid % 4 and four high at row iid % 2, and passes `pid` and `iid` flat; the fragment
// function writes (`[[primitive_id]]`, pid, iid, 1). Metal's `[[primitive_id]]` there is the
// patch's position in its draw, patch start included, the same in every instance.
#include <metal_stdlib>
using namespace metal;

struct TessIds {
    float4 position [[position]];
    uint pid [[flat]];
    uint iid [[flat]];
};

[[patch(triangle, 3)]]
vertex TessIds tess_primitive_ids(uint pid [[patch_id]], uint iid [[instance_id]],
                                  float3 bc [[position_in_patch]])
{
    float x = float(pid % 4) * 2.0f + 2.0f * bc.y;
    float y = float(iid % 2) * 4.0f + 4.0f * bc.z;
    TessIds o;
    o.position = float4(x / 4.0f - 1.0f, 1.0f - y / 4.0f, 0.0f, 1.0f);
    o.pid = pid;
    o.iid = iid;
    return o;
}

fragment uint4 tess_primitive_ids_fragment(TessIds in [[stage_in]],
                                           uint prim [[primitive_id]])
{
    return uint4(prim, in.pid, in.iid, 1u);
}
