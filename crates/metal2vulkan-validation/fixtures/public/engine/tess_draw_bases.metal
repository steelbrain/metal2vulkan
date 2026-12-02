// Owned fixture (written for this repository): a draw's base instance after tessellation. A
// rasterization-disabled post-tessellation vertex function (triangle patches of three control
// points, no stage-in): patch `pid` of instance `iid` writes `pid`, `iid`, `[[base_instance]]` and
// 1 to the four words of out[(iid % 4) * 8 + pid % 8], so each patch of up to eight consecutive
// ones and each instance of up to four consecutive ones lands in a slot of its own. Metal allows
// `[[base_instance]]` there (and refuses `[[base_vertex]]`); its instance id includes the draw's
// base instance. Loop-free.
#include <metal_stdlib>
using namespace metal;

[[patch(triangle, 3)]]
vertex void draw_bases_after_tessellation(uint pid [[patch_id]], uint iid [[instance_id]],
                                          uint base_instance [[base_instance]],
                                          device uint4 *out [[buffer(0)]])
{
    out[(iid % 4) * 8 + pid % 8] = uint4(pid, iid, base_instance, 1u);
}
