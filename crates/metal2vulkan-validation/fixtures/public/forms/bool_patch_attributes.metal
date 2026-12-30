// Attributes of the type `bool` in a post-tessellation vertex function, a control point's and a
// patch's own, as `bool_attributes` has them in a vertex function and a kernel. Each function
// writes what it read for its patch. No rasterization, no loop.
#include <metal_stdlib>
using namespace metal;

struct One {
    bool own [[attribute(0)]];
};

struct Four {
    bool4 own [[attribute(0)]];
};

struct PointsOfOne {
    patch_control_point<One> points;
};

struct PointsOfFour {
    patch_control_point<Four> points;
};

[[patch(quad, 1)]] vertex void ac_point_bool(PointsOfOne in [[stage_in]],
                                             device uint *out [[buffer(0)]],
                                             uint patch [[patch_id]]) {
    out[patch] = in.points[0].own;
}

[[patch(quad, 1)]] vertex void ac_point_bool4(PointsOfFour in [[stage_in]],
                                              device uint4 *out [[buffer(0)]],
                                              uint patch [[patch_id]]) {
    out[patch] = uint4(in.points[0].own);
}

[[patch(quad, 1)]] vertex void ac_patch_bool(One in [[stage_in]],
                                             device uint *out [[buffer(0)]],
                                             uint patch [[patch_id]]) {
    out[patch] = in.own;
}

[[patch(quad, 1)]] vertex void ac_patch_bool4(Four in [[stage_in]],
                                              device uint4 *out [[buffer(0)]],
                                              uint patch [[patch_id]]) {
    out[patch] = uint4(in.own);
}
