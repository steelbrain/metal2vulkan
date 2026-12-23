// Owned fixture: `patch_control_point<T>::size()`, the control points of a patch, as the bound of a
// loop over them, in a function that states no count of them: with `[[patch(quad, 4)]]` Metal's
// compiler folds it, and without a count it leaves a call. The position is a corner of the patch by
// the vertex's place in it, and the colour sums every control point's.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct CountCorner {
    float2 position [[attribute(0)]];
    float4 color [[attribute(1)]];
};

struct CountPatch {
    patch_control_point<CountCorner> corners;
};

struct CountOut {
    float4 position [[position]];
    float4 color;
};

[[patch(quad)]]
vertex CountOut patch_control_point_open(CountPatch patch [[stage_in]],
                                          float2 uv [[position_in_patch]]) {
    float2 low = mix(patch.corners[0].position, patch.corners[1].position, uv.x);
    float2 high = mix(patch.corners[3].position, patch.corners[2].position, uv.x);
    float4 color = 0.0;
    for (size_t i = 0; i < patch.corners.size(); ++i) {
        color += patch.corners[i].color;
    }
    return {float4(mix(low, high, uv.y), 0.0, 1.0), color / float(patch.corners.size())};
}

fragment float4 patch_control_point_open_color(CountOut in [[stage_in]]) {
    return in.color;
}
