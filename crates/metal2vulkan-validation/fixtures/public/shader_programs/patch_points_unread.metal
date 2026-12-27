// Owned fixture: post-tessellation functions that declare control points and fetch none: one reads
// an attribute of the patch, one the number of the control points, and one nothing of its stage
// input. Optimized, Metal's compiler names no function for their control points
// (`air.patch_control_point_function` is null) and marks the input itself unused.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct UnreadCorner {
    float2 position [[attribute(0)]];
    uint3 tag [[attribute(2)]];
};

struct UnreadPatch {
    patch_control_point<UnreadCorner> corners;
    float4 color [[attribute(5)]];
};

struct UnreadOut {
    float4 position [[position]];
    float4 color [[flat]];
};

static UnreadOut over_the_target(float2 uv, float4 color) {
    return {float4(uv * 2.0 - 1.0, 0.5, 1.0), color};
}

[[patch(quad, 4)]]
vertex UnreadOut patch_attribute_alone(UnreadPatch patch [[stage_in]],
                                       float2 uv [[position_in_patch]]) {
    return over_the_target(uv, patch.color);
}

[[patch(quad)]]
vertex UnreadOut patch_size_alone(UnreadPatch patch [[stage_in]], float2 uv [[position_in_patch]]) {
    return over_the_target(uv, float4(patch.corners.size(), 0.25, 0.5, 1.0));
}

[[patch(quad, 4)]]
vertex UnreadOut patch_input_unread(UnreadPatch patch [[stage_in]], float2 uv [[position_in_patch]],
                                    constant float4 &color [[buffer(3)]]) {
    return over_the_target(uv, color);
}

fragment float4 patch_points_unread_color(UnreadOut in [[stage_in]]) {
    return in.color;
}
