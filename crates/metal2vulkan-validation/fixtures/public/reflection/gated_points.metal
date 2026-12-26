// Owned fixture: a post-tessellation vertex function that reads its control points only where one
// function constant says, one field of which another constant gates. Written for this repository; no
// third-party source. Loop-free.
#include <metal_stdlib>
using namespace metal;

constant bool reflection_read_points [[function_constant(0)]];
constant bool reflection_hold_second [[function_constant(1)]];

struct ReflectionHeldPoint {
    float4 p [[attribute(0)]];
    float4 q [[attribute(1), function_constant(reflection_hold_second)]];
};

struct ReflectionHeldPatch {
    patch_control_point<ReflectionHeldPoint> cps;
    float4 pf [[attribute(3)]];
};

[[patch(quad, 4)]]
vertex float4 reflection_held_points(ReflectionHeldPatch in [[stage_in]],
                                     float2 uv [[position_in_patch]]) {
    float4 p = in.pf * uv.x;
    if (reflection_read_points) {
        p += in.cps[0].p;
        if (reflection_hold_second) {
            p += in.cps[1].q;
        }
    }
    return p;
}
