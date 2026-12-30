// Owned fixture: `passes_by_lot` with a post-tessellation vertex function, for the conformance suite's
// case of patches among the draws of a pass. A patch is a triangle of three control points, placed as a
// vertex of `placed_by_lot` is by an offset and a depth its instance holds, so its triangles lie where
// one of the control points would. Every fragment takes its first control point's number.
#include "passes_by_lot.metal"

struct ControlPoint {
    float4 position [[attribute(0)]];
    uint number [[attribute(1)]];
};

struct Patch {
    patch_control_point<ControlPoint> points;
};

struct Instance {
    packed_float4 place;
    uint number;
};

[[patch(triangle, 3)]]
vertex Sent patched_by_lot(Patch in [[stage_in]], float3 at [[position_in_patch]],
                           constant Instance *instances [[buffer(2)]],
                           uint instance [[instance_id]]) {
    float2 corner = in.points[0].position.xy * at.x + in.points[1].position.xy * at.y +
                    in.points[2].position.xy * at.z;
    float4 place = instances[instance].place;
    return {float4(corner + place.xy, place.z, 1.0), in.points[0].number,
            instances[instance].number};
}
