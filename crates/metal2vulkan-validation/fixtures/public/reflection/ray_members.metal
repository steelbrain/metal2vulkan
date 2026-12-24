// Owned fixture: an argument buffer that holds what ray tracing takes (acceleration structures of
// both kinds, an array of two, and an intersection function table) beside a texture and a buffer, as
// a scene's argument buffer that every kernel of a program shares, and a kernel that traces no ray:
// it uses the texture and the buffer alone. Written for this repository; no third-party source.
// Loop-free.
#include <metal_stdlib>
using namespace metal;
using namespace metal::raytracing;

struct RayMembers {
    instance_acceleration_structure scene [[id(0)]];
    primitive_acceleration_structure mesh [[id(1)]];
    array<instance_acceleration_structure, 2> levels [[id(2)]];
    intersection_function_table<triangle_data, instancing> hits [[id(4)]];
    texture2d<float> image [[id(5)]];
    device uint *words [[id(6)]];
};

kernel void reflection_ray_members(constant RayMembers &args [[buffer(0)]],
                                   uint tid [[thread_position_in_grid]]) {
    args.words[tid] = args.image.get_width();
}
