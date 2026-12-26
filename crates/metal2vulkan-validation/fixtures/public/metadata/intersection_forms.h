#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

struct Hit { bool accept [[accept_intersection]]; float distance [[distance]]; };

// Every value an intersection function takes, unused.
[[intersection(triangle, triangle_data, instancing)]]
bool unused_triangle(float3 origin [[origin]], float3 direction [[direction]], float nearest [[min_distance]],
                     float furthest [[max_distance]], uint primitive [[primitive_id]], uint geometry [[geometry_id]],
                     uint instance [[instance_id]], float2 weights [[barycentric_coord]], bool front [[front_facing]],
                     uint offset [[geometry_intersection_function_table_offset]],
                     uint instance_offset [[instance_intersection_function_table_offset]]) {
    return true;
}
[[intersection(bounding_box, triangle_data, instancing)]]
Hit unused_box(float3 origin [[origin]], float3 direction [[direction]], float nearest [[min_distance]],
               float furthest [[max_distance]], uint primitive [[primitive_id]], uint geometry [[geometry_id]],
               uint instance [[instance_id]], uint offset [[geometry_intersection_function_table_offset]]) {
    return {true, 1.0f};
}
[[intersection(bounding_box, triangle_data)]] Hit box_of_data(float nearest [[min_distance]]) { return {true, nearest}; }
[[intersection(triangle, instancing)]] bool instanced(uint instance [[instance_id]]) { return instance != 1; }
#if __METAL_VERSION__ >= 310
[[intersection(bounding_box, triangle_data, instancing, max_levels<3>)]] Hit levels_box(float nearest [[min_distance]]) { return {true, nearest}; }
[[intersection(triangle, instancing, max_levels<3>)]] bool deep_levels(uint primitive [[primitive_id]]) { return primitive != 2; }
[[intersection(triangle, instancing, max_levels<2>)]] bool levels(uint primitive [[primitive_id]]) { return primitive != 1; }
#endif
