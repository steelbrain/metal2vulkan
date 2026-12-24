#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

// Four rays down through the triangle of each instance and one beside it. The triangle counts as
// non-opaque, so entry 0 of the table decides whether a ray's hit is taken.
kernel void intersection_table_entries(
    instance_acceleration_structure acceleration_structure [[buffer(5)]],
    intersection_function_table<instancing, triangle_data> table [[buffer(6)]],
    device uint *output [[buffer(0)]],
    uint thread_index [[thread_position_in_grid]]) {
    ray query;
    query.origin = float3(float(thread_index) * 0.4f - 0.6f, -0.75f, 1.0f);
    query.direction = float3(0.0f, 0.0f, -1.0f);
    query.min_distance = 0.0f;
    query.max_distance = 10.0f;

    intersector<instancing, triangle_data> trace;
    trace.force_opacity(forced_opacity::non_opaque);
    auto hit = trace.intersect(query, acceleration_structure, 0xffu, table);
    output[thread_index] = uint(hit.type);
}
