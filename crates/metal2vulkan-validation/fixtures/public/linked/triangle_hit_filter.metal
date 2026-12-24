#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

// Takes a hit in the part of the triangle nearest its second vertex.
[[intersection(triangle, instancing, triangle_data)]]
bool accept_near_second_vertex(float2 barycentrics [[barycentric_coord]]) {
    return barycentrics.x > 0.5f;
}
