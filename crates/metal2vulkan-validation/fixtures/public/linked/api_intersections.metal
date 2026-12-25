// Owned fixture: intersection functions whose own facts the conformance suite reads: one of a
// triangle, one of a bounding box with a function constant. Written for this repository; no
// third-party source. No loops.
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

[[intersection(triangle)]] bool api_triangle(uint primitive [[primitive_id]]) {
    return primitive != 3u;
}

constant float api_radius [[function_constant(4)]];

struct ApiBoxHit {
    bool accept [[accept_intersection]];
    float distance [[distance]];
};

[[intersection(bounding_box)]] ApiBoxHit api_box(float3 origin [[origin]],
                                                 float nearest [[min_distance]]) {
    ApiBoxHit hit;
    hit.accept = origin.x < api_radius;
    hit.distance = nearest + 1.0f;
    return hit;
}
