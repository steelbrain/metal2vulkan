// Owned fixture: a visible function and an intersection function with a user annotation
// (MTLFunctionReflection.userAnnotation, the string the attribute passes), each beside one
// without: functions a pipeline links, which are no stage of it.
// Written for this repository; no third-party source. Loop-free.
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

[[visible]] [[user_annotation("visible annotation")]]
uint reflection_annotated_visible(uint x) {
    return x + 1u;
}

[[visible]]
uint reflection_unannotated_visible(uint x) {
    return x + 2u;
}

[[intersection(triangle, triangle_data)]] [[user_annotation("intersection annotation")]]
bool reflection_annotated_intersection(float2 barycentrics [[barycentric_coord]]) {
    return barycentrics.x > 0.5f;
}

[[intersection(triangle, triangle_data)]]
bool reflection_unannotated_intersection(float2 barycentrics [[barycentric_coord]]) {
    return barycentrics.x < 0.5f;
}
