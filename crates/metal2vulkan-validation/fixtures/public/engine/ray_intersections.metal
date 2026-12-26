// Owned fixture: every plain `intersector` a ray query answers, one entry each: a ray through a
// primitive or an instance structure, no intersection function, and every number of its result.
// Written for this repository; no third-party source.
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

static ray down() {
    ray r;
    r.origin = float3(0, 0, 1);
    r.direction = float3(0, 0, -1);
    r.min_distance = 0;
    r.max_distance = 10;
    return r;
}

// What every result has, words 0 to 3; the barycentrics and the face, 4 to 6; the instance, 8 and
// 9; and the transforms' columns weighed into words, 10 to 17.
template <typename R>
static void hit_words(R hit, device uint *out) {
    out[0] = uint(hit.type);
    out[1] = as_type<uint>(hit.distance);
    out[2] = hit.primitive_id;
    out[3] = hit.geometry_id;
}
template <typename R>
static void triangle_words(R hit, device uint *out) {
    out[4] = as_type<uint>(hit.triangle_barycentric_coord.x);
    out[5] = as_type<uint>(hit.triangle_barycentric_coord.y);
    out[6] = hit.triangle_front_facing;
}
template <typename R>
static void instance_words(R hit, device uint *out) {
    out[8] = hit.instance_id;
    out[9] = hit.user_instance_id;
}
template <typename R>
static void level_words(R hit, device uint *out) {
    out[7] = hit.instance_count;
    if (hit.instance_count > 0) {
        out[8] = hit.instance_id[0];
        out[9] = hit.user_instance_id[0];
    }
}
template <typename R>
static void space_words(R hit, device uint *out) {
    float4x3 world = hit.world_to_object_transform, object = hit.object_to_world_transform;
    for (uint i = 0; i < 4; i++) {
        out[10 + i] = as_type<uint>(dot(world[i], float3(1, 2, 4)));
        out[14 + i] = as_type<uint>(dot(object[i], float3(1, 2, 4)));
    }
}

#define TRACE(NAME, STRUCTURE, MASK, WORDS, ...)                                                     \
    kernel void NAME(STRUCTURE scene [[buffer(5)]], device uint *out [[buffer(0)]]) {                \
        intersector<__VA_ARGS__> trace;                                                              \
        auto hit = trace.intersect(down(), scene MASK);                                              \
        hit_words(hit, out);                                                                         \
        WORDS                                                                                        \
    }
#define PRIMITIVE(NAME, WORDS, ...) TRACE(NAME, primitive_acceleration_structure, , WORDS, __VA_ARGS__)
#define COMMA ,
#define INSTANCES(NAME, WORDS, ...) TRACE(NAME, instance_acceleration_structure, COMMA 0xffu, WORDS, __VA_ARGS__)
#define TRIANGLE triangle_words(hit, out);
#define INSTANCE instance_words(hit, out);
#define LEVELS level_words(hit, out);
#define SPACE space_words(hit, out);

PRIMITIVE(plain, )
PRIMITIVE(triangle, TRIANGLE, triangle_data)
PRIMITIVE(plain_of_many, , extended_limits)
PRIMITIVE(triangle_of_many, TRIANGLE, triangle_data, extended_limits)
INSTANCES(instance, INSTANCE, instancing)
INSTANCES(instance_triangle, INSTANCE TRIANGLE, instancing, triangle_data)
INSTANCES(instance_space, INSTANCE SPACE, instancing, world_space_data)
INSTANCES(instance_triangle_space, INSTANCE TRIANGLE SPACE, instancing, triangle_data, world_space_data)
INSTANCES(instance_of_many, INSTANCE, instancing, extended_limits)
INSTANCES(levels, LEVELS, instancing, max_levels<3>)
INSTANCES(levels_triangle, LEVELS TRIANGLE, instancing, max_levels<3>, triangle_data)
INSTANCES(levels_space, LEVELS SPACE, instancing, max_levels<3>, world_space_data)
INSTANCES(levels_triangle_space, LEVELS TRIANGLE SPACE, instancing, max_levels<3>, triangle_data, world_space_data)
INSTANCES(levels_of_many, LEVELS, instancing, max_levels<3>, extended_limits)
