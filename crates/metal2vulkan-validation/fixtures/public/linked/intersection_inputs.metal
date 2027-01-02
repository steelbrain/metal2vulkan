// Owned fixture: intersection functions whose inputs are resources, the ray's payload, an argument a
// function constant gates, and the values of a moving triangle, of a function buffer and of nested
// instances. Written for this repository; no third-party source. No loops.
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

constant bool inputs_limited [[function_constant(2)]];

struct InputsHeld {
    texture2d<float> image;
    sampler look;
    device uint *words;
};

struct InputsBoxHit {
    bool on [[continue_search]];
    bool accept [[accept_intersection]];
    float at [[distance]];
};

[[intersection(bounding_box)]] InputsBoxHit
inputs_resources(float3 origin [[origin]], ushort primitive [[primitive_id]],
                 bool solid [[opaque]],
                 constant float &limit [[buffer(0), function_constant(inputs_limited)]],
                 constant InputsHeld &held [[buffer(1)]],
                 visible_function_table<float(float)> shape [[buffer(2)]],
                 device atomic_uint *count [[buffer(3)]],
                 ray_data float2 &payload [[payload]]) {
    atomic_fetch_add_explicit(count, 1u, memory_order_relaxed);
    InputsBoxHit hit;
    hit.on = held.image.sample(held.look, origin.xy, level(0)).x > 0.5f;
    hit.accept = !solid && held.words[primitive] != 0u;
    hit.at = shape[primitive](inputs_limited ? limit : 1.0f);
    payload.x += hit.at;
    return hit;
}

[[intersection(triangle, primitive_motion)]] bool
inputs_motion(float when [[time]], float from [[motion_start_time]], float to [[motion_end_time]],
              uint keys [[key_frame_count]]) {
    return when > from && when < to && keys > 1u;
}

[[intersection(triangle, intersection_function_buffer, user_data)]] bool
inputs_function_buffer(uint which [[function_id]], const device uint *given [[user_data_buffer]]) {
    return given[which] > 0u;
}

[[intersection(triangle, instancing, max_levels<3>)]] bool
inputs_levels(array_ref<uint> ids [[instance_id]], array_ref<uint> users [[user_instance_id]]) {
    return ids[0] != users[users.size() - 1];
}
