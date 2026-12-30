// Structures of what `arrays_of_holders` leaves out, each taken as an array of no length by reference,
// which Apple's compiler describes as plain data: acceleration structures, function tables, pipeline
// and depth stencil states, arrays of these, C arrays of pointers and of textures, arrays of numbers
// and of structures, and pointers to packed types and to enumerations. Each kernel reads one word, so
// that every buffer counts as used. Read by the conformance suite's reflection cases alone.
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

struct Pair {
    uint key;
    uint load;
};

enum class Kind : ushort { one, two };

struct Traced {
    instance_acceleration_structure scene;
    primitive_acceleration_structure shape;
    acceleration_structure<instancing, primitive_motion> moving;
    intersection_function_table<triangle_data, instancing> hits;
    uint at;
};

struct States {
    compute_pipeline_state counted;
    render_pipeline_state drawn;
    depth_stencil_state tested;
    uint at;
};

struct Rows {
    constant Pair *pairs[2];
    texture2d<float> images[2];
    sampler hows[2];
    array<instance_acceleration_structure, 2> scenes;
    array<visible_function_table<uint(uint)>, 2> tables;
    array<command_buffer, 2> commands;
    uint at;
};

struct Plain {
    array<uint, 3> numbers;
    array<Pair, 2> pairs;
    Pair own[2];
    Kind kind;
    uint at;
};

struct Packed {
    device packed_float3 *points;
    device rgba8unorm<half4> *texels;
    device bool *flags;
    constant Kind *kinds;
    constant array<uint, 3> *triples;
    device atomic_int *count;
    device atomic_int *counts[2];
    uint at;
};

kernel void ho_traced(constant Traced (&held [[buffer(0)]])[], device uint *out [[buffer(1)]]) {
    out[0] = held[1].at;
}

kernel void ho_states(constant States (&held [[buffer(0)]])[], device uint *out [[buffer(1)]]) {
    out[0] = held[1].at;
}

kernel void ho_rows(constant Rows (&held [[buffer(0)]])[], device uint *out [[buffer(1)]]) {
    out[0] = held[1].at;
}

kernel void ho_plain(constant Plain (&held [[buffer(0)]])[], device uint *out [[buffer(1)]]) {
    out[0] = held[1].at + held[1].numbers[2];
}

kernel void ho_packed(constant Packed (&held [[buffer(0)]])[], device uint *out [[buffer(1)]]) {
    out[0] = held[1].at + uint(held[1].points[1].y);
}
