#include <metal_stdlib>
using namespace metal;

struct Outer { float4 row; uint tail[4]; };
struct Held { constant Outer *outer [[id(0)]]; device uint *words [[id(1)]]; };
struct Payload { uint count; float shade; };
struct Corner { float4 position [[position]]; float4 tint; };
struct Face { uint word [[flat]]; };
using Drawn = mesh<Corner, Face, 3, 1, topology::triangle>;

// Every argument an object function takes, unused but the grid it sets.
[[object]] void unused_object(mesh_grid_properties grid,
                              object_data Payload &payload [[payload]],
                              constant Outer &one_struct [[buffer(0)]],
                              const device uint *read_words [[buffer(1)]],
                              device uint *written_words [[buffer(2)]],
                              constant Held &held [[buffer(3)]],
                              texture2d<float> sampled [[texture(0)]],
                              sampler smooth [[sampler(0)]],
                              threadgroup uint *shared_words [[threadgroup(0)]],
                              uint3 place [[thread_position_in_grid]],
                              uint3 in_group [[thread_position_in_threadgroup]],
                              uint3 group [[threadgroup_position_in_grid]],
                              uint3 group_size [[threads_per_threadgroup]],
                              uint3 threads [[threads_per_grid]],
                              uint3 groups [[threadgroups_per_grid]],
                              uint index [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    grid.set_threadgroups_per_grid(uint3(1));
}

// The same of a mesh function.
[[mesh]] void unused_mesh(Drawn drawn,
                          const object_data Payload &payload [[payload]],
                          constant Outer &one_struct [[buffer(0)]],
                          const device uint *read_words [[buffer(1)]],
                          device uint *written_words [[buffer(2)]],
                          constant Held &held [[buffer(3)]],
                          texture2d<float> sampled [[texture(0)]],
                          sampler smooth [[sampler(0)]],
                          uint3 place [[thread_position_in_grid]],
                          uint3 in_group [[thread_position_in_threadgroup]],
                          uint3 group [[threadgroup_position_in_grid]],
                          uint3 group_size [[threads_per_threadgroup]],
                          uint3 threads [[threads_per_grid]],
                          uint3 groups [[threadgroups_per_grid]],
                          uint index [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    drawn.set_primitive_count(1);
    for (uint n = 0; n < 3; ++n) {
        Corner corner;
        corner.position = float4(n == 1 ? 3.0 : -1.0, n == 2 ? 3.0 : -1.0, 0.5, 1.0);
        corner.tint = float4(0.25, 0.75, 0.5, 1.0);
        drawn.set_vertex(n, corner);
        drawn.set_index(n, n);
    }
    Face face;
    face.word = 5;
    drawn.set_primitive(0, face);
}

struct Shown { Corner corner; Face face; };
fragment float4 mesh_shown(Shown in [[stage_in]]) {
    return float4(in.corner.tint.rgb, float(in.face.word) / 8.0);
}
