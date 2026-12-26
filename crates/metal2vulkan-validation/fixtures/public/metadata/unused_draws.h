#include <metal_stdlib>
using namespace metal;

struct Inner { uint2 pair; float weight; };
struct Outer { float4 row; Inner inner; uint tail[3]; };
struct Held {
    constant Outer *outer [[id(0)]];
    device uint *words [[id(1)]];
    texture2d<float> picture [[id(2)]];
};

struct Fetched { float4 first [[attribute(0)]]; float2 second [[attribute(1)]]; };
struct Placed { float4 position [[position]]; float4 tint; float2 across; uint word [[flat]]; };

// A triangle over the whole target from the vertex's number alone.
static float4 corner(uint vertex_index) {
    return float4(vertex_index == 1 ? 3.0 : -1.0, vertex_index == 2 ? 3.0 : -1.0, 0.5, 1.0);
}

// Every kind of argument a vertex function takes, unused but for the vertex's number.
vertex Placed unused_vertex(uint vertex_index [[vertex_id]],
                            Fetched fetched [[stage_in]],
                            uint instance [[instance_id]],
                            uint first_vertex [[base_vertex]],
                            uint first_instance [[base_instance]],
#if __METAL_VERSION__ >= 230
                            uint view [[amplification_id]],
                            uint views [[amplification_count]],
#endif
                            constant Outer &one_struct [[buffer(1)]],
                            constant Outer *structs [[buffer(2)]],
                            constant uint &one_word [[buffer(3)]],
                            constant uint *words [[buffer(4)]],
                            const device Outer *reads [[buffer(5)]],
                            const device uint *read_words [[buffer(6)]],
                            const device Outer &one_read [[buffer(7)]],
                            const device uint &one_read_word [[buffer(8)]],
                            constant Held &held [[buffer(9)]],
                            constant Held *several_held [[buffer(10)]],
                            texture2d<float> sampled [[texture(0)]],
                            texture2d<float, access::read> read [[texture(1)]],
                            sampler smooth [[sampler(0)]]) {
    Placed placed;
    placed.position = corner(vertex_index);
    placed.tint = float4(0.25, 0.5, 0.75, 1.0);
    placed.across = placed.position.xy;
    placed.word = 7;
    return placed;
}

// The buffers a vertex function writes, unused, in a function that returns nothing.
vertex void unused_vertex_writes(device Outer *writtens [[buffer(0)]],
                                 device uint *written_words [[buffer(1)]],
                                 device Outer &one_written [[buffer(2)]],
                                 device uint &one_written_word [[buffer(3)]],
                                 device Held &held [[buffer(4)]],
                                 device uint *out [[buffer(5)]],
                                 uint vertex_index [[vertex_id]]) {
    out[vertex_index] = 0x6a00 + vertex_index;
}

// Every kind of argument a fragment function takes, unused.
fragment float4 unused_fragment(Placed placed [[stage_in]],
                                bool front [[front_facing]],
                                uint primitive [[primitive_id]],
                                uint sample_index [[sample_id]],
                                uint covered [[sample_mask]],
                                uint slice [[render_target_array_index]],
                                uint viewport_index [[viewport_array_index]],
#if __METAL_VERSION__ >= 230
                                float3 weights [[barycentric_coord]],
#endif
#if __METAL_VERSION__ >= 300
                                uint view [[amplification_id]],
                                uint views [[amplification_count]],
#endif
                                uint lane [[thread_index_in_simdgroup]],
                                uint quad_lane [[thread_index_in_quadgroup]],
                                uint simd_width [[threads_per_simdgroup]],
                                constant Outer &one_struct [[buffer(1)]],
                                constant Outer *structs [[buffer(2)]],
                                constant uint &one_word [[buffer(3)]],
                                constant uint *words [[buffer(4)]],
                                const device Outer *reads [[buffer(5)]],
                                const device uint *read_words [[buffer(6)]],
                                const device Outer &one_read [[buffer(7)]],
                                const device uint &one_read_word [[buffer(8)]],
                                device Outer *writtens [[buffer(9)]],
                                device uint *written_words [[buffer(10)]],
                                constant Held &held [[buffer(11)]],
                                constant Held *several_held [[buffer(12)]],
                                texture2d<float> sampled [[texture(0)]],
                                texture2d<float, access::read> read [[texture(1)]],
                                texture2d<float, access::write> written [[texture(2)]],
                                texture2d<float, access::read_write> both [[texture(3)]],
                                sampler smooth [[sampler(0)]]) {
    return float4(1.0, 0.5, 0.25, 0.75);
}

fragment float4 shown(Placed placed [[stage_in]]) {
    return float4(placed.tint.rgb, float(placed.word) / 8.0);
}

struct Point { float4 at [[attribute(0)]]; };
struct Patch { patch_control_point<Point> points; float4 own [[attribute(1)]]; };

// A patch's number and place, unused.
[[patch(triangle, 3)]] vertex Placed unused_patch(Patch corners [[stage_in]],
                                                  uint patch_index [[patch_id]],
                                                  uint instance [[instance_id]],
                                                  uint first_instance [[base_instance]],
                                                  float3 place [[position_in_patch]]) {
    Placed placed;
    placed.position = corners.points[0].at * place.x + corners.points[1].at * place.y
        + corners.points[2].at * place.z;
    placed.tint = float4(0.5, 0.25, 0.125, 1.0);
    placed.across = place.xy;
    placed.word = 3;
    return placed;
}
