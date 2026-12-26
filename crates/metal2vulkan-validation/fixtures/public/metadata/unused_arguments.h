#include <metal_stdlib>
using namespace metal;
#if __METAL_VERSION__ >= 230
#include <metal_raytracing>
#include <metal_visible_function_table>
#endif

struct Inner { uint2 pair; float weight; };
struct Outer { float4 row; Inner inner; uint tail[3]; };
struct Held {
    constant Outer *outer [[id(0)]];
    device uint *words [[id(1)]];
    texture2d<float> picture [[id(2)]];
    uint plain [[id(3)]];
};

// Every kind of buffer argument, unused but for `out`: read alone and read and write, of a struct
// and of a word, a pointer, a reference and an array.
kernel void unused_buffers(device uint *out [[buffer(0)]],
                           constant Outer &one_struct [[buffer(1)]],
                           constant Outer *structs [[buffer(2)]],
                           constant uint &one_word [[buffer(3)]],
                           constant uint *words [[buffer(4)]],
                           const device Outer &one_read [[buffer(5)]],
                           const device Outer *reads [[buffer(6)]],
                           const device uint &one_read_word [[buffer(7)]],
                           const device uint *read_words [[buffer(8)]],
                           device Outer &one_written [[buffer(9)]],
                           device Outer *writtens [[buffer(10)]],
                           device uint &one_written_word [[buffer(11)]],
                           device uint *written_words [[buffer(12)]],
                           constant float3x3 &matrix [[buffer(13)]],
                           constant array<uint, 4> &row [[buffer(14)]],
                           device atomic_uint &counter [[buffer(15)]],
                           device void *bytes [[buffer(16)]],
                           constant void *read_bytes [[buffer(17)]],
                           threadgroup uint *shared_words [[threadgroup(0)]],
                           threadgroup Inner *shared_structs [[threadgroup(1)]],
                           threadgroup void *shared_bytes [[threadgroup(2)]],
                           uint thread_index [[thread_position_in_grid]]) {
    out[thread_index] = 0x5a00 + thread_index;
}

// Pointers whose pointees have no size of their own beside the struct's: argument buffers, unused.
kernel void unused_argument_buffers(device uint *out [[buffer(0)]],
                                    constant Held &one [[buffer(1)]],
                                    constant Held *several [[buffer(2)]],
                                    device Held &one_written [[buffer(3)]],
                                    device Held *writtens [[buffer(4)]],
                                    const device Held *reads [[buffer(5)]],
                                    uint thread_index [[thread_position_in_grid]]) {
    out[thread_index] = 0x5b00 + thread_index;
}

// Every texture access and a sampler, alone and in arrays, unused.
kernel void unused_textures(device uint *out [[buffer(0)]],
                            texture2d<float> sampled [[texture(0)]],
                            texture2d<float, access::read> read [[texture(1)]],
                            texture2d<float, access::write> written [[texture(2)]],
                            texture2d<float, access::read_write> both [[texture(3)]],
                            depth2d<float> depth [[texture(4)]],
                            texture2d_array<uint, access::read> layers [[texture(5)]],
                            texture_buffer<float, access::read> texels [[texture(6)]],
                            array<texture2d<float>, 3> several [[texture(7)]],
                            sampler smooth [[sampler(0)]],
                            array<sampler, 2> samplers [[sampler(1)]],
                            uint thread_index [[thread_position_in_grid]]) {
    out[thread_index] = 0x5c00 + thread_index;
}

// Every value a kernel takes from the grid, unused.
kernel void unused_grid(device uint *out [[buffer(0)]],
                        uint3 in_group [[thread_position_in_threadgroup]],
                        uint3 group [[threadgroup_position_in_grid]],
                        uint3 group_size [[threads_per_threadgroup]],
                        uint3 grid [[threads_per_grid]],
                        uint3 groups [[threadgroups_per_grid]],
                        uint index_in_group [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint quad_lane [[thread_index_in_quadgroup]],
                        uint simd_group [[simdgroup_index_in_threadgroup]],
                        uint quad_group [[quadgroup_index_in_threadgroup]],
                        uint simd_width [[threads_per_simdgroup]],
                        uint simd_groups [[simdgroups_per_threadgroup]],
                        uint quad_groups [[quadgroups_per_threadgroup]],
                        uint3 whole_group [[dispatch_threads_per_threadgroup]],
                        uint whole_simd_groups [[dispatch_simdgroups_per_threadgroup]],
                        uint whole_quad_groups [[dispatch_quadgroups_per_threadgroup]],
                        uint3 stage_origin [[grid_origin]],
                        uint3 stage_size [[grid_size]],
                        uint3 thread_place [[thread_position_in_grid]]) {
    out[thread_place.x] = 0x5d00 + thread_place.x;
}

// The place in the grid itself unused: every thread writes the same word.
kernel void unused_place(device atomic_uint *out [[buffer(0)]],
                         uint3 thread_place [[thread_position_in_grid]],
                         uint width [[thread_execution_width]]) {
    atomic_store_explicit(out, 0x5e01, memory_order_relaxed);
}

// Tables and acceleration structures, unused.
kernel void unused_ray_arguments(device uint *out [[buffer(0)]],
                                 raytracing::instance_acceleration_structure instances [[buffer(1)]],
                                 raytracing::primitive_acceleration_structure primitives [[buffer(2)]],
                                 visible_function_table<uint(uint)> calls [[buffer(3)]],
                                 raytracing::intersection_function_table<raytracing::triangle_data> hits [[buffer(4)]],
                                 uint thread_index [[thread_position_in_grid]]) {
    out[thread_index] = 0x5f00 + thread_index;
}
