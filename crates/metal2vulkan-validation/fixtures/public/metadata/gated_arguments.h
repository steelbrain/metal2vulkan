#include <metal_stdlib>
using namespace metal;
#include <metal_raytracing>
#include <metal_visible_function_table>

constant bool gate [[function_constant(0)]];
constant bool other_gate [[function_constant(1)]];
constant bool shut = !gate;

struct Inner { uint2 pair; float weight; };
struct Outer { float4 row; Inner inner; uint tail[3]; };
struct Held {
    constant Outer *outer [[id(0)]];
    device uint *words [[id(1)]];
    uint plain [[id(2)]];
};
struct Fed { uint4 first [[attribute(0), function_constant(gate)]]; uint4 second [[attribute(1)]]; };

// Every kind of buffer behind the constant, each read where it is there: `out` holds a word for
// each, 0xffffffff where the constant leaves the buffer out.
kernel void gated_buffers(device uint *out [[buffer(0)]],
                          constant Outer &one_struct [[buffer(1), function_constant(gate)]],
                          constant Outer *structs [[buffer(2), function_constant(gate)]],
                          constant uint &one_word [[buffer(3), function_constant(gate)]],
                          constant uint *words [[buffer(4), function_constant(gate)]],
                          const device Outer &one_read [[buffer(5), function_constant(gate)]],
                          const device Outer *reads [[buffer(6), function_constant(gate)]],
                          const device uint &one_read_word [[buffer(7), function_constant(gate)]],
                          const device uint *read_words [[buffer(8), function_constant(gate)]],
                          device Outer &one_written [[buffer(9), function_constant(gate)]],
                          device Outer *writtens [[buffer(10), function_constant(gate)]],
                          device uint &one_written_word [[buffer(11), function_constant(gate)]],
                          device uint *written_words [[buffer(12), function_constant(gate)]],
                          constant void *bytes [[buffer(13), function_constant(gate)]],
                          const device void *read_bytes [[buffer(14), function_constant(gate)]],
                          device void *written_bytes [[buffer(15), function_constant(gate)]],
                          constant uint *instead [[buffer(16), function_constant(shut)]],
                          uint thread_index [[thread_position_in_grid]]) {
    device uint *row = out + 16 * thread_index;
    for (uint n = 0; n < 16; ++n) {
        row[n] = 0xffffffff;
    }
    if (gate) {
        row[0] = one_struct.tail[thread_index];
        row[1] = structs[1].inner.pair.y + thread_index;
        row[2] = one_word;
        row[3] = words[thread_index];
        row[4] = one_read.tail[2];
        row[5] = reads[1].tail[thread_index];
        row[6] = one_read_word;
        row[7] = read_words[thread_index];
        row[8] = as_type<uint>(one_written.inner.weight);
        row[9] = writtens[1].inner.pair.x;
        row[10] = one_written_word;
        row[11] = written_words[thread_index];
        row[12] = ((constant uint *)bytes)[thread_index];
        row[13] = ((const device uint *)read_bytes)[thread_index];
        ((device uint *)written_bytes)[thread_index] = 0x77 + thread_index;
        writtens[0].tail[thread_index] = 0x88 + thread_index;
        written_words[4 + thread_index] = 0x99 + thread_index;
    } else {
        row[15] = instead[thread_index];
    }
}

// The same buffers behind the constant and never used.
kernel void gated_unused_buffers(device uint *out [[buffer(0)]],
                                 constant Outer &one_struct [[buffer(1), function_constant(gate)]],
                                 constant Outer *structs [[buffer(2), function_constant(gate)]],
                                 constant uint &one_word [[buffer(3), function_constant(gate)]],
                                 constant uint *words [[buffer(4), function_constant(gate)]],
                                 const device Outer &one_read [[buffer(5), function_constant(gate)]],
                                 const device Outer *reads [[buffer(6), function_constant(gate)]],
                                 const device uint &one_read_word [[buffer(7), function_constant(gate)]],
                                 const device uint *read_words [[buffer(8), function_constant(gate)]],
                                 device Outer &one_written [[buffer(9), function_constant(gate)]],
                                 device Outer *writtens [[buffer(10), function_constant(gate)]],
                                 device uint &one_written_word [[buffer(11), function_constant(gate)]],
                                 device uint *written_words [[buffer(12), function_constant(gate)]],
                                 device void *written_bytes [[buffer(13), function_constant(gate)]],
                                 constant Held &held [[buffer(14), function_constant(gate)]],
                                 constant Held *several_held [[buffer(15), function_constant(gate)]],
                                 device Held *written_held [[buffer(16), function_constant(gate)]],
                                 device Held &one_written_held [[buffer(17), function_constant(gate)]],
                                 threadgroup void *shared_bytes [[threadgroup(0), function_constant(gate)]],
                                 threadgroup uint *shared_words [[threadgroup(1), function_constant(gate)]],
                                 uint thread_index [[thread_position_in_grid]]) {
    out[thread_index] = 0x7a00 + thread_index;
}

// Argument buffers and threadgroup memory behind the constant.
kernel void gated_argument_buffers(device uint *out [[buffer(0)]],
                                   constant Held &one [[buffer(1), function_constant(gate)]],
                                   constant Held *several [[buffer(2), function_constant(gate)]],
                                   device Held &one_written [[buffer(3), function_constant(gate)]],
                                   device Held *writtens [[buffer(4), function_constant(gate)]],
                                   const device Held *reads [[buffer(5), function_constant(other_gate)]],
                                   threadgroup uint *shared_words [[threadgroup(0), function_constant(gate)]],
                                   threadgroup Inner *shared_structs [[threadgroup(1), function_constant(gate)]],
                                   threadgroup void *shared_bytes [[threadgroup(2), function_constant(gate)]],
                                   uint thread_index [[thread_index_in_threadgroup]],
                                   uint group [[threadgroup_position_in_grid]]) {
    device uint *row = out + 8 * thread_index;
    for (uint n = 0; n < 8; ++n) {
        row[n] = 0xeeeeeeee;
    }
    if (gate) {
        row[0] = one.outer->tail[thread_index % 3];
        row[1] = several[0].plain + several[0].words[thread_index];
        row[2] = one_written.plain;
        row[3] = writtens[0].outer->inner.pair.x;
        shared_words[thread_index] = 10 * thread_index;
        shared_structs[thread_index].pair = uint2(thread_index, 1);
        ((threadgroup uint *)shared_bytes)[thread_index] = 100 * thread_index;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint next = (thread_index + 1) % 4;
        row[4] = shared_words[next];
        row[5] = shared_structs[next].pair.x;
        row[6] = ((threadgroup uint *)shared_bytes)[next];
    }
    if (other_gate) {
        row[7] = reads[0].words[thread_index];
    }
}

// Textures of each access and samplers behind the constant.
kernel void gated_textures(device float4 *out [[buffer(0)]],
                           texture2d<float> sampled [[texture(0), function_constant(gate)]],
                           texture2d<float, access::read> read [[texture(1), function_constant(gate)]],
                           texture2d<float, access::write> written [[texture(2), function_constant(gate)]],
                           texture2d<float, access::read_write> both [[texture(3), function_constant(other_gate)]],
                           array<texture2d<float>, 2> several [[texture(4), function_constant(gate)]],
                           depth2d<float> unused_depth [[texture(6), function_constant(gate)]],
                           texture2d<float, access::write> unused_written [[texture(7), function_constant(gate)]],
                           texture2d<float, access::read> unused_read [[texture(8), function_constant(gate)]],
                           sampler near [[sampler(0), function_constant(gate)]],
                           sampler unused_sampler [[sampler(1), function_constant(gate)]],
                           uint2 place [[thread_position_in_grid]]) {
    float4 sum = float4(place.x, place.y, 0, 0);
    if (gate) {
        sum += sampled.sample(near, (float2(place) + 0.5) / 4.0) + 2.0 * read.read(place)
            + 4.0 * several[1].read(place);
        written.write(sum, place);
    }
    if (other_gate) {
        float4 held = both.read(place);
        both.write(held + 1.0, place);
        sum.w += held.x;
    }
    out[place.y * 4 + place.x] = sum;
}

// Every value of the grid behind the constant.
kernel void gated_grid(device uint *out [[buffer(0)]],
                       uint2 grid [[threads_per_grid, function_constant(gate)]],
                       uint2 groups [[threadgroups_per_grid, function_constant(gate)]],
                       uint2 group [[threadgroup_position_in_grid, function_constant(gate)]],
                       uint2 group_size [[threads_per_threadgroup, function_constant(gate)]],
                       uint2 in_group [[thread_position_in_threadgroup, function_constant(gate)]],
                       uint index_in_group [[thread_index_in_threadgroup, function_constant(gate)]],
                       uint simd_width [[threads_per_simdgroup, function_constant(gate)]],
                       uint simd_groups [[simdgroups_per_threadgroup, function_constant(gate)]],
                       uint simd_group [[simdgroup_index_in_threadgroup, function_constant(gate)]],
                       uint lane [[thread_index_in_simdgroup, function_constant(gate)]],
                       uint quad_groups [[quadgroups_per_threadgroup, function_constant(gate)]],
                       uint quad_group [[quadgroup_index_in_threadgroup, function_constant(gate)]],
                       uint quad_lane [[thread_index_in_quadgroup, function_constant(gate)]],
                       uint2 place [[thread_position_in_grid]]) {
    device uint *row = out + 8 * (place.y * 8 + place.x);
    for (uint n = 0; n < 8; ++n) {
        row[n] = 0xdddddddd;
    }
    if (gate) {
        row[0] = grid.x * 256 + grid.y;
        row[1] = groups.x * 256 + groups.y;
        row[2] = group.x * 256 + group.y;
        row[3] = group_size.x * 256 + group_size.y;
        row[4] = in_group.x * 256 + in_group.y;
        row[5] = index_in_group;
        // A SIMD group's width is the device's own: only what holds at every width is written.
        row[6] = lane < simd_width && simd_group < simd_groups;
        row[7] = quad_lane < 4 && quad_group < quad_groups;
    }
}

// Tables and acceleration structures behind the constant, unused.
kernel void gated_ray_arguments(device uint *out [[buffer(0)]],
                                raytracing::instance_acceleration_structure instances [[buffer(1), function_constant(gate)]],
                                raytracing::primitive_acceleration_structure primitives [[buffer(2), function_constant(gate)]],
                                visible_function_table<uint(uint)> calls [[buffer(3), function_constant(gate)]],
                                raytracing::intersection_function_table<raytracing::triangle_data> hits [[buffer(4), function_constant(gate)]],
                                uint thread_index [[thread_position_in_grid]]) {
    out[thread_index] = 0x7f00 + thread_index;
}

#if __METAL_VERSION__ >= 310
// Tables behind the constant that no call sets.
kernel void gated_null_tables(device uint *out [[buffer(0)]],
                              visible_function_table<uint(uint)> calls [[buffer(3), function_constant(gate)]],
                              raytracing::intersection_function_table<raytracing::triangle_data> hits [[buffer(4), function_constant(gate)]],
                              uint thread_index [[thread_position_in_grid]]) {
    uint word = 0x7e00 + thread_index;
    if (gate) {
        word += is_null_visible_function_table(calls) ? 0x10 : 0x20;
        // No grid here has so many threads: the table is used and never reached.
        if (thread_index > 1000) { hits.set_buffer(out, 0); }
    }
    out[thread_index] = word;
}
#endif

// A stage input behind the constant.
kernel void gated_stage_in(device uint4 *out [[buffer(0)]],
                           Fed fed [[stage_in]],
                           uint2 origin [[grid_origin, function_constant(gate)]],
                           uint2 size [[grid_size, function_constant(gate)]],
                           uint thread_index [[thread_position_in_grid]]) {
    out[thread_index] = fed.second + (gate ? fed.first + uint4(origin, size) : uint4(0xcccc0000));
}
