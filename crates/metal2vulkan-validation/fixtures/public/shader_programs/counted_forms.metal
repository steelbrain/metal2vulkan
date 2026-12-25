// Owned fixture: functions that call each other twice down a chain, a threadgroup that is no whole
// number of SIMD groups beside the most threadgroup memory a kernel may declare, a texture level a
// kernel computes, a level a sampler's clamp chooses, and
// a draw a kernel encodes. Read by the conformance suite's `counted_limits` and `asked_again`
// families. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// Twice the calls of the function below it: `doubled<N>` runs 2^N leaves.
template <int N>
[[clang::noinline]] static uint doubled(uint x) {
    return doubled<N - 1>(x * 3u + uint(N)) ^ doubled<N - 1>(x + 0x9e37u);
}

template <>
[[clang::noinline]] uint doubled<0>(uint x) {
    x ^= x << 13;
    x ^= x >> 17;
    return x ^ x << 5;
}

kernel void cf_doubled(device uint *out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    uint x = out[tid];
    if (x > 1000u) {
        x = doubled<20>(x);
    }
    out[tid] = x + 1u;
}

fragment uint4 cf_doubled_fragment(float4 position [[position]]) {
    return uint4(doubled<14>(uint(position.x)), 1u, 2u, 3u);
}

// Each thread takes its neighbour's word and one more, a round at a time, in 32 KiB of threadgroup
// memory, then counts itself through its SIMD group.
kernel void cf_short_group(device uint *out [[buffer(0)]], constant uint &rounds [[buffer(1)]],
                           device atomic_uint *counted [[buffer(2)]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint size [[threads_per_threadgroup]]) {
    threadgroup uint held[8192];
    held[tid] = tid;
    for (uint round = 0; round < rounds; ++round) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint beside = held[(tid + 1) % size];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        held[tid] = beside + 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[tid] = held[tid];
    uint beside = simd_sum(1u);
    if (simd_is_first()) {
        atomic_fetch_add_explicit(counted, beside, memory_order_relaxed);
    }
}

// Writes its word to the level the word's low bit names.
kernel void cf_level(constant uint &word [[buffer(0)]],
                     texture2d<uint, access::write> levels [[texture(0)]],
                     uint2 at [[thread_position_in_grid]]) {
    uint level = word & 1u;
    if (all(at < uint2(levels.get_width(level), levels.get_height(level)))) {
        levels.write(uint4(word), at, level);
    }
}

struct Nothing {
    uint word;
};

struct Placed {
    float4 position [[position]];
};

// The product of two 8 by 8 matrices of its SIMD group, stored in row order; it launches no mesh.
[[object, max_total_threads_per_threadgroup(32)]]
void cf_matrices(object_data Nothing &payload [[payload]], mesh_grid_properties grid,
                 device const float *in [[buffer(0)]], device float *out [[buffer(1)]]) {
    simdgroup_float8x8 a, b;
    simdgroup_load(a, in, 8);
    simdgroup_load(b, in + 64, 8);
    simdgroup_store(a * b, out, 8);
    payload.word = 0;
    grid.set_threadgroups_per_grid(uint3(0));
}

using None = metal::mesh<Placed, void, 3, 1, topology::triangle>;

[[mesh]] void cf_no_mesh(None out) {
    out.set_primitive_count(0);
}

fragment float4 cf_no_fragment() {
    return float4(1.0f);
}

struct Commands {
    command_buffer commands [[id(0)]];
};

// Command 0: a triangle of the box in the bound buffer, through the encoder's pipeline state.
kernel void cf_encode(device const Commands &table [[buffer(0)]],
                      constant float4 *box [[buffer(1)]]) {
    render_command command(table.commands, 0);
    command.set_vertex_buffer(box, 0);
    command.draw_primitives(primitive_type::triangle, 0, 3, 1, 0);
}

// The level the sampler's clamp leaves.
fragment float4 cf_clamped(texture2d<float> levels [[texture(0)]],
                           sampler clamped [[sampler(0)]]) {
    return levels.sample(clamped, float2(0.5f), level(0.0f));
}
