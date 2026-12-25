// Owned fixture: the functions of the conformance suite's program probes: a kernel over words, one
// that reaches buffers and textures through an argument buffer, a draw that writes the range of an
// indirect command buffer's execution and the columns its commands draw, barriers between the
// lanes of a SIMD group, and atomics on a texture an argument buffer names. Written for this
// repository; no third-party source. The loops are bounded by constants.
#include <metal_stdlib>
using namespace metal;

// Word i of `out` takes word i of `in` times k.x plus k.y.
kernel void apg_words(device uint *out [[buffer(0)]], const device uint *in [[buffer(1)]],
                      constant uint2 &k [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    out[i] = in[i] * k.x + k.y;
}

// Texel (x, y) of an 8-wide texture takes (y * 8 + x) * k.x + k.y.
kernel void apg_fill(texture2d<uint, access::write> t [[texture(0)]],
                     constant uint2 &k [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    t.write(uint4((p.y * 8u + p.x) * k.x + k.y), p);
}

// The texel under each thread, as a word.
kernel void apg_texels(texture2d<uint, access::read> t [[texture(0)]],
                       device uint *out [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    out[p.y * 8u + p.x] = t.read(p).x;
}

struct ApgReached {
    const device uint *from;
    device uint *into;
    texture2d<uint, access::read> texel;
    texture2d<uint> sampled;
    uint added;
};

// Everything the argument buffer names: two buffers, a texture it reads and one it samples.
kernel void apg_reached(const device ApgReached &reached [[buffer(0)]],
                        uint2 p [[thread_position_in_grid]]) {
    constexpr sampler nearest(coord::pixel, filter::nearest, address::clamp_to_edge);
    uint i = p.y * 8u + p.x;
    uint read = reached.texel.read(p).x;
    uint sampled = reached.sampled.sample(nearest, float2(p) + 0.5f).x;
    reached.into[i] = reached.from[i] * 3u + read * 5u + sampled * 7u + reached.added;
}

struct ApgColumn {
    float4 position [[position]];
    uint column [[flat]];
};

// Instance n covers column pair n of an 8x8 target.
vertex ApgColumn apg_column(uint v [[vertex_id]], uint n [[instance_id]]) {
    float x = float(n) * 0.5f - 1.0f + ((v & 1u) != 0u ? 0.5f : 0.0f);
    ApgColumn out;
    out.position = float4(x, (v & 2u) != 0u ? -1.0f : 1.0f, 0.0f, 1.0f);
    out.column = n;
    return out;
}

fragment uint apg_drawn(ApgColumn in [[stage_in]]) { return in.column + 101u; }

// The fragment at (0, 0) writes the range the next pass executes.
fragment uint apg_ranged(ApgColumn in [[stage_in]], device uint *range [[buffer(0)]],
                         constant uint2 &wanted [[buffer(1)]]) {
    if (all(uint2(in.position.xy) == uint2(0u))) {
        range[0] = wanted.x;
        range[1] = wanted.y;
    }
    return 1u;
}

// Each lane writes a word of threadgroup memory, of a buffer and a texel, and reads the next
// lane's behind a SIMD-group barrier: bit b of its answer is set where read b was right.
kernel void apg_neighbours(device uint *out [[buffer(0)]], device uint *words [[buffer(1)]],
                           threadgroup uint *held [[threadgroup(0)]],
                           texture2d<uint, access::read_write> texel [[texture(0)]],
                           uint i [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint width [[threads_per_simdgroup]],
                           uint group [[simdgroup_index_in_threadgroup]]) {
    uint own = group * width + lane;
    uint next = group * width + (lane + 1u) % width;
    uint right = 0u;
    held[own] = own * 7u + 1u;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    right |= held[next] == next * 7u + 1u ? 1u : 0u;
    words[own] = own * 11u + 2u;
    simdgroup_barrier(mem_flags::mem_device);
    right |= words[next] == next * 11u + 2u ? 2u : 0u;
    texel.write(uint4(own * 13u + 3u), uint2(own % 8u, own / 8u));
    texel.fence();
    simdgroup_barrier(mem_flags::mem_texture);
    right |= texel.read(uint2(next % 8u, next / 8u)).x == next * 13u + 3u ? 4u : 0u;
    out[i] = right;
}

struct ApgCounted {
    texture2d<uint, access::read_write> counts;
    texture2d<uint> levels;
};

// Threads add to eight texels of a texture the argument buffer names, and one more keeps the
// greatest thread; each thread's word states the other texture's levels and its second's extent.
kernel void apg_counted(const device ApgCounted &counted [[buffer(0)]],
                        device uint *out [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {
    uint i = p.y * 8u + p.x;
    counted.counts.atomic_fetch_add(uint2(p.x, 0u), uint4(i + 1u));
    counted.counts.atomic_fetch_max(uint2(0u, 1u), uint4(i));
    out[i] = counted.levels.get_num_mip_levels() * 10000u + counted.levels.get_width(1u) * 100u +
             counted.levels.get_height(1u);
}
