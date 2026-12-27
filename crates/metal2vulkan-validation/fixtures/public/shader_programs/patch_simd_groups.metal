// Owned fixture: SIMD-group and quad-group functions of a post-tessellation vertex function, whose
// answers hold however the device packs the vertices. Written for this repository; no third-party
// source. Loop-free.
#include <metal_stdlib>
using namespace metal;

// Every vertex of the draw holds the same `same`, so each reduction of it gives it back. Word 0
// counts the vertices, word 1 those whose reductions all did, word 2 adds the size of each
// SIMD-group once, by its first vertex, and word 3 counts the first vertices.
[[patch(quad, 4)]]
vertex void patch_simd_groups(uint base [[base_instance]], float2 uv [[position_in_patch]],
                              device atomic_uint *out [[buffer(0)]]) {
    uint same = base * 0x01010101u + 5u;
    float own = uv.x + 2.0f * uv.y;
    bool held = simd_max(same) == same && simd_min(same) == same;
    held = held && simd_and(same) == same && simd_or(same) == same;
    held = held && simd_broadcast_first(same) == same && simd_all(same > 0u);
    held = held && quad_max(same) == same && quad_min(same) == same;
    held = held && simd_max(own) >= own && simd_min(own) <= own && quad_max(own) >= own;
    uint members = simd_sum(1u);
    bool first = simd_is_first();
    atomic_fetch_add_explicit(&out[0], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&out[1], held && members <= 32u ? 1u : 0u, memory_order_relaxed);
    atomic_fetch_add_explicit(&out[2], first ? members : 0u, memory_order_relaxed);
    atomic_fetch_add_explicit(&out[3], first ? 1u : 0u, memory_order_relaxed);
}
