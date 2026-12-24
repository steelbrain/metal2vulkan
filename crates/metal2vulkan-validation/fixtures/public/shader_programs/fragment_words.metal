// Owned fixture: fragment functions that write a buffer: float atomics over quads a triangle
// covers in part, whose helpers' atomics have no effect, and a SIMD-group barrier that names device
// memory. Read by the conformance suite's `drawn_words` family. Written for this repository; no
// third-party source. Loop-free. MSL before 3.2 writes the barrier's memory scope as the
// threadgroup's.
// metal-std: metal3.1
#include <metal_stdlib>
using namespace metal;

struct CellVertex {
    float4 position [[position]];
    float2 at;
};

// Small triangles, one in each 8 by 8 cell of a 64 by 64 target: vertex 3k + c is corner c of
// cell k. Their edges cross quads.
vertex CellVertex fw_cells(uint id [[vertex_id]]) {
    uint cell = id / 3u;
    float2 corners[3] = {float2(1.3f, 0.7f), float2(6.6f, 1.9f), float2(2.1f, 6.8f)};
    float2 at = float2(float(cell % 8u), float(cell / 8u)) * 8.0f + corners[id % 3u];
    CellVertex out;
    out.position = float4(at.x / 32.0f - 1.0f, 1.0f - at.y / 32.0f, 0.0f, 1.0f);
    out.at = at;
    return out;
}

// One past the pixel's place in the target, and whether a neighbour's place is a pixel away in the
// derivative the quad's helpers take part in.
static float4 texel(uint2 pixel, float2 at) {
    float2 step = float2(dfdx(at.x), dfdy(at.y));
    return float4(float(pixel.y * 64 + pixel.x + 1), round(step.x), round(step.y), 1.0f);
}

// Counts its pixels up in word 0 and down in word 1, before a derivative that keeps the helpers.
fragment float4 fw_atomics(CellVertex in [[stage_in]], device atomic_float *words [[buffer(0)]]) {
    atomic_fetch_add_explicit(&words[0], 1.0f, memory_order_relaxed);
    atomic_fetch_sub_explicit(&words[1], 1.0f, memory_order_relaxed);
    return texel(uint2(in.position.xy), in.at);
}

// The same, of the pixels it keeps: every third one is discarded before the atomics.
fragment float4 fw_discarded(CellVertex in [[stage_in]],
                             device atomic_float *words [[buffer(0)]]) {
    uint2 pixel = uint2(in.position.xy);
    if ((pixel.x + pixel.y) % 3u == 0u) {
        discard_fragment();
    }
    atomic_fetch_add_explicit(&words[0], 1.0f, memory_order_relaxed);
    atomic_fetch_sub_explicit(&words[1], 1.0f, memory_order_relaxed);
    return texel(pixel, in.at);
}

// Writes its pixel's word, and reads it back past a barrier of its SIMD group's device memory.
fragment float4 fw_barrier(CellVertex in [[stage_in]], device uint *words [[buffer(0)]]) {
    uint2 pixel = uint2(in.position.xy);
    uint place = min(pixel.y * 64 + pixel.x, 4095u);
    words[place] = place * 3 + 1;
    simdgroup_barrier(mem_flags::mem_device);
    return float4(float(words[place]), float(place), 0.0f, 1.0f);
}
