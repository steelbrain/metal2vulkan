// Owned fixture: draws that read texels of the texture they render into, at one place and at two,
// and beside a write of memory; a halving of the attachment; and a kernel whose threads pass words
// round their threadgroup. Read by the conformance suite's `own_target_reads` family. Written for
// this repository; no third-party source. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct Corner {
    float4 position [[position]];
};

// A strip of four vertices over the whole viewport.
vertex Corner own_whole(uint vid [[vertex_id]]) {
    Corner out;
    out.position = float4(vid & 1u ? 1.0f : -1.0f, vid & 2u ? -1.0f : 1.0f, 0.0f, 1.0f);
    return out;
}

fragment float4 own_colored(float4 position [[position]], constant float4 &color [[buffer(0)]]) {
    return color + float4(floor(position.xy), 0.0f, 0.0f) / 16.0f;
}

// A quarter of the texel under the pixel and half of the one eight to the right.
fragment float4 own_two(float4 position [[position]], texture2d<float> here [[texture(0)]],
                        texture2d<float> there [[texture(1)]]) {
    uint2 at = uint2(position.xy);
    return 0.25f * here.read(at) + 0.5f * there.read(at + uint2(8, 0));
}

// Half of the texel eight to the right.
fragment float4 own_beside(float4 position [[position]], texture2d<float> held [[texture(0)]]) {
    return 0.5f * held.read(uint2(position.xy) + uint2(8, 0));
}

// Half of the texel under the pixel.
fragment float4 own_under(float4 position [[position]], texture2d<float> held [[texture(0)]]) {
    return 0.5f * held.read(uint2(position.xy));
}

// A colour, and the pixel's column into a buffer.
fragment float4 own_noted(float4 position [[position]], constant float4 &color [[buffer(0)]],
                          device uint *columns [[buffer(1)]]) {
    uint2 at = uint2(position.xy);
    columns[16 * at.y + at.x] = 1 + at.x;
    return color;
}

// Half of what the attachment holds.
fragment float4 own_halved(float4 held [[color(0)]]) {
    return 0.5f * held;
}

// The texel of a level that the pixel's first texel there is, and an eighth.
fragment float4 own_level(float4 position [[position]], texture2d<float> held [[texture(0)]],
                          constant uint &level [[buffer(0)]]) {
    return held.read(2 * uint2(position.xy), level) + 0.125f;
}

// What the next thread of the threadgroup wrote, beside how many there are.
kernel void own_ring(device uint *out [[buffer(0)]], threadgroup uint *held [[threadgroup(0)]],
                     uint i [[thread_index_in_threadgroup]],
                     uint count [[threads_per_threadgroup]], uint at [[thread_position_in_grid]]) {
    held[i] = 3 * at + 1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[at] = (held[(i + 1) % count] << 8) | count;
}
