// Owned fixture: reads of each sample of multisampled textures of every type of texel, at 32-bit
// and at 16-bit coordinates, and the draws that give each sample a value of its own.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

vertex float4 msr_whole(uint v [[vertex_id]]) {
    return float4(v == 1 ? 3 : -1, v == 2 ? -3 : 1, 0.5f, 1);
}

// The pixel, the sample and the layer.
static uint4 place(float4 position, uint sample, uint layer) {
    return uint4(uint2(position.xy), sample, layer + 5);
}
fragment float4 msr_float(float4 p [[position]], uint sample [[sample_id]], constant uint &layer [[buffer(0)]]) {
    return float4(place(p, sample, layer)) - 1.5f;
}
fragment int4 msr_int(float4 p [[position]], uint sample [[sample_id]], constant uint &layer [[buffer(0)]]) {
    return -int4(place(p, sample, layer));
}
fragment uint4 msr_uint(float4 p [[position]], uint sample [[sample_id]], constant uint &layer [[buffer(0)]]) {
    return place(p, sample, layer);
}
struct Depth {
    float depth [[depth(any)]];
};
fragment Depth msr_depth(float4 p [[position]], uint sample [[sample_id]], constant uint &layer [[buffer(0)]]) {
    uint4 at = place(p, sample, layer);
    return {float(at.x + 4 * at.y + 16 * at.z + 64 * (at.w - 5)) / 128};
}

// A texel's lanes in quarters, read of the plain texture and of a layer of the array, at the
// thread's pixel and, by 16-bit coordinates, at the one across the middle.
template <typename T>
static int4 quarters(T texel) {
    return int4(texel * 4);
}
#define READS(NAME, T)                                                                               \
    kernel void NAME(texture2d_ms<T> one [[texture(0)]], texture2d_ms_array<T> two [[texture(1)]],   \
                     device int4 *out [[buffer(0)]], uint3 t [[thread_position_in_grid]]) {          \
        out += 4 * (t.x + 4 * t.y + 16 * t.z);                                                       \
        ushort2 across = 3 - ushort2(t.xy);                                                          \
        out[0] = quarters(one.read(t.xy, t.z));                                                      \
        out[1] = quarters(one.read(across, ushort(t.z)));                                            \
        out[2] = quarters(two.read(t.xy, 1, t.z));                                                   \
        out[3] = quarters(two.read(across, ushort(0), ushort(t.z)));                                 \
    }
READS(msr_reads_half, half)
READS(msr_reads_float, float)
READS(msr_reads_short, short)
READS(msr_reads_ushort, ushort)
READS(msr_reads_int, int)
READS(msr_reads_uint, uint)

kernel void msr_reads_depth(depth2d_ms<float> one [[texture(0)]], depth2d_ms_array<float> two [[texture(1)]],
                            device int4 *out [[buffer(0)]], uint3 t [[thread_position_in_grid]]) {
    ushort2 across = 3 - ushort2(t.xy);
    out[4 * (t.x + 4 * t.y + 16 * t.z)] =
        int4(128 * float4(one.read(t.xy, t.z), one.read(across, ushort(t.z)), two.read(t.xy, 1, t.z),
                          two.read(across, ushort(0), ushort(t.z))));
}
