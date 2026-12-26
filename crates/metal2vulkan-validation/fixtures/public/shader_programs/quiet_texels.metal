// Owned fixture: signed 16-bit texels of a texture buffer, one sample of a multisampled texture that
// a word names, a texel's atomic read again until it is seen, the size of a level a word names, and
// colours to blend. Read by the conformance suite's `quiet_words` family. Written for this
// repository.
#include <metal_stdlib>
using namespace metal;

kernel void qt_store(texture_buffer<short, access::write> t [[texture(0)]],
                     uint i [[thread_position_in_grid]]) {
    t.write(short4(-short(i) - 1, 300, short(i) * 7, -9), i);
}

kernel void qt_load(texture_buffer<short> t [[texture(0)]], device int4 *out [[buffer(0)]],
                    uint i [[thread_position_in_grid]]) {
    out[i] = int4(t.read(i));
}

struct Drawn {
    float4 position [[position]];
    uint sample [[flat]];
};
struct Shown {
    float4 color [[color(0)]];
    uint mask [[sample_mask]];
};

// Instance `n` covers the target and keeps sample `n`.
vertex Drawn qt_covers(uint v [[vertex_id]], uint n [[instance_id]]) {
    return {float4(float(v & 1) * 4 - 1, float(v >> 1) * 4 - 1, 0, 1), n};
}

fragment Shown qt_sample(Drawn in [[stage_in]]) {
    return {float4(floor(in.position.xy), float(in.sample) + 1, 0.5f), 1u << in.sample};
}

// One sample of each pixel of a target 4 by 4, that `which` names, below 4.
kernel void qt_samples(texture2d_ms<float> t [[texture(0)]], device float4 *out [[buffer(0)]],
                       constant uint *which [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    out[i] = t.read(uint2(i & 3, i >> 2), which[i]);
}

// Each thread stores its own texel, then reads it until it is not 0.
kernel void qt_seen(texture2d<uint, access::read_write> t [[texture(0)]],
                    device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    const uint2 at = uint2(i & 3, i >> 2);
    t.atomic_store(uint4(i + 1), at);
    uint seen = 0;
    for (uint turn = 0; turn < 64 && seen == 0; ++turn) seen = t.atomic_load(at).x;
    out[i] = seen;
}

// The texture has the levels `level` names.
kernel void qt_sizes(texture2d<float> t [[texture(0)]], device float4 *out [[buffer(0)]],
                     constant uint *level [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    const uint l = level[i];
    const uint2 size = uint2(t.get_width(l), t.get_height(l));
    float4 texel = t.read(uint2(i & 3, i >> 2) % size, l);
    texel.x = float(size.x * 100 + size.y);
    out[i] = texel;
}

struct Two {
    float4 color [[color(0), index(0)]];
    float4 second [[color(0), index(1)]];
};

fragment float4 qt_one(constant float4 *colors [[buffer(0)]]) {
    return colors[0];
}

fragment Two qt_two(constant float4 *colors [[buffer(0)]]) {
    return {colors[0], colors[1]};
}
