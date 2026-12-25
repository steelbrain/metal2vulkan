// Owned fixture: the functions of the conformance suite's program probes of descriptors made in
// more than one step and of a heap's bytes under resources of several kinds: a kernel of two
// function constants, one of stage inputs, one over words, and what writes and reads a texture
// array and a render target. Written for this repository; no third-party source. No loops.
#include <metal_stdlib>
using namespace metal;

constant uint apf_first [[function_constant(0)]];
constant uint apf_second [[function_constant(1)]];
constant uint apf_first_or = is_function_constant_defined(apf_first) ? apf_first : 7u;
constant uint apf_second_or = is_function_constant_defined(apf_second) ? apf_second : 9u;

// The two constants, or 7 and 9 for one that has no value.
kernel void apf_constants(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    out[i] = i == 0u ? apf_first_or : apf_second_or;
}

struct ApfStaged {
    uint2 pair [[attribute(0)]];
    uint one [[attribute(1)]];
};

// Two words of a pair and one of another buffer, a thread.
kernel void apf_staged(ApfStaged in [[stage_in]], device uint *out [[buffer(0)]],
                       constant uint &added [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    out[i] = in.pair.x * 10000u + in.pair.y * 100u + in.one + added;
}

// Word i of `out` takes word i of `in` times k.x plus k.y.
kernel void apf_words(device uint *out [[buffer(0)]], const device uint *in [[buffer(1)]],
                      constant uint2 &k [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    out[i] = in[i] * k.x + k.y;
}

// Texel i of an array of 8x8 layers, counted through the layers, takes i * k.x + k.y.
kernel void apf_fill_layers(texture2d_array<uint, access::write> t [[texture(0)]],
                            constant uint2 &k [[buffer(0)]],
                            uint3 p [[thread_position_in_grid]]) {
    t.write(uint4(((p.z * 8u + p.y) * 8u + p.x) * k.x + k.y), p.xy, p.z);
}

// The texel under each thread, as a word: of an array, and of one texture.
kernel void apf_layers(texture2d_array<uint, access::read> t [[texture(0)]],
                       device uint *out [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {
    out[(p.z * 8u + p.y) * 8u + p.x] = t.read(p.xy, p.z).x;
}

kernel void apf_texels(texture2d<uint, access::read> t [[texture(0)]],
                       device uint *out [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    out[p.y * 8u + p.x] = t.read(p).x;
}

struct ApfCover {
    float4 position [[position]];
};

// One triangle over the whole target.
vertex ApfCover apf_cover(uint v [[vertex_id]]) {
    ApfCover out;
    out.position = float4((v & 1u) != 0u ? 3.0f : -1.0f, (v & 2u) != 0u ? 3.0f : -1.0f, 0.0f, 1.0f);
    return out;
}

// The pixel (x, y) takes (y * 8 + x) * k.x + k.y.
fragment uint apf_shade(ApfCover in [[stage_in]], constant uint2 &k [[buffer(0)]]) {
    uint2 p = uint2(in.position.xy);
    return (p.y * 8u + p.x) * k.x + k.y;
}
