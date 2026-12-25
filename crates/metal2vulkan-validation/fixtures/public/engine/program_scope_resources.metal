// metal-std: metal3.2
// metal-macos-min: 15.0
// Owned fixture: MSL 3.2's program-scope bindings of textures, samplers and threadgroup memory. Each
// function reads the ones it names: a picture and a sampler, arrays of two of each chosen by the
// thread, one of an array at a constant, an array copied to the thread's own memory, a texture
// written, a texture buffer, an argument buffer that holds a picture and a sampler, threadgroup
// memory whose length the encoder sets, a picture at the index of a parameter of the same type, the
// picture, the sampler and an array from a function kept out of line, and the picture and sampler
// from the two functions of a draw.
// Written for this repository; no third-party source. Loop-free.
#include <metal_stdlib>
using namespace metal;

constant texture2d<float> psr_picture [[texture(0)]];
constant sampler psr_sampler [[sampler(0)]];
constant array<texture2d<float>, 2> psr_pictures [[texture(1)]];
constant array<sampler, 2> psr_samplers [[sampler(1)]];
constant texture2d<float, access::write> psr_into [[texture(3)]];
constant texture_buffer<float> psr_texels [[texture(4)]];
threadgroup uint *constant psr_scratch [[threadgroup(0)]];

struct PsrArguments {
    texture2d<float> picture [[id(0)]];
    sampler taken [[id(1)]];
};
constant PsrArguments *constant psr_arguments [[buffer(1)]];

// The center of texel (i mod 4, i / 4) of a picture of 4 by 4.
static float2 center(uint i) {
    return (float2(i & 3u, i >> 2u) + 0.5f) / 4.0f;
}

kernel void psr_sampled(device float4 *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    out[i] = psr_picture.sample(psr_sampler, center(i), level(0.0f));
}

// The thread's own picture and sampler of two each, one picture's width to the right.
kernel void psr_chosen(device float4 *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    float2 at = center(i) + float2(1.0f, 0.0f);
    out[i] = psr_pictures[i & 1u].sample(psr_samplers[(i >> 2u) & 1u], at, level(0.0f));
}

kernel void psr_second(device float4 *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    out[i] = psr_pictures[1].read(uint2(i & 3u, i >> 2u));
}

kernel void psr_copied(device float4 *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    array<texture2d<float>, 2> pictures = psr_pictures;
    out[i] = pictures[(i >> 1u) & 1u].read(uint2(i & 3u, i >> 2u));
}

kernel void psr_held(device float4 *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    out[i] = psr_arguments->picture.sample(psr_arguments->taken, center(i), level(0.0f));
}

kernel void psr_written(uint2 at [[thread_position_in_grid]]) {
    psr_into.write(float4(float(at.x), float(at.y), 7.0f, 1.0f), at);
}

kernel void psr_from_buffer(device float4 *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    out[i] = psr_texels.read(15u - i);
}

// Each thread leaves a word for the one before it.
kernel void psr_exchanged(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]],
                          uint t [[thread_index_in_threadgroup]],
                          uint n [[threads_per_threadgroup]]) {
    psr_scratch[t] = 100u * i + 7u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[i] = psr_scratch[(t + 1u) % n];
}

// The parameter and the global name one index: both read the one picture bound there.
kernel void psr_beside(texture2d<float> picture [[texture(0)]], device float4 *out [[buffer(0)]],
                       uint i [[thread_position_in_grid]]) {
    uint2 at = uint2(i & 3u, i >> 2u);
    out[i] = picture.read(at) + 10.0f * psr_picture.read(3u - at);
}

[[gnu::noinline]] static float4 told(uint i) {
    float4 sampled = psr_picture.sample(psr_sampler, center(i), level(0.0f));
    return sampled + 10.0f * psr_pictures[i & 1u].read(uint2(i >> 2u, i & 3u));
}

kernel void psr_told(device float4 *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    out[i] = told(i);
}

struct PsrVertex {
    float4 position [[position]];
    float4 tint [[flat]];
};

// The whole target's rectangle, tinted with the picture's texel (1, 2).
vertex PsrVertex psr_vertex(uint vid [[vertex_id]]) {
    bool right = vid == 1u || vid == 3u || vid == 4u;
    bool up = vid == 2u || vid == 4u || vid == 5u;
    PsrVertex out;
    out.position = float4(right ? 1.0f : -1.0f, up ? 1.0f : -1.0f, 0.0f, 1.0f);
    out.tint = psr_picture.read(uint2(1u, 2u));
    return out;
}

fragment float4 psr_fragment(PsrVertex in [[stage_in]]) {
    return psr_picture.sample(psr_sampler, in.position.xy / 4.0f) + 10.0f * in.tint;
}
