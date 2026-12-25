// Owned fixture: kernels each with two arguments of one kind that may lie at overlapping indices,
// or of two kinds at one index. Function constants 0 and 1 (`first`, `second`) say which of the two
// is there, and function constant 2 (`place`) is an index where a kernel takes it from one. Metal
// refuses a function whose two present arguments overlap in one argument table, whether its code
// uses them or not, and one whose index no value decides. Buffers, argument buffers and function
// tables share a table; textures, samplers and threadgroup memory each have their own.
#include <metal_stdlib>
using namespace metal;

constant bool first [[function_constant(0)]];
constant bool second [[function_constant(1)]];
constant uint place [[function_constant(2)]];

kernel void placed_buffers(device uint *out [[buffer(0)]],
                           device const uint *a [[buffer(1), function_constant(first)]],
                           constant uint &b [[buffer(1), function_constant(second)]],
                           uint at [[thread_position_in_grid]]) {
    uint sum = at;
    if (first) {
        sum += a[at];
    }
    if (second) {
        sum += b;
    }
    out[at] = sum;
}

// Neither argument is used.
kernel void placed_unused(device uint *out [[buffer(0)]],
                          device const uint *a [[buffer(1), function_constant(first)]],
                          device const uint *b [[buffer(1), function_constant(second)]],
                          uint at [[thread_position_in_grid]]) {
    out[at] = at;
}

struct PlacedHeld {
    device const uint *words [[id(0)]];
};

kernel void placed_argument_buffer(device uint *out [[buffer(0)]],
                                   constant PlacedHeld &a [[buffer(1), function_constant(first)]],
                                   device const uint *b [[buffer(1), function_constant(second)]],
                                   uint at [[thread_position_in_grid]]) {
    uint sum = at;
    if (first) {
        sum += a.words[at];
    }
    if (second) {
        sum += b[at];
    }
    out[at] = sum;
}

kernel void placed_table(device uint *out [[buffer(0)]],
                         visible_function_table<uint(uint)> a [[buffer(1), function_constant(first)]],
                         device const uint *b [[buffer(1), function_constant(second)]],
                         uint at [[thread_position_in_grid]]) {
    uint sum = at;
    if (first) {
        sum += a[0](at);
    }
    if (second) {
        sum += b[at];
    }
    out[at] = sum;
}

kernel void placed_samplers(device float4 *out [[buffer(0)]], texture2d<float> from [[texture(0)]],
                            sampler a [[sampler(1), function_constant(first)]],
                            sampler b [[sampler(1), function_constant(second)]],
                            uint at [[thread_position_in_grid]]) {
    float4 sum = 0.0;
    if (first) {
        sum += from.sample(a, float2(0.25), level(0.0));
    }
    if (second) {
        sum += from.sample(b, float2(0.75), level(0.0));
    }
    out[at] = sum;
}

// An array of three textures at 0 to 2, and a texture at 2.
kernel void placed_texture_array(device float4 *out [[buffer(0)]],
                                 array<texture2d<float>, 3> a [[texture(0), function_constant(first)]],
                                 texture2d<float> b [[texture(2), function_constant(second)]],
                                 uint at [[thread_position_in_grid]]) {
    float4 sum = 0.0;
    if (first) {
        sum += a[0].read(uint2(0)) + a[1].read(uint2(0)) + a[2].read(uint2(0));
    }
    if (second) {
        sum += b.read(uint2(0));
    }
    out[at] = sum;
}

kernel void placed_threadgroup(device uint *out [[buffer(0)]],
                               threadgroup uint *a [[threadgroup(0), function_constant(first)]],
                               threadgroup uint *b [[threadgroup(0), function_constant(second)]],
                               uint at [[thread_position_in_grid]],
                               uint local [[thread_index_in_threadgroup]]) {
    uint sum = at;
    if (first) {
        a[local] = at;
        sum += a[local];
    }
    if (second) {
        b[local] = at;
        sum += b[local];
    }
    out[at] = sum;
}

// A buffer, a texture, a sampler and threadgroup memory, all at index 0.
kernel void placed_apart(device uint *out [[buffer(0)]], texture2d<float> from [[texture(0)]],
                         sampler by [[sampler(0)]], threadgroup uint *held [[threadgroup(0)]],
                         uint at [[thread_position_in_grid]],
                         uint local [[thread_index_in_threadgroup]]) {
    held[local] = at;
    out[at] = held[local] + uint(from.sample(by, float2(0.5), level(0.0)).x);
}

// A buffer where the constant says, beside one at 1.
kernel void placed_by_a_constant(device uint *out [[buffer(0)]],
                                 device const uint *a [[buffer(1)]],
                                 device const uint *b [[buffer(place)]],
                                 uint at [[thread_position_in_grid]]) {
    out[at] = a[at] + b[at];
}
