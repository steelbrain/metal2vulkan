// A small program in the form Apple's OpenGL front end gives one: every uniform is a read-only
// `constant` array of `float4`, attributes and varyings are plain values, and a texture and its
// sampler are arguments. The fragment functions discard every other pixel: nothing after the discard
// of `gl_cutout` can tell the pixel from one that ended there, and `gl_cutout_edge` reads derivatives
// after its own, which its live neighbours need the discarded pixel for.
#include <metal_stdlib>
using namespace metal;

struct Fed {
    float4 position [[attribute(0)]];
    float4 tint [[attribute(1)]];
};

struct Shown {
    float4 position [[position]];
    float4 tint [[user(slot0)]];
};

// The columns of a matrix, a tint, and what a fragment is scaled by.
#define UNIFORMS constant float4(&uniforms [[buffer(0)]])[6]

static float4 moved(constant float4 *columns, float4 by) {
    return columns[0] * by.x + columns[1] * by.y + columns[2] * by.z + columns[3] * by.w;
}

vertex Shown gl_vertex(Fed in [[stage_in]], UNIFORMS) {
    Shown out;
    out.position = moved(uniforms, in.position);
    out.tint = in.tint * uniforms[4];
    return out;
}

static bool odd(float4 position) {
    return ((uint(position.x) + uint(position.y)) & 1) != 0;
}

fragment float4 gl_cutout(Shown in [[stage_in]], UNIFORMS) {
    if (odd(in.position)) {
        discard_fragment();
    }
    return in.tint * uniforms[5];
}

fragment float4 gl_cutout_edge(Shown in [[stage_in]],
                               UNIFORMS,
                               texture2d<float> image [[texture(0)]],
                               sampler nearest [[sampler(0)]]) {
    if (odd(in.position)) {
        discard_fragment();
    }
    float2 at = in.position.xy * uniforms[5].xy;
    return float4(fwidth(at), image.sample(nearest, at).xy);
}

kernel void gl_transform(UNIFORMS,
                         const device float4 *in [[buffer(1)]],
                         device float4 *out [[buffer(2)]],
                         threadgroup float4 *held [[threadgroup(0)]],
                         uint i [[thread_position_in_grid]],
                         uint local [[thread_index_in_threadgroup]]) {
    held[local] = moved(uniforms, in[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[i] = held[local ^ 1] + uniforms[4];
}
