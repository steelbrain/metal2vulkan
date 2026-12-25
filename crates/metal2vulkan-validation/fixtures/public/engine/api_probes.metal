// Owned fixture: the functions the conformance cases `api-*` run while they ask Metal about its
// objects: words copied through a buffer, a rectangle and a colour drawn from buffers, a texture's
// texels packed into words, the width of a SIMD group, a function constant's value, and a kernel
// and a pair of render functions with one argument of each plain kind. Written for this
// repository; no third-party source. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct AprVertex {
    float4 position [[position]];
};

// out[i] = in[i] * k.x + k.y.
kernel void apr_words(device uint *out [[buffer(0)]], const device uint *in [[buffer(1)]],
                      constant uint2 &k [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    out[i] = in[i] * k.x + k.y;
}

// A rectangle, two triangles of six vertices, from corner r.xy to corner r.zw, at depth 0.25.
vertex AprVertex apr_rect(uint vid [[vertex_id]], const device float4 &r [[buffer(0)]]) {
    bool right = vid == 1u || vid == 3u || vid == 4u;
    bool up = vid == 2u || vid == 4u || vid == 5u;
    AprVertex out;
    out.position = float4(mix(r.xy, r.zw, float2(right ? 1.0 : 0.0, up ? 1.0 : 0.0)), 0.25, 1.0);
    return out;
}

fragment float4 apr_colour(const device float4 &c [[buffer(0)]]) {
    return c;
}

// The texel under each thread of an 8-wide grid, as a word of four 8-bit channels.
kernel void apr_texels(texture2d<float, access::read> t [[texture(0)]],
                       device uint *out [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    out[p.y * 8u + p.x] = pack_float_to_unorm4x8(t.read(p));
}

// Four words a thread: the threads of its SIMD group, the SIMD groups of its threadgroup, its
// place in its SIMD group, and its SIMD group's place in the threadgroup.
kernel void apr_width(device uint4 *out [[buffer(0)]], uint i [[thread_position_in_grid]],
                      uint threads [[threads_per_simdgroup]],
                      uint groups [[simdgroups_per_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint group [[simdgroup_index_in_threadgroup]]) {
    out[i] = uint4(threads, groups, lane, group);
}

constant uint apr_added [[function_constant(0)]];

// out[i] = in[i] plus the constant.
kernel void apr_constant(device uint *out [[buffer(0)]], const device uint *in [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
    out[i] = in[i] + apr_added;
}

struct AprUniforms {
    float4x4 matrix;
    float3 vector;
    uint count;
};

// One argument of each plain kind, buffer 7 and texture 9 among them left unread.
kernel void apr_arguments(device float4 *out [[buffer(0)]],
                          constant AprUniforms &uniforms [[buffer(1)]],
                          const device packed_float3 *points [[buffer(4)]],
                          const device uint *unread [[buffer(7)]],
                          threadgroup float4 *scratch [[threadgroup(0)]],
                          texture2d<float> sampled [[texture(0)]],
                          texture2d<half, access::write> written [[texture(1)]],
                          depth2d<float> depths [[texture(2)]],
                          texture2d_array<uint, access::read> layers [[texture(3)]],
                          array<texture2d<float>, 3> several [[texture(4)]],
                          texture3d<float> unsampled [[texture(9)]],
                          sampler how [[sampler(0)]],
                          uint i [[thread_position_in_grid]]) {
    scratch[0] = uniforms.matrix * float4(uniforms.vector, float(uniforms.count));
    written.write(half4(1.0h), uint2(i, 0u));
    out[i] = scratch[0] + float4(float3(points[i]), 1.0)
           + sampled.sample(how, float2(0.5), level(0.0))
           + depths.sample(how, float2(0.5), level(0.0))
           + float4(layers.read(uint2(0u), 1u))
           + several[i % 3u].sample(how, float2(0.5), level(0.0));
}

struct AprShaded {
    float4 position [[position]];
    float2 at;
};

vertex AprShaded apr_vertex(uint vid [[vertex_id]], const device float2 *corners [[buffer(2)]],
                            constant AprUniforms &uniforms [[buffer(3)]]) {
    AprShaded out;
    out.position = uniforms.matrix * float4(corners[vid], 0.0, 1.0);
    out.at = corners[vid];
    return out;
}

fragment float4 apr_fragment(AprShaded in [[stage_in]], constant float4 &tint [[buffer(1)]],
                             texture2d<float> picture [[texture(5)]],
                             sampler how [[sampler(2)]]) {
    return tint * picture.sample(how, in.at);
}
