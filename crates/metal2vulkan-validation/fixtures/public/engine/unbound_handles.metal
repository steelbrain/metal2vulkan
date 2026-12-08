// Owned fixture: operations that reach a resource through a handle an argument buffer holds
// without reading or writing a texel through a texture loaded from it, one function a piece, for
// the translator's test of `StageInterface::reaches_unbound_handles` (pipeline/compile/tests.rs):
// - uh_sampler: a bound texture sampled with a sampler an argument buffer holds;
// - uh_query: the width of a texture an argument buffer holds;
// - uh_null: a null test of such a texture;
// - uh_null_merge: such a texture or the null texture, selected, then tested for null;
// - uh_fence: a fence of such a texture, `access::read_write`;
// - uh_lod: a level-of-detail calculation through such a texture with a bound sampler.
// Every function is loop-free.
#include <metal_stdlib>
using namespace metal;

struct Samplers {
    sampler s [[id(0)]];
};

struct Textures {
    texture2d<float> t [[id(0)]];
};

struct Writable {
    texture2d<float, access::read_write> t [[id(0)]];
};

kernel void uh_sampler(texture2d<float> t [[texture(0)]],
                       constant Samplers &args [[buffer(0)]],
                       device float4 *out [[buffer(1)]],
                       uint gid [[thread_position_in_grid]]) {
    out[gid] = t.sample(args.s, float2(gid) * 0.25, level(0.0));
}

kernel void uh_query(constant Textures &args [[buffer(0)]],
                     device uint *out [[buffer(1)]],
                     uint gid [[thread_position_in_grid]]) {
    out[gid] = args.t.get_width();
}

kernel void uh_null(constant Textures &args [[buffer(0)]],
                    device uint *out [[buffer(1)]],
                    uint gid [[thread_position_in_grid]]) {
    out[gid] = is_null_texture(args.t) ? 1 : 0;
}

kernel void uh_null_merge(constant Textures &args [[buffer(0)]],
                          device uint *out [[buffer(1)]],
                          uint gid [[thread_position_in_grid]]) {
    texture2d<float> t = (gid & 1) ? args.t : texture2d<float>();
    out[gid] = is_null_texture(t) ? 1 : 0;
}

kernel void uh_fence(constant Writable &args [[buffer(0)]],
                     device uint *out [[buffer(1)]],
                     uint gid [[thread_position_in_grid]]) {
    args.t.fence();
    out[gid] = gid;
}

fragment float4 uh_lod(float4 pos [[position]],
                       constant Textures &args [[buffer(0)]],
                       sampler s [[sampler(0)]]) {
    return float4(args.t.calculate_clamped_lod(s, pos.xy * 0.0625));
}
