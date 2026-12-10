// Owned fixture: members of two present argument buffers, `left` and `right`, merged by the run-time
// word `mode`. Loop-free.
// - pab_textures: a texture chosen between the texture members of the two argument buffers; out[0]
//   says whether it is a null texture (x), and out[1] samples it at (0.5, 0.5), nearest, level 0;
// - pab_samplers: `left`'s texture sampled at (1.25, 0.5), level 0, through a sampler chosen between
//   the sampler members of the two argument buffers, into out[0]; on a texture two texels wide, a
//   clamping sampler and a repeating one read different texels there.
#include <metal_stdlib>
using namespace metal;

struct Material {
    texture2d<float> albedo [[id(0)]];
    sampler smp [[id(1)]];
};

kernel void pab_textures(constant uint &mode [[buffer(0)]],
                         constant Material &left [[buffer(1)]],
                         constant Material &right [[buffer(2)]],
                         device float4 *out [[buffer(3)]]) {
    constexpr sampler nearest(filter::nearest);
    texture2d<float> t = (mode & 1u) != 0u ? left.albedo : right.albedo;
    out[0] = float4(is_null_texture(t) ? 1.0f : 0.0f, 0.0f, 0.0f, 0.0f);
    out[1] = t.sample(nearest, float2(0.5f), level(0.0f));
}

kernel void pab_samplers(constant uint &mode [[buffer(0)]],
                         constant Material &left [[buffer(1)]],
                         constant Material &right [[buffer(2)]],
                         device float4 *out [[buffer(3)]]) {
    sampler s = (mode & 1u) != 0u ? left.smp : right.smp;
    out[0] = left.albedo.sample(s, float2(1.25f, 0.5f), level(0.0f));
}
