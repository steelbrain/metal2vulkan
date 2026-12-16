// Owned fixture: members of an argument buffer that the function constant `has_scene` removes,
// merged by the run-time word `mode` with members of the present argument buffer `fallback`, with
// each other, and with a texture argument. Without `has_scene` the specialized function reads
// `scene` as the null reference, so each of its members is null. Loop-free.
// - gmm_pointers: the nested address loaded from `scene` and the one loaded from `fallback`,
//   chosen by a select (`picked`) and by a phi (`joined`), compared, and read through where not
//   null; out[3] and out[4] say which way the phi's branch went;
// - gmm_textures: `a` chooses between the texture members of the two argument buffers, `b` between
//   two texture members of `scene`, `c` between a member of `scene` and the texture argument
//   `plain`; out[0] says which are null textures, out[1..3] sample each;
// - gmm_samplers: `fallback`'s texture sampled through a sampler chosen between the sampler
//   members of the two argument buffers.
#include <metal_stdlib>
using namespace metal;

constant bool has_scene [[function_constant(0)]];

struct Detail {
    float4 tint;
};

struct Scene {
    texture2d<float> albedo [[id(0)]];
    texture2d<float> normal [[id(1)]];
    sampler smp [[id(2)]];
    constant Detail *detail [[id(3)]];
};

kernel void gmm_pointers(constant uint &mode [[buffer(0)]],
                         constant Scene &scene [[buffer(1), function_constant(has_scene)]],
                         constant Scene &fallback [[buffer(2)]],
                         device float4 *out [[buffer(3)]]) {
    constant Detail *picked = (mode & 1u) != 0u ? scene.detail : fallback.detail;
    constant Detail *joined;
    if ((mode & 2u) != 0u) {
        joined = scene.detail;
        out[3] = float4(1.0f);
    } else {
        joined = fallback.detail;
        out[4] = float4(2.0f);
    }
    out[0] = float4(picked == fallback.detail ? 1.0f : 0.0f,
                    joined == fallback.detail ? 1.0f : 0.0f,
                    scene.detail == fallback.detail ? 1.0f : 0.0f, 0.0f);
    out[1] = picked != nullptr ? picked->tint : float4(5.0f);
    out[2] = joined != nullptr ? joined->tint : float4(5.0f);
}

kernel void gmm_textures(constant uint &mode [[buffer(0)]],
                         constant Scene &scene [[buffer(1), function_constant(has_scene)]],
                         constant Scene &fallback [[buffer(2)]],
                         texture2d<float> plain [[texture(0)]],
                         device float4 *out [[buffer(3)]]) {
    constexpr sampler nearest(filter::nearest);
    texture2d<float> a = (mode & 1u) != 0u ? scene.albedo : fallback.albedo;
    texture2d<float> b = (mode & 2u) != 0u ? scene.albedo : scene.normal;
    texture2d<float> c = (mode & 4u) != 0u ? scene.albedo : plain;
    out[0] = float4(is_null_texture(a) ? 1.0f : 0.0f, is_null_texture(b) ? 1.0f : 0.0f,
                    is_null_texture(c) ? 1.0f : 0.0f, 0.0f);
    out[1] = a.sample(nearest, float2(0.5f), level(0.0f));
    out[2] = b.sample(nearest, float2(0.5f), level(0.0f));
    out[3] = c.sample(nearest, float2(0.5f), level(0.0f));
}

kernel void gmm_samplers(constant uint &mode [[buffer(0)]],
                         constant Scene &scene [[buffer(1), function_constant(has_scene)]],
                         constant Scene &fallback [[buffer(2)]],
                         device float4 *out [[buffer(3)]]) {
    sampler s = (mode & 1u) != 0u ? scene.smp : fallback.smp;
    out[0] = fallback.albedo.sample(s, float2(0.5f), level(0.0f));
}
