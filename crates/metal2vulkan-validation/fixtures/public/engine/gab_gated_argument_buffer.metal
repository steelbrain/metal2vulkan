// Owned fixture: an argument buffer that the function constant `has_scene` removes, read where the
// run-time word `mode` asks. Without `has_scene` the argument `scene` is not declared, and the
// specialized function reads it as the null reference. Each read writes its own element of `out`;
// an element no read reaches keeps 7:
// - mode bit 0: out[0] says whether the texture member is the null texture (x) and whether the
//   nested argument buffer's address is null (y); out[1] is a sample of the texture member through
//   the sampler member;
// - mode bit 1: the nested argument buffer's address, loaded from `scene`; where it is not null and
//   its texture member is not the null texture, out[2] is a sample of that texture.
// Loop-free.
#include <metal_stdlib>
using namespace metal;

constant bool has_scene [[function_constant(0)]];

struct Detail {
    texture2d<float> albedo [[id(0)]];
};

struct Scene {
    texture2d<float> albedo [[id(0)]];
    sampler smp [[id(1)]];
    constant Detail *detail [[id(2)]];
};

kernel void gab_gated_argument_buffer(constant uint &mode [[buffer(0)]],
                                      constant Scene &scene [[buffer(1), function_constant(has_scene)]],
                                      device float4 *out [[buffer(2)]]) {
    out[0] = float4(7.0f);
    out[1] = float4(7.0f);
    out[2] = float4(7.0f);
    if ((mode & 1u) != 0u) {
        out[0] = float4(is_null_texture(scene.albedo) ? 1.0f : 0.0f,
                        scene.detail == nullptr ? 1.0f : 0.0f, 0.0f, 0.0f);
        out[1] = scene.albedo.sample(scene.smp, float2(0.5f), level(0.0f));
    }
    if ((mode & 2u) != 0u) {
        constant Detail *detail = scene.detail;
        if (detail != nullptr && !is_null_texture(detail->albedo)) {
            constexpr sampler nearest(filter::nearest);
            out[2] = detail->albedo.sample(nearest, float2(0.5f), level(0.0f));
        }
    }
}
