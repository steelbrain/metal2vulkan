// Owned fixture: the visible function `ubt_shade` that `ubt_untyped_buffer_texture.metal`'s
// `ubt_to_visible` calls with a `constant void *` buffer argument: it reads that buffer as a
// struct holding a texture and a sampler, and samples the one through the other. The kernel only
// gives the module an entry point. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct Material {
    texture2d<float> base;
    sampler smp;
};

[[visible]] float4 ubt_shade(constant Material *material, float2 uv) {
    return material->base.sample(material->smp, uv, level(0.0f));
}

kernel void ubt_visible_material(device float4 *out [[buffer(0)]]) {
    out[0] = float4(0.0f);
}
