// Owned fixture: a buffer argument declared `constant void *`, whose metadata states no layout,
// read as a struct that holds a texture and a sampler:
// - ubt_cast: the argument cast to `constant Material *` in the kernel itself, its texture sampled
//   through its sampler into out[0];
// - ubt_to_visible: the argument passed to the visible function `ubt_shade`, which
//   `ubt_visible_material.metal` defines over `constant Material *` and the pipeline links.
// Loop-free.
#include <metal_stdlib>
using namespace metal;

struct Material {
    texture2d<float> base;
    sampler smp;
};

[[visible]] float4 ubt_shade(const constant void *material, float2 uv);

kernel void ubt_cast(const constant void *raw [[buffer(0)]], device float4 *out [[buffer(1)]]) {
    constant Material *material = (constant Material *)raw;
    out[0] = material->base.sample(material->smp, float2(0.5f), level(0.0f));
}

kernel void ubt_to_visible(const constant void *raw [[buffer(0)]],
                           device float4 *out [[buffer(1)]]) {
    out[0] = ubt_shade(raw, float2(0.5f));
}
