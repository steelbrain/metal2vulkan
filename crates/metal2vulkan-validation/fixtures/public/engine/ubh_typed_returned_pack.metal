// Owned fixture: the typed twin of `ubh_returned_pack.metal`. Its buffer binds the struct of a
// texture and a sampler itself (an argument buffer whose metadata states its layout); a helper the
// compiler keeps out of line returns the texture packed with the buffer's own pointer, in a nested
// struct, and a scaled float. The kernel uses the packed members. Loop-free.
// - ubh_typed_returned_sampled: a constant SampledSet. out[0] samples the packed `image` through
//   the sampler member `smp`, read through the packed pointer, at (1.25, 0.5), level 0, times the
//   packed scale (2); out[1] reads the packed `image` at (0, 0); out[2] holds its width and height.
#include <metal_stdlib>
using namespace metal;

struct SampledSet {
    texture2d<float> image;
    sampler smp;
};

struct Inner {
    const constant SampledSet *set;
};

struct Pack {
    texture2d<float> image;
    Inner inner;
    float scale;
};

__attribute__((noinline)) static Pack ubh_typed_pack(texture2d<float> image,
                                                     const constant SampledSet *set, float scale) {
    return Pack{image, Inner{set}, scale * 2.0f};
}

kernel void ubh_typed_returned_sampled(constant SampledSet &set [[buffer(0)]],
                                       device float4 *out [[buffer(1)]]) {
    Pack p = ubh_typed_pack(set.image, &set, 1.0f);
    out[0] = p.image.sample(p.inner.set->smp, float2(1.25f, 0.5f), level(0.0f)) * p.scale;
    out[1] = p.image.read(uint2(0, 0));
    out[2] = float4(float(p.image.get_width()), float(p.image.get_height()), 0.0f, 0.0f);
}
