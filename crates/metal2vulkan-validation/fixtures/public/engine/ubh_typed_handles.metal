// Owned fixture: the typed twins of `ubh_untyped_buffer_handles.metal`'s direct kernels. Each binds
// its buffer as the struct of textures and samplers itself (an argument buffer whose metadata
// states its layout), and makes the same reads and writes, so the translator's lowering of each
// access and Metal's values compare between the two forms. Loop-free.
// - ubh_typed_sampled: a constant SampledSet. out[0] samples `image` through the sampler member
//   `smp` at (1.25, 0.5), level 0; out[1] reads `image` at (0, 0); out[2] holds `image`'s width
//   and height, and whether `image` (z) and `unset` (w) are null textures; out[3] samples `unset`,
//   which a case leaves nil, through `smp`;
// - ubh_typed_storage: a device StorageSet. out[0] reads `image` (read_write) at (0, 0); then
//   `image` is written there, fenced and read again into out[1]; out[2] holds `image`'s width and
//   height, and whether `image` (z) and `target` (w) are null textures; then `target` (write) is
//   written at (1, 0).
#include <metal_stdlib>
using namespace metal;

struct SampledSet {
    texture2d<float> image;
    sampler smp;
    texture2d<float> unset;
};

struct StorageSet {
    texture2d<float, access::read_write> image;
    texture2d<float, access::write> target;
};

kernel void ubh_typed_sampled(constant SampledSet &set [[buffer(0)]],
                              device float4 *out [[buffer(1)]]) {
    out[0] = set.image.sample(set.smp, float2(1.25f, 0.5f), level(0.0f));
    out[1] = set.image.read(uint2(0, 0));
    out[2] = float4(float(set.image.get_width()), float(set.image.get_height()),
                    is_null_texture(set.image) ? 1.0f : 0.0f,
                    is_null_texture(set.unset) ? 1.0f : 0.0f);
    out[3] = set.unset.sample(set.smp, float2(0.5f), level(0.0f));
}

kernel void ubh_typed_storage(device StorageSet &set [[buffer(0)]],
                              device float4 *out [[buffer(1)]]) {
    out[0] = set.image.read(uint2(0, 0));
    set.image.write(float4(9.0f, 10.0f, 11.0f, 12.0f), uint2(0, 0));
    set.image.fence();
    out[1] = set.image.read(uint2(0, 0));
    out[2] = float4(float(set.image.get_width()), float(set.image.get_height()),
                    is_null_texture(set.image) ? 1.0f : 0.0f,
                    is_null_texture(set.target) ? 1.0f : 0.0f);
    set.target.write(float4(13.0f, 14.0f, 15.0f, 16.0f), uint2(1, 0));
}
