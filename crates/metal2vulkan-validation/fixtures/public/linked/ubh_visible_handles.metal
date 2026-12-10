// Owned MSL: the visible functions `engine/ubh_untyped_buffer_handles.metal` calls with a buffer
// argument declared `void *`, each reading that buffer as a struct of textures and samplers. A
// case links them (by this module's `.ll` hash), directly or as a visible-function table's entry.
// Loop-free.
// - ubh_shade: out[0] samples `image` through the sampler member `smp` at (1.25, 0.5), level 0;
//   out[1] reads `image` at (0, 0); out[2] holds `image`'s width and height, and whether `image`
//   (z) and `unset` (w) are null textures; out[3] samples `unset` through `smp`;
// - ubh_store: out[0] reads `image` (read_write) at (0, 0); then `image` is written there, fenced
//   and read again into out[1]; out[2] holds `image`'s width and height, and whether `image` (z)
//   and `target` (w) are null textures; then `target` (write) is written at (1, 0).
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

[[visible]] void ubh_shade(constant SampledSet *set, device float4 *out) {
    out[0] = set->image.sample(set->smp, float2(1.25f, 0.5f), level(0.0f));
    out[1] = set->image.read(uint2(0, 0));
    out[2] = float4(float(set->image.get_width()), float(set->image.get_height()),
                    is_null_texture(set->image) ? 1.0f : 0.0f,
                    is_null_texture(set->unset) ? 1.0f : 0.0f);
    out[3] = set->unset.sample(set->smp, float2(0.5f), level(0.0f));
}

[[visible]] void ubh_store(const device StorageSet *set, device float4 *out) {
    out[0] = set->image.read(uint2(0, 0));
    set->image.write(float4(9.0f, 10.0f, 11.0f, 12.0f), uint2(0, 0));
    set->image.fence();
    out[1] = set->image.read(uint2(0, 0));
    out[2] = float4(float(set->image.get_width()), float(set->image.get_height()),
                    is_null_texture(set->image) ? 1.0f : 0.0f,
                    is_null_texture(set->target) ? 1.0f : 0.0f);
    set->target.write(float4(13.0f, 14.0f, 15.0f, 16.0f), uint2(1, 0));
}
