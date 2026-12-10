// Owned fixture: buffer arguments declared `void *`, whose metadata states no layout, read as
// structs of textures and samplers, each texture used by the access kinds its declared access
// allows. Loop-free.
// - ubh_sampled: a constant buffer read as a SampledSet. out[0] samples `image` through the
//   sampler member `smp` at (1.25, 0.5), level 0; out[1] reads `image` at (0, 0); out[2] holds
//   `image`'s width and height, and whether `image` (z) and `unset` (w) are null textures; out[3]
//   samples `unset`, which a case leaves nil, through `smp`;
// - ubh_storage: a device buffer read as a StorageSet. out[0] reads `image` (read_write) at
//   (0, 0); then `image` is written there, fenced and read again into out[1]; out[2] holds
//   `image`'s width and height, and whether `image` (z) and `target` (w) are null textures; then
//   `target` (write) is written at (1, 0);
// - ubh_visible_sampled, ubh_visible_storage: the buffer passed as `void *` to the visible
//   function `ubh_shade` or `ubh_store`, which `linked/ubh_visible_handles.metal` defines over the
//   same structs and which make the same reads and writes; the pipeline links them;
// - ubh_table_sampled: the buffer passed as `void *` to entry 0 of a visible-function table.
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

[[visible]] void ubh_shade(const constant void *set, device float4 *out);
[[visible]] void ubh_store(const device void *set, device float4 *out);

using Shade = void(const constant void *, device float4 *);

kernel void ubh_sampled(const constant void *raw [[buffer(0)]], device float4 *out [[buffer(1)]]) {
    constant SampledSet *set = (constant SampledSet *)raw;
    out[0] = set->image.sample(set->smp, float2(1.25f, 0.5f), level(0.0f));
    out[1] = set->image.read(uint2(0, 0));
    out[2] = float4(float(set->image.get_width()), float(set->image.get_height()),
                    is_null_texture(set->image) ? 1.0f : 0.0f,
                    is_null_texture(set->unset) ? 1.0f : 0.0f);
    out[3] = set->unset.sample(set->smp, float2(0.5f), level(0.0f));
}

kernel void ubh_storage(const device void *raw [[buffer(0)]], device float4 *out [[buffer(1)]]) {
    const device StorageSet *set = (const device StorageSet *)raw;
    out[0] = set->image.read(uint2(0, 0));
    set->image.write(float4(9.0f, 10.0f, 11.0f, 12.0f), uint2(0, 0));
    set->image.fence();
    out[1] = set->image.read(uint2(0, 0));
    out[2] = float4(float(set->image.get_width()), float(set->image.get_height()),
                    is_null_texture(set->image) ? 1.0f : 0.0f,
                    is_null_texture(set->target) ? 1.0f : 0.0f);
    set->target.write(float4(13.0f, 14.0f, 15.0f, 16.0f), uint2(1, 0));
}

kernel void ubh_visible_sampled(const constant void *raw [[buffer(0)]],
                                device float4 *out [[buffer(1)]]) {
    ubh_shade(raw, out);
}

kernel void ubh_visible_storage(const device void *raw [[buffer(0)]],
                                device float4 *out [[buffer(1)]]) {
    ubh_store(raw, out);
}

kernel void ubh_table_sampled(const constant void *raw [[buffer(0)]],
                              device float4 *out [[buffer(1)]],
                              visible_function_table<Shade> shades [[buffer(2)]]) {
    shades[0](raw, out);
}
