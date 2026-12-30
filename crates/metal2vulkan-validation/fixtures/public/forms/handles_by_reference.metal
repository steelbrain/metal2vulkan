// Buffers whose every element is a texture or a sampler, or an array of them, taken by a reference
// of no length. The compiler describes such a buffer as plain data of eight bytes an element and
// names the texture's type alone. The four textures and the two samplers differ, so a handle read
// at another place shows in the numbers.
#include <metal_stdlib>
using namespace metal;

struct Shown {
    uint2 at;
    texture2d<float> image;
    sampler how;
};

kernel void reads_handles(constant texture2d<float> (&images [[buffer(0)]])[],
                          const device texture2d<uint> (&words [[buffer(1)]])[],
                          constant sampler (&how [[buffer(2)]])[],
                          constant uint *at [[buffer(3)]],
                          device uint4 *out [[buffer(4)]],
                          uint i [[thread_position_in_grid]]) {
    uint k = at[i];
    out[2 * i] = uint4(uint(images[k].read(uint2(i, k)).y), words[k & 1].read(uint2(k, i)).x,
                       uint(images[1].sample(how[i & 1], float2(1.375, 0.625), level(0)).x), images[k].get_width());
    out[2 * i + 1] = uint4(uint(images[i].sample(how[k & 1], float2(-0.375, 0.125), level(0)).z),
                           words[i & 1].read(uint2(3, k)).w, uint(images[3].read(uint2(k, i)).w), words[1].get_height());
}

kernel void writes_handles(constant texture2d<uint, access::write> (&into [[buffer(0)]])[],
                           constant uint *at [[buffer(1)]],
                           uint i [[thread_position_in_grid]]) {
    uint k = at[i];
    into[i & 1].write(uint4(100 + i, 200 + k, 300 + i * k, 7), uint2(i, k));
}

kernel void reads_arrays_of_handles(constant array<texture2d<float>, 2> (&pairs [[buffer(0)]])[],
                                    constant Shown (&shown [[buffer(1)]])[],
                                    constant uint *at [[buffer(2)]],
                                    device uint4 *out [[buffer(3)]],
                                    uint i [[thread_position_in_grid]]) {
    uint k = at[i];
    constant Shown &one = shown[i & 1];
    out[i] = uint4(uint(pairs[k & 1][i & 1].read(uint2(i, k)).x), uint(pairs[1][k >> 1].read(uint2(k, 0)).z),
                   uint(one.image.sample(one.how, float2(1.375, 0.125), level(0)).y), uint(shown[k & 1].image.read(shown[k & 1].at).x));
}
