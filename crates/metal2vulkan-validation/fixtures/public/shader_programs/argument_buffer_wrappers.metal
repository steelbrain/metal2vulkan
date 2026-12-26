// Owned fixture: an argument buffer whose members are structs that hold one thing each: a number, a
// texture, a sampler, a pointer to a constant buffer, an array of such structs, and a struct of two of
// them. Metal's compiler describes such a member by the id its struct's own members count from, and
// the struct's layout, not by an argument of its own.
// Thread t stores eight vectors of 16 bytes: a vector of the member buffer, a texel of the texture,
// a sample by the wrapped sampler, a vector through the wrapped pointer, a texel of one texture of the
// array, one of the inner struct's texture times its number, the plain members, and the widths.
// - aw_members: straight from the argument buffer. - aw_copied: through a copy of the whole struct.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct OneNumber {
    uint value;
};
struct OneScale {
    float value;
};
struct OneTexture {
    texture2d<float> image;
};
struct OneSampler {
    sampler state;
};
struct OnePointer {
    constant float4 *values;
};
struct Inner {
    OneTexture image;
    OneScale scale;
};
struct Wrappers {
    constant float4 *values; // 0
    OneNumber first;         // 8
    uint step;               // 12
    OneTexture image;        // 16
    OneSampler state;        // 24
    OnePointer pointer;      // 32
    OneTexture images[3];    // 40
    Inner inner;             // 64
    OneScale scale;          // 80
    OneTexture last;         // 88
};

template <typename T>
static void stores(T w, device float4 *out, uint t) {
    device float4 *o = out + 8 * t;
    uint2 texel = uint2(t & 1, 0);
    o[0] = w.values[w.first.value + w.step * t];
    o[1] = w.image.image.read(texel);
    o[2] = w.image.image.sample(w.state.state, float2(1.25f, 0.5f), level(0));
    o[3] = w.pointer.values[t];
    o[4] = w.images[t % 3].image.read(texel);
    o[5] = w.inner.image.image.read(texel) * w.inner.scale.value;
    o[6] = float4(w.scale.value, float(w.first.value), float(w.step), w.inner.scale.value);
    o[7] = w.last.image.read(texel) + float(w.last.image.get_width());
}

kernel void aw_members(constant Wrappers &w [[buffer(0)]], device float4 *out [[buffer(1)]],
                       uint t [[thread_position_in_grid]]) {
    stores<constant Wrappers &>(w, out, t);
}

kernel void aw_copied(constant Wrappers &w [[buffer(0)]], device float4 *out [[buffer(1)]],
                      uint t [[thread_position_in_grid]]) {
    Wrappers own = w;
    stores<thread Wrappers &>(own, out, t);
}
