// Owned fixture: a fragment's level of detail of one of seventeen textures.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// The level of detail of one of seventeen textures, chosen a pixel at a time, at one coordinate for
// all: a quarter of each texture's size a pixel.
fragment float4 level_of_seventeen_textures(float4 position [[position]],
                                            array<texture2d<float>, 17> images [[texture(0)]],
                                            sampler s [[sampler(0)]]) {
    uint k = uint(position.x) % 17;
    return float4(images[k].calculate_clamped_lod(s, position.xy / 4.0f), k, 0, 1);
}
