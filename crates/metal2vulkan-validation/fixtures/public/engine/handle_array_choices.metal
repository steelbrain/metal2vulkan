// Owned fixture: an element of one of two texture or sampler array arguments, the array picked at
// run time.
// - `hac_textures`: one of two texture arrays.
// - `hac_samplers`: one of two sampler arrays.
// - `hac_carried`: the first array in the first pass of a loop, the second in the later ones.
// Written for this repository; no third-party source.
// The loop runs `picks.x` passes.
#include <metal_stdlib>
using namespace metal;

kernel void hac_textures(array<texture2d<float>, 4> first [[texture(0)]],
                         array<texture2d<float>, 3> second [[texture(5)]],
                         constant uint2 &picks [[buffer(0)]],
                         device float4 *out [[buffer(1)]],
                         uint gid [[thread_position_in_grid]]) {
    thread const texture2d<float> *of = picks.x != 0 ? &first[0] : &second[0];
    out[gid] = of[picks.y].read(uint2(gid & 1, 0));
}

kernel void hac_samplers(texture2d<float> plain [[texture(0)]],
                         array<sampler, 4> first [[sampler(0)]],
                         array<sampler, 4> second [[sampler(4)]],
                         constant uint2 &picks [[buffer(0)]],
                         device float4 *out [[buffer(1)]],
                         uint gid [[thread_position_in_grid]]) {
    out[gid] = plain.sample((picks.x != 0 ? first : second)[picks.y],
                            float2(float(gid) * 0.5f, 0.5f), level(0.0f));
}

kernel void hac_carried(array<texture2d<float>, 4> first [[texture(0)]],
                        array<texture2d<float>, 4> second [[texture(4)]],
                        constant uint2 &picks [[buffer(0)]],
                        device float4 *out [[buffer(1)]],
                        uint gid [[thread_position_in_grid]]) {
    thread const array<texture2d<float>, 4> *of = &first;
    float4 sum = 0.0f;
    for (uint i = 0; i < picks.x; ++i) {
        sum += (*of)[(picks.y + i) & 3].read(uint2(gid & 1, 0));
        of = &second;
    }
    out[gid] = sum;
}
