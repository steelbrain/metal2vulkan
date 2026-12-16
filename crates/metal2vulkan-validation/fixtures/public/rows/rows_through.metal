// metal-std: metal4.1
// metal-macos-min: 27.0
// Owned fixture: a plain 2D texture read through a sampler (Metal 4.1's `read(sampler s, coord)`,
// MSL 4.1 section 6.13) and at its coordinate, which keeps the texture its image's: the sampler's
// address modes are the image's (`LoweringInputs::texture_rows`). Loop-free.
#include <metal_stdlib>
using namespace metal;

kernel void rows_never_through(texture2d<float> t [[texture(0)]],
                               device float4 *out [[buffer(0)]],
                               uint2 gid [[thread_position_in_grid]]) {
    constexpr sampler s(address::clamp_to_zero);
    out[gid.y * 64 + gid.x] = t.read(s, int2(gid)) + t.read(gid);
}
