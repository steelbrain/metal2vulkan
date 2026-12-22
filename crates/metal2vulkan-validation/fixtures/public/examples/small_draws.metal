// Owned fixture: the functions metal2vulkan-runtime's small-draw tests draw with
// (src/tests/small_draws.rs): a mesh fetched through `[[stage_in]]` from three vertex buffers,
// placed by a 128-byte uniform block, and lit from a 32-byte block and two textures each read
// through a sampler of its own, as a WebGL program's functions are shaped. Written from scratch
// for it; `scripts/regen-air-fixtures/regen-air-fixtures.sh --dir examples small_draws` compiles
// it. No translator sweep reads this directory.
#include <metal_stdlib>
using namespace metal;

struct Placement {
    float4x4 clip;
    float4x4 world;
};

struct Light {
    float4 color;
    float4 direction;
};

struct Corner {
    float4 position [[attribute(0)]];
    float3 normal [[attribute(1)]];
    float2 at [[attribute(2)]];
};

struct Lit {
    float4 position [[position]];
    float3 normal;
    float2 at;
};

vertex Lit placed_vertex(Corner in [[stage_in]], constant Placement &placement [[buffer(3)]]) {
    Lit out;
    out.position = placement.clip * in.position;
    out.normal = (placement.world * float4(in.normal, 0.0)).xyz;
    out.at = in.at;
    return out;
}

// The light's colour, times the base texel, times the normal's share of the light's direction,
// plus the glow texel.
fragment float4 lit_fragment(Lit in [[stage_in]],
                             constant Light &light [[buffer(0)]],
                             texture2d<float> base [[texture(0)]],
                             texture2d<float> glow [[texture(1)]],
                             sampler base_sampler [[sampler(0)]],
                             sampler glow_sampler [[sampler(1)]]) {
    float share = max(dot(in.normal, light.direction.xyz), 0.0);
    float4 texel = base.sample(base_sampler, in.at);
    return light.color * texel * share + glow.sample(glow_sampler, in.at);
}
