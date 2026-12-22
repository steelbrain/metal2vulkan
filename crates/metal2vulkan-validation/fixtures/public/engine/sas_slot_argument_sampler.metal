// Owned fixture (written for this repository): a texture bound at a texture slot sampled through a
// sampler that an argument buffer holds, our own MSL. Loop-free.
//
// The argument buffer holds the sampler alone, so the texture's slot and the sampler's handle are
// two sources of one sampling: a sample, a gather of the green component, and a sample of one of
// two bound textures an index picks, in kernels at the base level; and a fragment function's
// sample, whose level of detail comes from its coordinate's derivatives, of one bound texture and
// of one of two. `sas_fragment_slot` is the control: the same sample through a sampler bound at a
// slot.
#include <metal_stdlib>
using namespace metal;

struct SamplerArgument {
    sampler s [[id(0)]];
};

kernel void sas_sample(texture2d<float> t [[texture(0)]],
                       constant SamplerArgument &a [[buffer(2)]],
                       device const float2 *uv [[buffer(0)]],
                       device float4 *out [[buffer(1)]],
                       uint g [[thread_position_in_grid]])
{
    out[g] = t.sample(a.s, uv[g]);
}

kernel void sas_gather(texture2d<float> t [[texture(0)]],
                       constant SamplerArgument &a [[buffer(2)]],
                       device const float2 *uv [[buffer(0)]],
                       device float4 *out [[buffer(1)]],
                       uint g [[thread_position_in_grid]])
{
    out[g] = t.gather(a.s, uv[g], int2(0), component::y);
}

// Even threads sample texture 0, odd ones texture 1.
kernel void sas_chosen(array<texture2d<float>, 2> t [[texture(0)]],
                       constant SamplerArgument &a [[buffer(2)]],
                       device const float2 *uv [[buffer(0)]],
                       device float4 *out [[buffer(1)]],
                       uint g [[thread_position_in_grid]])
{
    out[g] = t[g & 1].sample(a.s, uv[g]);
}

// A coordinate whose derivatives grow over the target: the square of the pixel's position.
static float2 squared(float4 pos)
{
    return pos.xy * pos.xy / 32.0f;
}

fragment float4 sas_fragment(float4 pos [[position]],
                             texture2d<float> t [[texture(0)]],
                             constant SamplerArgument &a [[buffer(0)]])
{
    return t.sample(a.s, squared(pos));
}

fragment float4 sas_fragment_slot(float4 pos [[position]],
                                  texture2d<float> t [[texture(0)]],
                                  sampler s [[sampler(0)]])
{
    return t.sample(s, squared(pos));
}

// The upper half of the target samples texture 0, the lower half texture 1.
fragment float4 sas_fragment_chosen(float4 pos [[position]],
                                    array<texture2d<float>, 2> t [[texture(0)]],
                                    constant SamplerArgument &a [[buffer(0)]])
{
    return t[pos.y < 4.0f ? 0 : 1].sample(a.s, squared(pos));
}
