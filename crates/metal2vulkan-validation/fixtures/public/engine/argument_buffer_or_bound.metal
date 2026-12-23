// Owned fixture: a texture or a sampler of an argument buffer, or a bound one, as run-time data
// says.
// - `aob_texture`: a bound texture or the argument buffer's.
// - `aob_two_textures`: one of two bound textures or the argument buffer's.
// - `aob_carried_texture`: a bound texture in the first pass of a loop, the argument buffers' in
//   the later ones.
// - `aob_written_texture`: the same choice, written.
// - `aob_sampler`: a bound sampler or the argument buffer's.
// - `aob_constexpr_sampler`: a sampler the source states or the argument buffer's.
// - `aob_carried_sampler`: the source's sampler in the first pass of a loop, the argument buffers'
//   in the later ones.
// - `aob_biased_sampler`: a sampler the source states with a level bias or the argument buffer's.
// Written for this repository; no third-party source.
// The loops run `count` passes.
#include <metal_stdlib>
using namespace metal;

struct Material {
    texture2d<float> map;
    sampler own;
};

struct Target {
    texture2d<float, access::write> image;
};

kernel void aob_texture(constant Material &m [[buffer(0)]],
                        constant uint &pick [[buffer(1)]],
                        device float4 *out [[buffer(2)]],
                        texture2d<float> plain [[texture(0)]],
                        uint gid [[thread_position_in_grid]]) {
    texture2d<float> t = pick != 0 ? m.map : plain;
    out[gid] = t.read(uint2(gid & 1, 0)) + float4(t.get_width());
}

kernel void aob_two_textures(constant Material &m [[buffer(0)]],
                             constant uint2 &pick [[buffer(1)]],
                             device float4 *out [[buffer(2)]],
                             texture2d<float> first [[texture(0)]],
                             texture2d<float> second [[texture(1)]],
                             uint gid [[thread_position_in_grid]]) {
    texture2d<float> bound = pick.y != 0 ? first : second;
    texture2d<float> t = pick.x != 0 ? m.map : bound;
    out[gid] = t.read(uint2(gid & 1, 0));
}

kernel void aob_carried_texture(constant Material *materials [[buffer(0)]],
                                constant uint &count [[buffer(1)]],
                                device float4 *out [[buffer(2)]],
                                texture2d<float> plain [[texture(0)]],
                                uint gid [[thread_position_in_grid]]) {
    texture2d<float> t = plain;
    float4 sum = 0.0f;
    for (uint i = 0; i < count; ++i) {
        sum += t.read(uint2(gid & 1, 0));
        t = materials[i].map;
    }
    out[gid] = sum;
}

kernel void aob_written_texture(constant Target &m [[buffer(0)]],
                                constant uint &pick [[buffer(1)]],
                                texture2d<float, access::write> plain [[texture(0)]],
                                uint gid [[thread_position_in_grid]]) {
    texture2d<float, access::write> t = pick != 0 ? m.image : plain;
    t.write(float4(gid), uint2(gid, 0));
}

kernel void aob_sampler(constant Material &m [[buffer(0)]],
                        constant uint &pick [[buffer(1)]],
                        device float4 *out [[buffer(2)]],
                        texture2d<float> plain [[texture(0)]],
                        sampler given [[sampler(0)]],
                        uint gid [[thread_position_in_grid]]) {
    sampler s = pick != 0 ? m.own : given;
    out[gid] = plain.sample(s, float2(float(gid) * 0.5f, 0.5f), level(0.0f));
}

kernel void aob_constexpr_sampler(constant Material &m [[buffer(0)]],
                                  constant uint &pick [[buffer(1)]],
                                  device float4 *out [[buffer(2)]],
                                  uint gid [[thread_position_in_grid]]) {
    constexpr sampler stated(filter::nearest, address::repeat);
    sampler s = pick != 0 ? m.own : stated;
    out[gid] = m.map.sample(s, float2(float(gid) * 0.5f, 0.5f), level(0.0f));
}

kernel void aob_carried_sampler(constant Material *materials [[buffer(0)]],
                                constant uint &count [[buffer(1)]],
                                device float4 *out [[buffer(2)]],
                                texture2d<float> plain [[texture(0)]],
                                uint gid [[thread_position_in_grid]]) {
    constexpr sampler stated(filter::nearest, address::repeat);
    sampler s = stated;
    float4 sum = 0.0f;
    for (uint i = 0; i < count; ++i) {
        sum += plain.sample(s, float2(float(gid) * 0.5f, 0.5f), level(0.0f));
        s = materials[i].own;
    }
    out[gid] = sum;
}

kernel void aob_biased_sampler(constant Material &m [[buffer(0)]],
                               constant uint &pick [[buffer(1)]],
                               device float4 *out [[buffer(2)]],
                               uint gid [[thread_position_in_grid]]) {
    constexpr sampler stated(filter::nearest, bias(0.5f));
    sampler s = pick != 0 ? m.own : stated;
    out[gid] = m.map.sample(s, float2(float(gid) * 0.5f, 0.5f), level(0.0f));
}
