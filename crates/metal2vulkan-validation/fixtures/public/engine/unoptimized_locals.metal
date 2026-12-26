// metal-optimize: off
// Owned fixture: textures and samplers of an argument buffer kept in a function's own arrays and
// structs, and read back at a place the run picks.
// - `abl_textures`: a local array of three of the argument buffer's textures.
// - `abl_samplers`: a local array of its samplers.
// - `abl_struct`: a local struct of two textures, a sampler and numbers a loop writes.
// - `abl_whole`: a copy of the whole argument buffer, one of its textures then replaced.
// - `abl_beside_bound`: a local array of two of the argument buffer's textures and a bound one.
// - `abl_samplers_beside_bound`: a local array of an argument buffer's sampler, a bound one and one
//   the source states.
// Compiled without optimization: each struct is assigned by a copy, and each argument is stored to
// memory and loaded back.
// - `abl_table`: a function table the kernel is given, called through a copy of it.
// Written for this repository; no third-party source.
// The loops run `count` passes, at most 8.
#include <metal_stdlib>
using namespace metal;

struct Material {
    texture2d<float> base;
    texture2d<float> detail;
    array<texture2d<float>, 2> layers;
    sampler first;
    sampler second;
    float4 tint;
};

struct Surface {
    texture2d<float> base;
    texture2d<float> detail;
    sampler own;
    float weights[8];
};

kernel void abl_textures(constant Material &m [[buffer(0)]],
                         constant uint &pick [[buffer(1)]],
                         device float4 *out [[buffer(2)]],
                         uint gid [[thread_position_in_grid]]) {
    array<texture2d<float>, 3> local = {m.base, m.detail, m.layers[1]};
    out[gid] = local[pick].read(uint2(gid & 1, 0));
}

kernel void abl_samplers(constant Material &m [[buffer(0)]],
                         constant uint &pick [[buffer(1)]],
                         device float4 *out [[buffer(2)]],
                         uint gid [[thread_position_in_grid]]) {
    array<sampler, 2> local = {m.first, m.second};
    out[gid] = m.base.sample(local[pick], float2(float(gid) * 0.5f, 0.5f), level(0.0f));
}

[[gnu::noinline]]
static float4 shade(thread const Surface &s, uint count) {
    float4 sum = s.base.sample(s.own, float2(0.25f), level(0.0f));
    for (uint i = 0; i < min(count, 8u); ++i) {
        sum += s.detail.sample(s.own, float2(float(i) * 0.5f, 0.5f), level(0.0f)) * s.weights[i];
    }
    return sum;
}

kernel void abl_struct(constant Material &m [[buffer(0)]],
                       constant uint &count [[buffer(1)]],
                       device float4 *out [[buffer(2)]],
                       uint gid [[thread_position_in_grid]]) {
    Surface s;
    s.base = m.base;
    s.detail = m.detail;
    s.own = m.first;
    for (uint i = 0; i < min(count, 8u); ++i) {
        s.weights[i] = float(i + gid);
    }
    out[gid] = shade(s, count);
}

kernel void abl_whole(constant Material &m [[buffer(0)]],
                      constant uint2 &picks [[buffer(1)]],
                      device float4 *out [[buffer(2)]],
                      uint gid [[thread_position_in_grid]]) {
    Material local = m;
    local.layers[picks.x & 1] = m.detail;
    out[gid] = local.layers[picks.y & 1].read(uint2(gid & 1, 0)) * local.tint;
}

kernel void abl_beside_bound(constant Material &m [[buffer(0)]],
                             constant uint &pick [[buffer(1)]],
                             device float4 *out [[buffer(2)]],
                             texture2d<float> plain [[texture(0)]],
                             uint gid [[thread_position_in_grid]]) {
    array<texture2d<float>, 3> local = {m.base, plain, m.detail};
    out[gid] = local[pick].read(uint2(gid & 1, 0));
}

kernel void abl_samplers_beside_bound(constant Material &m [[buffer(0)]],
                                      constant uint &pick [[buffer(1)]],
                                      device float4 *out [[buffer(2)]],
                                      texture2d<float> plain [[texture(0)]],
                                      sampler given [[sampler(0)]],
                                      uint gid [[thread_position_in_grid]]) {
    constexpr sampler stated(filter::nearest, address::repeat);
    array<sampler, 3> local = {m.first, given, stated};
    out[gid] = plain.sample(local[pick], float2(float(gid) * 0.5f, 0.5f), level(0.0f));
}

using op_t = uint(uint);

kernel void abl_table(device uint *out [[buffer(0)]],
                      visible_function_table<op_t> given [[buffer(1)]],
                      uint gid [[thread_position_in_grid]]) {
    visible_function_table<op_t> table = given;
    out[gid] = is_null_visible_function_table(table) ? 77u : table[gid % table.size()](gid);
}
