// Owned fixture: argument buffers in an array, one `MTLBuffer` holding several, read at constant
// element indices past the first.
// - `ab_second_element`: the texture and the plain word of element 1.
// - `ab_second_and_picked`: element 2's texture and the texture of the element the thread picks,
//   reads of one member.
// - `ab_nested_second_element`: the texture and the sampler of element 1 of an array of argument
//   buffers that another argument buffer points to.
// Written for this repository; no third-party source.
// Loop-free.
#include <metal_stdlib>
using namespace metal;

struct Tile {
    texture2d<float> t;
    uchar4 tint;
};

struct Sampled {
    texture2d<float> t;
    sampler s;
};

struct Outer {
    constant Sampled *inner;
};

kernel void ab_second_element(constant Tile *tiles [[buffer(0)]], device float4 *out [[buffer(1)]],
                              uint gid [[thread_position_in_grid]]) {
    out[gid] = tiles[1].t.read(uint2(gid, 0)) + float4(tiles[1].tint);
}

kernel void ab_second_and_picked(constant Tile *tiles [[buffer(0)]],
                                 device float4 *out [[buffer(1)]],
                                 uint gid [[thread_position_in_grid]]) {
    out[gid] = tiles[2].t.read(uint2(gid, 0)) + tiles[gid].t.read(uint2(gid, 0));
}

kernel void ab_nested_second_element(constant Outer &outer [[buffer(0)]],
                                     device float4 *out [[buffer(1)]],
                                     uint gid [[thread_position_in_grid]]) {
    out[gid] = outer.inner[1].t.sample(outer.inner[1].s, float2(float(gid), 0.5f), level(0.0f));
}
