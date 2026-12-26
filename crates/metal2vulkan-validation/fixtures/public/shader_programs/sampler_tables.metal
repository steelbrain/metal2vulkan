// Owned fixture: samplers the source states in tables, alone and beside numbers, of which the thread's
// place picks one: by one index or by two, through a reference, as a copy of the whole element, handed
// to a function, and from a table the function keeps itself. Written for this repository; no
// third-party source.
#include <metal_stdlib>
using namespace metal;

constant sampler st_grid[2][3] = {
    {sampler(filter::nearest), sampler(filter::linear), sampler(filter::nearest, address::repeat)},
    {sampler(filter::linear, address::repeat), sampler(filter::nearest, address::mirrored_repeat),
     sampler(filter::linear, address::mirrored_repeat)},
};

// A sampler and what its element's end pads.
struct Weighed {
    sampler taken;
    float weight;
};

constant Weighed st_weights[3] = {
    {sampler(filter::nearest), 1.0f},
    {sampler(filter::linear), 2.0f},
    {sampler(filter::linear, address::repeat), 4.0f},
};

// Padding ahead of the sampler, and an array of such in a structure.
struct Placed {
    float2 at;
    ushort2 scale;
    sampler taken;
    char bias;
};

struct Pair {
    Placed of[2];
    uchar last;
};

constant Pair st_pairs[2] = {
    {{{float2(0.1f, 0.2f), ushort2(1, 2), sampler(filter::linear), 3},
      {float2(1.4f, 0.3f), ushort2(3, 4), sampler(filter::nearest, address::repeat), -5}},
     7},
    {{{float2(0.6f, -0.7f), ushort2(5, 6), sampler(filter::linear, address::mirrored_repeat), 11},
      {float2(-0.9f, 0.4f), ushort2(7, 8), sampler(filter::nearest), 13}},
     17},
};

static float2 point(uint i) { return float2(i * 0.375f - 0.8f, 1.45f - i * 0.21f); }

static float4 through(texture2d<float> from, sampler taken, float2 at) {
    return from.sample(taken, at, level(0.0f));
}

kernel void st_two_indices(texture2d<float> from [[texture(0)]], device float4 *out [[buffer(0)]],
                           uint i [[thread_position_in_grid]]) {
    out[i] = from.sample(st_grid[i & 1][i % 3], point(i), level(0.0f));
}

kernel void st_handed_on(texture2d<float> from [[texture(0)]], device float4 *out [[buffer(0)]],
                         uint i [[thread_position_in_grid]]) {
    out[i] = through(from, st_grid[1][i % 3], point(i)) + 2.0f * through(from, st_grid[i & 1][2], point(i + 1));
}

kernel void st_weighed(texture2d<float> from [[texture(0)]], device float4 *out [[buffer(0)]],
                       uint i [[thread_position_in_grid]]) {
    out[i] = from.sample(st_weights[i % 3].taken, point(i), level(0.0f)) * st_weights[i % 3].weight;
}

kernel void st_referred(texture2d<float> from [[texture(0)]], device float4 *out [[buffer(0)]],
                        uint i [[thread_position_in_grid]]) {
    constant Placed &placed = st_pairs[(i >> 1) & 1].of[i & 1];
    out[i] = from.sample(placed.taken, placed.at, level(0.0f)) * placed.scale.y + placed.bias +
             st_pairs[i & 1].last;
}

kernel void st_copied(texture2d<float> from [[texture(0)]], device float4 *out [[buffer(0)]],
                      uint i [[thread_position_in_grid]]) {
    Placed placed = st_pairs[1].of[i & 1];
    Pair pair = st_pairs[i & 1];
    out[i] = from.sample(placed.taken, placed.at + pair.of[1].at, level(0.0f)) * placed.scale.x +
             pair.last + pair.of[0].bias;
}

kernel void st_kept(texture2d<float> from [[texture(0)]], device float4 *out [[buffer(0)]],
                    uint i [[thread_position_in_grid]]) {
    const Weighed kept[3] = {{sampler(filter::linear), 1.0f},
                             {sampler(filter::nearest, address::repeat), 3.0f},
                             {sampler(filter::nearest), 9.0f}};
    Weighed weighed = kept[i % 3];
    out[i] = from.sample(weighed.taken, point(i), level(0.0f)) * weighed.weight;
}
