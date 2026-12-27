// Owned fixture: textures of an argument buffer written and read at every level, by a level the run
// finds and by a constant one, by kernels and by a fragment function. No write leaves its level and no
// level is past the texture's last. Read by the conformance suite's `handle_levels` family. Written for
// this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// A number of its own for each texel of each level and slice, below 2^24.
static uint numbered(uint3 at, uint level) {
    return 1 + at.x + (at.y << 6) + (at.z << 12) + (level << 18);
}

static uint3 extent(uint3 size, uint level) {
    return max(size >> level, 1u);
}

struct Many {
    texture2d<uint, access::write> flat;
    array<texture2d<uint, access::write>, 4> each;
    texture2d_array<uint, access::write> layers;
    texture3d<uint, access::write> volume;
    texturecube<uint, access::write> box;
    texture2d<half, access::write> colours;
};

// `grid` holds the first level's extent and, in w, the levels: a thread each texel of the largest.
#define ALL constant Many &many [[buffer(0)]], constant uint4 &grid [[buffer(1)]], uint3 at [[thread_position_in_grid]]

kernel void hl_flat(ALL) {
    uint level = at.z;
    if (level < grid.w && all(at.xy < extent(grid.xyz, level).xy))
        many.flat.write(uint4(numbered(uint3(at.xy, 0), level)), at.xy, level);
}

kernel void hl_flat_third(ALL) {
    if (all(at.xy < extent(grid.xyz, 2).xy))
        many.flat.write(uint4(numbered(uint3(at.xy, 7), 2)), at.xy, 2);
}

// The texture and its level both of the run: textures of 1, 2, 3 and 4 levels.
kernel void hl_each(ALL) {
    uint which = at.z & 3, level = at.z >> 2;
    if (level <= which && all(at.xy < extent(grid.xyz, level).xy))
        many.each[which].write(uint4(numbered(uint3(at.xy, which), level)), at.xy, level);
}

kernel void hl_layers(ALL) {
    uint layer = at.z % 3, level = at.z / 3;
    if (level < grid.w && all(at.xy < extent(grid.xyz, level).xy))
        many.layers.write(uint4(numbered(uint3(at.xy, layer), level)), at.xy, layer, level);
}

kernel void hl_volume(ALL) {
    uint plane = at.z % grid.z, level = at.z / grid.z;
    uint3 to = uint3(at.xy, plane);
    if (level < grid.w && all(to < extent(grid.xyz, level)))
        many.volume.write(uint4(numbered(to, level)), to, level);
}

kernel void hl_box(ALL) {
    uint face = at.z % 6, level = at.z / 6;
    if (level < grid.w && all(at.xy < extent(grid.xyz, level).xy))
        many.box.write(uint4(numbered(uint3(at.xy, face), level)), at.xy, face, level);
}

kernel void hl_colours(ALL) {
    uint level = at.z;
    if (level < grid.w && all(at.xy < extent(grid.xyz, level).xy))
        many.colours.write(half4(at.x & 1, at.y & 1, level & 1, 1), at.xy, level);
}

struct Chain {
    texture2d<uint, access::read_write> kept;
    texture2d<uint, access::read> seen;
};

// `step` is the level written: a sum of the four texels under each.
#define STEP constant Chain &chain [[buffer(0)]], constant uint &step [[buffer(1)]], uint2 at [[thread_position_in_grid]]

kernel void hl_halved(STEP) {
    uint sum = 0;
    for (uint k = 0; k < 4; k++)
        sum += chain.kept.read(2 * at + uint2(k & 1, k >> 1), step - 1).x;
    chain.kept.write(uint4(sum), at, step);
}

kernel void hl_halved_seen(STEP) {
    uint sum = 0;
    for (uint k = 0; k < 4; k++)
        sum += chain.seen.read(2 * at + uint2(k & 1, k >> 1), step - 1).x;
    chain.kept.write(uint4(sum), at, step);
}

struct Covered {
    float4 at [[position]];
};

vertex Covered hl_cover(uint i [[vertex_id]]) {
    return {float4(i & 1 ? 3 : -1, i & 2 ? 3 : -1, 0, 1)};
}

fragment uint4 hl_numbers(Covered in [[stage_in]]) {
    return uint4(numbered(uint3(uint2(in.at.xy), 9), 1));
}

fragment uint4 hl_halved_drawn(Covered in [[stage_in]], constant Chain &chain [[buffer(0)]],
                               constant uint &step [[buffer(1)]]) {
    uint2 at = uint2(in.at.xy);
    uint sum = 0;
    for (uint k = 0; k < 4; k++)
        sum += chain.seen.read(2 * at + uint2(k & 1, k >> 1), step - 1).x;
    chain.kept.write(uint4(sum), at, step);
    return uint4(0);
}
