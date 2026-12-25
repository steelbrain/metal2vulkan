// Owned fixture: pictures of a screen's size and the sum of each tile of one, for the conformance
// cases `screen_sized`. A GPU keeps a large target's colours, depths and samples packed, and clears
// one by a note beside it, where a small one is plain memory; so these draw as many boxes as a desktop
// has pieces over 1,440,000 pixels, each box's place, size, distance and colour made from its number,
// and a kernel folds what is left into a word a tile. Every number is an integer or a code of an 8-bit
// channel. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct ScdVertex {
    float4 position [[position]];
    float4 color [[flat]];
};

struct ScdLook {
    uint seed;   // which boxes
    uint first;  // the number of the first
    uint count;  // of all of them, which their distances share out
    uint turned; // 1 to draw the last first
    uint2 size;  // the target's
    uint2 most;  // the most a box takes each way
};

// The corner `vid` of a rectangle's six: its right ones and its lower ones.
static uint2 scd_corner(uint vid) {
    return uint2(vid == 1u || vid == 3u || vid == 4u ? 1u : 0u,
                 vid == 2u || vid == 4u || vid == 5u ? 1u : 0u);
}

static uint scd_mixed(uint n) {
    n ^= n >> 16u;
    n *= 0x7feb352du;
    n ^= n >> 15u;
    n *= 0x846ca68bu;
    return n ^ (n >> 16u);
}

vertex ScdVertex scd_box(uint vid [[vertex_id]], uint iid [[instance_id]],
                         constant ScdLook &look [[buffer(0)]]) {
    uint n = look.first + (look.turned != 0u ? look.count - 1u - iid : iid);
    uint a = scd_mixed(n * 4u + look.seed * 65536u);
    uint b = scd_mixed(n * 4u + 1u + look.seed * 65536u);
    uint c = scd_mixed(n * 4u + 2u + look.seed * 65536u);
    uint2 at = uint2(a & 0xffffu, a >> 16u) % look.size;
    uint2 sides = 1u + uint2(b & 0xffffu, b >> 16u) % look.most;
    float2 pixel = float2(min(at + sides * scd_corner(vid), look.size));
    ScdVertex out;
    // No two boxes of a look lie alike far.
    out.position = float4(pixel.x * 2.0 / float(look.size.x) - 1.0,
                          1.0 - pixel.y * 2.0 / float(look.size.y),
                          float((n * 37u) % 1024u + 1u) / 2048.0, 1.0);
    out.color = unpack_unorm4x8_to_float(c | 0xff000000u);
    return out;
}

fragment float4 scd_color(ScdVertex in [[stage_in]]) {
    return in.color;
}

// The whole target.
vertex float4 scd_whole(uint vid [[vertex_id]]) {
    return float4(float2(scd_corner(vid)) * 2.0 - 1.0, 0.0, 1.0);
}

// The texel of `t` under the pixel.
fragment float4 scd_read(float4 at [[position]], texture2d<float, access::read> t [[texture(0)]]) {
    return t.read(uint2(at.xy));
}

// Writes every other square of eight texels of `into`, a colour of its own each.
kernel void scd_stamp(texture2d<float, access::write> into [[texture(0)]],
                      constant uint &seed [[buffer(0)]], uint2 at [[thread_position_in_grid]]) {
    uint2 square = at / 8u;
    if (((square.x ^ square.y) & 1u) == 0u) {
        uint c = scd_mixed(square.x + square.y * 1024u + seed * 1048576u);
        into.write(unpack_unorm4x8_to_float(c | 0xff000000u), at);
    }
}

// Adds each texel's codes, times a word of its place in the tile, to the sum of its tile of `side`
// texels each way.
kernel void scd_sums(texture2d<float, access::read> from [[texture(0)]],
                     device atomic_uint *sums [[buffer(0)]], constant uint2 &tile [[buffer(1)]],
                     uint2 at [[thread_position_in_grid]]) {
    uint2 place = at % tile.x;
    uint word = pack_float_to_unorm4x8(from.read(at)) * (2u * (place.x + place.y * tile.x) + 1u);
    atomic_fetch_add_explicit(&sums[at.x / tile.x + at.y / tile.x * tile.y], word,
                              memory_order_relaxed);
}
