// Owned fixture: fragments that read what the target holds under them (`[[color(n)]]`), for the
// conformance cases `fold_frames`. One folds a box's word into the target's, so that another order of
// the boxes leaves another word; the same over the codes of an 8-bit colour; a renderer's planes, a
// colour, a height and a mark for each pixel, written by one function and lit from by another in the
// same pass; and what draws a target into another. Every number is an integer or a code of an 8-bit
// channel. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct FofBox {
    int2 at;
    int2 size;
    uint4 word;
};

struct FofVertex {
    float4 position [[position]];
    uint4 word [[flat]];
};

// Box `iid` of `boxes` on a target of `size` pixels.
vertex FofVertex fof_box(uint vid [[vertex_id]], uint iid [[instance_id]],
                         const device FofBox *boxes [[buffer(0)]],
                         constant int2 &size [[buffer(1)]]) {
    FofBox box = boxes[iid];
    int2 corner = int2(vid == 1u || vid == 3u || vid == 4u ? 1 : 0,
                       vid == 2u || vid == 4u || vid == 5u ? 1 : 0);
    float2 at = float2(box.at + box.size * corner);
    FofVertex out;
    out.position = float4(at.x * 2.0 / float(size.x) - 1.0,
                          1.0 - at.y * 2.0 / float(size.y), 0.0, 1.0);
    out.word = box.word;
    return out;
}

// Three times what lies under the box and its own word, so that the order of two boxes tells.
fragment uint4 fof_fold(FofVertex in [[stage_in]], uint4 under [[color(0)]]) {
    return (under * 3u + in.word) & 255u;
}

// The box's own word, over what lies there.
fragment uint4 fof_word(FofVertex in [[stage_in]]) {
    return in.word & 255u;
}

// The same fold of a colour's codes.
fragment float4 fof_fold_codes(FofVertex in [[stage_in]], float4 under [[color(0)]]) {
    uint4 codes = uint4(round(under * 255.0));
    return float4((codes * 3u + in.word) & 255u) / 255.0;
}

fragment float4 fof_codes(FofVertex in [[stage_in]]) {
    return float4(in.word & 255u) / 255.0;
}

struct FofPlanes {
    uint4 lit [[color(0)]];
    uint4 color [[color(1)]];
    uint height [[color(2)]];
};

// A box of the scene: its colour, its height, and nothing lit yet.
fragment FofPlanes fof_place(FofVertex in [[stage_in]]) {
    FofPlanes out;
    out.lit = uint4(0u);
    out.color = uint4(in.word.xyz & 255u, 255u);
    out.height = in.word.w;
    return out;
}

// A lamp of `word.xyz` over the pixels no higher than `word.w`: it adds a sixteenth of the product
// of its colour and the pixel's, and halves what is lit where the pixel is higher.
fragment uint4 fof_light(FofVertex in [[stage_in]], uint4 lit [[color(0)]],
                         uint4 color [[color(1)]], uint height [[color(2)]]) {
    uint3 more = (color.xyz * in.word.xyz) >> 4u;
    uint3 now = height <= in.word.w ? lit.xyz + more : lit.xyz >> 1u;
    return uint4(min(now, 255u), lit.w + 1u);
}

// The texel of `t` under the pixel.
fragment uint4 fof_read(float4 at [[position]], texture2d<uint, access::read> t [[texture(0)]]) {
    return t.read(uint2(at.xy));
}
