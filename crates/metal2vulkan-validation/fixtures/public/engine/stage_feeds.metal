// Owned fixture: what the stages of one draw leave in memory for the next, for the conformance cases
// `stage_frames`. A vertex function that returns nothing keeps a list of boxes' vertices, as a program
// that captures them does, and another draws the list; a fragment function counts what it is run for,
// a tile of the target each, before or behind the depth test, and the counts are drawn as bars; and
// one writes its colour a second time, mirrored, into a texture. Every number is an integer or a code
// of an 8-bit channel. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct StfBox {
    int2 at;
    int2 size;
    uint color;
    float depth;
};

struct StfPoint {
    float4 at;
    uint color;
    uint pad[3];
};

struct StfVertex {
    float4 position [[position]];
    float4 color [[flat]];
};

// The corner `vid` of a rectangle's six: its right ones and its lower ones.
static int2 stf_corner(uint vid) {
    return int2(vid == 1u || vid == 3u || vid == 4u ? 1 : 0,
                vid == 2u || vid == 4u || vid == 5u ? 1 : 0);
}

// Pixel `at` of a target of `size`, in clip space.
static float4 stf_place(int2 at, int2 size, float depth) {
    return float4(float(at.x) * 2.0 / float(size.x) - 1.0,
                  1.0 - float(at.y) * 2.0 / float(size.y), depth, 1.0);
}

// Vertex `vid` of box `iid`, moved by `look.xy` on a target of `look.zw`, into the list.
vertex void stf_capture(uint vid [[vertex_id]], uint iid [[instance_id]],
                        const device StfBox *boxes [[buffer(0)]], constant int4 &look [[buffer(1)]],
                        device StfPoint *points [[buffer(2)]]) {
    StfBox box = boxes[iid];
    device StfPoint &point = points[iid * 6u + vid];
    point.at = stf_place(box.at + look.xy + box.size * stf_corner(vid), look.zw, box.depth);
    point.color = box.color + iid;
}

vertex StfVertex stf_point(uint vid [[vertex_id]], const device StfPoint *points [[buffer(0)]]) {
    StfVertex out;
    out.position = points[vid].at;
    out.color = unpack_unorm4x8_to_float(points[vid].color);
    return out;
}

vertex StfVertex stf_box(uint vid [[vertex_id]], uint iid [[instance_id]],
                         const device StfBox *boxes [[buffer(0)]],
                         constant int4 &look [[buffer(1)]]) {
    StfBox box = boxes[iid];
    StfVertex out;
    out.position = stf_place(box.at + look.xy + box.size * stf_corner(vid), look.zw, box.depth);
    out.color = unpack_unorm4x8_to_float(box.color);
    return out;
}

fragment float4 stf_color(StfVertex in [[stage_in]]) {
    return in.color;
}

// Counts the fragment in its tile's word: tiles of `tiles.x` pixels each way, `tiles.y` in a row.
static void stf_add(float4 position, device atomic_uint *counts, uint2 tiles) {
    uint2 tile = uint2(position.xy) / tiles.x;
    atomic_fetch_add_explicit(&counts[tile.x + tile.y * tiles.y], 1u, memory_order_relaxed);
}

fragment float4 stf_count(StfVertex in [[stage_in]], device atomic_uint *counts [[buffer(0)]],
                          constant uint2 &tiles [[buffer(1)]]) {
    stf_add(in.position, counts, tiles);
    return in.color;
}

// The same, only where the depth test lets the fragment through.
[[early_fragment_tests]] fragment float4 stf_count_seen(StfVertex in [[stage_in]],
                                                        device atomic_uint *counts [[buffer(0)]],
                                                        constant uint2 &tiles [[buffer(1)]]) {
    stf_add(in.position, counts, tiles);
    return in.color;
}

// The bar of count `iid`: `look.x` pixels wide, a pixel high for each `look.y` counted, on the lower
// edge of a target of `look.zw`.
vertex StfVertex stf_bar(uint vid [[vertex_id]], uint iid [[instance_id]],
                         const device uint *counts [[buffer(0)]],
                         constant int4 &look [[buffer(1)]]) {
    int height = min(int(counts[iid]) / look.y, look.w);
    int2 at = int2(int(iid) * look.x, look.w - height);
    StfVertex out;
    out.position = stf_place(at + int2(look.x, height) * stf_corner(vid), look.zw, 0.0);
    out.color = unpack_unorm4x8_to_float(0xff000000u | ((iid + 1u) * 0x0a1307u & 0xffffffu));
    return out;
}

// Its colour, and the same into `into` as far from the right edge as the pixel is from the left.
fragment float4 stf_mirror(StfVertex in [[stage_in]],
                           texture2d<float, access::write> into [[texture(0)]]) {
    uint2 at = uint2(in.position.xy);
    into.write(in.color, uint2(into.get_width() - 1u - at.x, at.y));
    return in.color;
}
