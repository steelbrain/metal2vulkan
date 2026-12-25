// Owned fixture: what a program that lets kernels feed its draws hands from one to the other, for the
// conformance cases `gpu_frames` and `drawn_shapes`. Motes a kernel moves and a draw shows an
// instance each, boxes a kernel keeps for an indirect draw, a picture's levels made smaller and larger
// again, a cube of colours a kernel fills and a fragment looks colours up in, a window drawn a row
// at a time at a place of the row's own, and a letter's coverage of each channel of a pixel. Every
// number is an integer or a code of an 8-bit channel, so no answer rests on how a GPU rounds.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct FfdMote {
    int2 at;
    int2 by;
    uint color;
    uint pad;
};

// Moves each mote by its step, and turns the step where the mote would leave a screen of `size`
// pixels, two of which a mote takes each way.
kernel void ffd_move(const device FfdMote *from [[buffer(0)]], device FfdMote *into [[buffer(1)]],
                     constant int2 &size [[buffer(2)]], uint id [[thread_position_in_grid]]) {
    FfdMote mote = from[id];
    int2 to = mote.at + mote.by;
    bool2 past = (to < 0) | (to > size - 2);
    mote.by = select(mote.by, -mote.by, past);
    mote.at += mote.by;
    into[id] = mote;
}

struct FfdVertex {
    float4 position [[position]];
    float4 color [[flat]];
};

// The corner `vid` of a rectangle's six: its right ones and its lower ones.
static float2 ffd_corner(uint vid) {
    return float2(vid == 1u || vid == 3u || vid == 4u ? 1.0 : 0.0,
                  vid == 2u || vid == 4u || vid == 5u ? 1.0 : 0.0);
}

// Pixel `at` of a screen of `size`, in clip space.
static float4 ffd_place(float2 at, float2 size) {
    return float4(at.x * 2.0 / size.x - 1.0, 1.0 - at.y * 2.0 / size.y, 0.0, 1.0);
}

// The whole screen.
vertex float4 ffd_whole(uint vid [[vertex_id]]) {
    return float4(ffd_corner(vid) * 2.0 - 1.0, 0.0, 1.0);
}

vertex FfdVertex ffd_mote(uint vid [[vertex_id]], uint iid [[instance_id]],
                          const device FfdMote *motes [[buffer(0)]],
                          constant int2 &size [[buffer(1)]]) {
    FfdVertex out;
    out.position = ffd_place(float2(motes[iid].at) + 2.0 * ffd_corner(vid), float2(size));
    out.color = unpack_unorm4x8_to_float(motes[iid].color);
    return out;
}

fragment float4 ffd_color(FfdVertex in [[stage_in]]) {
    return in.color;
}

struct FfdBox {
    int2 at;
    int2 size;
    uint color;
    uint pad;
};

// Adds each box that meets the window `view` (its left, top, right and bottom) to the list `kept`
// and to the instances of the indirect draw `arguments`, in the order the threads come.
kernel void ffd_keep(const device FfdBox *boxes [[buffer(0)]], device uint *kept [[buffer(1)]],
                     device atomic_uint *arguments [[buffer(2)]], constant int4 &view [[buffer(3)]],
                     uint id [[thread_position_in_grid]]) {
    FfdBox box = boxes[id];
    if (all(box.at < view.zw) && all(box.at + box.size > view.xy)) {
        kept[atomic_fetch_add_explicit(&arguments[1], 1u, memory_order_relaxed)] = id;
    }
}

// The box `kept` names for the instance, moved by the window's place.
vertex FfdVertex ffd_box(uint vid [[vertex_id]], uint iid [[instance_id]],
                         const device FfdBox *boxes [[buffer(0)]],
                         const device uint *kept [[buffer(1)]],
                         constant int4 &view [[buffer(2)]]) {
    FfdBox box = boxes[kept[iid]];
    FfdVertex out;
    float2 at = float2(box.at - view.xy) + float2(box.size) * ffd_corner(vid);
    out.position = ffd_place(at, float2(view.zw - view.xy));
    out.color = unpack_unorm4x8_to_float(box.color);
    return out;
}

// Each texel of `into`: a quarter of the sum of the four of `from` it covers.
kernel void ffd_smaller(texture2d<uint, access::read> from [[texture(0)]],
                        texture2d<uint, access::write> into [[texture(1)]],
                        uint2 at [[thread_position_in_grid]]) {
    uint4 sum = from.read(2u * at) + from.read(2u * at + uint2(1u, 0u)) +
                from.read(2u * at + uint2(0u, 1u)) + from.read(2u * at + uint2(1u, 1u));
    into.write(sum >> 2u, at);
}

// Each texel of `into`: half the sum of the one of `fine` there and the one of `coarse` over it.
kernel void ffd_larger(texture2d<uint, access::read> coarse [[texture(0)]],
                       texture2d<uint, access::read> fine [[texture(1)]],
                       texture2d<uint, access::write> into [[texture(2)]],
                       uint2 at [[thread_position_in_grid]]) {
    into.write((coarse.read(at / 2u) + fine.read(at)) >> 1u, at);
}

// The texel of `t` under the pixel, its integers the codes of an 8-bit colour.
fragment float4 ffd_codes(float4 at [[position]], texture2d<uint, access::read> t [[texture(0)]]) {
    return float4(t.read(uint2(at.xy))) / 255.0;
}

// Fills a cube of colours: the entry of (r, g, b) holds them turned by `turn` places, and their
// complements where `turn` is 3 or more.
kernel void ffd_fill_cube(texture3d<float, access::write> cube [[texture(0)]],
                          constant uint &turn [[buffer(0)]], uint3 at [[thread_position_in_grid]]) {
    uint last = cube.get_width() - 1u;
    uint3 from = turn >= 3u ? last - at : at;
    uint3 turned = turn % 3u == 0u ? from : turn % 3u == 1u ? from.yzx : from.zxy;
    cube.write(float4(float3(turned) / float(last), 1.0), at);
}

// The entry of the cube at the colour of `t` under the pixel.
fragment float4 ffd_look_up(float4 at [[position]], texture2d<float, access::read> t [[texture(0)]],
                            texture3d<float, access::read> cube [[texture(1)]]) {
    float3 color = t.read(uint2(at.xy)).rgb;
    return cube.read(uint3(round(color * float(cube.get_width() - 1u))));
}

struct FfdRow {
    float4 position [[position]];
    int2 from [[flat]];
};

// The row `iid` of a window `extent.x` texels wide on a screen of `extent.zw` pixels, its first texel
// at the pixel `rows[iid]`.
vertex FfdRow ffd_row(uint vid [[vertex_id]], uint iid [[instance_id]],
                      const device int2 *rows [[buffer(0)]], constant int4 &extent [[buffer(1)]]) {
    FfdRow out;
    out.position = ffd_place(float2(rows[iid]) + float2(float(extent.x), 1.0) * ffd_corner(vid),
                             float2(extent.zw));
    out.from = int2(0, int(iid)) - rows[iid];
    return out;
}

// The texel of the window's row that lies at the pixel.
fragment float4 ffd_row_texel(FfdRow in [[stage_in]], texture2d<float, access::read> t [[texture(0)]]) {
    return t.read(uint2(int2(in.position.xy) + in.from));
}

struct FfdInk {
    float4 ink [[color(0), index(0)]];
    float4 cover [[color(0), index(1)]];
};

struct FfdLetter {
    float4 position [[position]];
    int2 from [[flat]];
    float4 color [[flat]];
};

struct FfdPlaced {
    int2 at;    // the letter's first pixel
    int2 from;  // its first texel in the atlas
    int2 size;
    uint color;
    uint pad;
};

vertex FfdLetter ffd_letter(uint vid [[vertex_id]], uint iid [[instance_id]],
                            const device FfdPlaced *letters [[buffer(0)]],
                            constant int2 &size [[buffer(1)]]) {
    FfdPlaced letter = letters[iid];
    FfdLetter out;
    out.position = ffd_place(float2(letter.at) + float2(letter.size) * ffd_corner(vid), float2(size));
    out.from = letter.from - letter.at;
    out.color = unpack_unorm4x8_to_float(letter.color);
    return out;
}

// A letter's colour beside how much of each channel it covers, which the blend takes for the
// second source.
fragment FfdInk ffd_ink(FfdLetter in [[stage_in]], texture2d<float, access::read> atlas [[texture(0)]]) {
    float4 cover = atlas.read(uint2(int2(in.position.xy) + in.from));
    FfdInk out;
    out.ink = in.color;
    out.cover = float4(cover.rgb, max(max(cover.r, cover.g), cover.b));
    return out;
}
