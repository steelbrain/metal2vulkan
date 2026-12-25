// Owned fixture: what a program that runs another graphics interface's calls on Metal gives the GPU to
// do in their place, for the conformance cases `translated_frames`: a picture of three bytes a texel
// unpacked into a texture, a fan's or a loop's indices written out as a list's, a query's words of
// several passes added into the count of a draw, and rectangles that clear a part of a target. Every
// number is an integer or a code of an 8-bit channel. Written for this repository; no third-party
// source.
#include <metal_stdlib>
using namespace metal;

struct TrfRows {
    uint first;   // the byte the picture begins at
    uint pitch;   // from one row to the next
    uint2 origin; // of the picture in the texture
};

// Texel `at` of the picture, of three bytes from any address, opaque.
kernel void trf_unpack(const device uchar *bytes [[buffer(0)]], constant TrfRows &rows [[buffer(1)]],
                       texture2d<float, access::write> into [[texture(0)]],
                       uint2 at [[thread_position_in_grid]]) {
    const device uchar *texel = bytes + rows.first + at.y * rows.pitch + at.x * 3u;
    into.write(float4(float3(texel[0], texel[1], texel[2]) / 255.0, 1.0), at + rows.origin);
}

// The three indices of triangle `id` of a run of fans of four corners each, from the 16-bit indices
// of the fans. The fan's first corner stays the triangle's first.
kernel void trf_fan(const device ushort *fans [[buffer(0)]], device uint *list [[buffer(1)]],
                    uint id [[thread_position_in_grid]]) {
    const device ushort *fan = fans + (id / 2u) * 4u;
    list[id * 3u] = fan[0];
    list[id * 3u + 1u] = fan[1u + id % 2u];
    list[id * 3u + 2u] = fan[2u + id % 2u];
}

// The instances of draw `id`: `most` where any of the query's `passes` words, `draws` apart, is not 0.
kernel void trf_count(const device ulong *words [[buffer(0)]], device uint *arguments [[buffer(1)]],
                      constant uint3 &shape [[buffer(2)]], uint id [[thread_position_in_grid]]) {
    ulong seen = 0;
    for (uint pass = 0u; pass < min(shape.x, 4u); pass++) {
        seen |= words[pass * shape.y + id];
    }
    arguments[id * 4u] = 6u;
    arguments[id * 4u + 1u] = seen != 0 ? shape.z : 0u;
    arguments[id * 4u + 2u] = 0u;
    arguments[id * 4u + 3u] = id;
}

struct TrfCorner {
    int2 at;
    uint color;
    float depth;
};

struct TrfVertex {
    float4 position [[position]];
    float4 color [[flat]];
    int2 from [[flat]];
};

static float4 trf_place(int2 at, constant int2 &size, float depth) {
    return float4(float(at.x) * 2.0 / float(size.x) - 1.0,
                  1.0 - float(at.y) * 2.0 / float(size.y), depth, 1.0);
}

vertex TrfVertex trf_corner(uint vid [[vertex_id]], const device TrfCorner *corners [[buffer(0)]],
                            constant int2 &size [[buffer(1)]]) {
    TrfCorner corner = corners[vid];
    TrfVertex out;
    out.position = trf_place(corner.at, size, corner.depth);
    out.color = unpack_unorm4x8_to_float(corner.color);
    out.from = int2(0);
    return out;
}

struct TrfBox {
    int2 at;
    int2 size;
    uint color;
    float depth;
    int2 from;    // the picture's texel under the target's (0, 0)
};

vertex TrfVertex trf_box(uint vid [[vertex_id]], uint iid [[instance_id]],
                         const device TrfBox *boxes [[buffer(0)]],
                         constant int2 &size [[buffer(1)]]) {
    TrfBox box = boxes[iid];
    int2 past = int2(vid == 1u || vid == 3u || vid == 4u ? 1 : 0,
                     vid == 2u || vid == 4u || vid == 5u ? 1 : 0);
    TrfVertex out;
    out.position = trf_place(box.at + box.size * past, size, box.depth);
    out.color = unpack_unorm4x8_to_float(box.color);
    out.from = box.from;
    return out;
}

fragment float4 trf_color(TrfVertex in [[stage_in]]) {
    return in.color;
}

// The picture's texel under the pixel.
fragment float4 trf_texel(TrfVertex in [[stage_in]], texture2d<float, access::read> t [[texture(0)]]) {
    return t.read(uint2(int2(in.position.xy) + in.from));
}
