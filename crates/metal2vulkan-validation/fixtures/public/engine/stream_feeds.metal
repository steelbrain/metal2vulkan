// Owned fixture: pieces of pictures that arrive a level, a slice or a table's slot at a time, for the
// conformance cases `streamed_textures`. Each instance is a piece that shows a texel of its picture's
// level 0 every `scale` along each axis, so the derivatives ask for the level whose texels lie on the
// pixels; one function samples a texture, one finds the slice of an array through a table of pages,
// and one takes both the texture and the sampler from a table in memory. Every sample lies at a
// texel's centre, and the numbers are powers of two. Written for this repository; no third-party
// source.
#include <metal_stdlib>
using namespace metal;

struct SfdPiece {
    int2 at;      // its place on the target
    int2 size;
    int2 from;    // the picture's texel under the target's (0, 0), in texels of the piece's level
    uint scale;   // texels of level 0 from one pixel to the next
    uint slot;    // the page or the picture
};

struct SfdVertex {
    float4 position [[position]];
    int2 from [[flat]];
    uint scale [[flat]];
    uint slot [[flat]];
};

vertex SfdVertex sfd_piece(uint vid [[vertex_id]], uint iid [[instance_id]],
                           const device SfdPiece *pieces [[buffer(0)]],
                           constant int2 &target [[buffer(1)]]) {
    SfdPiece piece = pieces[iid];
    int2 corner = int2(vid == 1u || vid == 3u || vid == 4u ? 1 : 0,
                       vid == 2u || vid == 4u || vid == 5u ? 1 : 0);
    float2 at = float2(piece.at + piece.size * corner);
    SfdVertex out;
    out.position = float4(at.x * 2.0 / float(target.x) - 1.0, 1.0 - at.y * 2.0 / float(target.y),
                          0.0, 1.0);
    out.from = piece.from;
    out.scale = piece.scale;
    out.slot = piece.slot;
    return out;
}

// Where the pixel's centre lies in a picture of `size` texels.
static float2 sfd_where(SfdVertex in, float2 size) {
    return (in.position.xy + float2(in.from)) * float(in.scale) / size;
}

fragment float4 sfd_sample(SfdVertex in [[stage_in]], texture2d<float> t [[texture(0)]],
                           sampler s [[sampler(0)]]) {
    return t.sample(s, sfd_where(in, float2(t.get_width(), t.get_height())));
}

// The slice the table gives the piece's page, or the page's number in green where it gives none.
fragment float4 sfd_page(SfdVertex in [[stage_in]], texture2d_array<float> t [[texture(0)]],
                         sampler s [[sampler(0)]], const device uint *pages [[buffer(0)]]) {
    float2 at = sfd_where(in, float2(t.get_width(), t.get_height()));
    uint slice = pages[in.slot];
    float4 color = t.sample(s, at, min(slice, 31u));
    return slice > 31u ? float4(0.0, float(in.slot) / 255.0, 0.0, 1.0) : color;
}

struct SfdTable {
    array<texture2d<float>, 400> pictures [[id(0)]];
    array<sampler, 8> samplers [[id(400)]];
};

// The piece's picture through the sampler of the eighth its number falls in.
fragment float4 sfd_table(SfdVertex in [[stage_in]], const device SfdTable &table [[buffer(0)]]) {
    texture2d<float> t = table.pictures[in.slot];
    float2 at = sfd_where(in, float2(t.get_width(), t.get_height()));
    return t.sample(table.samplers[in.slot % 8u], at);
}
