// Owned fixture: pieces of pictures that a draw finds through a table in memory, for the conformance
// cases `table_frames`. The table holds sixteen textures' resource IDs, the address of a list of
// pieces and the target's size; each instance is a piece, and its fragments read the picture the
// piece names. One kernel deals the IDs of one table to another, as a program does whose GPU picks
// what a frame shows. Every number is an integer. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct TfdPiece {
    int2 at;      // its place on the target
    int2 size;
    int2 from;    // the picture's texel under the target's (0, 0)
    uint picture;
    uint pad;
};

struct TfdTable {
    array<texture2d<float, access::read>, 16> pictures [[id(0)]];
    const device TfdPiece *pieces [[id(16)]];
    int2 target [[id(17)]];
};

struct TfdVertex {
    float4 position [[position]];
    int2 from [[flat]];
    uint picture [[flat]];
};

vertex TfdVertex tfd_piece(uint vid [[vertex_id]], uint iid [[instance_id]],
                           const device TfdTable &table [[buffer(0)]]) {
    TfdPiece piece = table.pieces[iid];
    int2 corner = int2(vid == 1u || vid == 3u || vid == 4u ? 1 : 0,
                       vid == 2u || vid == 4u || vid == 5u ? 1 : 0);
    float2 at = float2(piece.at + piece.size * corner);
    TfdVertex out;
    out.position = float4(at.x * 2.0 / float(table.target.x) - 1.0,
                          1.0 - at.y * 2.0 / float(table.target.y), 0.0, 1.0);
    out.from = piece.from;
    out.picture = piece.picture;
    return out;
}

fragment float4 tfd_picture(TfdVertex in [[stage_in]],
                            const device TfdTable &table [[buffer(0)]]) {
    return table.pictures[in.picture].read(uint2(int2(in.position.xy) + in.from));
}

// Deals sixteen words of `from` to `into`: word `id` is the one `by` places on, stepping by the second.
kernel void tfd_deal(const device ulong *from [[buffer(0)]], device ulong *into [[buffer(1)]],
                     constant uint2 &by [[buffer(2)]], uint id [[thread_position_in_grid]]) {
    into[id] = from[(id * by.y + by.x) % 16u];
}
