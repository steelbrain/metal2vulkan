// Owned fixture: what a small game's or a picture editor's frame runs, for the conformance cases
// `scene_frames`. A strip of ground, leaves cut out by a discard, mist that asks the depth behind it,
// pieces a kernel sorts by their distance, the count of a picture's codes that a second kernel turns
// into a curve and a third applies, and a frame whose middle is drawn larger than its corners. Every
// number is an integer or a code of an 8-bit channel, so no answer rests on how a GPU rounds.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct SfdVertex {
    float4 position [[position]];
    float4 color [[flat]];
};

// The corner `vid` of a rectangle's six: its right ones and its lower ones.
static float2 sfd_corner(uint vid) {
    return float2(vid == 1u || vid == 3u || vid == 4u ? 1.0 : 0.0,
                  vid == 2u || vid == 4u || vid == 5u ? 1.0 : 0.0);
}

// Pixel `at` of a screen of `size`, in clip space at depth `z`.
static float4 sfd_place(float2 at, float2 size, float z) {
    return float4(at.x * 2.0 / size.x - 1.0, 1.0 - at.y * 2.0 / size.y, z, 1.0);
}

// The whole screen at a depth.
vertex SfdVertex sfd_whole(uint vid [[vertex_id]], constant float &z [[buffer(0)]],
                           constant uint &color [[buffer(1)]]) {
    SfdVertex out;
    out.position = float4(sfd_corner(vid) * 2.0 - 1.0, z, 1.0);
    out.color = unpack_unorm4x8_to_float(color);
    return out;
}

struct SfdPoint {
    float2 at;
    float depth;
    uint color;
};

// A point of a mesh, `by` pixels to the right.
vertex SfdVertex sfd_ground(uint vid [[vertex_id]], const device SfdPoint *points [[buffer(0)]],
                            constant float4 &screen [[buffer(1)]]) {
    SfdPoint point = points[vid];
    SfdVertex out;
    out.position = sfd_place(point.at + float2(screen.z, 0.0), screen.xy, point.depth);
    out.color = unpack_unorm4x8_to_float(point.color);
    return out;
}

fragment float4 sfd_color(SfdVertex in [[stage_in]]) {
    return in.color;
}

struct SfdPiece {
    int2 at;
    int2 size;
    uint color;
    uint far;  // how far away it lies, in sixty-fourths of the depth
};

vertex SfdVertex sfd_piece(uint vid [[vertex_id]], uint iid [[instance_id]],
                           const device SfdPiece *pieces [[buffer(0)]],
                           constant float4 &screen [[buffer(1)]]) {
    SfdPiece piece = pieces[iid];
    float2 at = float2(piece.at) + float2(piece.size) * sfd_corner(vid);
    SfdVertex out;
    out.position = sfd_place(at + float2(screen.z, 0.0), screen.xy, float(piece.far) / 64.0);
    out.color = unpack_unorm4x8_to_float(piece.color);
    return out;
}

// A leaf: the pixels whose row and column differ in their lowest bit, or whose row is a third.
fragment float4 sfd_leaf(SfdVertex in [[stage_in]]) {
    uint2 at = uint2(in.position.xy);
    if (((at.x ^ at.y) & 1u) == 0u && at.y % 3u != 0u) {
        discard_fragment();
    }
    return in.color;
}

// Mist: its colour where the scene behind it lies an eighth of the depth or more away, half of it
// where the scene is nearer than that, and nothing where the scene covers it.
fragment float4 sfd_mist(SfdVertex in [[stage_in]],
                         depth2d<float, access::read> scene [[texture(0)]]) {
    float behind = scene.read(uint2(in.position.xy)) - in.position.z;
    if (behind <= 0.0) {
        discard_fragment();
    }
    return behind >= 0.125 ? in.color : float4(0.0, 0.0, in.color.b, 1.0);
}

// One step of a sort of the pieces by their distance, the farthest first: thread `id` compares two
// that lie `step.y` apart, in the order its run of `step.x` pieces asks.
kernel void sfd_sort(device SfdPiece *pieces [[buffer(0)]], constant uint2 &step [[buffer(1)]],
                     uint id [[thread_position_in_grid]]) {
    uint low = (id & ~(step.y - 1u)) * 2u | (id & (step.y - 1u));
    uint high = low + step.y;
    SfdPiece a = pieces[low];
    SfdPiece b = pieces[high];
    bool first = (low & step.x) == 0u;
    if ((a.far < b.far) == first) {
        pieces[low] = b;
        pieces[high] = a;
    }
}

// Counts the picture's green codes.
kernel void sfd_count(texture2d<float, access::read> from [[texture(0)]],
                      device atomic_uint *counts [[buffer(0)]],
                      uint2 at [[thread_position_in_grid]]) {
    uint code = uint(round(from.read(at).g * 255.0));
    atomic_fetch_add_explicit(&counts[code], 1u, memory_order_relaxed);
}

// The code each code becomes: the share of the picture's texels at or below it. One thread.
kernel void sfd_curve(const device uint *counts [[buffer(0)]], device uint *curve [[buffer(1)]],
                      uint id [[thread_position_in_grid]]) {
    uint total = 0u;
    for (uint n = 0u; n < 256u; n++) {
        total += counts[n];
    }
    uint below = 0u;
    for (uint n = 0u; n < 256u; n++) {
        below += counts[n];
        curve[n] = total == 0u ? n : below * 255u / total;
    }
}

// The picture with each channel through the curve.
kernel void sfd_apply(texture2d<float, access::read> from [[texture(0)]],
                      texture2d<float, access::write> into [[texture(1)]],
                      const device uint *curve [[buffer(0)]],
                      uint2 at [[thread_position_in_grid]]) {
    uint3 code = uint3(round(from.read(at).rgb * 255.0));
    float3 to = float3(float(curve[code.r]), float(curve[code.g]), float(curve[code.b]));
    into.write(float4(to / 255.0, 1.0), at);
}

// The texel of `t` under the pixel.
fragment float4 sfd_read(SfdVertex in [[stage_in]], texture2d<float, access::read> t [[texture(0)]]) {
    return t.read(uint2(in.position.xy));
}

struct SfdPart {
    int2 at;     // its first pixel
    int2 size;   // in pixels
    int2 from;   // its first texel
    int2 texel;  // the pixels a texel of it takes each way
};

struct SfdPartVertex {
    float4 position [[position]];
    int2 at [[flat]];
    int2 from [[flat]];
    int2 texel [[flat]];
};

vertex SfdPartVertex sfd_part(uint vid [[vertex_id]], uint iid [[instance_id]],
                              const device SfdPart *parts [[buffer(0)]],
                              constant float4 &screen [[buffer(1)]]) {
    SfdPart part = parts[iid];
    SfdPartVertex out;
    out.position = sfd_place(float2(part.at) + float2(part.size) * sfd_corner(vid), screen.xy, 0.0);
    out.at = part.at;
    out.from = part.from;
    out.texel = part.texel;
    return out;
}

fragment float4 sfd_part_texel(SfdPartVertex in [[stage_in]],
                               texture2d<float, access::read> t [[texture(0)]]) {
    return t.read(uint2(in.from + (int2(in.position.xy) - in.at) / in.texel));
}
