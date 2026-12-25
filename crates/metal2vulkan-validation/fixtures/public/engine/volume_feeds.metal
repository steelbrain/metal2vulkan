// Owned fixture: boxes drawn into the faces of a cube and the planes of a volume, and both laid out
// flat, for the conformance cases `volume_frames`. The cube is read by face and texel, and sampled
// along the direction of each texel's centre; the volume is read plane by plane, and a kernel moves
// it. Every number is an integer, a code of an 8-bit channel or a direction to a texel's centre, so
// no answer rests on how a GPU rounds. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct VfdBox {
    int2 at;
    int2 size;
    uint color;
    uint pad;
};

struct VfdVertex {
    float4 position [[position]];
    float4 color [[flat]];
};

// The corner `vid` of a rectangle's six: its right ones and its lower ones.
static int2 vfd_corner(uint vid) {
    return int2(vid == 1u || vid == 3u || vid == 4u ? 1 : 0,
                vid == 2u || vid == 4u || vid == 5u ? 1 : 0);
}

vertex VfdVertex vfd_box(uint vid [[vertex_id]], uint iid [[instance_id]],
                         const device VfdBox *boxes [[buffer(0)]],
                         constant int2 &target [[buffer(1)]]) {
    VfdBox box = boxes[iid];
    float2 at = float2(box.at + box.size * vfd_corner(vid));
    VfdVertex out;
    out.position = float4(at.x * 2.0 / float(target.x) - 1.0, 1.0 - at.y * 2.0 / float(target.y),
                          0.0, 1.0);
    out.color = unpack_unorm4x8_to_float(box.color);
    return out;
}

fragment float4 vfd_color(VfdVertex in [[stage_in]]) {
    return in.color;
}

// The whole target.
vertex float4 vfd_whole(uint vid [[vertex_id]]) {
    return float4(float2(vfd_corner(vid)) * 2.0 - 1.0, 0.0, 1.0);
}

// The six faces of level `at_level`, three across and two down.
fragment float4 vfd_faces(float4 at [[position]],
                          texturecube<float, access::read> cube [[texture(0)]],
                          constant uint &at_level [[buffer(0)]]) {
    uint side = cube.get_width(at_level);
    uint2 pixel = uint2(at.xy);
    return cube.read(pixel % side, pixel.x / side + pixel.y / side * 3u, at_level);
}

// The same, sampled along the direction from the cube's centre to each texel's.
fragment float4 vfd_around(float4 at [[position]], texturecube<float> cube [[texture(0)]],
                           constant uint &at_level [[buffer(0)]]) {
    constexpr sampler nearest(filter::nearest, mip_filter::nearest);
    uint side = cube.get_width(at_level);
    uint2 pixel = uint2(at.xy);
    float2 st = (float2(pixel % side) + 0.5) * 2.0 / float(side) - 1.0;
    uint face = pixel.x / side + pixel.y / side * 3u;
    float3 to = face == 0u   ? float3(1.0, -st.y, -st.x)
                : face == 1u ? float3(-1.0, -st.y, st.x)
                : face == 2u ? float3(st.x, 1.0, st.y)
                : face == 3u ? float3(st.x, -1.0, -st.y)
                : face == 4u ? float3(st.x, -st.y, 1.0)
                             : float3(-st.x, -st.y, -1.0);
    return cube.sample(nearest, to, level(float(at_level)));
}

// The planes of a volume, four across.
fragment float4 vfd_planes(float4 at [[position]],
                           texture3d<float, access::read> volume [[texture(0)]]) {
    uint side = volume.get_width();
    uint2 pixel = uint2(at.xy);
    return volume.read(uint3(pixel % side, pixel.x / side + pixel.y / side * 4u));
}

// Moves a volume by `by`, what leaves it on one side coming in on the other.
kernel void vfd_move(texture3d<float, access::read> from [[texture(0)]],
                     texture3d<float, access::write> into [[texture(1)]],
                     constant uint4 &by [[buffer(0)]], uint3 at [[thread_position_in_grid]]) {
    uint3 size = uint3(from.get_width(), from.get_height(), from.get_depth());
    into.write(from.read((at + by.xyz) % size), at);
}
