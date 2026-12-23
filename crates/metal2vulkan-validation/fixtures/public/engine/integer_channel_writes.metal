// Owned fixture (written for this repository): integers written past the range of a texture's
// channels, one texel per thread or fragment, buffer 0's element at its column: `uint4` and `int4`
// through `access::write` of a `texture2d` at a slot (`icw_uint`, `icw_int`), through the one an
// argument buffer (buffer 1) holds (`icw_held_uint`, `icw_held_int`), and as a fragment function's
// colour output (`icw_color_uint`, `icw_color_int`, under `icw_vertex`'s full-screen triangle). For
// channels of 8 or 16 bits Metal saturates a texture write (MSL 4.1, table 8.8). Loop-free.
#include <metal_stdlib>
using namespace metal;

kernel void icw_uint(texture2d<uint, access::write> t [[texture(0)]],
                     device const uint4 *values [[buffer(0)]],
                     uint2 gid [[thread_position_in_grid]])
{
    t.write(values[gid.x], gid);
}

kernel void icw_int(texture2d<int, access::write> t [[texture(0)]],
                    device const int4 *values [[buffer(0)]],
                    uint2 gid [[thread_position_in_grid]])
{
    t.write(values[gid.x], gid);
}

struct HeldUint {
    texture2d<uint, access::write> t;
};

kernel void icw_held_uint(constant HeldUint &held [[buffer(1)]],
                          device const uint4 *values [[buffer(0)]],
                          uint2 gid [[thread_position_in_grid]])
{
    held.t.write(values[gid.x], gid);
}

struct HeldInt {
    texture2d<int, access::write> t;
};

kernel void icw_held_int(constant HeldInt &held [[buffer(1)]],
                         device const int4 *values [[buffer(0)]],
                         uint2 gid [[thread_position_in_grid]])
{
    held.t.write(values[gid.x], gid);
}

vertex float4 icw_vertex(uint vid [[vertex_id]])
{
    float2 at = float2(float((vid << 1) & 2u), float(vid & 2u));
    return float4(at * 2.0 - 1.0, 0.0, 1.0);
}

fragment uint4 icw_color_uint(float4 position [[position]],
                              device const uint4 *values [[buffer(0)]])
{
    return values[uint(position.x)];
}

fragment int4 icw_color_int(float4 position [[position]],
                            device const int4 *values [[buffer(0)]])
{
    return values[uint(position.x)];
}
