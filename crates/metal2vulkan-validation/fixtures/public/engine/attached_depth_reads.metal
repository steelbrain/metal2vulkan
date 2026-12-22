// Owned fixture: a draw that reads, through a texture, the depth or the stencil its own pass
// attaches.
//
//  * adr_vertex: one triangle over the whole target at the depth buffer 0 holds.
//  * adr_solid: (1, 2, 3, 4), for the draws that only write the attachment.
//  * adr_depth: the depth at the fragment's own pixel, as (depth, 5, 6, 7).
//  * adr_stencil: the stencil there, as (stencil, 5, 6, 7).
//  * adr_depth_vertex, adr_flat: the vertex function reads the depth at pixel `at` (buffer 1) and
//    the fragment function returns it as (depth, 5, 6, 7).
//
// Loop-free.
#include <metal_stdlib>
using namespace metal;

static float2 corner(uint vertex_id) {
    return float2((vertex_id << 1) & 2, vertex_id & 2) * 2.0 - 1.0;
}

vertex float4 adr_vertex(uint vertex_id [[vertex_id]], constant float &depth [[buffer(0)]]) {
    return float4(corner(vertex_id), depth, 1.0);
}

fragment float4 adr_solid() {
    return float4(1.0, 2.0, 3.0, 4.0);
}

fragment float4 adr_depth(float4 position [[position]],
                          depth2d<float, access::read> attached [[texture(0)]]) {
    return float4(attached.read(uint2(position.xy)), 5.0, 6.0, 7.0);
}

fragment float4 adr_stencil(float4 position [[position]],
                            texture2d<uint, access::read> attached [[texture(0)]]) {
    return float4(float(attached.read(uint2(position.xy)).r), 5.0, 6.0, 7.0);
}

struct Flat {
    float4 position [[position]];
    float read [[flat]];
};

vertex Flat adr_depth_vertex(uint vertex_id [[vertex_id]],
                             constant float &depth [[buffer(0)]],
                             constant uint2 &at [[buffer(1)]],
                             depth2d<float, access::read> attached [[texture(0)]]) {
    return {float4(corner(vertex_id), depth, 1.0), attached.read(at)};
}

fragment float4 adr_flat(Flat in [[stage_in]]) {
    return float4(in.read, 5.0, 6.0, 7.0);
}
