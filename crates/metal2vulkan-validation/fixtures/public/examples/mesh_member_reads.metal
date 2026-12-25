// Owned fixture: fragment functions that read the outputs of mesh functions whose own libraries
// hold no fragment function: `engine/mesh_gated`'s, whose vertex `tint` and primitive `weight`
// exist only where its constant holds, and `engine/mesh_amplified`'s, whose primitives name the
// view that drew them, and the slice and viewport they went to. Each returns whole numbers: the
// primitive's word, and the interpolated `uv` in sixteenths. Written for this repository; no
// third-party source. No translator sweep reads this directory. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct MemberVertex {
    float4 position [[position]];
    float2 uv;
    uint id [[flat]];
};

struct TintedVertex {
    float4 position [[position]];
    float2 uv;
    half4 tint;
    uint id [[flat]];
    float weight;
};

struct ViewVertex {
    float4 position [[position]];
    float2 uv;
    uint view [[flat]];
};

struct LayeredVertex {
    float4 position [[position]];
    float2 uv;
    uint view [[flat]];
    uint layer [[render_target_array_index]];
    uint viewport [[viewport_array_index]];
};

static uint sixteenths(float v) {
    return uint(round(v * 16.0));
}

fragment uint4 mesh_member_reads(MemberVertex in [[stage_in]]) {
    return uint4(in.id, sixteenths(in.uv.x), sixteenths(in.uv.y), 1);
}

fragment uint4 mesh_member_reads_tinted(TintedVertex in [[stage_in]]) {
    return uint4(in.id, sixteenths(in.uv.x), sixteenths(float(in.tint.w)), sixteenths(in.weight));
}

fragment uint4 mesh_member_reads_view(ViewVertex in [[stage_in]]) {
    return uint4(in.view, sixteenths(in.uv.x), sixteenths(in.uv.y), 1);
}

fragment uint4 mesh_member_reads_layer(LayeredVertex in [[stage_in]]) {
    return uint4(in.view, sixteenths(in.uv.x), in.layer, in.viewport);
}
