#include <metal_stdlib>
using namespace metal;

constant bool gate [[function_constant(0)]];
constant bool shut = !gate;

static float4 corner(uint n) { return float4(n == 1 ? 3.0 : -1.0, n == 2 ? 3.0 : -1.0, 0.5, 1.0); }

struct Spread {
    float4 position [[position, invariant]];
    float4 tint;
    float4 linear_tint [[center_no_perspective]];
    float clip [[clip_distance]];
};
vertex Spread clipped_vertex(uint n [[vertex_id]]) {
    Spread spread;
    spread.position = corner(n);
    spread.tint = float4(0.5, 0.25, 0.75, 1.0);
    spread.linear_tint = float4(0.125);
    spread.clip = 1.0 - 2.0 * spread.position.x;
    return spread;
}
struct Tinted { float4 position [[position]]; float4 tint; };
fragment float4 tinted(Tinted in [[stage_in]]) { return in.tint; }

struct Arrayed {
    float4 position [[position]];
    float4 tint;
    float clips [[clip_distance, function_constant(gate)]] [2];
};
vertex Arrayed clipped_by_two(uint n [[vertex_id]]) {
    Arrayed arrayed;
    arrayed.position = corner(n);
    arrayed.tint = float4(0.75, 0.25, 0.5, 1.0);
    if (gate) {
        arrayed.clips[0] = 1.0 - 2.0 * arrayed.position.x;
        arrayed.clips[1] = 1.0 - 2.0 * arrayed.position.y;
    }
    return arrayed;
}

struct Depths { float4 color [[color(0)]]; float depth [[depth(less), function_constant(gate)]]; };
fragment Depths lessened(Tinted in [[stage_in]]) {
    Depths depths;
    depths.color = in.tint;
    if (gate) { depths.depth = 0.25; }
    return depths;
}

// Ordered writes and colours, behind the constant.
struct Ordered {
    float4 one [[color(0), raster_order_group(0)]];
    float4 two [[color(1), raster_order_group(1), function_constant(gate)]];
};
fragment Ordered ordered(Tinted in [[stage_in]],
                         float4 held [[color(1), raster_order_group(1), function_constant(gate)]],
                         texture2d<float, access::write> written [[texture(0), raster_order_group(0)]],
                         uint lane [[thread_index_in_quadgroup]]) {
    Ordered out;
    out.one = in.tint;
    if (gate) { out.two = held + 0.25; }
    written.write(in.tint, uint2(in.position.xy));
    return out;
}

struct Views {
    float4 position [[position, invariant, shared]];
    float4 tint [[shared]];
    float4 own_tint;
    float4 gated_tint [[shared, function_constant(gate)]];
    float size [[point_size, shared]];
    float clip [[clip_distance, shared, function_constant(gate)]];
    uint slice [[render_target_array_index, shared, function_constant(shut)]];
    uint viewport_index [[viewport_array_index, shared, function_constant(shut)]];
};
// Outputs shared by the views of one amplified draw.
vertex Views shared_vertex(uint n [[vertex_id]], ushort view [[amplification_id, function_constant(gate)]]) {
    Views views;
    views.position = corner(n);
    views.tint = float4(0.25);
    views.own_tint = float4(0.125);
    views.size = 1.0;
    if (gate) { views.own_tint = float4(0.25 * (view + 1)); views.gated_tint = float4(0.5); views.clip = 1.0; }
    else { views.slice = 0; views.viewport_index = 0; }
    return views;
}
struct Viewed { float4 position [[position]]; float4 tint; float4 own_tint; float4 gated_tint [[function_constant(gate)]]; };
fragment float4 viewed(Viewed in [[stage_in]]) { return in.tint + in.own_tint + (gate ? in.gated_tint : float4(0)); }

struct Clipped { float4 position [[position]]; float4 tint; float clips [[clip_distance, shared]]; };
vertex Clipped shared_clip(uint n [[vertex_id]], ushort view [[amplification_id]]) {
    Clipped clipped;
    clipped.position = corner(n);
    clipped.tint = float4(0.25 * (view + 1));
    clipped.clips = 1.0 - 2.0 * clipped.position.x;
    return clipped;
}
