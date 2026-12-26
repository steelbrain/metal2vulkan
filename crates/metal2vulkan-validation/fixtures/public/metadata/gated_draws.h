#include <metal_stdlib>
using namespace metal;
#if __METAL_VERSION__ >= 310
#include <metal_visible_function_table>
#endif

constant bool gate [[function_constant(0)]];
constant bool shut = !gate;

struct Outer { float4 row; uint tail[4]; };
struct Held {
    constant Outer *outer [[id(0)]];
    texture2d<float> picture [[id(1)]];
};

struct Fetched {
    float4 first [[attribute(0), function_constant(gate)]];
    float4 second [[attribute(1), function_constant(gate)]];
    float4 third [[attribute(2)]];
};

struct Placed {
    float4 position [[position]];
    float4 smooth_tint;
    float4 gated_tint [[function_constant(gate)]];
    float4 flat_tint [[flat, function_constant(gate)]];
    float4 centroid_tint [[centroid_perspective, function_constant(gate)]];
    float4 linear_tint [[center_no_perspective, function_constant(gate)]];
    float4 unread_tint [[function_constant(gate)]];
    float4 unread_flat [[flat, function_constant(gate)]];
    float4 unread_centroid [[centroid_perspective, function_constant(gate)]];
    float4 unread_linear [[center_no_perspective, function_constant(gate)]];
    float clip [[clip_distance, function_constant(gate)]];
    uint slice [[render_target_array_index, function_constant(gate)]];
    uint viewport_index [[viewport_array_index, function_constant(shut)]];
};

static float4 corner(uint vertex_index) {
    return float4(vertex_index == 1 ? 3.0 : -1.0, vertex_index == 2 ? 3.0 : -1.0, 0.5, 1.0);
}

vertex Placed gated_vertex(uint vertex_index [[vertex_id]],
                           Fetched fetched [[stage_in]],
                           uint instance [[instance_id, function_constant(gate)]],
                           uint first_vertex [[base_vertex, function_constant(gate)]],
                           uint first_instance [[base_instance, function_constant(gate)]],
                           constant Outer &one_struct [[buffer(1), function_constant(gate)]],
                           constant Outer *structs [[buffer(2), function_constant(gate)]],
                           constant uint &one_word [[buffer(3), function_constant(gate)]],
                           constant uint *words [[buffer(4), function_constant(gate)]],
                           const device Outer *reads [[buffer(5), function_constant(gate)]],
                           const device uint *read_words [[buffer(6), function_constant(gate)]],
                           constant Held &held [[buffer(7), function_constant(gate)]],
                           constant Held *several_held [[buffer(8), function_constant(gate)]],
                           constant void *bytes [[buffer(9), function_constant(gate)]],
                           texture2d<float> sampled [[texture(0), function_constant(gate)]],
                           sampler near [[sampler(0), function_constant(gate)]],
                           constant Outer &unused_struct [[buffer(10), function_constant(gate)]],
                           constant Outer *unused_structs [[buffer(11), function_constant(gate)]],
                           constant uint *unused_words [[buffer(12), function_constant(gate)]],
                           const device Outer *unused_reads [[buffer(13), function_constant(gate)]],
                           const device uint *unused_read_words [[buffer(14), function_constant(gate)]],
                           constant Held &unused_held [[buffer(15), function_constant(gate)]]) {
    Placed placed;
    placed.position = corner(vertex_index);
    placed.smooth_tint = fetched.third;
    if (gate) {
        uint n = first_vertex + first_instance;
        placed.gated_tint = fetched.first + one_struct.row;
        placed.flat_tint = structs[1].row + float4(one_word, words[n + 1], 0, 0) / 256.0;
        placed.centroid_tint = reads[1].row + float4(read_words[n + 1], 0, 0, 0) / 256.0;
        placed.linear_tint = held.outer->row + several_held[0].picture.read(uint2(0));
        placed.unread_tint = sampled.sample(near, float2(0.5), level(0.0));
        placed.unread_flat = float4(((constant uint *)bytes)[0]);
        placed.unread_centroid = float4(0);
        placed.unread_linear = float4(0);
        placed.clip = 1.0;
        placed.slice = instance;
    } else {
        placed.viewport_index = 0;
    }
    return placed;
}

struct Seen {
    float4 position [[position]];
    float4 smooth_tint;
    float4 gated_tint [[function_constant(gate)]];
    float4 flat_tint [[flat, function_constant(gate)]];
    float4 centroid_tint [[centroid_perspective, function_constant(gate)]];
    float4 linear_tint [[center_no_perspective, function_constant(gate)]];
    float4 unread_tint [[function_constant(gate)]];
    float4 unread_flat [[flat, function_constant(gate)]];
    float4 unread_centroid [[centroid_perspective, function_constant(gate)]];
    float4 unread_linear [[center_no_perspective, function_constant(gate)]];
};

struct Shaded {
    float4 color [[color(0)]];
    float4 second [[color(1), function_constant(gate)]];
    float depth [[depth(any), function_constant(shut)]];
};

fragment Shaded gated_fragment(Seen seen [[stage_in]],
                               bool front [[front_facing, function_constant(gate)]],
                               uint primitive [[primitive_id, function_constant(gate)]],
                               uint covered [[sample_mask, function_constant(gate)]],
                               uint slice [[render_target_array_index, function_constant(gate)]],
                               uint viewport_index [[viewport_array_index, function_constant(gate)]],
                               uint quad_lane [[thread_index_in_quadgroup, function_constant(gate)]],
                               constant Outer &one_struct [[buffer(1), function_constant(gate)]],
                               constant Outer *structs [[buffer(2), function_constant(gate)]],
                               constant uint &one_word [[buffer(3), function_constant(gate)]],
                               constant uint *words [[buffer(4), function_constant(gate)]],
                               const device Outer *reads [[buffer(5), function_constant(gate)]],
                               const device uint *read_words [[buffer(6), function_constant(gate)]],
                               const device Outer &one_read [[buffer(7), function_constant(gate)]],
                               constant Held &held [[buffer(8), function_constant(gate)]],
                               constant void *bytes [[buffer(9), function_constant(gate)]],
                               device uint *written_words [[buffer(10), function_constant(gate)]],
                               device Outer *writtens [[buffer(11), function_constant(gate)]],
                               device void *written_bytes [[buffer(12), function_constant(gate)]],
                               texture2d<float> sampled [[texture(0), function_constant(gate)]],
                               texture2d<float, access::read> read [[texture(1), function_constant(gate)]],
                               texture2d<float, access::write> written [[texture(2), function_constant(gate)]],
                               sampler near [[sampler(0), function_constant(gate)]]) {
    Shaded shaded;
    shaded.color = seen.smooth_tint;
    uint2 place = uint2(seen.position.xy);
    if (gate) {
        shaded.color = seen.gated_tint + seen.linear_tint + float4(front, primitive, covered, slice) / 128.0;
        shaded.second = seen.flat_tint + seen.centroid_tint + one_struct.row + structs[1].row
            + float4(one_word, words[1], read_words[1], viewport_index) / 256.0 + reads[1].row
            + one_read.row + held.outer->row + float4(((constant uint *)bytes)[1]) / 256.0
            + sampled.sample(near, float2(0.5)) + read.read(place) + float4(quad_lane > 3);
        written_words[place.y * 4 + place.x] = 0x40 + place.x;
        writtens[1].tail[place.x] = 0x50 + place.x;
        ((device uint *)written_bytes)[place.x] = 0x60 + place.x;
        written.write(float4(place.x, place.y, 0, 1) / 4.0, place);
    } else {
        shaded.depth = 0.25;
    }
    return shaded;
}

// The same kinds behind the constant and never used.
fragment float4 gated_unused_fragment(Seen seen [[stage_in]],
                                      bool front [[front_facing, function_constant(gate)]],
                                      uint primitive [[primitive_id, function_constant(gate)]],
                                      uint covered [[sample_mask, function_constant(gate)]],
                                      uint slice [[render_target_array_index, function_constant(gate)]],
                                      uint viewport_index [[viewport_array_index, function_constant(gate)]],
                                      float3 weights [[barycentric_coord, function_constant(gate)]],
#if __METAL_VERSION__ >= 300
                                      uint view [[amplification_id, function_constant(gate)]],
#endif
                                      constant Outer &one_struct [[buffer(1), function_constant(gate)]],
                                      constant Outer *structs [[buffer(2), function_constant(gate)]],
                                      constant uint *words [[buffer(3), function_constant(gate)]],
                                      const device Outer *reads [[buffer(4), function_constant(gate)]],
                                      const device Outer &one_read [[buffer(5), function_constant(gate)]],
                                      constant Held &held [[buffer(6), function_constant(gate)]],
                                      const device void *bytes [[buffer(7), function_constant(gate)]],
                                      constant void *more_bytes [[buffer(8), function_constant(gate)]],
                                      texture2d<float> sampled [[texture(0), function_constant(gate)]],
                                      texture2d<float, access::read> read [[texture(1), function_constant(gate)]],
                                      sampler near [[sampler(0), function_constant(gate)]]) {
    return float4(0.5, 0.25, 0.125, 1.0) + seen.smooth_tint * 0.0;
}

struct Point {
    float4 at [[attribute(0)]];
    float4 extra [[attribute(1), function_constant(gate)]];
    float4 unread [[attribute(4), function_constant(gate)]];
};
struct Patch {
    patch_control_point<Point> points;
    float4 own [[attribute(2), function_constant(gate)]];
    float4 unread [[attribute(3), function_constant(gate)]];
};

struct Drawn { float4 position [[position]]; float4 tint; float size [[point_size, function_constant(gate)]]; };

[[patch(triangle, 3)]] vertex Drawn gated_patch(Patch corners [[stage_in]],
                                                uint patch_index [[patch_id, function_constant(gate)]],
                                                float3 place [[position_in_patch]]) {
    Drawn drawn;
    drawn.position = corners.points[0].at * place.x + corners.points[1].at * place.y
        + corners.points[2].at * place.z;
    drawn.tint = float4(0.5);
    if (gate) {
        drawn.tint = corners.points[0].extra + corners.own + float4(patch_index);
        drawn.size = 1.0;
    }
    return drawn;
}

fragment float4 gated_shown(Drawn drawn [[stage_in]]) { return drawn.tint; }

// The colour the target holds, behind the constant.
fragment float4 gated_fetch(float4 position [[position]],
                            float4 held [[color(0), function_constant(gate)]],
                            float4 unread [[color(1), function_constant(gate)]]) {
    return gate ? held + 0.25 : float4(0.125);
}

struct Dot { float4 position [[position]]; float size [[point_size]]; };
// One point over the whole target.
vertex Dot dotted() {
    Dot dot;
    dot.position = float4(0.0, 0.0, 0.5, 1.0);
    dot.size = 8.0;
    return dot;
}

// The place of the pixel and the place in a point, behind the constant.
fragment float4 gated_place(float4 position [[position, function_constant(gate)]],
                            float2 across [[point_coord, function_constant(gate)]]) {
    return gate ? float4(position.xy / 8.0, across.x >= 0.0, 1.0) : float4(0.75);
}

// The buffers a vertex function writes, behind the constant, used and not.
vertex void gated_vertex_writes(uint vertex_index [[vertex_id]],
                                device uint *out [[buffer(0)]],
                                device Outer *writtens [[buffer(1), function_constant(gate)]],
                                device uint *written_words [[buffer(2), function_constant(gate)]],
                                device void *written_bytes [[buffer(3), function_constant(gate)]],
                                device Outer *unused_writtens [[buffer(4), function_constant(gate)]],
                                constant void *unused_bytes [[buffer(5), function_constant(gate)]]) {
    out[vertex_index] = 0x500 + vertex_index;
    if (gate) {
        writtens[1].tail[vertex_index] = 0x600 + vertex_index;
        written_words[vertex_index] = 0x700 + vertex_index;
        ((device uint *)written_bytes)[vertex_index] = 0x800 + vertex_index;
    }
}

// Threadgroup memory of a fragment function's tile, behind the constant, and the view.
fragment float4 gated_view(float4 position [[position]],
#if __METAL_VERSION__ >= 300
                           uint view [[amplification_id, function_constant(gate)]],
#endif
                           constant void *bytes [[buffer(0)]]) {
    float4 shaded = float4(((constant uint *)bytes)[0]) / 8.0;
#if __METAL_VERSION__ >= 300
    if (gate) { shaded.x += view; }
#endif
    return shaded;
}

#if __METAL_VERSION__ >= 310
// Tables of functions behind the constant, unused by a draw and called by none.
struct Tabled { float4 position [[position]]; float4 tint; };
vertex Tabled gated_tables_vertex(uint vertex_index [[vertex_id]],
                                  visible_function_table<float(float)> calls [[buffer(1), function_constant(gate)]]) {
    Tabled tabled;
    tabled.position = corner(vertex_index);
    tabled.tint = float4(0.25, 0.5, 0.75, 1.0);
    if (gate) { tabled.tint.x += is_null_visible_function_table(calls) ? 0.5 : 0.125; }
    return tabled;
}
fragment float4 gated_tables_fragment(Tabled tabled [[stage_in]],
                                      visible_function_table<float(float)> calls [[buffer(1), function_constant(gate)]]) {
    return tabled.tint + float4(0.0, gate && is_null_visible_function_table(calls) ? 0.25 : 0.0, 0.0, 0.0);
}
#endif
