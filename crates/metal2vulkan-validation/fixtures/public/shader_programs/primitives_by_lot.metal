// Owned fixture: draws whose primitives go to layers and viewports by lot, for the conformance suite's
// case of that name. A vertex function takes a vertex's place in eighths of a viewport and its w from a
// table, moves it by the instance, and names the instance's layer and viewport; its twins cut the
// primitive by two planes or give a point its size. A fragment function writes what it was told: the
// draw, the primitive, the face, the layer, the viewport and the place in a point, the first vertex's
// own numbers, the pixel, and three values interpolated over the primitive, each a whole number at
// every pixel's centre once it is multiplied; its twin takes two of the three in the target's plane.
// No function loops, and none reads past the table.
#include <metal_stdlib>
using namespace metal;

struct Step {
    uint draw;
    // A point's, in pixels.
    uint size;
    // By instance: a factor, a summand and a count.
    uint4 layer;
    uint4 viewport;
    // Eighths of a viewport an instance moves by.
    int4 moves;
    // Each keeps the places where x * place.x + y * place.y is z or more.
    int4 planes[2];
};

struct Sent {
    float4 position [[position]];
    uint layer [[render_target_array_index]];
    uint viewport [[viewport_array_index]];
    uint2 who [[flat]];
    float2 place [[center_no_perspective]];
    float2 across [[center_perspective]];
    float slope [[center_perspective]];
};

struct SentCut {
    float4 position [[position]];
    float kept [[clip_distance]][2];
    uint layer [[render_target_array_index]];
    uint viewport [[viewport_array_index]];
    uint2 who [[flat]];
    float2 place [[center_no_perspective]];
    float2 across [[center_perspective]];
    float slope [[center_perspective]];
};

struct SentPoint {
    float4 position [[position]];
    float size [[point_size]];
    uint layer [[render_target_array_index]];
    uint viewport [[viewport_array_index]];
    uint2 who [[flat]];
    float2 place [[center_no_perspective]];
    float2 across [[center_perspective]];
    float slope [[center_perspective]];
};

struct SentPointCut {
    float4 position [[position]];
    float kept [[clip_distance]][2];
    float size [[point_size]];
    uint layer [[render_target_array_index]];
    uint viewport [[viewport_array_index]];
    uint2 who [[flat]];
    float2 place [[center_no_perspective]];
    float2 across [[center_perspective]];
    float slope [[center_perspective]];
};

struct Seen {
    float4 position [[position]];
    uint layer [[render_target_array_index]];
    uint viewport [[viewport_array_index]];
    uint2 who [[flat]];
    float2 across [[center_perspective]];
    float slope [[center_perspective]];
};

struct SeenInPlane {
    float4 position [[position]];
    uint layer [[render_target_array_index]];
    uint viewport [[viewport_array_index]];
    uint2 who [[flat]];
    float2 place [[center_no_perspective]];
    float slope [[center_perspective]];
};

struct Numbers {
    uint vertex_id;
    uint instance;
    uint base_vertex;
    uint base_instance;
};

// A vertex of the table: its place plus 64 in two bytes, and the power of two its w is.
static int2 placed(uint word, uint instance, constant Step &step) {
    return int2(int(word & 255), int(word >> 8 & 255)) - 64 + step.moves.xy * int(instance);
}

static float deep(uint word) {
    return float(1u << (word >> 16));
}

template <typename T>
static T sent(uint word, Numbers told, constant Step &step) {
    uint instance = told.instance - told.base_instance;
    int2 at = placed(word, instance, step);
    float w = deep(word);
    T out;
    float2 across = float2(at) / 4.0 - 1.0;
    out.position = float4(across.x * w, -across.y * w, 0.5 * w, w);
    out.layer = (instance * step.layer.x + step.layer.y) % step.layer.z;
    out.viewport = (instance * step.viewport.x + step.viewport.y) % step.viewport.z;
    out.who = uint2(told.vertex_id | told.instance << 16,
                    (told.base_vertex & 0xffff) | told.base_instance << 16);
    out.place = float2(at);
    out.across = float2(at) * w;
    out.slope = float(3 * at.x - at.y + 10) * w;
    return out;
}

static float kept(uint word, uint instance, constant Step &step, uint plane) {
    int2 at = placed(word, instance, step);
    int4 by = step.planes[plane];
    return float(at.x * by.x + at.y * by.y - by.z) * deep(word);
}

vertex Sent sends_primitive(uint number [[vertex_id]], uint instance [[instance_id]],
                            uint base_vertex [[base_vertex]], uint base_instance [[base_instance]],
                            constant uint *table [[buffer(0)]], constant Step &step [[buffer(1)]]) {
    return sent<Sent>(table[number & 511], {number, instance, base_vertex, base_instance}, step);
}

vertex SentCut sends_primitive_cut(uint number [[vertex_id]], uint instance [[instance_id]],
                                   uint base_vertex [[base_vertex]],
                                   uint base_instance [[base_instance]],
                                   constant uint *table [[buffer(0)]],
                                   constant Step &step [[buffer(1)]]) {
    uint word = table[number & 511];
    SentCut out = sent<SentCut>(word, {number, instance, base_vertex, base_instance}, step);
    out.kept[0] = kept(word, instance - base_instance, step, 0);
    out.kept[1] = kept(word, instance - base_instance, step, 1);
    return out;
}

vertex SentPoint sends_point(uint number [[vertex_id]], uint instance [[instance_id]],
                             uint base_vertex [[base_vertex]], uint base_instance [[base_instance]],
                             constant uint *table [[buffer(0)]], constant Step &step [[buffer(1)]]) {
    SentPoint out =
        sent<SentPoint>(table[number & 511], {number, instance, base_vertex, base_instance}, step);
    out.size = float(step.size);
    return out;
}

vertex SentPointCut sends_point_cut(uint number [[vertex_id]], uint instance [[instance_id]],
                                    uint base_vertex [[base_vertex]],
                                    uint base_instance [[base_instance]],
                                    constant uint *table [[buffer(0)]],
                                    constant Step &step [[buffer(1)]]) {
    uint word = table[number & 511];
    SentPointCut out = sent<SentPointCut>(word, {number, instance, base_vertex, base_instance}, step);
    out.size = float(step.size);
    out.kept[0] = kept(word, instance - base_instance, step, 0);
    out.kept[1] = kept(word, instance - base_instance, step, 1);
    return out;
}

template <typename T>
static uint4 told(T in, float2 at, uint primitive, bool front, uint draw) {
    uint2 pixel = uint2(in.position.xy);
    uint2 place = uint2(round(at * 4.0));
    uint slope = uint(round(in.slope * in.position.w * 4.0));
    uint x = draw | primitive << 8 | uint(front) << 16 | in.layer << 17 | in.viewport << 19;
    return uint4(x, in.who,
                 pixel.x | pixel.y << 4 | place.x << 8 | place.y << 14 | slope << 20);
}

fragment uint4 tells_primitive(Seen in [[stage_in]], uint primitive [[primitive_id]],
                               bool front [[front_facing]], constant uint &draw [[buffer(0)]]) {
    return told(in, in.across * in.position.w, primitive, front, draw);
}

fragment uint4 tells_primitive_in_plane(SeenInPlane in [[stage_in]], uint primitive [[primitive_id]],
                                        bool front [[front_facing]],
                                        constant uint &draw [[buffer(0)]]) {
    return told(in, in.place, primitive, front, draw);
}

fragment uint4 tells_point(SeenInPlane in [[stage_in]], uint primitive [[primitive_id]],
                           bool front [[front_facing]], float2 at [[point_coord]],
                           constant uint &draw [[buffer(0)]]) {
    uint2 sixteenths = uint2(round(at * 16.0));
    uint4 out = told(in, in.place, primitive, front, draw);
    out.x |= sixteenths.x << 22 | sixteenths.y << 26;
    return out;
}
