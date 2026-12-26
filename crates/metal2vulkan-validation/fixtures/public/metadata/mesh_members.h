#include <metal_stdlib>
using namespace metal;

constant bool gate [[function_constant(0)]];

struct Row { float4 row; uint tail[4]; };
struct Tints { float4 tint; texture2d<float> picture; };
struct Held {
    constant Row &one [[id(0)]];
    constant void *bytes [[id(1)]];
    constant uint *words [[id(2)]];
    constant Row *rows [[id(3)]];
    texture2d<float> picture [[id(4)]];
    sampler near [[id(5)]];
    float tint [[id(6)]];
    Tints tints [[id(7)]];
};
struct Corner {
    float4 position [[position]];
    float4 tint;
    float clip [[clip_distance, function_constant(gate)]];
};
struct Face {
    float4 shade [[flat]];
    uint slice [[render_target_array_index, function_constant(gate)]];
    uint viewport_index [[viewport_array_index, function_constant(gate)]];
};
using Drawn = mesh<Corner, Face, 3, 1, topology::triangle>;

[[mesh]] void mesh_of_members(Drawn drawn,
                              constant Held &held [[buffer(0)]],
                              constant Held &gated_held [[buffer(1), function_constant(gate)]],
                              constant Row &gated_row [[buffer(2), function_constant(gate)]],
                              const device uint *gated_words [[buffer(3), function_constant(gate)]],
                              constant void *gated_bytes [[buffer(4), function_constant(gate)]]) {
    drawn.set_primitive_count(1);
    float4 tint = held.one.row + held.rows[1].row
        + float4(((constant uint *)held.bytes)[1], held.words[2], held.tint, held.tints.tint.w) / 64.0
        + held.picture.sample(held.near, float2(0.5), level(0)) / 64.0 + held.tints.picture.read(uint2(1)) / 64.0;
    if (gate) {
        tint += gated_held.one.row + gated_row.row + float4(gated_words[1], ((constant uint *)gated_bytes)[2], 0, 0) / 64.0;
    }
    for (uint n = 0; n < 3; ++n) {
        Corner corner;
        corner.position = float4(n == 1 ? 3.0 : -1.0, n == 2 ? 3.0 : -1.0, 0.5, 1.0);
        corner.tint = tint;
        if (gate) { corner.clip = 1.0 - 2.0 * corner.position.x; }
        drawn.set_vertex(n, corner);
        drawn.set_index(n, n);
    }
    Face face;
    face.shade = float4(0.125);
    if (gate) { face.slice = 0; face.viewport_index = 0; }
    drawn.set_primitive(0, face);
}

struct Shown { float4 position [[position]]; float4 tint; float4 shade [[flat]]; };
fragment float4 mesh_members_shown(Shown in [[stage_in]]) { return in.tint + in.shade; }
