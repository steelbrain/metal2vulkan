// Owned fixture: vertex, fragment, object and mesh functions that take a table of functions. Read by the
// conformance suite's `pipelines_made_or_not` family.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

using Table = visible_function_table<float(float)>;

struct Placed { float4 position [[position]]; };
struct Payload { float shade; };

static float4 corner(uint i) { return float4(i & 1, i >> 1, 0, 1); }

vertex Placed ra_vertex(uint i [[vertex_id]]) { return {corner(i)}; }

vertex Placed ra_vertex_table(uint i [[vertex_id]], Table table [[buffer(1)]]) {
    float4 at = corner(i);
    at.z = table[0](at.x);
    return {at};
}

fragment float4 ra_float4() { return 1; }

fragment float4 ra_fragment_table(Placed in [[stage_in]], Table table [[buffer(1)]]) {
    return table[0](in.position.x);
}

using Triangle = metal::mesh<Placed, void, 3, 1, topology::triangle>;

static void shaped(Triangle out, float z) {
    out.set_primitive_count(1);
    for (uint i = 0; i < 3; i++) {
        float4 at = corner(i);
        at.z = z;
        out.set_vertex(i, {at});
        out.set_index(i, i);
    }
}

[[object]] void ra_object(object_data Payload &payload [[payload]], mesh_grid_properties grid) {
    payload.shade = 0;
    grid.set_threadgroups_per_grid(uint3(1));
}

[[object]] void ra_object_table(object_data Payload &payload [[payload]], mesh_grid_properties grid,
                                Table table [[buffer(1)]]) {
    payload.shade = table[0](0.5f);
    grid.set_threadgroups_per_grid(uint3(1));
}

[[mesh]] void ra_mesh(Triangle out, const object_data Payload &payload [[payload]]) {
    shaped(out, payload.shade);
}

[[mesh]] void ra_mesh_table(Triangle out, const object_data Payload &payload [[payload]],
                            Table table [[buffer(1)]]) {
    shaped(out, table[0](payload.shade));
}
