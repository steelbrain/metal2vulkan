// Owned fixture: a texture buffer read at a texture slot and one read through an argument buffer, by
// a kernel, a vertex, a fragment, an object and a mesh function, for the conformance suite's
// `texel-swizzles-handles` and `texel-swizzles-mesh`. Each stage reads both, so a swizzle one of the
// two was made with shows where it is applied and where it is not. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct SwizzleArguments {
    texture_buffer<float, access::read> held;
};


// Thread `t` reads texel `t` of each, some past their width.
kernel void tss_kernel(constant SwizzleArguments &args [[buffer(0)]],
                       device float4 *out [[buffer(1)]],
                       texture_buffer<float, access::read> bound [[texture(0)]],
                       uint t [[thread_position_in_grid]]) {
    out[2 * t] = bound.read(t);
    out[2 * t + 1] = args.held.read(t);
}

struct SwizzleVertex {
    float4 position [[position]];
    float4 bound [[flat]];
    float4 held [[flat]];
};

// One triangle over the target, each vertex with texel 1 of each.
vertex SwizzleVertex tss_vertex(uint vid [[vertex_id]],
                                constant SwizzleArguments &args [[buffer(0)]],
                                texture_buffer<float, access::read> bound [[texture(0)]]) {
    SwizzleVertex out;
    out.position = float4(vid == 1 ? 3.0 : -1.0, vid == 2 ? 3.0 : -1.0, 0.5, 1.0);
    out.bound = bound.read(1u);
    out.held = args.held.read(1u);
    return out;
}

// Columns 0 and 1 are the vertex function's reads, 2 and 3 the fragment function's of the texel its
// row names.
fragment float4 tss_fragment(SwizzleVertex in [[stage_in]],
                             constant SwizzleArguments &args [[buffer(0)]],
                             texture_buffer<float, access::read> bound [[texture(0)]]) {
    uint2 at = uint2(in.position.xy);
    if (at.x < 2) {
        return at.x == 0 ? in.bound : in.held;
    }
    return at.x == 2 ? bound.read(at.y) : args.held.read(at.y);
}

struct SwizzlePayload {
    float4 bound;
    float4 held;
};

struct SwizzleCorner {
    float4 position [[position]];
};

struct SwizzlePrimitive {
    float4 object_bound [[flat]];
    float4 object_held [[flat]];
    float4 mesh_bound [[flat]];
    float4 mesh_held [[flat]];
};

using SwizzleMesh = metal::mesh<SwizzleCorner, SwizzlePrimitive, 3, 1, topology::triangle>;

[[object]] void tss_object(object_data SwizzlePayload &payload [[payload]],
                           mesh_grid_properties grid,
                           constant SwizzleArguments &args [[buffer(0)]],
                           texture_buffer<float, access::read> bound [[texture(0)]]) {
    payload.bound = bound.read(1u);
    payload.held = args.held.read(1u);
    grid.set_threadgroups_per_grid(uint3(1));
}

[[mesh]] void tss_mesh(SwizzleMesh out,
                       const object_data SwizzlePayload &payload [[payload]],
                       constant SwizzleArguments &args [[buffer(0)]],
                       texture_buffer<float, access::read> bound [[texture(0)]]) {
    SwizzleCorner corner;
    corner.position = float4(-1.0, -1.0, 0.5, 1.0);
    out.set_vertex(0, corner);
    corner.position = float4(3.0, -1.0, 0.5, 1.0);
    out.set_vertex(1, corner);
    corner.position = float4(-1.0, 3.0, 0.5, 1.0);
    out.set_vertex(2, corner);
    out.set_index(0, 0);
    out.set_index(1, 1);
    out.set_index(2, 2);
    SwizzlePrimitive read;
    read.object_bound = payload.bound;
    read.object_held = payload.held;
    read.mesh_bound = bound.read(2u);
    read.mesh_held = args.held.read(2u);
    out.set_primitive(0, read);
    out.set_primitive_count(1);
}

struct SwizzleMeshIn {
    SwizzleCorner corner;
    SwizzlePrimitive read;
};

// Columns 0 to 3 are the object and the mesh function's reads, 4 and 5 the fragment function's.
fragment float4 tss_mesh_fragment(SwizzleMeshIn in [[stage_in]],
                                  constant SwizzleArguments &args [[buffer(0)]],
                                  texture_buffer<float, access::read> bound [[texture(0)]]) {
    uint2 at = uint2(in.corner.position.xy);
    if (at.x < 2) {
        return at.x == 0 ? in.read.object_bound : in.read.object_held;
    }
    if (at.x < 4) {
        return at.x == 2 ? in.read.mesh_bound : in.read.mesh_held;
    }
    return at.x == 4 ? bound.read(at.y) : args.held.read(at.y);
}
