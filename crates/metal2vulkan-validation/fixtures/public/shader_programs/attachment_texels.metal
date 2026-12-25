// Owned fixture: draws that read the texels of their pass's own attachments, fetch a colour of one,
// interpolate at a sample, choose a viewport or launch a mesh that reads one. Read by the
// conformance suite's `one_pass_limits` family. Written for this repository; no third-party source.
// Loop-free.
#include <metal_stdlib>
using namespace metal;

// A box of the target, x0 y0 x1 y1 in clip space, and the depth at its left and its right edge.
struct Box {
    float4 edges;
    float2 depths;
};

struct Corner {
    float4 position [[position]];
    float across;
};

static float4 corner_of(constant Box &box, uint corner) {
    bool right = corner & 1u;
    return float4(right ? box.edges.z : box.edges.x, corner & 2u ? box.edges.w : box.edges.y,
                  right ? box.depths.y : box.depths.x, 1.0f);
}

// A strip of four vertices, one a corner of the box.
vertex Corner at_box(uint vid [[vertex_id]], constant Box &box [[buffer(0)]]) {
    Corner out;
    out.position = corner_of(box, vid);
    out.across = float(vid & 1u);
    return out;
}

struct Placed {
    float4 position [[position]];
    uint viewport [[viewport_array_index]];
};

// The same, through the viewport of its instance.
vertex Placed at_viewport(uint vid [[vertex_id]], uint iid [[instance_id]],
                          constant Box &box [[buffer(0)]]) {
    Placed out;
    out.position = corner_of(box, vid);
    out.viewport = iid;
    return out;
}

fragment float4 at_color(constant float4 &color [[buffer(0)]]) {
    return color;
}

fragment float4 at_half(constant float4 &color [[buffer(0)]]) {
    return 0.5f * color;
}

// Half of what the attachment holds, and the draw's colour.
fragment float4 at_fetched(float4 held [[color(0)]], constant float4 &color [[buffer(0)]]) {
    return 0.5f * held + color;
}

// The depth of the texel four to the left.
fragment float4 at_depth(float4 position [[position]], depth2d<float> held [[texture(0)]]) {
    float depth = held.read(uint2(position.xy) - uint2(4, 0));
    return float4(depth, 0.0f, 0.0f, 1.0f);
}

// The first depth plane's texel under the pixel, and the draw's colour.
fragment float4 at_plane(float4 position [[position]], texture3d<float> held [[texture(0)]],
                         constant float4 &color [[buffer(0)]]) {
    return held.read(uint3(uint2(position.xy), 0)) + color;
}

// The texel eight to the left, and the draw's colour.
fragment float4 at_texel(float4 position [[position]], texture2d<float> held [[texture(0)]],
                         constant float4 &color [[buffer(0)]]) {
    return held.read(uint2(position.xy) - uint2(8, 0)) + color;
}

struct Between {
    float4 position [[position]];
    interpolant<float, interpolation::no_perspective> across;
};

// How far across the box each of the first two samples lies, in 64ths.
fragment float4 at_samples(Between in [[stage_in]]) {
    return float4(rint(64.0f * in.across.interpolate_at_sample(0)),
                  rint(64.0f * in.across.interpolate_at_sample(1)), 0.0f, 1.0f);
}

struct Texel {
    float4 held;
};

struct Colored {
    float4 color [[flat]];
};

using BoxMesh = metal::mesh<Corner, Colored, 4, 2, topology::triangle>;

static void launch(BoxMesh out, uint tid, constant Box &box, float4 color) {
    Corner v;
    v.position = corner_of(box, tid);
    v.across = float(tid & 1u);
    out.set_vertex(tid, v);
    if (tid < 2) {
        out.set_index(3 * tid, tid);
        out.set_index(3 * tid + 1, tid + 1);
        out.set_index(3 * tid + 2, tid + 2);
        Colored of;
        of.color = color;
        out.set_primitive(tid, of);
    }
    if (tid == 0) {
        out.set_primitive_count(2);
    }
}

// Hands the texture's first texel to its one mesh threadgroup.
[[object]] void at_object(object_data Texel &payload [[payload]], mesh_grid_properties grid,
                          texture2d<float> held [[texture(0)]]) {
    payload.held = held.read(uint2(0));
    grid.set_threadgroups_per_grid(uint3(1));
}

// The box in the payload's colour.
[[mesh]] void at_launched(BoxMesh out, const object_data Texel &payload [[payload]],
                          uint tid [[thread_index_in_threadgroup]],
                          constant Box &box [[buffer(0)]]) {
    launch(out, tid, box, payload.held);
}

// The box in the colour of the texture's first texel.
[[mesh]] void at_mesh(BoxMesh out, uint tid [[thread_index_in_threadgroup]],
                      constant Box &box [[buffer(0)]], texture2d<float> held [[texture(0)]]) {
    launch(out, tid, box, held.read(uint2(0)));
}

struct Meshed {
    Colored primitive;
};

// Half the mesh's colour, which the attachment holds nowhere before the draw.
fragment float4 at_meshed(Meshed in [[stage_in]]) {
    return 0.5f * in.primitive.color;
}
