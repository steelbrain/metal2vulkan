// Owned fixture: boxes a mesh function builds, sixteen at a time, for the conformance cases
// `mesh_frames`. One object function keeps the boxes of its sixteen that the window meets and that
// bear one of the marks asked for; another also asks a small picture whether the tile a box begins
// in was drawn. A mesh function builds the kept boxes, one builds a run of the list as it is, and a
// vertex function draws a box as they do. Every number is an integer or a code of an 8-bit channel.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct MfdBox {
    int2 at;
    int2 size;
    uint color;
    uint mark;
};

struct MfdView {
    int2 move;    // of every box
    int2 screen;  // its sides
    uint first;   // the first box of the run
    uint count;   // how many, sixteen at most
    uint marks;   // the marks asked for
    uint tile;    // the sides of a tile of the picture
};

struct MfdKept {
    uint count;
    uint boxes[16];
};

struct MfdVertex {
    float4 position [[position]];
};

struct MfdPrimitive {
    float4 color [[flat]];
};

struct MfdPixel {
    MfdVertex point;
    MfdPrimitive box;
};

using MfdMesh = mesh<MfdVertex, MfdPrimitive, 64, 32, topology::triangle>;

static float4 mfd_place(int2 at, int2 screen) {
    return float4(float(at.x) * 2.0 / float(screen.x) - 1.0,
                  1.0 - float(at.y) * 2.0 / float(screen.y), 0.0, 1.0);
}

// Whether the window shows any of `box`.
static bool mfd_met(MfdBox box, constant MfdView &view) {
    int2 at = box.at + view.move;
    return all(at < view.screen) && all(at + box.size > 0) && (box.mark & view.marks) != 0u;
}

[[object]] void mfd_keep(object_data MfdKept &kept [[payload]], mesh_grid_properties grid,
                         const device MfdBox *boxes [[buffer(0)]],
                         constant MfdView &view [[buffer(1)]]) {
    uint count = 0u;
    for (uint n = 0u; n < min(view.count, 16u); n++) {
        if (mfd_met(boxes[view.first + n], view)) {
            kept.boxes[count++] = view.first + n;
        }
    }
    kept.count = count;
    grid.set_threadgroups_per_grid(uint3(count == 0u ? 0u : 1u, 1u, 1u));
}

// As `mfd_keep`, of the boxes whose first pixel lies in a tile the picture shows.
[[object]] void mfd_keep_shown(object_data MfdKept &kept [[payload]], mesh_grid_properties grid,
                               const device MfdBox *boxes [[buffer(0)]],
                               constant MfdView &view [[buffer(1)]],
                               texture2d<uint, access::read> picture [[texture(0)]]) {
    uint count = 0u;
    for (uint n = 0u; n < min(view.count, 16u); n++) {
        MfdBox box = boxes[view.first + n];
        uint2 tile = uint2(max(box.at + view.move, 0)) / view.tile;
        if (mfd_met(box, view) && picture.read(tile).x != 0u) {
            kept.boxes[count++] = view.first + n;
        }
    }
    kept.count = count;
    grid.set_threadgroups_per_grid(uint3(count == 0u ? 0u : 1u, 1u, 1u));
}

// Box `n` of the mesh.
static void mfd_build(thread MfdMesh &out, uint n, MfdBox box, constant MfdView &view) {
    for (uint corner = 0u; corner < 4u; corner++) {
        MfdVertex point;
        int2 past = int2(int(corner & 1u), int(corner >> 1u));
        point.position = mfd_place(box.at + view.move + box.size * past, view.screen);
        out.set_vertex(4u * n + corner, point);
    }
    const uint order[6] = {0u, 1u, 2u, 2u, 1u, 3u};
    for (uint k = 0u; k < 6u; k++) {
        out.set_index(6u * n + k, uchar(4u * n + order[k]));
    }
    MfdPrimitive primitive;
    primitive.color = unpack_unorm4x8_to_float(box.color);
    out.set_primitive(2u * n, primitive);
    out.set_primitive(2u * n + 1u, primitive);
}

[[mesh]] void mfd_kept(MfdMesh out, const object_data MfdKept &kept [[payload]],
                       const device MfdBox *boxes [[buffer(0)]],
                       constant MfdView &view [[buffer(1)]]) {
    uint count = min(kept.count, 16u);
    for (uint n = 0u; n < count; n++) {
        mfd_build(out, n, boxes[kept.boxes[n]], view);
    }
    out.set_primitive_count(2u * count);
}

[[mesh]] void mfd_run(MfdMesh out, const device MfdBox *boxes [[buffer(0)]],
                      constant MfdView &view [[buffer(1)]]) {
    uint count = min(view.count, 16u);
    for (uint n = 0u; n < count; n++) {
        mfd_build(out, n, boxes[view.first + n], view);
    }
    out.set_primitive_count(2u * count);
}

fragment float4 mfd_color(MfdPixel in [[stage_in]]) {
    return in.box.color;
}

struct MfdDrawn {
    float4 position [[position]];
    float4 color [[flat]];
};

vertex MfdDrawn mfd_box(uint vid [[vertex_id]], uint iid [[instance_id]],
                        const device MfdBox *boxes [[buffer(0)]],
                        constant MfdView &view [[buffer(1)]]) {
    MfdBox box = boxes[view.first + iid];
    int2 past = int2(vid == 1u || vid == 3u || vid == 4u ? 1 : 0,
                     vid == 2u || vid == 4u || vid == 5u ? 1 : 0);
    MfdDrawn out;
    out.position = mfd_place(box.at + view.move + box.size * past, view.screen);
    out.color = unpack_unorm4x8_to_float(box.color);
    return out;
}

fragment float4 mfd_drawn(MfdDrawn in [[stage_in]]) {
    return in.color;
}

// A tile of the picture that shows.
fragment uint4 mfd_shown(MfdDrawn in [[stage_in]]) {
    return uint4(1u);
}
