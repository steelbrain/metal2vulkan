// Owned fixture: lists that one stage links in memory and another walks, for the conformance cases
// `linked_frames`. A fragment function adds a node to the list of its pixel, and another takes a
// pixel's nodes from the farthest to the nearest and folds them, so that their order tells; a kernel
// lists the lamps that meet each tile of the target, and a fragment function adds up those of its
// tile; and a kernel writes the address of the shape each object has, which a vertex function
// follows. No list is longer than its boxes, and each walk ends at a count. Every number is an
// integer or a code of an 8-bit channel. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct LfdBox {
    int2 at;
    int2 size;
    uint color;
    uint depth;
};

struct LfdLook {
    int2 screen;
    uint count;  // of nodes a frame may link, or of lamps
    uint tile;   // a tile's sides
};

struct LfdVertex {
    float4 position [[position]];
    uint color [[flat]];
    uint depth [[flat]];
};

static float4 lfd_place(int2 at, int2 screen) {
    return float4(float(at.x) * 2.0 / float(screen.x) - 1.0,
                  1.0 - float(at.y) * 2.0 / float(screen.y), 0.0, 1.0);
}

static int2 lfd_corner(uint vid) {
    return int2(vid == 1u || vid == 3u || vid == 4u ? 1 : 0,
                vid == 2u || vid == 4u || vid == 5u ? 1 : 0);
}

vertex LfdVertex lfd_box(uint vid [[vertex_id]], uint iid [[instance_id]],
                         const device LfdBox *boxes [[buffer(0)]],
                         constant LfdLook &look [[buffer(1)]]) {
    LfdBox box = boxes[iid];
    LfdVertex out;
    out.position = lfd_place(box.at + box.size * lfd_corner(vid), look.screen);
    out.color = box.color;
    out.depth = box.depth;
    return out;
}

vertex float4 lfd_whole(uint vid [[vertex_id]]) {
    return float4(float2(lfd_corner(vid)) * 2.0 - 1.0, 0.0, 1.0);
}

struct LfdNode {
    uint next;
    uint depth;
    uint color;
};

// Puts the box's colour and depth at the head of the pixel's list. Node 0 is no node.
fragment void lfd_link(LfdVertex in [[stage_in]], constant LfdLook &look [[buffer(0)]],
                       device atomic_uint *heads [[buffer(1)]],
                       device atomic_uint &made [[buffer(2)]],
                       device LfdNode *nodes [[buffer(3)]]) {
    uint node = atomic_fetch_add_explicit(&made, 1u, memory_order_relaxed) + 1u;
    if (node < look.count) {
        uint2 at = uint2(in.position.xy);
        uint pixel = at.y * uint(look.screen.x) + at.x;
        nodes[node].depth = in.depth;
        nodes[node].color = in.color;
        nodes[node].next = atomic_exchange_explicit(&heads[pixel], node, memory_order_relaxed);
    }
}

// Three times what the farther nodes left and the node's own codes, from the farthest on.
fragment float4 lfd_fold(float4 position [[position]], constant LfdLook &look [[buffer(0)]],
                         const device uint *heads [[buffer(1)]],
                         const device LfdNode *nodes [[buffer(3)]]) {
    uint2 at = uint2(position.xy);
    uint head = heads[at.y * uint(look.screen.x) + at.x];
    uint3 codes = uint3(0u);
    uint below = 0xffffffffu;
    for (uint turn = 0u; turn < 32u; turn++) {
        uint best = 0u;
        uint node = head;
        for (uint step = 0u; step < 32u && node != 0u; step++) {
            uint depth = nodes[node].depth;
            if (depth < below && (best == 0u || depth > nodes[best].depth)) {
                best = node;
            }
            node = nodes[node].next;
        }
        if (best == 0u) {
            break;
        }
        below = nodes[best].depth;
        uint color = nodes[best].color;
        codes = (codes * 3u + (uint3(color, color >> 8u, color >> 16u) & 255u)) & 255u;
    }
    return float4(float3(codes) / 255.0, 1.0);
}

// The list of tile `id`: how many lamps meet it, and which. A list has a place for each lamp.
kernel void lfd_list(const device LfdBox *lamps [[buffer(0)]], constant LfdLook &look [[buffer(1)]],
                     device uint *lists [[buffer(2)]], uint2 id [[thread_position_in_grid]]) {
    uint across = uint(look.screen.x) / look.tile;
    device uint *list = lists + (id.y * across + id.x) * (look.count + 1u);
    int2 from = int2(id * look.tile);
    uint met = 0u;
    for (uint n = 0u; n < min(look.count, 64u); n++) {
        LfdBox lamp = lamps[n];
        if (all(lamp.at < from + int(look.tile)) && all(lamp.at + lamp.size > from)) {
            list[++met] = n;
        }
    }
    list[0] = met;
}

// The sum of the lamps that lie over the pixel, of those its tile lists, and in alpha's place how
// many the tile lists.
fragment float4 lfd_lit(float4 position [[position]], constant LfdLook &look [[buffer(0)]],
                        const device uint *lists [[buffer(1)]],
                        const device LfdBox *lamps [[buffer(2)]]) {
    int2 at = int2(position.xy);
    uint2 tile = uint2(at) / look.tile;
    uint across = uint(look.screen.x) / look.tile;
    const device uint *list = lists + (tile.y * across + tile.x) * (look.count + 1u);
    uint met = min(list[0], 64u);
    uint3 sum = uint3(0u);
    for (uint n = 1u; n <= met; n++) {
        LfdBox lamp = lamps[list[n]];
        if (all(at >= lamp.at) && all(at < lamp.at + lamp.size)) {
            sum += uint3(lamp.color, lamp.color >> 8u, lamp.color >> 16u) & 255u;
        }
    }
    return float4(uint4(sum & 255u, met)) / 255.0;
}

struct LfdShape {
    int2 size;
    uint color;
    uint pad;
};

struct LfdObject {
    const device LfdShape *shape;
    int2 at;
};

struct LfdShapes {
    array<const device LfdShape *, 4> of [[id(0)]];
};

// Gives object `id` a shape of one of the four lists, picked by `turn`, and a number for its place. The
// kernel reads no shape.
kernel void lfd_give(const device LfdShapes &shapes [[buffer(0)]],
                     device LfdObject *objects [[buffer(1)]], constant uint &turn [[buffer(2)]],
                     uint id [[thread_position_in_grid]]) {
    uint pick = id * 7u + turn * 5u;
    objects[id].shape = shapes.of[pick % 4u] + (pick / 4u) % 8u;
    objects[id].at = int2(id * 23u + turn * 9u, id * 11u + turn * 4u);
}

vertex LfdVertex lfd_object(uint vid [[vertex_id]], uint iid [[instance_id]],
                            const device LfdObject *objects [[buffer(0)]],
                            constant LfdLook &look [[buffer(1)]]) {
    LfdObject object = objects[iid];
    LfdVertex out;
    int2 size = object.shape->size;
    int2 at = object.at % (look.screen - size);
    out.position = lfd_place(at + size * lfd_corner(vid), look.screen);
    out.color = object.shape->color;
    out.depth = 0u;
    return out;
}

fragment float4 lfd_color(LfdVertex in [[stage_in]]) {
    return unpack_unorm4x8_to_float(in.color);
}
