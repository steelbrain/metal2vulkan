// Owned fixture: boxes a kernel writes the draws of into an indirect command buffer, for the
// conformance cases `command_frames`. One kernel writes a command for each box of a frame's list, or
// takes back the command of a box with no width; another writes only those of the boxes that count,
// one behind another in the order its threads come, and how many they are. A command binds the list
// from its own box on. Every number is an integer or a code of an 8-bit channel. Written for this
// repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct CfdBox {
    int2 at;
    int2 size;
    uint color;
    float depth;
};

struct CfdCommands {
    command_buffer commands;
};

struct CfdVertex {
    float4 position [[position]];
    float4 color [[flat]];
};

// The box `iid` places past the first of `boxes`, on a target of `look.zw` pixels, moved by
// `look.xy`.
vertex CfdVertex cfd_box(uint vid [[vertex_id]], uint iid [[instance_id]],
                         const device CfdBox *boxes [[buffer(0)]],
                         constant int4 &look [[buffer(1)]]) {
    CfdBox box = boxes[iid];
    int2 corner = int2(vid == 1u || vid == 3u || vid == 4u ? 1 : 0,
                       vid == 2u || vid == 4u || vid == 5u ? 1 : 0);
    int2 at = box.at + look.xy + box.size * corner;
    CfdVertex out;
    out.position = float4(float(at.x) * 2.0 / float(look.z) - 1.0,
                          1.0 - float(at.y) * 2.0 / float(look.w), box.depth, 1.0);
    out.color = unpack_unorm4x8_to_float(box.color);
    return out;
}

fragment float4 cfd_color(CfdVertex in [[stage_in]]) {
    return in.color;
}

// The colour with its channels turned one place.
fragment float4 cfd_turned(CfdVertex in [[stage_in]]) {
    return in.color.yzxw;
}

// Writes command `id`: box `id`, or none where the box has no width.
kernel void cfd_write(device const CfdCommands &into [[buffer(0)]],
                      const device CfdBox *boxes [[buffer(1)]], constant int4 &look [[buffer(2)]],
                      uint id [[thread_position_in_grid]]) {
    render_command command(into.commands, id);
    if (boxes[id].size.x == 0) {
        command.reset();
        return;
    }
    command.set_vertex_buffer(boxes + id, 0);
    command.set_vertex_buffer(&look, 1);
    command.draw_primitives(primitive_type::triangle, 0, 6, 1, 0);
}

// Writes the commands of the boxes that have a width from command `first` on, and counts them in
// `kept`.
kernel void cfd_keep(device const CfdCommands &into [[buffer(0)]],
                     const device CfdBox *boxes [[buffer(1)]], constant int4 &look [[buffer(2)]],
                     constant uint &first [[buffer(3)]], device atomic_uint &kept [[buffer(4)]],
                     uint id [[thread_position_in_grid]]) {
    if (boxes[id].size.x == 0) {
        return;
    }
    uint place = first + atomic_fetch_add_explicit(&kept, 1u, memory_order_relaxed);
    render_command command(into.commands, place);
    command.set_vertex_buffer(boxes + id, 0);
    command.set_vertex_buffer(&look, 1);
    command.draw_primitives(primitive_type::triangle, 0, 6, 1, 0);
}
