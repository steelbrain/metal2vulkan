// Owned fixture: kernels that edit the commands of two indirect command buffers, and the functions those
// commands run, for the conformance suite's cases of that name. Thread `tid` of an editing kernel makes
// the calls that entry `tid` of its list names on one command, in this order: a copy of another command, a
// reset, the buffers, the draw or the dispatch, the barrier. The kernels without `copy` in their name make
// no copy. No function loops, and each reads fixed places.
#include <metal_stdlib>
using namespace metal;

struct Edited {
    array<command_buffer, 2> commands;
};

struct Edit {
    // The command, and the bits of `EDIT_*`.
    uint buffer;
    uint at;
    uint calls;
    uint copied_buffer;
    uint copied_at;
    // The place of each slot's buffer.
    uint places[4];
    // A draw's form, first vertex or index, instances, base instance and base vertex; a dispatch's form,
    // threads or threadgroups, and threads per threadgroup.
    uint form;
    uint numbers[4];
    uint2 unused;
};

constant uint EDIT_COPY = 1;
constant uint EDIT_RESET = 2;
constant uint EDIT_BARRIER = 4;
constant uint EDIT_NO_BARRIER = 8;
constant uint EDIT_SLOT = 16;

// The words from one place of the bound words to the next, and from one cell to the next.
constant uint PLACE = 64;
constant uint CELL = 8;

static void edit_draw(render_command command, device const Edit &edit, constant uint *constants,
                      device const uint *words, device const ushort *narrow,
                      device const uint *wide) {
    if (edit.calls & EDIT_RESET) {
        command.reset();
    }
    if (edit.calls & EDIT_SLOT) {
        command.set_vertex_buffer(constants + PLACE * edit.places[0], 0);
    }
    if (edit.calls & EDIT_SLOT << 1) {
        command.set_vertex_buffer(words + PLACE * edit.places[1], 1);
    }
    if (edit.calls & EDIT_SLOT << 2) {
        command.set_fragment_buffer(constants + PLACE * edit.places[2], 0);
    }
    if (edit.calls & EDIT_SLOT << 3) {
        command.set_fragment_buffer(words + PLACE * edit.places[3], 1);
    }
    uint first = edit.numbers[0], instances = edit.numbers[1], base = edit.numbers[2];
    int base_vertex = int(edit.numbers[3]);
    if (edit.form == 1) {
        command.draw_primitives(primitive_type::triangle, first, 3, instances, base);
    } else if (edit.form == 2) {
        command.draw_primitives(primitive_type::triangle_strip, first, 3, instances, base);
    } else if (edit.form == 3) {
        command.draw_indexed_primitives(primitive_type::triangle, 3, narrow + first, instances,
                                        base_vertex, base);
    } else if (edit.form == 4) {
        command.draw_indexed_primitives(primitive_type::triangle, 3, wide + first, instances,
                                        base_vertex, base);
    }
}

kernel void ce_edit_draws(device const Edited &edited [[buffer(0)]],
                          device const Edit *edits [[buffer(1)]],
                          constant uint *constants [[buffer(2)]],
                          device const uint *words [[buffer(3)]],
                          device const ushort *narrow [[buffer(4)]],
                          device const uint *wide [[buffer(5)]],
                          uint tid [[thread_position_in_grid]]) {
    device const Edit &edit = edits[tid];
    render_command command(edited.commands[edit.buffer], edit.at);
    edit_draw(command, edit, constants, words, narrow, wide);
}

kernel void ce_edit_and_copy_draws(device const Edited &edited [[buffer(0)]],
                                   device const Edit *edits [[buffer(1)]],
                                   constant uint *constants [[buffer(2)]],
                                   device const uint *words [[buffer(3)]],
                                   device const ushort *narrow [[buffer(4)]],
                                   device const uint *wide [[buffer(5)]],
                                   uint tid [[thread_position_in_grid]]) {
    device const Edit &edit = edits[tid];
    render_command command(edited.commands[edit.buffer], edit.at);
    if (edit.calls & EDIT_COPY) {
        command.copy_command(render_command(edited.commands[edit.copied_buffer], edit.copied_at));
    }
    edit_draw(command, edit, constants, words, narrow, wide);
}

// Dispatches `count` threads, or threadgroups, in threadgroups of `size`.
static void dispatch(compute_command command, uint form, uint count, uint size) {
    if (form == 1) {
        command.concurrent_dispatch_threadgroups(uint3(count, 1, 1), uint3(size, 1, 1));
    } else {
        command.concurrent_dispatch_threads(uint3(count, 1, 1), uint3(size, 1, 1));
    }
}

static void edit_dispatch(compute_command command, device const Edit &edit, constant uint *constants,
                          device uint *cells, device uint *runs) {
    if (edit.calls & EDIT_RESET) {
        command.reset();
    }
    if (edit.calls & EDIT_SLOT) {
        command.set_kernel_buffer(constants + PLACE * edit.places[0], 0);
    }
    if (edit.calls & EDIT_SLOT << 1) {
        command.set_kernel_buffer(cells + CELL * edit.places[1], 1);
    }
    if (edit.calls & EDIT_SLOT << 2) {
        command.set_kernel_buffer(cells + CELL * edit.places[2], 2);
    }
    if (edit.calls & EDIT_SLOT << 3) {
        command.set_kernel_buffer(runs + edit.places[3], 3);
    }
    if (edit.form != 0) {
        // Each size is a constant of its own.
        switch (edit.numbers[1]) {
            case 2: dispatch(command, edit.form, edit.numbers[0], 2); break;
            case 4: dispatch(command, edit.form, edit.numbers[0], 4); break;
            default: dispatch(command, edit.form, edit.numbers[0], 8); break;
        }
    }
    if (edit.calls & EDIT_BARRIER) {
        command.set_barrier();
    }
    if (edit.calls & EDIT_NO_BARRIER) {
        command.clear_barrier();
    }
}

kernel void ce_edit_dispatches(device const Edited &edited [[buffer(0)]],
                               device const Edit *edits [[buffer(1)]],
                               constant uint *constants [[buffer(2)]],
                               device uint *cells [[buffer(3)]], device uint *runs [[buffer(4)]],
                               uint tid [[thread_position_in_grid]]) {
    device const Edit &edit = edits[tid];
    compute_command command(edited.commands[edit.buffer], edit.at);
    edit_dispatch(command, edit, constants, cells, runs);
}

kernel void ce_edit_and_copy_dispatches(device const Edited &edited [[buffer(0)]],
                                        device const Edit *edits [[buffer(1)]],
                                        constant uint *constants [[buffer(2)]],
                                        device uint *cells [[buffer(3)]],
                                        device uint *runs [[buffer(4)]],
                                        uint tid [[thread_position_in_grid]]) {
    device const Edit &edit = edits[tid];
    compute_command command(edited.commands[edit.buffer], edit.at);
    if (edit.calls & EDIT_COPY) {
        command.copy_command(compute_command(edited.commands[edit.copied_buffer], edit.copied_at));
    }
    edit_dispatch(command, edit, constants, cells, runs);
}

struct Drawn {
    float4 position [[position]];
    uint2 words [[flat]];
    uint4 names [[flat]];
};

struct Written {
    uint4 words [[color(0)]];
    uint4 names [[color(1)]];
    // One more of the target's codes.
    float4 drawn [[color(2)]];
};

// Triangle `n` lies about the centre of the texel `n` of a viewport of 8 texels by 1.
#define OF_EACH_NUMBER(number)                                                                     \
    vertex Drawn ce_vertex_##number(uint vertex_id [[vertex_id]], uint instance [[instance_id]],   \
                                    uint base [[base_instance]],                                   \
                                    constant uint *b0 [[buffer(0)]],                               \
                                    device const uint *b1 [[buffer(1)]]) {                         \
        uint corner = vertex_id % 3;                                                               \
        float x = float(vertex_id / 3) + 0.5 + 0.4 * (float(corner) - 1.0);                        \
        float y = corner == 1 ? 0.8 : -0.8;                                                        \
        return {float4(x / 4.0 - 1.0, y, 0.0, 1.0), uint2(b0[0], b1[0]),                           \
                uint4(instance, base, vertex_id / 3, number)};                                     \
    }                                                                                              \
    fragment Written ce_fragment_##number(Drawn in [[stage_in]], constant uint *b0 [[buffer(0)]],  \
                                          device const uint *b1 [[buffer(1)]]) {                   \
        return {uint4(in.words, b0[0], b1[0]),                                                     \
                uint4(in.names.xyz, in.names.w << 4 | number), float4(1.0 / 255.0)};               \
    }

OF_EACH_NUMBER(1)
OF_EACH_NUMBER(2)

// Makes the word of `into` it finds into one of that, of `from`'s, of the bound word and of what the
// command dispatched, and counts itself.
#define DISPATCHED(number)                                                                         \
    kernel void ce_kernel_##number(constant uint *word [[buffer(0)]],                              \
                                   device const uint *from [[buffer(1)]],                          \
                                   device uint *into [[buffer(2)]],                                \
                                   device atomic_uint *runs [[buffer(3)]],                         \
                                   uint at [[thread_position_in_grid]],                            \
                                   uint group [[threadgroup_position_in_grid]],                    \
                                   uint threads [[threads_per_grid]],                              \
                                   uint size [[dispatch_threads_per_threadgroup]]) {               \
        uint seen = threads | size << 4 | group << 8 | number << 12;                               \
        into[at] = into[at] * 31 + (from[at] ^ word[0]) * 7 + seen;                                \
        atomic_fetch_add_explicit(runs, 1, memory_order_relaxed);                                  \
    }

DISPATCHED(1)
DISPATCHED(2)
DISPATCHED(3)
