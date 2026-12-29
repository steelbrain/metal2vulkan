// Owned fixture: a kernel that edits the draws of two indirect command buffers and chooses their
// pipelines too, for the conformance suite's case command-states-drawn-by-lot. Thread `tid` makes the
// calls that entry `tid` of its list names on one command, in this order: a copy of another command, a
// reset, the pipeline, the buffers, the draw. The commands run the functions of command_edits_by_lot.
// Nothing loops, and the kernel reads fixed places.
#include <metal_stdlib>
using namespace metal;

struct Drawing {
    array<command_buffer, 2> commands;
    array<render_pipeline_state, 4> pipelines;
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
    // The draw's form, first vertex or index, instances, base instance and base vertex.
    uint form;
    uint numbers[4];
    uint pipeline;
    uint unused;
};

constant uint EDIT_COPY = 1;
constant uint EDIT_RESET = 2;
constant uint EDIT_SLOT = 16;
constant uint EDIT_PIPELINE = 256;

// The words from one place of the bound words to the next.
constant uint PLACE = 64;

kernel void cs_edit_draws(device const Drawing &drawing [[buffer(0)]],
                          device const Edit *edits [[buffer(1)]],
                          constant uint *constants [[buffer(2)]],
                          device const uint *words [[buffer(3)]],
                          device const ushort *narrow [[buffer(4)]],
                          device const uint *wide [[buffer(5)]],
                          uint tid [[thread_position_in_grid]]) {
    device const Edit &edit = edits[tid];
    render_command command(drawing.commands[edit.buffer], edit.at);
    if (edit.calls & EDIT_COPY) {
        command.copy_command(render_command(drawing.commands[edit.copied_buffer], edit.copied_at));
    }
    if (edit.calls & EDIT_RESET) {
        command.reset();
    }
    if (edit.calls & EDIT_PIPELINE) {
        command.set_render_pipeline_state(drawing.pipelines[edit.pipeline]);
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
