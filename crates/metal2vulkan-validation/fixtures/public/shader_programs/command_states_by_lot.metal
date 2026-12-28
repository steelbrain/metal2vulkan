// Owned fixture: a kernel that edits the commands of two indirect command buffers and chooses their
// pipelines too, for the conformance suite's case kernel-command-states-drawn-by-lot. Thread `tid`
// makes the calls that entry `tid` of its list names on one command, in this order: a copy of another
// command, a reset, the pipeline, the buffers, the dispatch, the barrier. The commands run the kernels
// of command_edits_by_lot. Nothing loops, and the kernel reads fixed places.
#include <metal_stdlib>
using namespace metal;

struct Dispatching {
    array<command_buffer, 2> commands;
    array<compute_pipeline_state, 3> pipelines;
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
    // The dispatch's form, its threads or threadgroups, and its threads per threadgroup.
    uint form;
    uint numbers[4];
    uint pipeline;
    uint unused;
};

constant uint EDIT_COPY = 1;
constant uint EDIT_RESET = 2;
constant uint EDIT_BARRIER = 4;
constant uint EDIT_NO_BARRIER = 8;
constant uint EDIT_SLOT = 16;
constant uint EDIT_PIPELINE = 256;

// The words from one place of the bound words to the next, and from one cell to the next.
constant uint PLACE = 64;
constant uint CELL = 8;

// Dispatches `count` threads, or threadgroups, in threadgroups of `size`.
static void dispatch(compute_command command, uint form, uint count, uint size) {
    if (form == 1) {
        command.concurrent_dispatch_threadgroups(uint3(count, 1, 1), uint3(size, 1, 1));
    } else {
        command.concurrent_dispatch_threads(uint3(count, 1, 1), uint3(size, 1, 1));
    }
}

kernel void cs_edit_dispatches(device const Dispatching &dispatching [[buffer(0)]],
                               device const Edit *edits [[buffer(1)]],
                               constant uint *constants [[buffer(2)]],
                               device uint *cells [[buffer(3)]], device uint *runs [[buffer(4)]],
                               uint tid [[thread_position_in_grid]]) {
    device const Edit &edit = edits[tid];
    compute_command command(dispatching.commands[edit.buffer], edit.at);
    if (edit.calls & EDIT_COPY) {
        command.copy_command(
            compute_command(dispatching.commands[edit.copied_buffer], edit.copied_at));
    }
    if (edit.calls & EDIT_RESET) {
        command.reset();
    }
    if (edit.calls & EDIT_PIPELINE) {
        command.set_compute_pipeline_state(dispatching.pipelines[edit.pipeline]);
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
