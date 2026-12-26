// Owned fixture: a kernel that encodes compute commands into the command buffer it chooses as it
// runs, among those an argument buffer names. Buffer 1 holds a `uint4` a thread: the command's
// grid's width and which of the two buffers it goes into, 0 or 1. Thread `tid` encodes command
// `tid`, which binds 32 words of buffer 2 from word `32 * tid` on as its kernel buffer 0 and runs in
// threadgroups of 4 by 1:
//   icc_chosen: into one of two members, by a condition;
//   icc_indexed: into an element of an array member;
//   icc_kept: into an element of an array of the kernel's own, which holds the two members;
//   icc_swapped: command `tid` of both buffers, the two exchanged between a loop's turns, the
//     second of a grid twice as wide;
//   icc_sized: into one of two members, at the last command but `tid` by the buffer's own size.
// `icc_marks`, which they run: thread `gid` writes 1 more than its position to word `gid`.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct IccCommands {
    command_buffer first;
    command_buffer second;
    array<command_buffer, 2> both;
};

static void encode(command_buffer into, uint at, uint width, device uint *out) {
    compute_command command(into, at);
    command.set_kernel_buffer(out, 0);
    command.concurrent_dispatch_threads(uint3(width, 1, 1), uint3(4, 1, 1));
}

kernel void icc_chosen(device const IccCommands &held [[buffer(0)]],
                       constant uint4 *plans [[buffer(1)]],
                       device uint *out [[buffer(2)]],
                       uint tid [[thread_position_in_grid]]) {
    uint4 plan = plans[tid];
    encode(plan.y == 0 ? held.first : held.second, tid, plan.x, out + 32 * tid);
}

kernel void icc_indexed(device const IccCommands &held [[buffer(0)]],
                        constant uint4 *plans [[buffer(1)]],
                        device uint *out [[buffer(2)]],
                        uint tid [[thread_position_in_grid]]) {
    uint4 plan = plans[tid];
    encode(held.both[plan.y], tid, plan.x, out + 32 * tid);
}

kernel void icc_kept(device const IccCommands &held [[buffer(0)]],
                     constant uint4 *plans [[buffer(1)]],
                     device uint *out [[buffer(2)]],
                     uint tid [[thread_position_in_grid]]) {
    uint4 plan = plans[tid];
    command_buffer kept[2] = {held.first, held.second};
    encode(kept[plan.y], tid, plan.x, out + 32 * tid);
}

kernel void icc_swapped(device const IccCommands &held [[buffer(0)]],
                        constant uint4 *plans [[buffer(1)]],
                        device uint *out [[buffer(2)]],
                        uint tid [[thread_position_in_grid]]) {
    uint4 plan = plans[tid];
    command_buffer next = held.both[plan.y];
    command_buffer other = held.both[1 - plan.y];
    for (uint turn = 1; turn <= plan.z; turn++) {
        encode(next, tid, plan.x * turn, out + 32 * tid);
        command_buffer last = next;
        next = other;
        other = last;
    }
}

kernel void icc_sized(device const IccCommands &held [[buffer(0)]],
                      constant uint4 *plans [[buffer(1)]],
                      device uint *out [[buffer(2)]],
                      uint tid [[thread_position_in_grid]]) {
    uint4 plan = plans[tid];
    command_buffer into = plan.y == 0 ? held.first : held.second;
    encode(into, uint(into.size()) - 1 - tid, plan.x, out + 32 * tid);
}

kernel void icc_marks(device uint *out [[buffer(0)]],
                      uint gid [[thread_position_in_grid]]) {
    out[gid] = gid + 1;
}
