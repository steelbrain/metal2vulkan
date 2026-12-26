// Owned fixture: compute commands a kernel encodes at threadgroup sizes of its own, and the kernels
// they run. Buffer 1 of an encoding kernel holds a `uint4` a command: the grid's width, a choice, and
// the command's kind (0 threadgroups, 1 threads, 2 a reset). Command `tid` binds 32 words of buffer 2,
// from word `32 * tid` on, as its kernel buffer 0, and dispatches:
//   isd_encode: in threadgroups of 4 by 1 where the choice is 0, of 8 by 1 where it is 1, and of 2
//     by 2 where it is another, all three named here;
//   isd_encode_one: in threadgroups of 4 by 1;
//   isd_encode_read: in threadgroups of the choice by 1, which it reads;
//   isd_encode_many: in threadgroups of 1 more than the choice, below 9, by 3;
//   isd_encode_memory: in threadgroups of 4 by 1, with 16 bytes of threadgroup memory at index 0
//     where the choice is 0 and 64 where it is another;
//   isd_encode_ordered: in threadgroups of 4 by 1, all binding the words from 0 on, each command
//     behind a barrier.
// What they run: `isd_sizes`: thread `gid` of a row writes 10000 times its threadgroup's threads
// along x, 100 times its threadgroup's position and its own position there to word `gid`. `isd_count`:
// it adds each threadgroup's threads, counted in threadgroup memory (index 0), to word
// `threadgroup`. `isd_step`: a thread of position 0 makes word 0 three times it and one more.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct IsdCommands {
    command_buffer commands;
};

static void dispatch(compute_command command, uint4 plan, uint3 size) {
    if (plan.z == 1) {
        command.concurrent_dispatch_threads(uint3(plan.x, 1, 1), size);
    } else {
        command.concurrent_dispatch_threadgroups(uint3(plan.x, 1, 1), size);
    }
}

kernel void isd_encode(device const IsdCommands &encoder [[buffer(0)]],
                       constant uint4 *plans [[buffer(1)]],
                       device uint *out [[buffer(2)]],
                       uint tid [[thread_position_in_grid]]) {
    compute_command command(encoder.commands, tid);
    uint4 plan = plans[tid];
    if (plan.z == 2) {
        command.reset();
        return;
    }
    command.set_kernel_buffer(out + 32 * tid, 0);
    if (plan.y == 0) {
        dispatch(command, plan, uint3(4, 1, 1));
    } else if (plan.y == 1) {
        dispatch(command, plan, uint3(8, 1, 1));
    } else {
        dispatch(command, plan, uint3(2, 2, 1));
    }
}

kernel void isd_encode_one(device const IsdCommands &encoder [[buffer(0)]],
                           constant uint4 *plans [[buffer(1)]],
                           device uint *out [[buffer(2)]],
                           uint tid [[thread_position_in_grid]]) {
    compute_command command(encoder.commands, tid);
    command.set_kernel_buffer(out + 32 * tid, 0);
    dispatch(command, plans[tid], uint3(4, 1, 1));
}

kernel void isd_encode_read(device const IsdCommands &encoder [[buffer(0)]],
                            constant uint4 *plans [[buffer(1)]],
                            device uint *out [[buffer(2)]],
                            uint tid [[thread_position_in_grid]]) {
    compute_command command(encoder.commands, tid);
    uint4 plan = plans[tid];
    command.set_kernel_buffer(out + 32 * tid, 0);
    dispatch(command, plan, uint3(plan.y, 1, 1));
}

kernel void isd_encode_many(device const IsdCommands &encoder [[buffer(0)]],
                            constant uint4 *plans [[buffer(1)]],
                            device uint *out [[buffer(2)]],
                            uint tid [[thread_position_in_grid]]) {
    compute_command command(encoder.commands, tid);
    uint4 plan = plans[tid];
    command.set_kernel_buffer(out + 32 * tid, 0);
    switch (plan.y) {
        case 0: dispatch(command, plan, uint3(1, 3, 1)); break;
        case 1: dispatch(command, plan, uint3(2, 3, 1)); break;
        case 2: dispatch(command, plan, uint3(3, 3, 1)); break;
        case 3: dispatch(command, plan, uint3(4, 3, 1)); break;
        case 4: dispatch(command, plan, uint3(5, 3, 1)); break;
        case 5: dispatch(command, plan, uint3(6, 3, 1)); break;
        case 6: dispatch(command, plan, uint3(7, 3, 1)); break;
        case 7: dispatch(command, plan, uint3(8, 3, 1)); break;
        default: dispatch(command, plan, uint3(9, 3, 1)); break;
    }
}

kernel void isd_encode_memory(device const IsdCommands &encoder [[buffer(0)]],
                              constant uint4 *plans [[buffer(1)]],
                              device uint *out [[buffer(2)]],
                              uint tid [[thread_position_in_grid]]) {
    compute_command command(encoder.commands, tid);
    uint4 plan = plans[tid];
    command.set_kernel_buffer(out + 32 * tid, 0);
    if (plan.y == 0) {
        command.set_threadgroup_memory_length(16, 0);
    } else {
        command.set_threadgroup_memory_length(64, 0);
    }
    dispatch(command, plan, uint3(4, 1, 1));
}

kernel void isd_encode_ordered(device const IsdCommands &encoder [[buffer(0)]],
                               constant uint4 *plans [[buffer(1)]],
                               device uint *out [[buffer(2)]],
                               uint tid [[thread_position_in_grid]]) {
    compute_command command(encoder.commands, tid);
    command.set_kernel_buffer(out, 0);
    command.set_barrier();
    dispatch(command, plans[tid], uint3(4, 1, 1));
}

kernel void isd_sizes(device uint *out [[buffer(0)]],
                      uint3 threads [[threads_per_threadgroup]],
                      uint3 group [[threadgroup_position_in_grid]],
                      uint3 local [[thread_position_in_threadgroup]],
                      uint3 gid [[thread_position_in_grid]]) {
    if (gid.y == 0) {
        out[gid.x] = 10000 * threads.x + 100 * group.x + local.x;
    }
}

kernel void isd_count(device atomic_uint *out [[buffer(0)]],
                     threadgroup atomic_uint *count [[threadgroup(0)]],
                     uint group [[threadgroup_position_in_grid]],
                     uint local [[thread_index_in_threadgroup]]) {
    if (local == 0) {
        atomic_store_explicit(count, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_fetch_add_explicit(count, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local == 0) {
        uint held = atomic_load_explicit(count, memory_order_relaxed);
        atomic_fetch_add_explicit(&out[group], held, memory_order_relaxed);
    }
}

kernel void isd_step(device uint *out [[buffer(0)]],
                     uint gid [[thread_position_in_grid]]) {
    if (gid == 0) {
        out[0] = 3 * out[0] + 1;
    }
}
