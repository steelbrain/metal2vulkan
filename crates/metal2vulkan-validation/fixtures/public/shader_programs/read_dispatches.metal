// Owned fixture: compute commands to which a kernel gives their pipeline state, threadgroup sizes of
// which it names some and reads others from a buffer, and threadgroup memory of a length it reads.
//
// Each encoding kernel runs one thread. Buffer 1 holds a `uint4` a command, buffer 2 the words the
// commands write, 64 a command, which is its kernel buffer 0.
//   rdd_encode, rdd_encode_ordered: seven commands. The first five are in threadgroups of 8 by 1, 4
//     by 2, 8 by 1, 4 by 2 and 16 by 1, named here; the sixth is in threadgroups of the three words of
//     its plan, and the seventh covers as many threads as its plan's last word says by those of its
//     first three. The others dispatch as many threadgroups as their plan's last word says. The states
//     alternate between the two `sizes` holds. `ordered`: all bind the words from 0 on, each command
//     behind a barrier.
//   rdd_encode_again: the sixth command alone.
//   rdd_encode_bare: command 0 of a buffer whose commands take their state and their buffers from
//     the encoder: as many threadgroups as its plan's last word says, of its first three.
//   rdd_encode_memory: `count` commands in threadgroups of 4 by 1, each with threadgroup memory of its
//     plan's first word of bytes at the index its second word says.
// What they run: `rdd_sizes`, `rdd_turned`: thread `gid` of the grid's first row writes 10000 times
// its threadgroup's threads along x, 1000 times those along y, 100 times its threadgroup's position
// and its own position there to word `gid`, `rdd_turned` one more. `rdd_step`, `rdd_leap`: the thread
// of position 0 makes word 0 three times it, or five times, and adds its threadgroup's threads along
// x. `rdd_fill`: each threadgroup fills the words of its threadgroup memory, as many as word 63 of
// its buffer says, and writes their sum to word `group`; `rdd_fill_second` the memory at index 1.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct RddCommands {
    command_buffer commands;
    compute_pipeline_state states[2];
};

// Command `at`, reset and given its state and its words.
template <bool ordered>
static compute_command given(device const RddCommands &encoder, device uint *out, uint at) {
    compute_command command(encoder.commands, at);
    command.reset();
    command.set_compute_pipeline_state(encoder.states[at & 1]);
    if (ordered) {
        command.set_kernel_buffer(out, 0);
        command.set_barrier();
    } else {
        command.set_kernel_buffer(out + 64 * at, 0);
    }
    return command;
}

template <bool ordered>
static void encode(device const RddCommands &encoder, constant uint4 *plans, device uint *out) {
    given<ordered>(encoder, out, 0)
        .concurrent_dispatch_threadgroups(uint3(plans[0].w, 1, 1), uint3(8, 1, 1));
    given<ordered>(encoder, out, 1)
        .concurrent_dispatch_threadgroups(uint3(plans[1].w, 1, 1), uint3(4, 2, 1));
    given<ordered>(encoder, out, 2)
        .concurrent_dispatch_threadgroups(uint3(plans[2].w, 1, 1), uint3(8, 1, 1));
    given<ordered>(encoder, out, 3)
        .concurrent_dispatch_threadgroups(uint3(plans[3].w, 1, 1), uint3(4, 2, 1));
    given<ordered>(encoder, out, 4)
        .concurrent_dispatch_threadgroups(uint3(plans[4].w, 1, 1), uint3(16, 1, 1));
    given<ordered>(encoder, out, 5)
        .concurrent_dispatch_threadgroups(uint3(plans[5].w, 1, 1), plans[5].xyz);
    given<ordered>(encoder, out, 6)
        .concurrent_dispatch_threads(uint3(plans[6].w, 1, 1), plans[6].xyz);
}

kernel void rdd_encode(device const RddCommands &encoder [[buffer(0)]],
                       constant uint4 *plans [[buffer(1)]],
                       device uint *out [[buffer(2)]]) {
    encode<false>(encoder, plans, out);
}

kernel void rdd_encode_ordered(device const RddCommands &encoder [[buffer(0)]],
                               constant uint4 *plans [[buffer(1)]],
                               device uint *out [[buffer(2)]]) {
    encode<true>(encoder, plans, out);
}

kernel void rdd_encode_again(device const RddCommands &encoder [[buffer(0)]],
                             constant uint4 *plans [[buffer(1)]]) {
    compute_command command(encoder.commands, 5);
    uint4 plan = plans[5];
    command.concurrent_dispatch_threadgroups(uint3(plan.w, 1, 1), plan.xyz);
}

kernel void rdd_encode_bare(device const RddCommands &encoder [[buffer(0)]],
                            constant uint4 *plans [[buffer(1)]]) {
    compute_command command(encoder.commands, 0);
    command.concurrent_dispatch_threadgroups(uint3(plans[0].w, 1, 1), plans[0].xyz);
}

kernel void rdd_encode_memory(device const RddCommands &encoder [[buffer(0)]],
                              constant uint4 *plans [[buffer(1)]],
                              device uint *out [[buffer(2)]],
                              constant uint &count [[buffer(3)]]) {
    for (uint at = 0; at < min(count, 8u); at++) {
        compute_command command(encoder.commands, at);
        command.reset();
        uint4 plan = plans[at];
        command.set_compute_pipeline_state(encoder.states[plan.y & 1]);
        command.set_kernel_buffer(out + 64 * at, 0);
        command.set_threadgroup_memory_length(plan.x, plan.y);
        command.concurrent_dispatch_threadgroups(uint3(plan.w, 1, 1), uint3(4, 1, 1));
    }
}

static uint shown(uint3 threads, uint3 group, uint3 local) {
    return 10000 * threads.x + 1000 * threads.y + 100 * group.x + local.x;
}

kernel void rdd_sizes(device uint *out [[buffer(0)]],
                      uint3 threads [[threads_per_threadgroup]],
                      uint3 group [[threadgroup_position_in_grid]],
                      uint3 local [[thread_position_in_threadgroup]],
                      uint3 gid [[thread_position_in_grid]]) {
    if (gid.y == 0 && gid.z == 0) {
        out[gid.x] = shown(threads, group, local);
    }
}

kernel void rdd_turned(device uint *out [[buffer(0)]],
                       uint3 threads [[threads_per_threadgroup]],
                       uint3 group [[threadgroup_position_in_grid]],
                       uint3 local [[thread_position_in_threadgroup]],
                       uint3 gid [[thread_position_in_grid]]) {
    if (gid.y == 0 && gid.z == 0) {
        out[gid.x] = shown(threads, group, local) + 1;
    }
}

kernel void rdd_step(device uint *out [[buffer(0)]],
                     uint3 threads [[threads_per_threadgroup]],
                     uint3 gid [[thread_position_in_grid]]) {
    if (all(gid == 0)) {
        out[0] = 3 * out[0] + threads.x;
    }
}

kernel void rdd_leap(device uint *out [[buffer(0)]],
                     uint3 threads [[threads_per_threadgroup]],
                     uint3 gid [[thread_position_in_grid]]) {
    if (all(gid == 0)) {
        out[0] = 5 * out[0] + threads.x;
    }
}

static void fill(device uint *out, threadgroup uint *words, uint group, uint local) {
    uint count = min(out[63], 64u);
    for (uint at = local; at < count; at += 4) {
        words[at] = 7 * at + 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local == 0) {
        uint sum = 0;
        for (uint at = 0; at < count; at++) {
            sum += words[at];
        }
        out[group] = sum;
    }
}

kernel void rdd_fill(device uint *out [[buffer(0)]],
                     threadgroup uint *words [[threadgroup(0)]],
                     uint group [[threadgroup_position_in_grid]],
                     uint local [[thread_index_in_threadgroup]]) {
    fill(out, words, group, local);
}

kernel void rdd_fill_second(device uint *out [[buffer(0)]],
                            threadgroup uint *words [[threadgroup(1)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint local [[thread_index_in_threadgroup]]) {
    fill(out, words, group, local);
}
