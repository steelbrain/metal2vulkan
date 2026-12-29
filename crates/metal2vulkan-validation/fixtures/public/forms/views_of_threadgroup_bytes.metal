// Owned fixture: threadgroup memory handed over as bytes, which one kernel sees as numbers of two
// or three types.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// The room holds a table of 16 words and, behind it, a row of 32 bytes; the threads fill both
// together. Each thread then takes one word of the table apart through a pointer to bytes. A bit of
// one byte of the row takes the byte of its place below zero.
template <typename Word>
kernel void takes_a_word_apart(constant uint *picks [[buffer(0)]], constant Word *words [[buffer(1)]],
                               constant uchar *marks [[buffer(2)]], device int *out [[buffer(3)]],
                               threadgroup char *room [[threadgroup(0)]],
                               uint at [[thread_position_in_grid]],
                               uint t [[thread_index_in_threadgroup]],
                               uint threads [[threads_per_threadgroup]]) {
    threadgroup Word *table = (threadgroup Word *)room;
    threadgroup uchar *row = (threadgroup uchar *)(table + 16);
    for (uint i = t; i < 16; i += threads) table[i] = words[i];
    for (uint i = t; i < 32; i += threads) row[i] = marks[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pick = picks[at];
    const threadgroup uchar *bytes = (const threadgroup uchar *)(table + (pick & 15));
    uint mark = row[(pick >> 4) & 31];
    int sum = 0;
    for (uint i = 0; i < sizeof(Word); ++i) {
        int part = int(bytes[i]) * int(i + 1);
        sum += (mark >> i) & 1 ? -part : part;
    }
    out[at] = sum;
}
template [[host_name("takes_a_long_apart")]] kernel void takes_a_word_apart<ulong>(
    constant uint *, constant ulong *, constant uchar *, device int *, threadgroup char *, uint, uint, uint);
template [[host_name("takes_an_int_apart")]] kernel void takes_a_word_apart<uint>(
    constant uint *, constant uint *, constant uchar *, device int *, threadgroup char *, uint, uint, uint);

// Each of 32 threads writes one byte, all at once; the bytes are then read as wider numbers.
struct Joined {
    ulong of_eight;
    uint of_four;
    ushort of_two;
    ushort kept;
    float of_a_half;
    float of_a_float;
};
kernel void joins_bytes_written_apart(constant uchar *bytes [[buffer(0)]], device Joined *out [[buffer(1)]],
                                      threadgroup char *room [[threadgroup(0)]],
                                      uint t [[thread_index_in_threadgroup]]) {
    ((threadgroup uchar *)room)[t] = bytes[t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device Joined &joined = out[t];
    joined.of_eight = ((threadgroup ulong *)room)[t / 8];
    joined.of_four = ((threadgroup uint *)room)[t / 4];
    joined.of_two = ((threadgroup ushort *)room)[t / 2];
    joined.of_a_half = ((threadgroup half *)room)[t / 2];
    joined.of_a_float = ((threadgroup float *)room)[t / 4];
}

// Two blocks of halves with eight sums behind them. A thread writes one column and its sum, and
// reads what the others wrote: one number of a block, a block whole, and the sums four at a time.
kernel void blocks_and_their_sums(constant half4 *columns [[buffer(0)]], device float4 *out [[buffer(1)]],
                                  threadgroup char *room [[threadgroup(0)]],
                                  uint t [[thread_index_in_threadgroup]]) {
    threadgroup half4x4 *blocks = (threadgroup half4x4 *)room;
    threadgroup float *sums = (threadgroup float *)(blocks + 2);
    half4 column = columns[t];
    blocks[t / 4][t % 4] = column;
    sums[t] = dot(float4(column), float4(1.0f));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const threadgroup half *cells = (const threadgroup half *)room;
    out[3 * t] = float4(cells[t], cells[t + 8], cells[t + 16], cells[31 - t]);
    out[3 * t + 1] = float4x4(blocks[1 - t / 4]) * float4(1.0f, 2.0f, 3.0f, 4.0f);
    out[3 * t + 2] = ((threadgroup float4 *)sums)[t & 1];
}
