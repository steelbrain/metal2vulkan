// Owned fixture: structures passed by value and returned by functions that are not inlined, out of
// thread, threadgroup and device memory, one inside another and one of a table, and matrices made from
// lists of columns, in a library of MSL 4.1 built without optimization, whose compiler copies each
// through a pointer of no stated address space. Read by the conformance suite's `shader_words` family.
// Written for this repository; no third-party source. Loop-free.
// metal-std: metal4.1
// metal-optimize: off
#include <metal_stdlib>
using namespace metal;

struct Part {
    float2 place;
    int count;
    short lanes[3];
    bool kept;
};
struct Whole {
    Part parts[2];
    uchar4 bytes;
    float3 last;
};

__attribute__((noinline)) static Part turned(Part part, uint by) {
    part.place = part.place.yx;
    part.count += int(by);
    part.lanes[by % 3] = short(part.count);
    part.kept = !part.kept;
    return part;
}
__attribute__((noinline)) static float total(Whole whole, uint at) {
    Part part = turned(whole.parts[at & 1], at);
    whole.bytes.x += 1;
    return part.place.x * 2 + part.place.y + float(part.count) + float(part.lanes[at % 3]) +
           float(whole.bytes.x) + whole.last.z + (part.kept ? 0.5 : 0);
}
__attribute__((noinline)) static float corner(float3x3 matrix, uint at) {
    return matrix[at % 3][(at + 1) % 3];
}

static Part made(uint tid) {
    Part part = { float2(tid, 3), int(tid) * 5, { 1, short(tid), 7 }, tid > 2 };
    return part;
}

// A structure passed and returned, and the caller's own left as it was.
kernel void struct_passed(device float *out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    Part part = made(tid);
    Part other = turned(turned(part, tid), 1);
    out[tid] = other.place.x + float(other.count * 100 + part.count) + float(other.lanes[1]) +
               (other.kept == part.kept ? 0.25 : 0);
}

// One that holds others, changed by the function it is passed to.
kernel void struct_of_structs_passed(device float *out [[buffer(0)]],
                                     uint tid [[thread_position_in_grid]]) {
    Whole whole = { { made(tid), made(tid + 9) }, uchar4(tid, 2, 3, 4), float3(1, 2, tid) };
    out[tid] = total(whole, tid) + float(whole.bytes.x) * 1000;
}

// One out of a buffer and one out of threadgroup memory.
kernel void struct_passed_from_memory(device float *out [[buffer(0)]],
                                      device const Part *in [[buffer(1)]],
                                      threadgroup Part *shared [[threadgroup(0)]],
                                      uint tid [[thread_position_in_grid]],
                                      uint lane [[thread_index_in_threadgroup]]) {
    shared[lane] = made(tid + 4);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Part first = turned(in[tid & 1], tid);
    Part second = turned(shared[(lane + 1) % 4], tid);
    out[tid] = first.place.y + float(first.count) + float(second.count * 100) + second.place.y;
}

// An empty one, and one the word chooses.
kernel void struct_chosen_and_passed(device float *out [[buffer(0)]],
                                     uint tid [[thread_position_in_grid]]) {
    Part part = made(tid);
    Part empty = {};
    Part other = turned(tid % 3 == 0 ? empty : part, tid);
    out[tid] = other.place.x + float(other.count) + float(other.lanes[2]) * 100;
}

// Matrices made from lists, passed on, and one worked out of two.
kernel void matrices_listed_and_passed(device float *out [[buffer(0)]],
                                       uint tid [[thread_position_in_grid]]) {
    float3x3 matrix = float3x3(float3(tid), float3(1, 2, 3), float3(4, tid + 1, 6));
    float3x3 other = transpose(matrix);
    other[tid % 3][1] = 9;
    out[tid] = corner(matrix, tid) + corner(other, tid + 1) * 100 + (other * float3(1, 2, 4)).y;
}
