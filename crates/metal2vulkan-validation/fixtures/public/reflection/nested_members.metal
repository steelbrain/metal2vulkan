// Owned fixture: what an argument buffer's members reflect as where the type says less than its
// layout: arrays of structs that hold resources through another struct, with a constant among them
// and without, pointers to a `constant` type of 1 and of 2 bytes, and a pointer to an atomic; and,
// as arguments, an atomic buffer and threadgroup memory of no type. Written for this repository;
// no third-party source. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct Leaf {
    texture2d<float> image [[id(0)]];
    device uint *words [[id(1)]];
};

struct Mixed {
    texture2d<float> image [[id(0)]];
    float scale [[id(1)]];
};

struct HoldsLeaf {
    Leaf leaf [[id(0)]];
};

struct HoldsMixed {
    Mixed mixed [[id(0)]];
};

struct HoldsLeaves {
    Leaf leaves [[id(0)]][2];
    sampler s [[id(4)]];
};

struct NestedMembers {
    HoldsLeaf resources [[id(0)]][2];
    HoldsMixed with_constant [[id(4)]][2];
    HoldsLeaves arrays [[id(8)]][2];
    constant uchar *bytes [[id(20)]];
    constant half *halves [[id(21)]];
    device atomic_uint *counters [[id(22)]];
};

kernel void reflection_nested_members(constant NestedMembers &args [[buffer(0)]],
                                      device atomic_uint *counter [[buffer(1)]],
                                      threadgroup void *scratch [[threadgroup(0)]],
                                      uint tid [[thread_position_in_grid]],
                                      uint lid [[thread_index_in_threadgroup]]) {
    threadgroup uint *words = static_cast<threadgroup uint *>(scratch);
    words[lid] = args.bytes[tid];
    atomic_fetch_add_explicit(counter, words[lid], memory_order_relaxed);
    atomic_fetch_add_explicit(args.counters, uint(args.halves[tid]), memory_order_relaxed);
    args.resources[1].leaf.words[tid] = args.resources[0].leaf.image.get_width();
    args.arrays[1].leaves[1].words[tid] = uint(args.with_constant[1].mixed.scale);
}
