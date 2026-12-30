// Structures that hold pointers and resources, taken as an array of no length by reference, by a
// pointer and by a plain reference. Apple's compiler describes the first as plain data, without an
// argument index for any member, and the other two as argument buffers. Each kernel reads one word,
// so that every buffer counts as used. Read by the conformance suite's reflection cases alone.
#include <metal_stdlib>
using namespace metal;

struct Pair {
    uint key;
    uint load;
};

struct Holder {
    constant Pair *pairs;
    device uint *words;
    const device float4 *lanes;
    uint at;
};

struct Rows {
    constant Pair (&open)[];
    constant Pair (&four)[4];
    uint count;
};

struct Shown {
    texture2d<float> image;
    sampler how;
    uint at;
};

// Pointers whose eight bytes are as many as the number they lead to, so that no size tells the two
// apart, beside numbers of the same types held by value.
struct Alike {
    device ulong *longs;
    ulong long_own;
    constant float2 *pairs;
    float2 pair_own;
    constant float4x4 *turns;
    device void *any;
    device atomic_uint *count;
    device uint *two[2];
    Pair own;
};

// The compiler takes a pointer to pointers as a member of the first kind alone.
struct Rowed {
    constant Pair *constant *rows;
    uint own;
};

struct Objects {
    depth2d<float> depth;
    texture_buffer<uint, access::read_write> texels;
    array<texture2d<half>, 3> many;
    array<sampler, 2> hows;
    visible_function_table<uint(uint)> table;
    command_buffer commands;
};

kernel void ah_open(constant Holder (&held [[buffer(0)]])[], device uint *out [[buffer(1)]]) {
    out[0] = held[1].at + held[1].pairs[2].load;
}

kernel void ah_open_device(const device Holder (&held [[buffer(0)]])[], device uint *out [[buffer(1)]]) {
    out[0] = held[1].at + held[1].words[2];
}

kernel void ah_pointer(device Holder *held [[buffer(0)]], device uint *out [[buffer(1)]]) {
    out[0] = held[1].at + held[1].pairs[2].load;
}

kernel void ah_reference(constant Holder &held [[buffer(0)]], device uint *out [[buffer(1)]]) {
    out[0] = held.at + held.pairs[2].load;
}

kernel void ah_rows(constant Rows (&held [[buffer(0)]])[], device uint *out [[buffer(1)]]) {
    out[0] = held[1].count + held[1].open[2].load + held[1].four[3].key;
}

kernel void ah_shown(constant Shown (&held [[buffer(0)]])[], device uint *out [[buffer(1)]]) {
    out[0] = held[1].at + held[1].image.get_width();
}

kernel void ah_alike(constant Alike (&held [[buffer(0)]])[], device uint *out [[buffer(1)]]) {
    out[0] = uint(held[1].longs[2] + held[1].long_own) + uint(held[1].pairs[1].y + held[1].pair_own.x) + held[1].own.load;
}

kernel void ah_alike_pointer(constant Alike *held [[buffer(0)]], device uint *out [[buffer(1)]]) {
    out[0] = uint(held[1].longs[2] + held[1].long_own) + uint(held[1].pairs[1].y + held[1].pair_own.x) + held[1].own.load;
}

kernel void ah_objects(constant Objects (&held [[buffer(0)]])[], device uint *out [[buffer(1)]]) {
    out[0] = held[1].depth.get_width() + held[1].texels.get_width() + held[1].many[2].get_width();
}

kernel void ah_rowed(constant Rowed (&held [[buffer(0)]])[], device uint *out [[buffer(1)]]) {
    out[0] = held[1].rows[1][2].load + held[1].own;
}
