// Members of an argument buffer that refer to arrays, to argument buffers and to structures of
// little: by a pointer and by a plain reference, of handles alone, of pointers alone, of numbers,
// and an empty structure. An array of a known length holds numbers alone here: the compiler takes
// no member that refers to a known number of argument buffers. Each kernel reads one word, so that
// every buffer counts as used. Read by the conformance suite's reflection cases alone.
#include <metal_stdlib>
using namespace metal;

struct Inner {
    texture2d<float> image;
    constant uint *words;
    uint at;
};

struct Handles {
    texture2d<float> image;
    sampler how;
};

struct Pointers {
    constant uint *words;
    device float *more;
};

struct Nothing {};

struct Counted {
    constant Inner (&open)[];
    constant Inner *many;
    constant Inner &one;
    constant Pointers (&all_pairs)[];
    constant Pointers *pair;
    uint at;
};

struct Little {
    constant Handles (&every)[];
    constant Handles *handles;
    constant Nothing *nothing;
    device uint (&four)[4];
    device uint (&open)[];
    constant float4x4 (&turns)[2];
    device packed_float3 (&points)[5];
    device atomic_uint (&counts)[3];
    uint at;
};

kernel void ai_counted(constant Counted &held [[buffer(0)]], device uint *out [[buffer(1)]]) {
    out[0] = held.at;
}

kernel void ai_little(constant Little &held [[buffer(0)]], device uint *out [[buffer(1)]]) {
    out[0] = held.at;
}

kernel void ai_counted_open(constant Counted (&held [[buffer(0)]])[],
                            device uint *out [[buffer(1)]]) {
    out[0] = held[1].at;
}
