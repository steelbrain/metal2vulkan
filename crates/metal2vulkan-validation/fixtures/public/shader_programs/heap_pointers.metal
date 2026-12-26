// Resources of a heap reached through an argument buffer alone: words by address and a texture by
// its handle, by a kernel, a vertex function and a fragment function.
#include <metal_stdlib>
using namespace metal;

struct Reached {
    device uint4 *words;
    texture2d<uint, access::read> texels;
};

struct Written {
    device uint4 *words;
    texture2d<uint, access::write> texels;
};

struct Placed {
    float4 at [[position]];
    uint4 word [[flat]];
};

// A triangle over the target, its corners the first three words' x and y in 1/16ths.
vertex Placed hp_vertex(uint v [[vertex_id]], constant Reached &from [[buffer(0)]]) {
    const uint4 word = from.words[v];
    return {float4(float2(word.xy) / 16.0 - 1.0, 0, 1), from.words[3]};
}

fragment uint4 hp_fragment(Placed in [[stage_in]], constant Reached &from [[buffer(0)]]) {
    const uint2 at = uint2(in.at.xy);
    return from.texels.read(at) + from.words[4 + (at.x & 3)] + in.word;
}

kernel void hp_read(constant Reached &from [[buffer(0)]], device uint4 *out [[buffer(1)]],
                    uint2 at [[thread_position_in_grid]]) {
    out[at.y * 8 + at.x] = from.texels.read(at) + from.words[at.x];
}

kernel void hp_write(constant Written &into [[buffer(0)]], constant uint4 &seed [[buffer(1)]],
                     uint2 at [[thread_position_in_grid]]) {
    into.texels.write(seed + uint4(at, at.y * 8 + at.x, 0), at);
    if (at.y == 0) {
        into.words[at.x] = seed * (at.x + 1);
    }
}
