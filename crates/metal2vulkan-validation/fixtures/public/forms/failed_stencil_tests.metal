// Owned fixture: two draws over each other whose second one fails its stencil test where the first
// stands, into two targets, and the kernels that read each sample of what they left.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

constant bool writes [[function_constant(0)]];

struct Corner {
    float4 position [[position]];
    uint draw [[flat]];
};

// A corner in pixels of a target of 8x8 texels, from its top left.
vertex Corner fst_corner(uint corner [[vertex_id]], constant float2 *corners [[buffer(0)]],
                         constant uint &draw [[buffer(1)]]) {
    float2 at = corners[corner];
    return {float4(at.x / 4 - 1, 1 - at.y / 4, 0.5, 1), draw};
}

struct Texels {
    float4 first [[color(0)]];
    float4 second [[color(1)]];
};

// The first draw is red, the second green.
static float4 of_draw(uint draw) {
    return float4(draw == 0, draw != 0, 0, 1);
}

static void note(device uint *written, Corner in) {
    uint2 at = uint2(in.position.xy);
    written[in.draw * 64 + at.y * 8 + at.x] = in.draw + 1;
}

fragment Texels fst_plain(Corner in [[stage_in]],
                          device uint *written [[buffer(0), function_constant(writes)]]) {
    if (writes) {
        note(written, in);
    }
    return {of_draw(in.draw), of_draw(in.draw)};
}

// The same, the first target's blue kept by reading it.
fragment Texels fst_fetching(Corner in [[stage_in]], float4 held [[color(0)]],
                             device uint *written [[buffer(0), function_constant(writes)]]) {
    if (writes) {
        note(written, in);
    }
    float4 mine = of_draw(in.draw);
    return {float4(mine.rg, held.b, mine.a), mine};
}

// The samples of a texel, one behind the other.
kernel void fst_samples(texture2d_ms<float> of [[texture(0)]], device float4 *out [[buffer(1)]],
                        uint2 at [[thread_position_in_grid]]) {
    for (uint sample = 0; sample < 4; ++sample) {
        out[(at.y * 8 + at.x) * 4 + sample] = of.read(at, sample);
    }
}
kernel void fst_stencil_samples(texture2d_ms<uint> of [[texture(0)]],
                                device uint *out [[buffer(1)]],
                                uint2 at [[thread_position_in_grid]]) {
    for (uint sample = 0; sample < 4; ++sample) {
        out[(at.y * 8 + at.x) * 4 + sample] = of.read(at, sample).x;
    }
}
kernel void fst_texels(texture2d<float> of [[texture(0)]], device float4 *out [[buffer(1)]],
                       uint2 at [[thread_position_in_grid]]) {
    out[at.y * 8 + at.x] = of.read(at);
}
kernel void fst_stencil(texture2d<uint> of [[texture(0)]], device uint *out [[buffer(1)]],
                        uint2 at [[thread_position_in_grid]]) {
    out[at.y * 8 + at.x] = of.read(at).x;
}
