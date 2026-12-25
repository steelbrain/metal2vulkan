// Owned fixture: rectangles drawn as the instances of one draw, each with a depth, a facing and a word
// of its own, and the fragment functions that meet beside each other in one pass: functions that read
// the colors they draw into, discard, return a depth, a stencil or a sample mask, or write up to eight
// targets of several types; functions that show a level, a sample or a shape of texture; and kernels
// over counts of samples. Each color is a code of 8 bits or a small number, so nothing rests on how a
// GPU rounds. Written for this repository; no third-party source. Loop-free.
// metal-fast-math: off
#include <metal_stdlib>
using namespace metal;

struct PcBox {
    float4 corners; // from corner xy to corner zw; zw below xy turns no winding, swapped x does
    float depth;
    uint word;
    uint2 unused;
};

struct PcVertex {
    float4 position [[position]];
    uint word [[flat]];
};

// Box `iid` of `boxes`, two triangles of six vertices.
vertex PcVertex pc_boxes(uint vid [[vertex_id]], uint iid [[instance_id]],
                         constant PcBox *boxes [[buffer(0)]]) {
    constant PcBox &box = boxes[iid];
    bool right = vid == 1u || vid == 3u || vid == 4u;
    bool up = vid == 2u || vid == 4u || vid == 5u;
    PcVertex out;
    out.position = float4(right ? box.corners.z : box.corners.x, up ? box.corners.w : box.corners.y,
                          box.depth, 1.0);
    out.word = box.word;
    return out;
}

// What a draw of word `w` makes of a color of 8-bit codes: another code for each code, and another
// again where two draws change places.
static float4 pc_step(float4 color, uint w) {
    uint4 code = uint4(rint(color * 255.0));
    return float4((code * 3u + w + uint4(0u, 1u, 2u, 3u)) & 255u) / 255.0;
}

static float4 pc_codes(uint w) {
    return float4((w + uint4(0u, 85u, 170u, 255u)) & 255u) / 255.0;
}

static bool pc_drops(float4 position) {
    return (uint(position.x) & 3u) == 0u;
}

fragment float4 pc_solid(PcVertex in [[stage_in]]) {
    return pc_codes(in.word);
}

fragment float4 pc_fetch(PcVertex in [[stage_in]], float4 under [[color(0)]]) {
    return pc_step(under, in.word);
}

fragment float4 pc_fetch_discard(PcVertex in [[stage_in]], float4 under [[color(0)]]) {
    if (pc_drops(in.position)) {
        discard_fragment();
    }
    return pc_step(under, in.word);
}

struct PcDepth {
    float4 color [[color(0)]];
    float depth [[depth(any)]];
};

// It returns the depth of its column, 0.25 or 0.75.
fragment PcDepth pc_fetch_depth(PcVertex in [[stage_in]], float4 under [[color(0)]]) {
    PcDepth out;
    out.color = pc_step(under, in.word);
    out.depth = (uint(in.position.x) & 1u) == 0u ? 0.25 : 0.75;
    return out;
}

[[early_fragment_tests]]
fragment float4 pc_fetch_early(PcVertex in [[stage_in]], float4 under [[color(0)]]) {
    return pc_step(under, in.word);
}

struct PcMasked {
    float4 color [[color(0)]];
    uint mask [[sample_mask]];
};

// The samples of the word's high byte, in the codes of its low one.
fragment PcMasked pc_masked(PcVertex in [[stage_in]]) {
    PcMasked out;
    out.color = pc_codes(in.word & 255u);
    out.mask = in.word >> 8;
    return out;
}

fragment PcMasked pc_fetch_masked(PcVertex in [[stage_in]], float4 under [[color(0)]]) {
    PcMasked out;
    out.color = pc_step(under, in.word & 255u);
    out.mask = in.word >> 8;
    return out;
}

struct PcThree {
    float4 first [[color(0)]];
    float4 second [[color(1)]];
    float4 third [[color(2)]];
};

fragment PcThree pc_three(PcVertex in [[stage_in]]) {
    PcThree out;
    out.first = pc_codes(in.word);
    out.second = pc_codes(in.word + 1u);
    out.third = float4(in.word);
    return out;
}

// It reads the second of the three targets it writes.
fragment PcThree pc_three_fetch_second(PcVertex in [[stage_in]], float4 second [[color(1)]]) {
    PcThree out;
    out.first = pc_step(second, in.word + 7u);
    out.second = pc_step(second, in.word);
    out.third = float4(uint4(rint(second * 255.0)));
    return out;
}

struct PcThird {
    float4 third [[color(2)]];
};

// It reads the first two and writes the third alone.
fragment PcThird pc_third_of_two(PcVertex in [[stage_in]], float4 first [[color(0)]],
                                 float4 second [[color(1)]]) {
    PcThird out;
    out.third = float4(uint4(rint(first * 255.0)) * 256u + uint4(rint(second * 255.0)));
    return out;
}

struct PcEight {
    float4 a [[color(0)]];
    float4 b [[color(1)]];
    uint4 c [[color(2)]];
    int4 d [[color(3)]];
    float4 e [[color(4)]];
    half4 f [[color(5)]];
    uint4 g [[color(6)]];
    float4 h [[color(7)]];
};

// Eight targets of three types, from the word `w` of the box: codes, halves of whole numbers and whole
// numbers.
fragment PcEight pc_eight(PcVertex in [[stage_in]]) {
    uint w = in.word;
    PcEight out;
    out.a = pc_codes(w);
    out.b = float4(w) * 0.5 + float4(0.0, 1.0, 2.0, 3.0);
    out.c = uint4(w, w + 1u, w + 2u, w + 3u);
    out.d = int4(int(w), -int(w), int(w) + 100, -100);
    out.e = pc_codes(w + 51u);
    out.f = half4(half(w), 0.0h, 1.0h, 0.5h);
    out.g = uint4(w * 65537u);
    out.h = float4(-float(w), float(w), 0.25, 8.0);
    return out;
}

fragment float4 pc_discard(PcVertex in [[stage_in]]) {
    if (pc_drops(in.position)) {
        discard_fragment();
    }
    return pc_codes(in.word);
}

fragment PcDepth pc_depth(PcVertex in [[stage_in]]) {
    PcDepth out;
    out.color = pc_codes(in.word);
    out.depth = (uint(in.position.x) & 1u) == 0u ? 0.25 : 0.75;
    return out;
}

struct PcStencil {
    float4 color [[color(0)]];
    uint stencil [[stencil]];
};

// Its stencil is the word and the pixel's column.
fragment PcStencil pc_stencil(PcVertex in [[stage_in]]) {
    PcStencil out;
    out.color = pc_codes(in.word);
    out.stencil = in.word + uint(in.position.x);
    return out;
}

// Texel (x, y) of a target, four floats each from `texels`, `width` a row.
fragment float4 pc_texels(PcVertex in [[stage_in]], constant float4 *texels [[buffer(0)]],
                          constant uint &width [[buffer(1)]]) {
    uint2 p = uint2(in.position.xy);
    return texels[p.y * width + p.x];
}

// Sample x % n of texel (x / n, y) of a texture of n samples.
fragment float4 pc_samples(PcVertex in [[stage_in]],
                           texture2d_ms<float, access::read> t [[texture(0)]]) {
    uint2 p = uint2(in.position.xy);
    uint n = t.get_num_samples();
    return t.read(uint2(p.x / n, p.y), p.x % n);
}

// Row y: level y of `t` along its middle row, x of 16 places.
fragment float4 pc_levels(PcVertex in [[stage_in]], texture2d<float> t [[texture(0)]],
                          sampler s [[sampler(0)]]) {
    float2 p = float2(in.position.x / 16.0, 0.5);
    return t.sample(s, p, level(floor(in.position.y)));
}

// What the shapes below are sampled at: pixel x of the target takes place x.
struct PcPlace {
    float4 at;    // the coordinate
    float layer;  // of an array
    float lod;
    float reference;
    float unused;
};

fragment float4 pc_at_volume(PcVertex in [[stage_in]], texture3d<float> t [[texture(0)]],
                             sampler s [[sampler(0)]], constant PcPlace *places [[buffer(0)]]) {
    constant PcPlace &p = places[uint(in.position.x)];
    return t.sample(s, p.at.xyz, level(p.lod));
}

fragment float4 pc_at_array(PcVertex in [[stage_in]], texture2d_array<float> t [[texture(0)]],
                            sampler s [[sampler(0)]], constant PcPlace *places [[buffer(0)]]) {
    constant PcPlace &p = places[uint(in.position.x)];
    return t.sample(s, p.at.xy, uint(p.layer), level(p.lod));
}

fragment float4 pc_at_cube(PcVertex in [[stage_in]], texturecube<float> t [[texture(0)]],
                           sampler s [[sampler(0)]], constant PcPlace *places [[buffer(0)]]) {
    constant PcPlace &p = places[uint(in.position.x)];
    return t.sample(s, p.at.xyz, level(p.lod));
}

fragment float4 pc_at_cubes(PcVertex in [[stage_in]], texturecube_array<float> t [[texture(0)]],
                            sampler s [[sampler(0)]], constant PcPlace *places [[buffer(0)]]) {
    constant PcPlace &p = places[uint(in.position.x)];
    return t.sample(s, p.at.xyz, uint(p.layer), level(p.lod));
}

fragment float4 pc_gather_array(PcVertex in [[stage_in]], texture2d_array<float> t [[texture(0)]],
                                sampler s [[sampler(0)]], constant PcPlace *places [[buffer(0)]]) {
    constant PcPlace &p = places[uint(in.position.x)];
    return t.gather(s, p.at.xy, uint(p.layer));
}

fragment float4 pc_gather_cube(PcVertex in [[stage_in]], texturecube<float> t [[texture(0)]],
                               sampler s [[sampler(0)]], constant PcPlace *places [[buffer(0)]]) {
    constant PcPlace &p = places[uint(in.position.x)];
    return t.gather(s, p.at.xyz);
}

// `t` sampled with the gradients at.xy / 16 along x and at.zw / 16 along y, at its middle.
fragment float4 pc_with_gradients(PcVertex in [[stage_in]], texture2d<float> t [[texture(0)]],
                                  sampler s [[sampler(0)]],
                                  constant PcPlace *places [[buffer(0)]]) {
    constant PcPlace &p = places[uint(in.position.x)];
    return t.sample(s, float2(0.5), gradient2d(p.at.xy / 16.0, p.at.zw / 16.0));
}

fragment float4 pc_compare_array(PcVertex in [[stage_in]], depth2d_array<float> t [[texture(0)]],
                                 sampler s [[sampler(0)]],
                                 constant PcPlace *places [[buffer(0)]]) {
    constant PcPlace &p = places[uint(in.position.x)];
    return float4(t.sample_compare(s, p.at.xy, uint(p.layer), p.reference, level(0.0)), 0.0, 0.0,
                  1.0);
}

fragment float4 pc_compare_cube(PcVertex in [[stage_in]], depthcube<float> t [[texture(0)]],
                                sampler s [[sampler(0)]], constant PcPlace *places [[buffer(0)]]) {
    constant PcPlace &p = places[uint(in.position.x)];
    return float4(t.sample_compare(s, p.at.xyz, p.reference, level(0.0)), 0.0, 0.0, 1.0);
}

fragment float4 pc_gather_compare(PcVertex in [[stage_in]], depth2d<float> t [[texture(0)]],
                                  sampler s [[sampler(0)]],
                                  constant PcPlace *places [[buffer(0)]]) {
    constant PcPlace &p = places[uint(in.position.x)];
    return t.gather_compare(s, p.at.xy, p.reference);
}

fragment float4 pc_gather_compare_array(PcVertex in [[stage_in]],
                                        depth2d_array<float> t [[texture(0)]],
                                        sampler s [[sampler(0)]],
                                        constant PcPlace *places [[buffer(0)]]) {
    constant PcPlace &p = places[uint(in.position.x)];
    return t.gather_compare(s, p.at.xy, uint(p.layer), p.reference);
}

fragment float4 pc_gather_compare_cube(PcVertex in [[stage_in]], depthcube<float> t [[texture(0)]],
                                       sampler s [[sampler(0)]],
                                       constant PcPlace *places [[buffer(0)]]) {
    constant PcPlace &p = places[uint(in.position.x)];
    return t.gather_compare(s, p.at.xyz, p.reference);
}

// The sum of the four counts of `counts`, and four draws' indirect arguments: six vertices, and one
// instance where the draw's count is not zero.
kernel void pc_counts(device const ulong *counts [[buffer(0)]], device uint *sum [[buffer(1)]],
                      device uint *arguments [[buffer(2)]], uint at [[thread_position_in_grid]]) {
    if (at == 0u) {
        sum[0] = uint(counts[0] + counts[1] + counts[2] + counts[3]);
    }
    arguments[at * 4u] = 6u;
    arguments[at * 4u + 1u] = counts[at] != 0ul ? 1u : 0u;
    arguments[at * 4u + 2u] = 0u;
    arguments[at * 4u + 3u] = 0u;
}
