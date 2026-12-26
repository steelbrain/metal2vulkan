// Owned fixture: fragment functions that read [[sample_mask]] and [[sample_id]], so that Metal
// runs them once per covered sample, and that discard or look across their quad. A discard ends one
// sample's run; a derivative or a quad operation pairs the quad's runs at one sample. Each function
// returns the same color from every run of a pixel, and each run writes its own word: its pixel's
// four words begin at 4 * (y * 4 + x), one per sample, and its count is 64 words later. The
// triangle covers the lower left half of a 4x4 target inside the viewport, so no clipping splits
// it, and its diagonal parts the samples of four pixels. The kernel alone loops, over a pixel's
// samples.
#include <metal_stdlib>
using namespace metal;

struct PassPoint {
    float4 position [[position]];
};

vertex PassPoint cvp_vertex(uint id [[vertex_id]]) {
    float2 p = float2(float(id & 1u), float(id >> 1));
    return PassPoint { float4(p * 2.0 - 1.0, 0.5, 1.0) };
}

// The same triangle mirrored, the lower right half, and nearer.
vertex PassPoint cvp_vertex_near(uint id [[vertex_id]]) {
    float2 p = float2(float(id & 1u), float(id >> 1));
    return PassPoint { float4(1.0 - p.x * 2.0, p.y * 2.0 - 1.0, 0.25, 1.0) };
}

fragment uint cvp_plain() {
    return 0x5000u;
}

static void cvp_mark(device atomic_uint *words, uint2 pixel, uint sample, uint word) {
    uint slot = (pixel.y * 4u + pixel.x) * 4u + sample;
    atomic_fetch_or_explicit(&words[slot], word, memory_order_relaxed);
    atomic_fetch_add_explicit(&words[64u + slot], 1u, memory_order_relaxed);
}

// Marks its word, then discards every other sample, a checkerboard over the pixels. A discarded run
// is a helper, whose writes behind the discard reach no memory, as cvp_discard_derivative's do not;
// an M3 Max lands them in a function that, like this one, does nothing across its quad after the
// discard, so what this one writes lies ahead of it.
fragment uint cvp_discard(PassPoint in [[stage_in]], uint mask [[sample_mask]],
                          uint sample [[sample_id]], device atomic_uint *words [[buffer(0)]]) {
    uint2 pixel = uint2(in.position.xy);
    cvp_mark(words, pixel, sample, 0x100u | mask);
    if (((pixel.x + pixel.y + sample) & 1u) == 0u) {
        discard_fragment();
    }
    return 0x1000u | pixel.x | (pixel.y << 4);
}

struct Kept {
    uint color [[color(0)]];
    uint mask [[sample_mask]];
};

// The same beside a mask of its own, which keeps samples 1 and 2: a sample is stored where its run
// neither discards nor leaves its bit out.
fragment Kept cvp_discard_masked(PassPoint in [[stage_in]], uint mask [[sample_mask]],
                                 uint sample [[sample_id]],
                                 device atomic_uint *words [[buffer(0)]]) {
    uint2 pixel = uint2(in.position.xy);
    cvp_mark(words, pixel, sample, 0x100u | mask);
    if (((pixel.x + sample) & 1u) == 0u) {
        discard_fragment();
    }
    return Kept { 0x1000u | pixel.x | (pixel.y << 4), 0b0110u };
}

// A value that rises by 4 a pixel across, by 32 a pixel down and by 256 a sample: its derivatives
// are 4 and 32 where the quad's runs are paired at one sample. The color says whether the run's
// sample is covered, which it is in every run.
fragment uint cvp_derivative(PassPoint in [[stage_in]], uint mask [[sample_mask]],
                             uint sample [[sample_id]], device atomic_uint *words [[buffer(0)]]) {
    uint2 pixel = uint2(in.position.xy);
    float v = float(pixel.x * 4u + pixel.y * 32u + sample * 256u);
    uint across = uint(int(dfdx(v))) & 0xffu;
    uint down = uint(int(dfdy(v))) & 0xffu;
    cvp_mark(words, pixel, sample, across | (down << 8) | (mask << 16));
    return 0x2000u | ((mask >> sample) & 1u);
}

// The horizontal neighbor's pixel and sample: a value where the neighbor's pixel covers that sample,
// and undefined, as a helper's is, where it does not.
fragment uint cvp_neighbor(PassPoint in [[stage_in]], uint mask [[sample_mask]],
                           uint sample [[sample_id]], device atomic_uint *words [[buffer(0)]]) {
    uint2 pixel = uint2(in.position.xy);
    uint other = quad_shuffle_xor(0x80u | pixel.x | (pixel.y << 2) | (sample << 4), ushort(1));
    cvp_mark(words, pixel, sample, other | (mask << 8));
    return 0x3000u | ((mask >> sample) & 1u);
}

// A discard, then a derivative, which Metal's discarded run still takes part in.
fragment uint cvp_discard_derivative(PassPoint in [[stage_in]], uint mask [[sample_mask]],
                                     uint sample [[sample_id]],
                                     device atomic_uint *words [[buffer(0)]]) {
    uint2 pixel = uint2(in.position.xy);
    if (((pixel.x + sample) & 1u) == 0u) {
        discard_fragment();
    }
    float v = float(pixel.x * 4u + pixel.y * 32u + sample * 256u);
    uint across = uint(int(dfdx(v))) & 0xffu;
    uint down = uint(int(dfdy(v))) & 0xffu;
    cvp_mark(words, pixel, sample, across | (down << 8) | (mask << 16));
    return 0x4000u | ((mask >> sample) & 1u);
}

// Behind the nearer triangle, under early tests: the coverage left after them, which is the samples
// that run. Every run of a pixel returns it.
[[early_fragment_tests]]
fragment uint cvp_post_depth(PassPoint in [[stage_in]],
                             uint mask [[sample_mask, post_depth_coverage]],
                             uint sample [[sample_id]],
                             device atomic_uint *words [[buffer(0)]]) {
    cvp_mark(words, uint2(in.position.xy), sample, 0x100u | mask);
    return 0x6000u | mask;
}

// Each sample's texel of a multisampled target.
kernel void cvp_read(texture2d_ms<uint> target [[texture(0)]], device uint *out [[buffer(1)]],
                     uint2 g [[thread_position_in_grid]]) {
    uint n = target.get_num_samples();
    for (uint s = 0; s < n; s++) {
        out[(g.y * target.get_width() + g.x) * n + s] = target.read(g, s).r;
    }
}
