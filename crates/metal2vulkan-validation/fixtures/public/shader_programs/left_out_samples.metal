// Owned fixture: fragments that leave samples out, for the conformance suite's case
// `tests-of-samples-left-out`. The vertex function covers the target with one triangle at one depth.
// Each fragment function writes a colour whose alpha the draw names, for alpha to coverage; its twins
// return a depth too, or a sample mask, or both, or discard where the draw says so, or ask for the tests
// before them.
// Written for this repository; no third-party source. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct How {
    float alpha;
    float depth;
    uint mask;
    uint discards;
};

struct Cover {
    float4 position [[position]];
};

vertex Cover cover_at(uint vid [[vertex_id]], constant float &z [[buffer(0)]]) {
    float2 at = float2(vid == 1 ? 3.0 : -1.0, vid == 2 ? 3.0 : -1.0);
    return {float4(at, z, 1.0)};
}

static float4 color(constant How &how) {
    return float4(1.0, 0.0, 0.0, how.alpha);
}

struct Deep {
    float4 color [[color(0)]];
    float depth [[depth(any)]];
};

struct Masked {
    float4 color [[color(0)]];
    uint mask [[sample_mask]];
};

struct DeepMasked {
    float4 color [[color(0)]];
    float depth [[depth(any)]];
    uint mask [[sample_mask]];
};

fragment float4 plain(constant How &how [[buffer(0)]]) {
    return color(how);
}

fragment Deep deep(constant How &how [[buffer(0)]]) {
    return {color(how), how.depth};
}

fragment Masked masked(constant How &how [[buffer(0)]]) {
    return {color(how), how.mask};
}

fragment DeepMasked deep_masked(constant How &how [[buffer(0)]]) {
    return {color(how), how.depth, how.mask};
}

fragment float4 discarding(constant How &how [[buffer(0)]]) {
    if (how.discards != 0) {
        discard_fragment();
    }
    return color(how);
}

fragment Deep deep_discarding(constant How &how [[buffer(0)]]) {
    if (how.discards != 0) {
        discard_fragment();
    }
    return {color(how), how.depth};
}

[[early_fragment_tests]] fragment float4 early(constant How &how [[buffer(0)]]) {
    return color(how);
}

[[early_fragment_tests]] fragment float4 early_discarding(constant How &how [[buffer(0)]]) {
    if (how.discards != 0) {
        discard_fragment();
    }
    return color(how);
}
