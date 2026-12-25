// Owned fixture: `interpolate_at_offset` at an offset read from a buffer, where not every pixel of a
// quad reaches the read: on one side of a branch, behind a discard of every other pixel, and in a
// loop whose count is each pixel's own. The varyings are each pixel's place in the target, so a read
// at an offset is the pixel plus the offset; every result is rounded to a sixteenth of a pixel, which
// the offsets are whole numbers of.
// Written for this repository; no third-party source. The loop runs at most 4 times.
#include <metal_stdlib>
using namespace metal;

struct IroVarying {
    float4 position [[position]];
    float2 p;
    float2 n;
};

struct IroIn {
    interpolant<float2, interpolation::perspective> p;
    interpolant<float2, interpolation::no_perspective> n;
};

// The whole target's rectangle, of `size` pixels.
vertex IroVarying iro_place(uint vid [[vertex_id]], constant float2 &size [[buffer(0)]]) {
    bool right = vid == 1u || vid == 3u || vid == 4u;
    bool up = vid == 2u || vid == 4u || vid == 5u;
    IroVarying out;
    out.position = float4(right ? 1.0f : -1.0f, up ? 1.0f : -1.0f, 0.0f, 1.0f);
    out.p = float2(right ? size.x : 0.0f, up ? 0.0f : size.y);
    out.n = out.p;
    return out;
}

static float4 sixteenths(float4 v) {
    return rint(v * 16.0f) / 16.0f;
}

// The odd columns read at offsets[0]; the even ones at their center.
fragment float4 iro_in_a_branch(IroIn in [[stage_in]], float4 position [[position]],
                                constant float2 *offsets [[buffer(0)]]) {
    float4 read;
    if ((uint(position.x) & 1u) != 0u) {
        read = float4(in.p.interpolate_at_offset(offsets[0]),
                      in.n.interpolate_at_offset(offsets[0]));
    } else {
        read = float4(in.p.interpolate_at_center(), in.n.interpolate_at_center());
    }
    return sixteenths(read);
}

// Every other pixel, as on a chessboard, is discarded; the rest read at offsets[1].
fragment float4 iro_after_a_discard(IroIn in [[stage_in]], float4 position [[position]],
                                    constant float2 *offsets [[buffer(0)]]) {
    uint2 at = uint2(position.xy);
    if (((at.x ^ at.y) & 1u) != 0u) {
        discard_fragment();
    }
    return sixteenths(float4(in.p.interpolate_at_offset(offsets[1]),
                             in.n.interpolate_at_offset(offsets[1])));
}

// The sum of the reads at the first (x + y) mod 4 + 1 offsets.
fragment float4 iro_in_a_loop(IroIn in [[stage_in]], float4 position [[position]],
                              constant float2 *offsets [[buffer(0)]]) {
    uint2 at = uint2(position.xy);
    uint count = ((at.x + at.y) & 3u) + 1u;
    float4 sum = 0.0f;
    for (uint k = 0u; k < count; k++) {
        sum += float4(in.p.interpolate_at_offset(offsets[k]),
                      in.n.interpolate_at_offset(offsets[k]));
    }
    return sixteenths(sum);
}
