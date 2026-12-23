// Owned fixture: points of any size, and primitives with a vertex at no place. Each vertex takes its
// whole clip-space position from buffer 0 at its vertex id, so a lane may be a NaN and `w` may be 0;
// `psp_point` also takes the draw's point size from buffer 1. The fragment function writes white.
// Written for this repository; no third-party source. Loop-free.
#include <metal_stdlib>
using namespace metal;

struct PspPoint {
    float4 position [[position]];
    float size [[point_size]];
};

vertex PspPoint psp_point(uint vid [[vertex_id]],
                          const device float4 *positions [[buffer(0)]],
                          constant float &size [[buffer(1)]]) {
    return {positions[vid], size};
}

struct PspPlain {
    float4 position [[position]];
};

vertex PspPlain psp_plain(uint vid [[vertex_id]],
                          const device float4 *positions [[buffer(0)]]) {
    return {positions[vid]};
}

fragment float4 psp_white() {
    return float4(1.0);
}
