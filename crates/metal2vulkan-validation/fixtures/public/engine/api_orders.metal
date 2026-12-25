// Owned fixture: the functions the conformance cases of queues, events and indirect commands run:
// words worked on in place, texels filled, stepped and read, and a draw whose corners and value
// come from the buffers its command binds. Written for this repository; no third-party source.
// Loop-free.
#include <metal_stdlib>
using namespace metal;

// out[i] = in[i] * k.x + k.y.
kernel void aor_words(device uint *out [[buffer(0)]], const device uint *in [[buffer(1)]],
                      constant uint2 &k [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    out[i] = in[i] * k.x + k.y;
}

// Texel (x, y) of an 8-wide texture takes (y * 8 + x) * k.x + k.y.
kernel void aor_fill(texture2d<uint, access::write> t [[texture(0)]],
                     constant uint2 &k [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    t.write(uint4((p.y * 8u + p.x) * k.x + k.y), p);
}

// Each texel takes itself times k.x plus k.y.
kernel void aor_step(texture2d<uint, access::read_write> t [[texture(0)]],
                     constant uint2 &k [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    t.write(uint4(t.read(p).x * k.x + k.y), p);
}

// The texel under each thread, as a word.
kernel void aor_texels(texture2d<uint, access::read> t [[texture(0)]],
                       device uint *out [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    out[p.y * 8u + p.x] = t.read(p).x;
}

struct AorVertex {
    float4 position [[position]];
    float size [[point_size]];
};

// A corner in pixels of an 8x8 target, each instance one pixel further right.
vertex AorVertex aor_corner(const device float2 *corners [[buffer(0)]], uint v [[vertex_id]],
                            uint n [[instance_id]]) {
    AorVertex out;
    float2 at = corners[v] + float2(float(n), 0.0);
    out.position = float4(at.x / 4.0 - 1.0, 1.0 - at.y / 4.0, 0.0, 1.0);
    out.size = 1.0;
    return out;
}

fragment uint aor_value(const device uint &value [[buffer(0)]]) {
    return value;
}
