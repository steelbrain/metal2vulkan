// Owned fixture: every access of a single-level 2D texture, through an argument buffer and through
// slots (`access.handle.lookup`, `texture.read.heap`, `sampler.heap.sample`), for a padded 10-bit
// plane (`R10Unorm_X6`, `RG10Unorm_X12`) against its value. Each thread takes `(u, v, level,
// gradient)` from `at` and writes ten results: a read of the texel that holds `(u, v)` (zero or
// past one reads outside), a sample, a sample at the level, a sample at a gradient of that many
// texture widths along each axis, the red and the green gather, a sample through a constexpr linear
// sampler, a `half` sample, and a nearest and a linear sample through constexpr pixel samplers. `pph_write` writes its position's texel, `pph_frame` takes one sample
// a thread over the grid, and the draw samples with the derivatives of a coordinate that moves
// `step` texture widths a pixel. Loop-free.
#include <metal_stdlib>
using namespace metal;

constexpr sampler edge(filter::linear, address::clamp_to_edge, coord::normalized);
constexpr sampler pixel_nearest(filter::nearest, address::clamp_to_edge, coord::pixel);
constexpr sampler pixel_linear(filter::linear, address::clamp_to_edge, coord::pixel);

struct Plane {
    texture2d<float> t;
    texture2d<half> h;
    sampler s;
};

static void accesses(texture2d<float> t, texture2d<half> h, sampler s, float4 p,
                     device float4 *out) {
    float2 size = float2(t.get_width(), t.get_height());
    out[0] = t.read(uint2(int2(floor(p.xy * size))));
    out[1] = t.sample(s, p.xy);
    out[2] = t.sample(s, p.xy, level(p.z));
    out[3] = t.sample(s, p.xy, gradient2d(float2(p.w, 0.0), float2(0.0, p.w)));
    out[4] = t.gather(s, p.xy, int2(0), component::x);
    out[5] = t.gather(s, p.xy, int2(0), component::y);
    out[6] = t.sample(edge, p.xy);
    out[7] = float4(h.sample(s, p.xy, level(p.z)));
    out[8] = t.sample(pixel_nearest, p.xy * size);
    out[9] = t.sample(pixel_linear, p.xy * size);
}

kernel void pph_handle(constant Plane &plane [[buffer(0)]], device const float4 *at [[buffer(1)]],
                       device float4 *out [[buffer(2)]], uint g [[thread_position_in_grid]]) {
    accesses(plane.t, plane.h, plane.s, at[g], out + 10 * g);
}

kernel void pph_slot(texture2d<float> t [[texture(0)]], texture2d<half> h [[texture(1)]],
                     sampler s [[sampler(0)]], device const float4 *at [[buffer(1)]],
                     device float4 *out [[buffer(2)]], uint g [[thread_position_in_grid]]) {
    accesses(t, h, s, at[g], out + 10 * g);
}

kernel void pph_frame(constant Plane &plane [[buffer(0)]], device float4 *out [[buffer(1)]],
                      uint2 g [[thread_position_in_grid]], uint2 n [[threads_per_grid]]) {
    out[g.x + n.x * g.y] = plane.t.sample(plane.s, (float2(g) + 0.5) / float2(n));
}

struct Target {
    texture2d<float, access::write> t;
};

kernel void pph_write(constant Target &target [[buffer(0)]],
                      device const float4 *values [[buffer(1)]],
                      uint2 g [[thread_position_in_grid]]) {
    target.t.write(values[g.x + target.t.get_width() * g.y], g);
}

struct Varying {
    float4 position [[position]];
    float2 step [[flat]];
};

// A triangle over the whole target.
vertex Varying pph_vertex(uint id [[vertex_id]], constant float2 &step [[buffer(0)]]) {
    float2 corner = float2(float((id & 1) << 2), float((id & 2) << 1));
    return Varying { float4(corner - 1.0, 0.0, 1.0), step };
}

fragment float4 pph_fragment(Varying in [[stage_in]], constant Plane &plane [[buffer(0)]]) {
    return plane.t.sample(plane.s, in.position.xy * in.step);
}
