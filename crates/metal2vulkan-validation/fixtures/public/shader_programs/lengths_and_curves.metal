// Owned fixture: squared lengths and distances, determinants, and the points and derivatives of
// every curve of MSL's curve functions, each from whole numbers. Read by the conformance suite's
// `quiet_words` family. Each answer is a whole number of 64ths and is written as that number, so no
// rounding of a step shows. Written for this repository; no third-party source. Loop-free.
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;

template <typename T>
static int4 whole(T value) { return int4(rint(float4(value) * 64)); }

// `p` holds five points a thread, whole numbers from -12 to 12.
kernel void lc_lengths(const device int4 *p [[buffer(0)]], device int4 *out [[buffer(1)]],
                       uint tid [[thread_position_in_grid]]) {
    const device int4 *q = p + 5 * tid;
    float4 a = float4(q[0]), b = float4(q[1]), c = float4(q[2]), d = float4(q[3]);
    half4 g = half4(q[0]), h = half4(q[1]), k = half4(q[2]), l = half4(q[3]) / 4;
    device int4 *o = out + 6 * tid;
    o[0] = whole(float4(length_squared(a), length_squared(a.xyz), length_squared(a.xy), 0));
    o[1] = whole(float4(distance_squared(a, b), distance_squared(a.xyz, b.xyz),
                        distance_squared(a.xy, b.xy), 0));
    o[2] = whole(float4(length_squared(g.xy), length_squared(g.xyz), distance_squared(g.zw, h.zw),
                        distance_squared(g.xyz, h.xyz)));
    o[3] = whole(float4(determinant(float2x2(a.xy, b.xy)),
                        determinant(float3x3(a.xyz, b.xyz, c.xyz)),
                        determinant(float4x4(a, b, c, d)), 0));
    o[4] = whole(float4(determinant(half2x2(g.xy, h.xy)), determinant(half2x2(h.zw, k.xy)),
                        determinant(half3x3(half3(1, 0, 0), h.xyz, k.xyz)),
                        determinant(half2x2(l.xy, g.zw))));
    o[5] = whole(float4(dot(a, b), dot(a.xyz, c.xyz), dot(b.xy, d.xy), dot(g.xy, h.xy)));
}

// The points are taken six times, and `t` is a quarter of the thread's number.
kernel void lc_curves(const device int4 *p [[buffer(0)]], device int4 *out [[buffer(1)]],
                      uint tid [[thread_position_in_grid]]) {
    float4 a = 6 * float4(p[0]), b = 6 * float4(p[1]), c = 6 * float4(p[2]), d = 6 * float4(p[3]);
    float t = float(tid) / 4;
    device int4 *o = out + 15 * tid;
    o[0] = whole(bezier(t, a, b, c));
    o[1] = whole(bezier_derivative(t, a, b, c));
    o[2] = whole(bezier_second_derivative(t, a, b, c));
    o[3] = whole(bezier(t, a, b, c, d));
    o[4] = whole(bezier_derivative(t, a, b, c, d));
    o[5] = whole(bezier_second_derivative(t, a, b, c, d));
    o[6] = whole(bspline(t, a, b, c) + bspline_derivative(t, b, c, d));
    o[7] = whole(bspline_second_derivative(t, a, b, c));
    o[8] = whole(bspline(t, a, b, c, d));
    o[9] = whole(bspline_derivative(t, a, b, c, d));
    o[10] = whole(bspline_second_derivative(t, a, b, c, d));
    o[11] = whole(hermite(t, a, b, c, d) + hermite_second_derivative(t, a, b, c, d));
    o[12] = whole(hermite_derivative(t, a, b, c, d));
    o[13] = whole(catmull_rom(t, a, b, c, d));
    o[14] = whole(catmull_rom_derivative(t, a, b, c, d) +
                  catmull_rom_second_derivative(t, a, b, c, d));
}
