#include <metal_stdlib>
using namespace metal;

struct Pair { float2 along; uint count; half4 tint; };
struct Nest { Pair pairs[2]; float3x3 turn; Pair last; };
enum class Mode : uint { plain, doubled };

// A function of each type a stitched function takes or returns.
[[stitchable]] float4 of_vectors(float4 a, float2 b, half4 c, half3 d, int2 e, uint4 f, uchar4 g, ushort2 h) {
    return a + float4(b, float2(c.xy)) + float4(float3(d), 0) + float4(float2(e), 0, 0) + float4(f) + float4(g) + float4(float2(h), 0, 0);
}
[[stitchable]] float of_scalars(float a, half b, int c, uint d, short e, ushort f, char g, uchar h, long i, ulong j, bool k) {
    return a + b + c + d + e + f + g + h + i + j + (k ? 1 : 0);
}
[[stitchable]] Pair of_structs(Pair one, Nest nest) {
    Pair out = nest.pairs[1]; out.along += one.along + nest.turn[0].xy; out.count += nest.last.count; return out;
}
[[stitchable]] float4x4 of_matrices(float4x4 a, float3x3 b, half2x2 c) { a[0] += float4(b[0], c[0].x); return a; }
[[stitchable]] half4 of_textures(texture2d<half> flat, texture2d<float, access::read> read, texture3d<float> deep, texture2d_array<float> layers,
                                 texturecube<float> cube, texture1d<float> line, texture2d<float, access::write> written, sampler smooth, float2 at) {
    written.write(read.read(uint2(at)), uint2(at));
    return flat.sample(smooth, at) + half4(deep.sample(smooth, float3(at, 0))) + half4(layers.sample(smooth, at, 0)) + half4(cube.sample(smooth, float3(at, 1))) + half4(line.sample(smooth, at.x));
}
[[stitchable]] float of_pointers(device float *written, constant Pair *pairs, const device uint *words, constant float4 &one, device Pair &out, uint at) {
    written[at] = pairs[at].along.x; out.count = words[at]; return one.x + pairs[0].along.y;
}
[[stitchable]] void of_nothing(device uint *written, uint at) { written[at] = at; }
[[stitchable]] uint of_modes(Mode mode, uint word) { return mode == Mode::doubled ? 2 * word : word; }
[[stitchable]] float of_packed(packed_float3 a, float3 b) { return a[0] + b.y; }
[[stitchable]] float of_locals(thread float &held, float by) { held += by; return held; }
[[visible]] float only_visible(float a, constant Pair &pair) { return a + pair.along.x; }
