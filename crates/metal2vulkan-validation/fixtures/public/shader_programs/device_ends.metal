// Owned fixture: a sampler of a level bias past -15, a vertex fetched once for hundreds of millions
// of instances, a fragment function that reads a render target's own memory as a texture buffer, and
// one of a million calls that no pixel makes. Read by the suite's
// `device_counts`, `one_pass_limits` and `counted_limits` families. Written for this repository; no
// third-party source.
#include <metal_stdlib>
using namespace metal;

constexpr sampler least(coord::normalized, filter::nearest, mip_filter::nearest, bias(-15.5f));

// The level an implicit sample reads, `scale` texels of the first one a pixel.
fragment float4 de_biased(float4 position [[position]], texture2d<float> levels [[texture(0)]],
                          constant float &scale [[buffer(0)]]) {
    return levels.sample(least, position.xy * scale);
}

struct Stepped {
    uint value [[attribute(0)]];
};

struct Column {
    float4 position [[position]];
    uint value [[flat]];
};

// A strip of four vertices over the instance's column of four.
vertex Column de_stepped(Stepped in [[stage_in]], uint at [[vertex_id]],
                         uint instance [[instance_id]]) {
    Column out;
    out.position = float4(-1.0f + 0.5f * float(instance + (at & 1u)),
                          (at & 2u) ? 1.0f : -1.0f, 0.5f, 1.0f);
    out.value = in.value;
    return out;
}

fragment uint4 de_value(Column in [[stage_in]]) {
    return uint4(in.value, 1, 2, 3);
}

// The texel eight to the right, of rows of `width` texels.
fragment float4 de_row(float4 position [[position]], texture_buffer<float> held [[texture(0)]],
                       constant uint &width [[buffer(0)]]) {
    uint2 at = uint2(position.xy);
    return held.read(at.y * width + at.x + 8);
}

// Twice the calls of the function below it: `doubled<N>` runs 2^N leaves.
template <int N>
[[clang::noinline]] static uint doubled(uint x) {
    return doubled<N - 1>(x * 3u + uint(N)) ^ doubled<N - 1>(x + 0x9e37u);
}

template <>
[[clang::noinline]] uint doubled<0>(uint x) {
    x ^= x << 13;
    x ^= x >> 17;
    return x ^ x << 5;
}

// Only a pixel past the thousandth column makes the calls.
fragment uint4 de_doubled(float4 position [[position]]) {
    uint x = uint(position.x);
    if (x > 1000u) {
        x = doubled<20>(x);
    }
    return uint4(x, 1u, 2u, 3u);
}
