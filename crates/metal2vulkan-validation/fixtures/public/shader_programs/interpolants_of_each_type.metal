// Owned fixture: every function of an `interpolant` of every type it has, with perspective and
// without: `float` and `half`, alone and in vectors of two, three and four. Each pixel writes what
// it reads, in sixteenths, into words of its own.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct Drawn {
    float4 position [[position]];
    float4 a0;
    float3 a1;
    float2 a2;
    float a3;
    half4 a4;
    half3 a5;
    half2 a6;
    half a7;
    float4 b0;
    float3 b1;
    float2 b2;
    float b3;
    half4 b4;
    half3 b5;
    half2 b6;
    half b7;
};

// A triangle over the viewport's upper-left half, `reach` pixels a side. An input holds the pixel
// place it lies at, from either side, and its own number.
vertex Drawn iet_place(uint v [[vertex_id]], constant float &reach [[buffer(0)]]) {
    float2 corner = float2(v == 1, v == 2);
    float2 at = corner * reach;
    float4 held = float4(at, 8 - at);
    Drawn out;
    out.position = float4(2 * corner.x - 1, 1 - 2 * corner.y, 0.5f, 1);
    out.a0 = held;
    out.a1 = held.xyz + 1;
    out.a2 = held.xy + 2;
    out.a3 = held.x + 3;
    out.a4 = half4(held + 4);
    out.a5 = half3(held.xyz + 5);
    out.a6 = half2(held.xy + 6);
    out.a7 = half(held.y + 7);
    out.b0 = held + 8;
    out.b1 = held.xyz + 9;
    out.b2 = held.xy + 10;
    out.b3 = held.x + 11;
    out.b4 = half4(held + 12);
    out.b5 = half3(held.xyz + 13);
    out.b6 = half2(held.xy + 14);
    out.b7 = half(held.y + 15);
    return out;
}

template <typename T> using Bent = interpolant<T, interpolation::perspective>;
template <typename T> using Flat = interpolant<T, interpolation::no_perspective>;

struct Read {
    float4 position [[position]];
    Bent<float4> a0;
    Bent<float3> a1;
    Bent<float2> a2;
    Bent<float> a3;
    Bent<half4> a4;
    Bent<half3> a5;
    Bent<half2> a6;
    Bent<half> a7;
    Flat<float4> b0;
    Flat<float3> b1;
    Flat<float2> b2;
    Flat<float> b3;
    Flat<half4> b4;
    Flat<half3> b5;
    Flat<half2> b6;
    Flat<half> b7;
};

static void put(device int4 *out, float4 v) { *out = int4(rint(v * 16)); }
static void put(device int4 *out, float3 v) { put(out, float4(v, 0)); }
static void put(device int4 *out, float2 v) { put(out, float4(v, 0, 0)); }
static void put(device int4 *out, float v) { put(out, float4(v, 0, 0, 0)); }
static void put(device int4 *out, half4 v) { put(out, float4(v)); }
static void put(device int4 *out, half3 v) { put(out, float3(v)); }
static void put(device int4 *out, half2 v) { put(out, float2(v)); }
static void put(device int4 *out, half v) { put(out, float(v)); }

#define EACH(AT, READ)                                                                               \
    put(AT + 0, in.a0.READ); put(AT + 1, in.a1.READ); put(AT + 2, in.a2.READ);                       \
    put(AT + 3, in.a3.READ); put(AT + 4, in.a4.READ); put(AT + 5, in.a5.READ);                       \
    put(AT + 6, in.a6.READ); put(AT + 7, in.a7.READ); put(AT + 8, in.b0.READ);                       \
    put(AT + 9, in.b1.READ); put(AT + 10, in.b2.READ); put(AT + 11, in.b3.READ);                     \
    put(AT + 12, in.b4.READ); put(AT + 13, in.b5.READ); put(AT + 14, in.b6.READ);                    \
    put(AT + 15, in.b7.READ);

// Sixty-four reads a pixel of a target of four by four.
fragment float4 iet_reads(Read in [[stage_in]], device int4 *out [[buffer(0)]],
                          constant uint &sample [[buffer(1)]],
                          constant float2 &offset [[buffer(2)]]) {
    uint2 pixel = uint2(in.position.xy);
    device int4 *own = out + 64 * (4 * pixel.y + pixel.x);
    EACH(own, interpolate_at_center())
    EACH(own + 16, interpolate_at_centroid())
    EACH(own + 32, interpolate_at_sample(sample))
    EACH(own + 48, interpolate_at_offset(offset))
    return 0;
}
