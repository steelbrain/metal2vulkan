// metal-std: metal4.0
//
// Owned fixture: vertex functions that write a hash of each attribute they fetch, for the case
// vertex-layouts-drawn-by-lot. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// Where a draw's words go: the first of them, the instance the draw starts from, and the vertices an
// instance has room for.
struct Place {
    uint words;
    uint first_instance;
    uint vertices;
};

// Attributes of 32-bit numbers, one after another.
struct Whole {
    uint4 a [[attribute(0)]];
    int4 b [[attribute(1)]];
    uint2 c [[attribute(2)]];
    int d [[attribute(3)]];
    float4 e [[attribute(4)]];
    float4 f [[attribute(5)]];
    float3 g [[attribute(6)]];
    float2 h [[attribute(7)]];
};

// Attributes of 16-bit numbers among them, at places far apart.
struct Mixed {
    ushort4 a [[attribute(0)]];
    short2 b [[attribute(3)]];
    half4 c [[attribute(5)]];
    float2 d [[attribute(6)]];
    uint3 e [[attribute(9)]];
    int3 f [[attribute(17)]];
    half2 g [[attribute(20)]];
    float h [[attribute(30)]];
};

// Few, of which the function leaves out one.
struct Few {
    float4 a [[attribute(1)]];
    uint b [[attribute(2)]];
    float3 unread [[attribute(4)]];
    short4 c [[attribute(11)]];
};

static uint hash(uint4 lanes) {
    uint all = 17;
    for (uint k = 0; k < 4; k++) {
        all = (all ^ lanes[k]) * 0x9E3779B1u;
        all ^= all >> 15;
    }
    return all;
}

// A normalized or small number is a whole one over `scale`.
static uint hash(float4 lanes, float scale) {
    return hash(as_type<uint4>(int4(rint(lanes * scale))));
}

static device uint *words_of(device uint *out, constant Place &place, uint vertex_id, uint instance_id) {
    return out + place.words + ((instance_id - place.first_instance) * place.vertices + vertex_id) * 8;
}

vertex void fetch_whole(Whole in [[stage_in]], device uint *out [[buffer(28)]], constant Place &place [[buffer(29)]],
    constant float *scales [[buffer(30)]], uint vertex_id [[vertex_id]], uint instance_id [[instance_id]]) {
    device uint *to = words_of(out, place, vertex_id, instance_id);
    to[0] = hash(in.a);
    to[1] = hash(as_type<uint4>(in.b));
    to[2] = hash(uint4(in.c, 0, 0));
    to[3] = hash(uint4(as_type<uint>(in.d), 0, 0, 0));
    to[4] = hash(in.e, scales[4]);
    to[5] = hash(in.f, scales[5]);
    to[6] = hash(float4(in.g, 0), scales[6]);
    to[7] = hash(float4(in.h, 0, 0), scales[7]);
}

vertex void fetch_mixed(Mixed in [[stage_in]], device uint *out [[buffer(28)]], constant Place &place [[buffer(29)]],
    constant float *scales [[buffer(30)]], uint vertex_id [[vertex_id]], uint instance_id [[instance_id]]) {
    device uint *to = words_of(out, place, vertex_id, instance_id);
    to[0] = hash(uint4(in.a));
    to[1] = hash(uint4(as_type<uint2>(int2(in.b)), 0, 0));
    to[2] = hash(float4(in.c), scales[2]);
    to[3] = hash(float4(in.d, 0, 0), scales[3]);
    to[4] = hash(uint4(in.e, 0));
    to[5] = hash(uint4(as_type<uint3>(in.f), 0));
    to[6] = hash(float4(float2(in.g), 0, 0), scales[6]);
    to[7] = hash(float4(in.h, 0, 0, 0), scales[7]);
}

vertex void fetch_few(Few in [[stage_in]], device uint *out [[buffer(28)]], constant Place &place [[buffer(29)]],
    constant float *scales [[buffer(30)]], uint vertex_id [[vertex_id]], uint instance_id [[instance_id]]) {
    device uint *to = words_of(out, place, vertex_id, instance_id);
    to[0] = hash(in.a, scales[0]);
    to[1] = hash(uint4(in.b, 0, 0, 0));
    to[2] = hash(as_type<uint4>(int4(in.c)));
}
