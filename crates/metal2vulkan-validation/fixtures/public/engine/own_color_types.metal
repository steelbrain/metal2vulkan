// Owned fixture: a fragment function that reads colour 0 as each type a colour may be read as, and
// writes what it read to colour 1. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct Placed {
    float4 at [[position]];
};

vertex Placed oct_vertex(uint v [[vertex_id]]) {
    return {float4(v == 1 ? 3.0 : -1.0, v == 2 ? 3.0 : -1.0, 0.0, 1.0)};
}

struct Seen {
    float4 seen [[color(1)]];
};

#define READS(name, type)                                                                          \
    fragment Seen name(type own [[color(0)]]) {                                                    \
        return {float4(own)};                                                                      \
    }

READS(oct_half, half4)
READS(oct_float, float4)
READS(oct_uint, uint4)
READS(oct_int, int4)
READS(oct_ushort, ushort4)
READS(oct_short, short4)

struct Both {
    half4 own [[color(0)]];
    float4 seen [[color(1)]];
};

// Swaps colour 0's channels, and says what it held.
fragment Both oct_swapped(half4 own [[color(0)]]) {
    return {half4(own.gbr, 1.0h), float4(own)};
}

fragment half4 oct_solid(constant float4 &color [[buffer(0)]]) {
    return half4(color);
}
