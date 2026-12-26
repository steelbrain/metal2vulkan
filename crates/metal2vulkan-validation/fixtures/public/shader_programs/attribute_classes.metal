// Owned fixture: vertex functions that each read one attribute of one declared type and write what
// they read, the integers widened to 32 bits. Read by the suite's `attribute_classes` family.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

#define READS(TYPE, WORDS)                                                                         \
    struct Held_##TYPE {                                                                           \
        TYPE a [[attribute(0)]];                                                                   \
    };                                                                                             \
    vertex void ac_##TYPE(Held_##TYPE in [[stage_in]], device WORDS *out [[buffer(0)]],            \
                          uint at [[vertex_id]]) {                                                 \
        out[at] = WORDS(in.a);                                                                     \
    }

READS(float4, float4)
READS(half4, float4)
READS(int4, int4)
READS(uint4, uint4)
READS(short4, int4)
READS(ushort4, uint4)
