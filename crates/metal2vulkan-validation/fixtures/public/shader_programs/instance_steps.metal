// A vertex function that writes what each instance's attributes held.
#include <metal_stdlib>
using namespace metal;

struct Held {
    float4 a [[attribute(0)]];
    uint b [[attribute(1)]];
};

struct Shown {
    float4 a;
    uint4 b;
};

vertex void is_shown(Held in [[stage_in]], device Shown *out [[buffer(0)]],
                     uint at [[instance_id]]) {
    out[at] = {in.a, uint4(in.b, at, 0, 0)};
}

// The same, beside words the function reads of the buffer its attributes come from.
vertex void is_both(Held in [[stage_in]], device Shown *out [[buffer(0)]],
                    constant uint *same [[buffer(1)]], constant uint &step [[buffer(2)]],
                    uint at [[vertex_id]]) {
    out[at] = {in.a, uint4(in.b, at, same[at * step + 4], same[at * step + 5])};
}
