// Owned fixture: fragment functions whose integer colours have one, two and three lanes of 16 and of
// 32 bits, alone and four different ones together.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

vertex float4 covers_all(uint v [[vertex_id]]) {
    return float4(v == 1 ? 3.0f : -1.0f, v == 2 ? 3.0f : -1.0f, 0.0f, 1.0f);
}

// The number of a pixel of a target 8 wide.
static uint pixel(float4 at) { return uint(at.y) * 8 + uint(at.x); }

#define COLOURS(NUMBER)                                                                              \
    fragment NUMBER one_##NUMBER(float4 at [[position]], constant NUMBER *numbers [[buffer(0)]]) {   \
        return numbers[pixel(at)];                                                                   \
    }                                                                                                \
    fragment NUMBER##2 two_##NUMBER(float4 at [[position]], constant NUMBER *numbers [[buffer(0)]]) { \
        uint p = pixel(at);                                                                          \
        return NUMBER##2(numbers[p], numbers[31 - p]);                                               \
    }                                                                                                \
    fragment NUMBER##3 three_##NUMBER(float4 at [[position]], constant NUMBER *numbers [[buffer(0)]]) { \
        uint p = pixel(at);                                                                          \
        return NUMBER##3(numbers[p], numbers[31 - p], numbers[p ^ 1]);                               \
    }
COLOURS(short)
COLOURS(ushort)
COLOURS(int)
COLOURS(uint)

struct Four {
    short first [[color(0)]];
    ushort2 second [[color(1)]];
    int2 third [[color(2)]];
    uint3 fourth [[color(3)]];
};
fragment Four four_unlike(float4 at [[position]], constant short *shorts [[buffer(0)]],
                          constant ushort *ushorts [[buffer(1)]], constant int *ints [[buffer(2)]],
                          constant uint *uints [[buffer(3)]]) {
    uint p = pixel(at);
    Four four;
    four.first = shorts[p];
    four.second = ushort2(ushorts[p], ushorts[31 - p]);
    four.third = int2(ints[p], ints[31 - p]);
    four.fourth = uint3(uints[p], uints[31 - p], uints[p ^ 1]);
    return four;
}
