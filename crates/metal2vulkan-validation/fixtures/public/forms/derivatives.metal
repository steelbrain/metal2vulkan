// Owned fixture: MSL's derivative functions, on one lane and on vectors of two, three and four of
// `float` and of `half`.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// The derivatives of plain sums of the pixel's coordinates are whole numbers. A channel holds a
// lane of the vector of four, 32 times one of three (or the one lane), and 1024 times one of two.
template <typename S>
static float4 lanes(vec<S, 4> four, vec<S, 3> three, vec<S, 2> two, S one) {
    return float4(four) + 32 * float4(float3(three), one) + 1024 * float4(float2(two), 0, 0);
}
#define OF(F, S, V) lanes<S>(F(V), F(V.yzw), F(V.zy), F(V.w))

struct Slopes {
    float4 x_float [[color(0)]], y_float [[color(1)]], width_float [[color(2)]];
    float4 x_half [[color(3)]], y_half [[color(4)]], width_half [[color(5)]];
};

fragment Slopes slopes(float4 position [[position]]) {
    float x = position.x, y = position.y;
    float4 v = float4(3 * x + y, 2 * y - x, 5 * x - 4 * y, x + 7 * y);
    half4 h = half4(v);
    return {OF(dfdx, float, v), OF(dfdy, float, v), OF(fwidth, float, v),
            OF(dfdx, half, h), OF(dfdy, half, h), OF(fwidth, half, h)};
}
