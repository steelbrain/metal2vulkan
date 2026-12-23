// Owned fixture: the derivatives of a `half`, which Metal's library gives as a `half`. Each pixel of
// an 8 by 8 target reads its own `half` of a table and writes the three derivatives across its quad,
// widened to `float`, and whether the third compares at or above one. Most differences of two of the
// table's values are no `half`. Written for this repository; no third-party source. Loop-free.
#include <metal_stdlib>
using namespace metal;

// One triangle over the whole target.
vertex float4 hd_triangle(uint v [[vertex_id]]) {
    return float4(v == 1 ? 3.0f : -1.0f, v == 2 ? 3.0f : -1.0f, 0.0f, 1.0f);
}

fragment float4 hd_differences(float4 position [[position]],
                               constant half *table [[buffer(0)]]) {
    uint2 at = uint2(position.xy);
    half h = table[at.y * 8 + at.x];
    half x = dfdx(h);
    half y = dfdy(h);
    half w = fwidth(h);
    return float4(float(x), float(y), float(w), w >= 1.0h ? 1.0f : 0.0f);
}
